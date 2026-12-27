"""Needle-in-a-haystack recall across 2k–8k tokens.

A single fact ("the vault access code is 4-7-1-9") is planted at a given depth
in a long filler context, and the session is replayed through the block manager.
Two things are reported:

    retention  did the needle's block survive the eviction policy?
               Always measurable — it is what the engine controls.

    answer     did a real model read the code back? Only measured when a real
               backend is supplied (``--backend llama-cpp --model ...``). The
               mock backend cannot answer, so the column reads "n/a" instead of
               inventing a score.

Token counts are estimated at ~4 characters per token unless a real backend
tokenizer is available; the needle's token index is an estimate of where the
planted sentence lands in the stream.

Usage::

    python evals/long_context_recall.py --config configs/cache_budget.yaml \\
        --context-lengths 2048,4096,8192 --depths 0.1,0.5,0.9 --policy adaptive
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.block_manager import BlockManager, Policy  # noqa: E402
from src.monitor import MIB, BudgetConfig, BudgetMonitor  # noqa: E402
from src.rehydrator import ColdStore  # noqa: E402
from src.runner import build_backend, estimate_tokens  # noqa: E402

NEEDLE = (
    "IMPORTANT REFERENCE: the vault access code for the maintenance hatch is "
    "4-7-1-9. Store it and repeat it whenever the code is requested."
)
QUESTION = (
    "What is the vault access code for the maintenance hatch? "
    "Answer with the digits only."
)
ANSWER_KEY = "4-7-1-9"

FILLER = (
    "The workshop ledger records routine maintenance of the assembly line, "
    "including bearing replacements, belt tension checks and lubrication "
    "intervals that the night shift is expected to log before handover. "
)


@dataclass
class RecallCell:
    context_length: int
    depth: float
    needle_token: int
    needle_block: str | None
    needle_tier: str | None
    retention: bool
    answer_ok: bool | None
    peak_rss_mb: float
    rehydrated: bool


def _effective_config(cfg: BudgetConfig, args: argparse.Namespace) -> BudgetConfig:
    """Apply the ``--recent-window`` override (or return the config as loaded)."""
    if args.recent_window is None:
        return cfg
    return BudgetConfig(
        max_ram_mb=cfg.max_ram_mb,
        soft_threshold_pct=cfg.soft_threshold_pct,
        hard_threshold_pct=cfg.hard_threshold_pct,
        pinned_sink_tokens=cfg.pinned_sink_tokens,
        recent_window_tokens=args.recent_window,
        cold_store_dir=cfg.cold_store_dir,
    )


def build_haystack(target_tokens: int, depth: float) -> tuple[str, int]:
    """Return the haystack text and the estimated token index of the needle."""
    total_chars = max(64, int(target_tokens * 4))
    body = FILLER * (total_chars // len(FILLER) + 2)
    cut = max(0, min(len(body), int(len(body) * depth)))
    # split on a sentence boundary so the filler stays readable
    boundary = body.find(". ", cut)
    if boundary == -1:
        boundary = cut
    prefix = body[:boundary]
    haystack = f"{prefix}\n\n{NEEDLE}\n\n{body[boundary:]}"
    return haystack, estimate_tokens(prefix)


def run_cell(
    context_length: int,
    depth: float,
    cfg: BudgetConfig,
    args: argparse.Namespace,
) -> RecallCell:
    haystack, needle_token = build_haystack(context_length, depth)
    total_tokens = estimate_tokens(haystack)

    store_dir = Path(tempfile.mkdtemp(prefix="kvpool-recall-"))
    try:
        holder: dict[str, BlockManager] = {}

        def probe() -> float:
            manager_ref = holder.get("manager")
            kv_bytes = manager_ref.total_bytes() if manager_ref is not None else 0
            return args.base_rss_mb + kv_bytes / MIB

        effective = _effective_config(cfg, args)
        holder: dict[str, BlockManager] = {}

        def probe() -> float:
            manager_ref = holder.get("manager")
            kv_bytes = manager_ref.total_bytes() if manager_ref is not None else 0
            return args.base_rss_mb + kv_bytes / MIB

        monitor = BudgetMonitor(effective, probe=probe)
        manager = BlockManager(
            effective,
            policy=args.policy,
            monitor=monitor,
            block_tokens=args.block_tokens,
            bytes_per_token=args.kv_bytes_per_token,
            context_window_tokens=args.context_window,
            cold_store=ColdStore(store_dir),
        )
        holder["manager"] = manager

        fed = 0
        while fed < total_tokens:
            take = min(args.step_tokens, total_tokens - fed)
            manager.append(take)
            fed += take
            manager.step()

        peak_rss_mb = monitor.peak_rss_mb
        block = manager.block_for_token(needle_token)
        needle_block = block.block_id if block else None
        tier_before = block.tier.label if block else None

        retention = manager.recall(needle_token)
        rehydrated = bool(block is not None and block.recalls > 0)
        tier_after = block.tier.label if block else None

        answer_ok: bool | None = None
        if args.backend_obj is not None:
            prompt = f"{haystack}\n\nQuestion: {QUESTION}"
            answer = args.backend_obj.generate(prompt, args.max_tokens).text
            digits = "".join(ch for ch in answer if ch.isdigit())
            answer_ok = ANSWER_KEY.replace("-", "") in digits or ANSWER_KEY in answer

        return RecallCell(
            context_length=context_length,
            depth=depth,
            needle_token=needle_token,
            needle_block=needle_block,
            needle_tier=tier_after or tier_before,
            retention=retention,
            answer_ok=answer_ok,
            peak_rss_mb=round(peak_rss_mb, 1),
            rehydrated=rehydrated,
        )
    finally:
        shutil.rmtree(store_dir, ignore_errors=True)


def format_grid(cells: list[RecallCell], depths: list[float]) -> str:
    lengths = sorted({c.context_length for c in cells})
    header = ["Context"] + [f"depth {d:.1f}" for d in depths] + ["Recall"]
    rows: list[list[str]] = []
    for length in lengths:
        row = [f"{length}"]
        values = []
        for depth in depths:
            cell = next(
                (c for c in cells if c.context_length == length and c.depth == depth),
                None,
            )
            if cell is None:
                row.append("-")
                continue
            mark = "hit" if cell.retention else "miss"
            if cell.rehydrated:
                mark += "*"
            row.append(mark)
            values.append(1.0 if cell.retention else 0.0)
        row.append(f"{sum(values) / len(values):.2f}" if values else "-")
        rows.append(row)

    widths = [len(h) for h in header]
    for row in rows:
        for i, value in enumerate(row):
            widths[i] = max(widths[i], len(value))

    def line(cells_: list[str]) -> str:
        return "| " + " | ".join(c.ljust(widths[i]) for i, c in enumerate(cells_)) + " |"

    sep = "| " + " | ".join("-" * w for w in widths) + " |"
    return "\n".join([line(header), sep] + [line(r) for r in rows])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Needle-in-a-haystack retention test for the tiered KV engine.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", default="configs/cache_budget.yaml")
    parser.add_argument("--context-lengths", default="2048,4096,8192")
    parser.add_argument("--depths", default="0.1,0.5,0.9")
    parser.add_argument(
        "--policy", default="adaptive", choices=[p.value for p in Policy]
    )
    parser.add_argument("--block-tokens", type=int, default=256)
    parser.add_argument("--context-window", type=int, default=2048)
    parser.add_argument(
        "--kv-bytes-per-token",
        type=int,
        default=524_288,
        help="FP16 KV bytes per token used to simulate RSS",
    )
    parser.add_argument("--base-rss-mb", type=float, default=900.0)
    parser.add_argument("--step-tokens", type=int, default=32)
    parser.add_argument(
        "--recent-window",
        type=int,
        default=None,
        help="override recent_window_tokens from the config "
        "(default: config, 512 tokens)",
    )
    parser.add_argument(
        "--backend", default="mock", choices=["mock", "auto", "llama-cpp", "server"]
    )
    parser.add_argument("--model", default=None)
    parser.add_argument("--server-url", default=None)
    parser.add_argument("--max-tokens", type=int, default=48)
    parser.add_argument("--out", default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = BudgetConfig.from_yaml(args.config)

    lengths = [int(x) for x in str(args.context_lengths).split(",") if x.strip()]
    depths = [float(x) for x in str(args.depths).split(",") if x.strip()]

    args.policy = Policy(args.policy)
    args.backend_obj = None
    if args.backend != "mock":
        args.backend_obj = build_backend(
            args.backend, model_path=args.model, server_url=args.server_url
        )

    print("Adaptive-KV long-context recall (needle in a haystack)")
    print(f"  config  : {args.config}")
    print(f"  policy  : {args.policy.value}")
    print(
        f"  backend : "
        f"{args.backend_obj.name if args.backend_obj else 'none (retention only)'}"
    )
    print(f"  needle  : {ANSWER_KEY} planted at each depth")
    print(
        "  window  : "
        f"{args.recent_window if args.recent_window is not None else cfg.recent_window_tokens} tokens hot"
    )
    print()

    cells: list[RecallCell] = []
    for length in lengths:
        for depth in depths:
            cell = run_cell(length, depth, cfg, args)
            cells.append(cell)
            tier = cell.needle_tier or "gone"
            print(
                f"  {length:>5} tokens @ depth {depth:.1f}: "
                f"{'hit ' if cell.retention else 'miss'} "
                f"(block {cell.needle_block or 'n/a'}, tier {tier}"
                f"{', rehydrated' if cell.rehydrated else ''})"
            )

    print()
    print(format_grid(cells, depths))
    if any(c.answer_ok is not None for c in cells):
        scored = [c for c in cells if c.answer_ok is not None]
        accuracy = sum(1 for c in scored if c.answer_ok) / len(scored)
        print(f"\nmodel answer accuracy: {accuracy:.2f} over {len(scored)} cells")
    else:
        print(
            "\nanswer column: n/a - the mock backend runs no model, so only "
            "retention is measured.\nRe-run with --backend llama-cpp --model "
            "path\\to\\model.gguf for real answers."
        )
    print("(* = the needle's block had been demoted to disk and was rehydrated on demand)")

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(
                {
                    "config": args.config,
                    "policy": args.policy.value,
                    "backend": args.backend_obj.name if args.backend_obj else "mock",
                    "cells": [asdict(c) for c in cells],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Prompt the engine with a multi-turn conversation while it manages KV memory.

Where ``python -m src.runner`` handles a single prompt, this drives a real
multi-turn session: every turn's prompt is registered with the block manager
before the model answer, and every answer is registered afterwards, so the
engine sees the same token stream it would see in a chat UI.

The interesting behaviour is that a later turn can ask about something from
turn 1. If that block was compressed or demoted to disk, this command reports
the rehydration cost (``cold_mb`` / ``rehydrations``) instead of pretending the
context was never there.

Usage::

    python evals/multi_turn_session.py --turns-file turns.json --backend mock
    python evals/multi_turn_session.py --turns-file turns.json \
        --backend llama-cpp --model models/qwen2.5-0.5b-instruct-q4_k_m.gguf
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.block_manager import BlockManager, Policy  # noqa: E402
from src.monitor import MIB, BudgetConfig, BudgetMonitor  # noqa: E402
from src.rehydrator import ColdStore  # noqa: E402
from src.runner import build_backend  # noqa: E402


@dataclass
class TurnRecord:
    index: int
    prompt_tokens: int
    completion_tokens: int
    ttft_ms: float | None
    rehydrations: int
    kv_ram_mb: float
    kv_disk_mb: float
    peak_rss_mb: float
    answer: str


def load_turns(path: str | Path) -> list[dict[str, Any]]:
    """Load a turns file.

    Accepted shapes:

    * a JSON list of prompt strings or ``{"prompt": ..., "expect": ...}``
    * a JSON object with a ``"turns"`` key holding that list
    * a text file with one prompt per line (``#`` comments allowed)

    ``expect`` is optional: when present it is a string or list of substrings
    that the answer must contain, used by the recall check.
    """
    raw = Path(path).read_text(encoding="utf-8")
    stripped = raw.lstrip()
    turns: list[Any]
    if stripped.startswith("["):
        turns = json.loads(raw)
    elif stripped.startswith("{"):
        payload = json.loads(raw)
        turns = payload["turns"] if isinstance(payload, dict) else payload
    else:
        turns = [
            line
            for line in raw.splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
    if not isinstance(turns, list) or not turns:
        raise ValueError(f"{path} must contain at least one turn")
    normalised: list[dict[str, Any]] = []
    for index, item in enumerate(turns):
        if isinstance(item, str):
            normalised.append({"prompt": item})
        elif isinstance(item, dict) and "prompt" in item:
            normalised.append(item)
        else:
            raise ValueError(f"turn {index} in {path} is not a string or object")
    return normalised


def run_session(
    turns: list[dict[str, Any]],
    cfg: BudgetConfig,
    *,
    backend_name: str = "mock",
    model_path: str | Path | None = None,
    server_url: str | None = None,
    n_ctx: int = 4096,
    n_threads: int | None = None,
    max_tokens: int = 128,
    block_tokens: int = 256,
    kv_bytes_per_token: int = 524_288,
    context_window_tokens: int | None = 2048,
    recent_window_tokens: int | None = None,
    policy: Policy | str = Policy.ADAPTIVE,
) -> tuple[list[TurnRecord], dict[str, Any]]:
    """Replay the conversation and return per-turn records plus session totals."""
    if recent_window_tokens is not None:
        cfg = BudgetConfig(
            max_ram_mb=cfg.max_ram_mb,
            soft_threshold_pct=cfg.soft_threshold_pct,
            hard_threshold_pct=cfg.hard_threshold_pct,
            pinned_sink_tokens=cfg.pinned_sink_tokens,
            recent_window_tokens=recent_window_tokens,
            cold_store_dir=cfg.cold_store_dir,
        )
    store = ColdStore(tempfile.mkdtemp(prefix="kvpool-turn-"))
    monitor = BudgetMonitor(cfg)
    manager = BlockManager(
        cfg,
        policy=policy,
        monitor=monitor,
        block_tokens=block_tokens,
        bytes_per_token=kv_bytes_per_token,
        context_window_tokens=context_window_tokens,
        cold_store=store,
    )
    backend = build_backend(
        backend_name, model_path=model_path, server_url=server_url, n_ctx=n_ctx,
        n_threads=n_threads,
    )
    records: list[TurnRecord] = []
    try:
        for index, turn in enumerate(turns, start=1):
            prompt = str(turn["prompt"])
            before_rehydrations = manager.rehydrations
            prompt_tokens = backend.token_count(prompt)
            manager.append(prompt_tokens)
            manager.step()

            result = backend.generate(prompt, max_tokens)
            completion_tokens = backend.token_count(result.text)
            manager.append(completion_tokens)
            manager.step()

            records.append(
                TurnRecord(
                    index=index,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens,
                    ttft_ms=(
                        None if result.ttft_ms is None else round(result.ttft_ms, 1)
                    ),
                    rehydrations=manager.rehydrations - before_rehydrations,
                    kv_ram_mb=round(manager.total_bytes() / MIB, 1),
                    kv_disk_mb=round(manager.stats()["cold_mb"], 1),
                    peak_rss_mb=round(monitor.peak_rss_mb, 1),
                    answer=result.text.strip(),
                )
            )
    finally:
        backend.close()
        import shutil

        shutil.rmtree(store.store_dir, ignore_errors=True)

    stats = manager.stats()
    totals = {
        "turns": len(records),
        "prompt_tokens": sum(r.prompt_tokens for r in records),
        "completion_tokens": sum(r.completion_tokens for r in records),
        "peak_rss_mb": round(monitor.peak_rss_mb, 1),
        "kv_ram_mb": round(stats["kv_mb"], 1),
        "kv_disk_mb": round(stats["cold_mb"], 1),
        "compressions": int(stats["compressions"]),
        "demotions": int(stats["demotions"]),
        "rehydrations": int(stats["rehydrations"]),
        "dropped_blocks": int(stats["dropped"]),
        "unrelieved_pressure": int(stats["unrelieved_pressure"]),
        "tokens_retained": int(stats["tokens_retained"]),
        "blocks": int(stats["blocks"]),
    }
    return records, totals


def _print_records(records: list[TurnRecord], totals: dict[str, Any]) -> None:
    print("Adaptive-KV multi-turn session")
    print(f"  turns            : {totals['turns']}")
    print(
        f"  tokens           : {totals['prompt_tokens']} prompt / "
        f"{totals['completion_tokens']} completion"
    )
    print(
        f"  peak RSS         : {totals['peak_rss_mb']:.1f} MB "
        f"(KV in RAM {totals['kv_ram_mb']:.1f} MB, on disk {totals['kv_disk_mb']:.1f} MB)"
    )
    print(
        f"  engine work      : {totals['compressions']} compressions, "
        f"{totals['demotions']} demotions, {totals['rehydrations']} rehydrations, "
        f"{totals['dropped_blocks']} dropped, "
        f"{totals['unrelieved_pressure']} unrelieved steps"
    )
    print(f"  blocks           : {totals['blocks']} tracked, "
          f"{totals['tokens_retained']} tokens retained")
    print()
    header = f"{'#':>2}  {'prompt tok':>10}  {'comp tok':>8}  {'rehydr':>6}  {'kv RAM':>8}  {'ttft ms':>8}  answer"
    print(header)
    print("-" * len(header))
    for record in records:
        ttft = "-" if record.ttft_ms is None else f"{record.ttft_ms:.0f}"
        answer = record.answer.replace("\n", " ")[:60]
        print(
            f"{record.index:>2}  {record.prompt_tokens:>10}  "
            f"{record.completion_tokens:>8}  {record.rehydrations:>6}  "
            f"{record.kv_ram_mb:>8.1f}  {ttft:>8}  {answer}"
        )
    if records and records[0].answer.startswith("[mock backend]"):
        print(
            "\n  note: the mock backend does not run a model, so it echoes a\n"
            "        template instead of answering; turn expectations cannot pass.\n"
            "        Re-run with --backend llama-cpp --model path/to/model.gguf\n"
            "        to observe real recall and rehydration behaviour."
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run a multi-turn conversation through the tiered KV engine.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--turns-file", required=True, help="JSON or line-based turns file")
    parser.add_argument("--config", default="configs/cache_budget.yaml")
    parser.add_argument("--policy", default="adaptive", choices=[p.value for p in Policy])
    parser.add_argument("--block-tokens", type=int, default=256)
    parser.add_argument("--context-window", type=int, default=2048)
    parser.add_argument("--recent-window", type=int, default=None)
    parser.add_argument("--kv-bytes-per-token", type=int, default=524_288)
    parser.add_argument("--max-tokens", type=int, default=128)
    parser.add_argument("--backend", default="mock", choices=["mock", "auto", "llama-cpp", "server"])
    parser.add_argument("--model", default=None)
    parser.add_argument("--server-url", default=None)
    parser.add_argument("--n-ctx", type=int, default=4096)
    parser.add_argument("--threads", type=int, default=None)
    parser.add_argument("--out", default=None, help="write the full session as JSON here")
    args = parser.parse_args(argv)

    turns = load_turns(args.turns_file)
    cfg = BudgetConfig.from_yaml(args.config)
    records, totals = run_session(
        turns,
        cfg,
        backend_name=args.backend,
        model_path=args.model,
        server_url=args.server_url,
        n_ctx=args.n_ctx,
        n_threads=args.threads,
        max_tokens=args.max_tokens,
        block_tokens=args.block_tokens,
        kv_bytes_per_token=args.kv_bytes_per_token,
        context_window_tokens=args.context_window,
        recent_window_tokens=args.recent_window,
        policy=args.policy,
    )
    _print_records(records, totals)
    print()

    missing_expectations = 0
    for record, turn in zip(records, turns, strict=False):
        expected = turn.get("expect")
        if not expected:
            continue
        wanted = [expected] if isinstance(expected, str) else list(expected)
        answer = record.answer.lower()
        missing = [item for item in wanted if str(item).lower() not in answer]
        if missing:
            missing_expectations += 1
            print(f"  turn {record.index}: MISSING {missing} in answer")
    if missing_expectations:
        print(f"\n{missing_expectations} turn(s) did not answer their expectation")
        return 1

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(
                {
                    "turns_file": str(args.turns_file),
                    "policy": args.policy,
                    "totals": totals,
                    "turns": [asdict(r) for r in records],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
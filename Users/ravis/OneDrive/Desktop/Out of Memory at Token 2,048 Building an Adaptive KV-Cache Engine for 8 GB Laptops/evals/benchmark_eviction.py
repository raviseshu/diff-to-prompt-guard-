"""FIFO vs. attention-sink vs. Adaptive-KV eviction benchmark.

Replays one identical token stream through each eviction policy and reports what
each one costs. Memory is simulated: the RSS seen by the budget monitor is

    base_rss_mb + KV bytes retained in RAM

where a block costs ``tokens x bytes_per_element(precision)``. Nothing allocates
gigabytes of real KV vectors, so the whole sweep finishes in under a second and
is reproducible on any machine. These are analytic numbers, not hardware
measurements — run ``--context-length 8192`` to push the adaptive policy past
compression and into disk demotion.

Usage::

    python evals/benchmark_eviction.py \\
        --config configs/cache_budget.yaml \\
        --context-length 4096 \\
        --policy all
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
from src.compressor import DEFAULT_KV_BYTES_PER_TOKEN  # noqa: E402
from src.monitor import MIB, BudgetConfig, BudgetMonitor  # noqa: E402
from src.rehydrator import ColdStore  # noqa: E402


@dataclass
class PolicyResult:
    policy: str
    peak_rss_mb: float
    kv_ram_mb: float
    kv_disk_mb: float
    prompt_retained: bool
    recall_score: float
    swaps: bool
    tokens_retained: int
    compressions: int
    demotions: int
    rehydrations: int
    dropped_blocks: int
    unrelieved_pressure: int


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


def simulate(policy: Policy, cfg: BudgetConfig, args: argparse.Namespace) -> PolicyResult:
    """Replay ``args.context_length`` tokens under one eviction policy."""
    store_dir = Path(tempfile.mkdtemp(prefix=f"kvpool-{policy.value}-"))
    try:
        holder: dict[str, BlockManager] = {}
        eff_cfg = _effective_config(cfg, args)

        def probe() -> float:
            manager_ref = holder.get("manager")
            kv_bytes = manager_ref.total_bytes() if manager_ref is not None else 0
            return args.base_rss_mb + kv_bytes / MIB

        monitor = BudgetMonitor(eff_cfg, probe=probe)
        manager = BlockManager(
            eff_cfg,
            policy=policy,
            monitor=monitor,
            block_tokens=args.block_tokens,
            bytes_per_token=args.kv_bytes_per_token,
            context_window_tokens=args.context_window,
            cold_store=ColdStore(store_dir),
        )
        holder["manager"] = manager

        fed = 0
        while fed < args.context_length:
            take = min(args.step_tokens, args.context_length - fed)
            manager.append(take)
            fed += take
            manager.step()

        peak_rss_mb = monitor.peak_rss_mb
        kv_ram_mb = manager.total_bytes() / MIB

        # Probe early content that a plain 2k sliding window would have dropped.
        lo = min(cfg.pinned_sink_tokens, max(0, args.context_length - 1))
        hi = max(lo + 1, args.context_length // 2)
        probes = sorted({int(lo + (hi - lo) * i / 7.0) for i in range(8)})
        hits = sum(1 for index in probes if manager.recall(index))
        recall_score = hits / len(probes) if probes else 0.0

        stats = manager.stats()
        return PolicyResult(
            policy=policy.value,
            peak_rss_mb=round(peak_rss_mb, 1),
            kv_ram_mb=round(kv_ram_mb, 1),
            kv_disk_mb=float(stats["cold_mb"]),
            prompt_retained=manager.retains(0),
            recall_score=round(recall_score, 3),
            # Swapping is defined as exceeding the RAM budget itself: the
            # soft/hard thresholds are internal triggers, and one admission
            # step can land between two enforcement passes.
            swaps=peak_rss_mb > cfg.max_ram_mb,
            tokens_retained=int(stats["tokens_retained"]),
            compressions=int(stats["compressions"]),
            demotions=int(stats["demotions"]),
            rehydrations=int(stats["rehydrations"]),
            dropped_blocks=int(stats["dropped"]),
            unrelieved_pressure=int(stats["unrelieved_pressure"]),
        )
    finally:
        if args.keep_pool:
            print(f"  (cold pool kept at {store_dir})")
        else:
            shutil.rmtree(store_dir, ignore_errors=True)


def _recall_label(result: PolicyResult) -> str:
    if result.recall_score >= 0.999:
        detail = "rehydrated" if result.rehydrations else "retained"
        return f"{result.recall_score:.2f} ({detail})"
    if result.recall_score <= 0.001:
        return f"{result.recall_score:.2f} (dropped)"
    return f"{result.recall_score:.2f} (partial)"


def format_table(results: list[PolicyResult]) -> str:
    headers = [
        "Policy",
        "Peak RSS (RAM)",
        "System prompt retained?",
        "Cold recall score",
        "OOM / swap?",
    ]
    rows = []
    for result in results:
        rows.append(
            [
                result.policy,
                f"{result.peak_rss_mb:.0f} MB",
                "yes - pinned" if result.prompt_retained else "no - dropped",
                _recall_label(result),
                f"yes - peak {result.peak_rss_mb:.0f} MB over budget"
                if result.swaps
                else "no",
            ]
        )
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def line(cells: list[str]) -> str:
        return "| " + " | ".join(c.ljust(widths[i]) for i, c in enumerate(cells)) + " |"

    sep = "| " + " | ".join("-" * w for w in widths) + " |"
    return "\n".join([line(headers), sep] + [line(r) for r in rows])


def format_details(results: list[PolicyResult]) -> str:
    headers = [
        "Policy",
        "Tokens kept",
        "KV in RAM",
        "KV on disk",
        "Compress",
        "Demote",
        "Rehydrate",
        "Dropped",
        "Unrelieved",
    ]
    rows = [
        [
            r.policy,
            str(r.tokens_retained),
            f"{r.kv_ram_mb:.0f} MB",
            f"{r.kv_disk_mb:.0f} MB",
            str(r.compressions),
            str(r.demotions),
            str(r.rehydrations),
            str(r.dropped_blocks),
            str(r.unrelieved_pressure),
        ]
        for r in results
    ]
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    def line(cells: list[str]) -> str:
        return "| " + " | ".join(c.ljust(widths[i]) for i, c in enumerate(cells)) + " |"

    sep = "| " + " | ".join("-" * w for w in widths) + " |"
    return "\n".join([line(headers), sep] + [line(r) for r in rows])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Compare KV eviction policies over one identical token stream.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", default="configs/cache_budget.yaml")
    parser.add_argument("--context-length", type=int, default=4096)
    parser.add_argument(
        "--policy",
        default="all",
        choices=[p.value for p in Policy] + ["all"],
    )
    parser.add_argument("--block-tokens", type=int, default=256)
    parser.add_argument(
        "--context-window",
        type=int,
        default=2048,
        help="fixed window used by the fifo and sink policies",
    )
    parser.add_argument(
        "--kv-bytes-per-token",
        type=int,
        default=DEFAULT_KV_BYTES_PER_TOKEN,
        help="FP16 KV bytes per token for the model being simulated",
    )
    parser.add_argument(
        "--base-rss-mb",
        type=float,
        default=900.0,
        help="RSS of model weights + runtime before any KV cache",
    )
    parser.add_argument(
        "--recent-window",
        type=int,
        default=None,
        help="override recent_window_tokens from the config "
        "(default: config, 512 MB -> keeps the recent 512 tokens hot)",
    )
    parser.add_argument(
        "--step-tokens", type=int, default=32, help="tokens admitted per enforcement step"
    )
    parser.add_argument("--out", default=None, help="write the results as JSON here")
    parser.add_argument("--keep-pool", action="store_true", help="keep the temp cold pools")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = BudgetConfig.from_yaml(args.config)

    policies = (
        [Policy(p) for p in ("none", "fifo", "sink", "adaptive")]
        if args.policy == "all"
        else [Policy(args.policy)]
    )

    print("Adaptive-KV eviction benchmark")
    print(f"  config          : {args.config}")
    print(
        f"  budget          : {cfg.max_ram_mb:.0f} MB "
        f"(soft {cfg.soft_threshold_pct:.0f}% = {cfg.soft_bytes / MIB:.0f} MB, "
        f"hard {cfg.hard_threshold_pct:.0f}% = {cfg.hard_bytes / MIB:.0f} MB)"
    )
    print(f"  session         : {args.context_length} tokens, {args.block_tokens}-token blocks")
    print(f"  recent window   : "
          f"{args.recent_window if args.recent_window is not None else cfg.recent_window_tokens} tokens hot")
    print(
        f"  simulated RSS   : {args.base_rss_mb:.0f} MB baseline + "
        f"{args.kv_bytes_per_token / 1024:.0f} KB/token of FP16 KV"
    )
    print(
        f"  full-context KV : "
        f"{args.context_length * args.kv_bytes_per_token / MIB:.0f} MB at FP16"
    )
    print()

    results = [simulate(policy, cfg, args) for policy in policies]

    print(format_table(results))
    print()
    print(format_details(results))
    print()
    print(
        "Simulated session - RSS is analytic (baseline + KV bytes), not a hardware\n"
        "measurement. Raise --context-length to 8192 to push Adaptive-KV past\n"
        "compression and into cold-block demotion."
    )

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(
            json.dumps(
                {
                    "config": args.config,
                    "context_length": args.context_length,
                    "block_tokens": args.block_tokens,
                    "context_window": args.context_window,
                    "kv_bytes_per_token": args.kv_bytes_per_token,
                    "base_rss_mb": args.base_rss_mb,
                    "results": [asdict(r) for r in results],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Unit tests for the tiered KV block manager.

The engine's byte accounting is analytic, so these tests drive it with a
deliberately round scale: ``KV_BYTES_PER_TOKEN = 1 MB`` and a ``10 MB`` budget
make every threshold checkable by hand (soft 7 MB, hard 8.5 MB).

The simulated RSS probe reads ``manager.total_bytes()`` live, exactly like the
benchmark, so the enforcement loop sees the effect of its own evictions.
"""

from __future__ import annotations

import numpy as np
import pytest

from src.block_manager import BlockManager, KVBlock, Policy, Tier
from src.compressor import (
    bytes_per_element,
    compression_ratio,
    estimate_bytes,
    kv_block_bytes,
    quantize,
    reconstruction_error,
)
from src.monitor import MIB, BudgetConfig, BudgetMonitor, Pressure
from src.rehydrator import ColdStore

#: 1 MB per FP16 KV token: the budget numbers below are all whole megabytes.
KV_BYTES_PER_TOKEN = 1_000_000


# ----------------------------------------------------------------------
# helpers
# ----------------------------------------------------------------------
def make_env(
    tmp_path,
    *,
    policy: str = "adaptive",
    budget_mb: float = 10.0,
    soft: float = 70.0,
    hard: float = 85.0,
    sink: int = 2,
    recent: int = 0,
    block: int = 4,
    window: int | None = None,
    disk: bool = True,
    base_mb: float = 0.0,
):
    """Build a manager whose simulated RSS tracks its own live KV bytes."""
    cfg = BudgetConfig(
        max_ram_mb=budget_mb,
        soft_threshold_pct=soft,
        hard_threshold_pct=hard,
        pinned_sink_tokens=sink,
        recent_window_tokens=recent,
        cold_store_dir=str(tmp_path / "pool"),
    )
    holder: dict[str, BlockManager] = {}

    def probe() -> float:
        manager_ref = holder.get("manager")
        kv_bytes = manager_ref.total_bytes() if manager_ref is not None else 0
        return base_mb + kv_bytes / MIB

    monitor = BudgetMonitor(cfg, probe=probe)
    manager = BlockManager(
        cfg,
        policy=policy,
        monitor=monitor,
        block_tokens=block,
        bytes_per_token=KV_BYTES_PER_TOKEN,
        context_window_tokens=window,
        cold_store=ColdStore(cfg.cold_store_dir, enabled=disk),
    )
    holder["manager"] = manager
    return manager, monitor


def feed(manager: BlockManager, total_tokens: int, step: int = 1) -> None:
    fed = 0
    while fed < total_tokens:
        take = min(step, total_tokens - fed)
        manager.append(take)
        fed += take
        manager.step()


# ----------------------------------------------------------------------
# token intake
# ----------------------------------------------------------------------
def test_append_creates_fixed_size_blocks(tmp_path):
    manager, _ = make_env(tmp_path, block=4, sink=0)
    manager.append(10)

    assert [b.tokens for b in manager.blocks] == [4, 4, 2]
    assert manager.total_tokens == 10
    assert [b.start_token for b in manager.blocks] == [0, 4, 8]
    assert manager.blocks[-1].end_token == 10


def test_append_ignores_non_positive_counts(tmp_path):
    manager, _ = make_env(tmp_path, sink=0)
    assert manager.append(0) == []
    assert manager.append(-5) == []
    assert len(manager) == 0


# ----------------------------------------------------------------------
# attention-sink pinning
# ----------------------------------------------------------------------
def test_sink_blocks_are_pinned(tmp_path):
    manager, _ = make_env(tmp_path, sink=4, block=4)
    manager.append(12)

    assert [b.pinned for b in manager.blocks] == [True, False, False]
    assert manager.is_pinned("blk-00000")
    assert not manager.is_pinned("blk-00001")


def test_sinks_are_not_pinned_under_fifo_policy(tmp_path):
    manager, _ = make_env(tmp_path, policy="fifo", sink=4, block=4, window=100)
    manager.append(8)
    assert not any(b.pinned for b in manager.blocks)


# ----------------------------------------------------------------------
# soft pressure -> compression
# ----------------------------------------------------------------------
def test_soft_pressure_compresses_before_dropping(tmp_path):
    manager, monitor = make_env(tmp_path, sink=2, block=4)
    manager.append(12)  # 3 blocks x 4 MB = 12 MB, hard limit is 8.5 MB
    manager.step()

    assert manager.compressions > 0
    assert manager.demotions == 0
    assert manager.dropped == 0
    assert manager.retains(0)
    assert monitor.last.pressure is Pressure.OK

    warm = [b for b in manager.blocks if b.tier is Tier.WARM]
    assert warm and all(b.precision == "q4_0" for b in warm)
    assert manager.total_bytes() < 12 * MIB


def test_compression_ratio_is_about_3_5x(tmp_path):
    manager, _ = make_env(tmp_path, sink=0, block=4)
    manager.append(4)
    fp16_bytes = manager.total_bytes()
    manager._compress(manager.blocks[0])

    assert manager.blocks[0].precision == "q4_0"
    assert manager.total_bytes() < fp16_bytes / 3


# ----------------------------------------------------------------------
# hard pressure -> disk demotion
# ----------------------------------------------------------------------
def test_hard_pressure_demotes_blocks_to_disk(tmp_path):
    manager, _ = make_env(tmp_path, sink=2, block=4)
    feed(manager, 40)

    assert manager.demotions > 0
    cold = [b for b in manager.blocks if b.tier is Tier.COLD]
    assert cold, "expected at least one block in the cold tier"
    assert all(b.on_disk and b.payload is None for b in cold)
    assert all(b.nbytes == 0 for b in cold)
    assert len(manager.cold_store) == len(cold)
    assert manager.cold_store.disk_bytes() > 0


def test_cold_block_is_rehydrated_on_recall(tmp_path):
    manager, _ = make_env(tmp_path, sink=2, block=4)
    feed(manager, 40)

    cold = next(b for b in manager.blocks if b.tier is Tier.COLD)
    token_index = cold.start_token
    rehydrations_before = manager.rehydrations

    assert manager.recall(token_index) is True
    assert manager.rehydrations == rehydrations_before + 1
    assert cold.tier is Tier.WARM
    assert cold.on_disk is False
    assert cold.recalls == 1


def test_recall_of_dropped_block_fails(tmp_path):
    manager, _ = make_env(tmp_path, policy="fifo", sink=0, block=4, window=8)
    feed(manager, 40)

    assert manager.recall(0) is False
    assert manager.recall_failures >= 1


def test_rehydrated_payload_round_trips(tmp_path):
    manager, _ = make_env(tmp_path, sink=2, block=4, budget_mb=40.0)
    manager.append(8)
    manager.materialize("blk-00001", dim=16, seed=7)
    expected = manager.get("blk-00001").payload.dequantize()

    manager._compress(manager.get("blk-00001"))
    compressed = manager.get("blk-00001").payload.dequantize()
    assert manager._demote(manager.get("blk-00001"))
    assert manager.get("blk-00001").payload is None

    assert manager.recall_block("blk-00001") is True
    restored = manager.get("blk-00001").payload.dequantize()

    assert restored.shape == compressed.shape
    np.testing.assert_allclose(restored, compressed, rtol=1e-5, atol=1e-5)
    # Q4_0 is lossy against the original FP32 tensor, but only mildly.
    assert reconstruction_error(expected, manager.get("blk-00001").payload) < 0.2


# ----------------------------------------------------------------------
# protection rules
# ----------------------------------------------------------------------
def test_recent_window_is_never_evicted(tmp_path):
    manager, _ = make_env(tmp_path, sink=2, recent=10_000, block=4)
    feed(manager, 40)

    assert manager.compressions == 0
    assert manager.demotions == 0
    assert manager.dropped == 0
    assert manager.unrelieved_pressure > 0


def test_pinned_blocks_survive_hard_pressure(tmp_path):
    manager, _ = make_env(tmp_path, sink=4, block=4)
    feed(manager, 60)

    pinned = [b for b in manager.blocks if b.pinned]
    assert pinned, "sink blocks should still be resident"
    assert all(b.tier is Tier.HOT and b.precision == "fp16" for b in pinned)
    assert manager.retains(0)


# ----------------------------------------------------------------------
# policies
# ----------------------------------------------------------------------
def test_none_policy_never_relieves(tmp_path):
    manager, monitor = make_env(tmp_path, policy="none", sink=2, block=4)
    feed(manager, 40)

    assert manager.compressions == 0
    assert manager.demotions == 0
    assert manager.dropped == 0
    assert manager.retains(0)
    assert monitor.peak_rss_mb > manager.config.hard_bytes / MIB


def test_fifo_policy_forgets_the_prompt(tmp_path):
    manager, _ = make_env(tmp_path, policy="fifo", sink=2, block=4, window=8)
    feed(manager, 40)

    assert manager.retains(0) is False
    assert manager.dropped > 0
    assert manager.compressions == 0
    assert manager.demotions == 0
    assert manager.retained_tokens() <= 8


def test_sink_policy_keeps_prompt_but_drops_history(tmp_path):
    manager, _ = make_env(tmp_path, policy="sink", sink=4, block=4, window=8)
    feed(manager, 40)

    assert manager.retains(0) is True
    assert manager.retains(20) is False
    assert manager.dropped > 0
    assert manager.retained_tokens() <= 8 + 4


def test_adaptive_policy_holds_the_budget(tmp_path):
    manager, monitor = make_env(tmp_path, sink=2, block=1)
    feed(manager, 100)

    hard_mb = manager.config.hard_bytes / MIB
    # One admission step (1 MB here) can land between two enforcement passes,
    # so the peak is bounded by the hard limit plus a single block.
    assert monitor.peak_rss_mb <= hard_mb + 1.0
    assert monitor.peak_rss_mb < manager.config.max_ram_mb
    assert manager.retains(0) is True
    assert manager.demotions > 0
    # Once compression is exhausted the engine parks between soft and hard:
    # demotion is a hard-limit action, so the resident KV stays under hard.
    assert manager.total_bytes() <= manager.config.hard_bytes


def test_policy_parse_accepts_case_and_enum():
    assert Policy.parse("ADAPTIVE") is Policy.ADAPTIVE
    assert Policy.parse(Policy.FIFO) is Policy.FIFO
    assert Policy.ADAPTIVE == "adaptive"
    with pytest.raises(ValueError):
        Policy.parse("magic")


# ----------------------------------------------------------------------
# compressor
# ----------------------------------------------------------------------
def test_precision_sizes_match_llama_block_layout():
    assert bytes_per_element("fp16") == 2.0
    assert bytes_per_element("q8_0") == pytest.approx(34 / 32)
    assert bytes_per_element("q4_0") == pytest.approx(18 / 32)
    assert compression_ratio("fp16", "q4_0") == pytest.approx(2.0 / (18 / 32))
    with pytest.raises(ValueError):
        bytes_per_element("q2_k")


def test_kv_block_bytes_scales_with_precision():
    fp16 = kv_block_bytes(1024, "fp16", 524_288)
    q4 = kv_block_bytes(1024, "q4_0", 524_288)

    assert fp16 == 512 * 1024 * 1024  # 512 MB for 1024 tokens at 512 KB/token
    assert q4 < fp16 / 3
    assert q4 > fp16 / 4
    assert estimate_bytes(32, "q4_0") == 18


def test_quantization_round_trip_quality():
    rng = np.random.default_rng(0)
    tensor = rng.standard_normal(4096).astype(np.float32)

    q8 = quantize(tensor, "q8_0")
    q4 = quantize(tensor, "q4_0")

    assert q8.nbytes < quantize(tensor, "fp16").nbytes
    assert q4.nbytes < q8.nbytes
    assert reconstruction_error(tensor, q8) < 0.01
    assert reconstruction_error(tensor, q4) < 0.15
    assert reconstruction_error(tensor, q4) > reconstruction_error(tensor, q8)


def test_quantization_preserves_shape_for_non_multiple_of_32():
    tensor = np.arange(70, dtype=np.float32).reshape(7, 10)
    for precision in ("fp16", "q8_0", "q4_0"):
        block = quantize(tensor, precision)
        assert block.dequantize().shape == (7, 10)
        assert block.n_elements == 70


def test_quantize_handles_all_zero_blocks():
    tensor = np.zeros(64, dtype=np.float32)
    for precision in ("q8_0", "q4_0"):
        restored = quantize(tensor, precision).dequantize()
        np.testing.assert_array_equal(restored, tensor)


# ----------------------------------------------------------------------
# cold store
# ----------------------------------------------------------------------
def test_cold_store_round_trips_a_real_payload(tmp_path):
    store = ColdStore(tmp_path / "pool")
    tensor = np.linspace(-1.0, 1.0, 128, dtype=np.float32)
    block = quantize(tensor, "q4_0")

    written = store.write("blk-a", precision="q4_0", tokens=128, payload=block)
    assert written > 0
    assert store.has("blk-a")
    assert store.list_blocks() == ["blk-a"]

    restored = store.read("blk-a")
    assert restored is not None
    assert restored.stub is False
    assert restored.precision == "q4_0"
    assert restored.payload is not None
    np.testing.assert_allclose(restored.payload.dequantize(), block.dequantize())


def test_cold_store_stub_records_declared_size(tmp_path):
    store = ColdStore(tmp_path / "pool")
    store.write(
        "blk-b", precision="q4_0", tokens=256, declared_nbytes=150_000
    )

    restored = store.read("blk-b")
    assert restored is not None
    assert restored.stub is True
    assert restored.payload is None
    assert restored.declared_nbytes == 150_000
    assert restored.tokens == 256


def test_cold_store_rejects_a_foreign_file(tmp_path):
    store = ColdStore(tmp_path / "pool")
    (tmp_path / "pool" / "bogus.kvblk").write_bytes(b"not an adaptive-kv block")

    with pytest.raises(ValueError, match="not an Adaptive-KV block"):
        store.read("bogus")


def test_cold_store_delete_and_clear(tmp_path):
    store = ColdStore(tmp_path / "pool")
    store.write("blk-c", precision="q4_0", tokens=32)
    assert store.delete("blk-c") is True
    assert store.delete("blk-c") is False

    store.write("blk-d", precision="q4_0", tokens=32)
    store.clear()
    assert len(store) == 0


def test_disabled_store_writes_nothing(tmp_path):
    manager, _ = make_env(tmp_path, sink=0, block=4, disk=False)
    feed(manager, 40)

    assert manager.demotions == 0
    assert len(manager.cold_store) == 0
    assert all(b.tier is not Tier.COLD for b in manager.blocks)


# ----------------------------------------------------------------------
# budget monitor and config
# ----------------------------------------------------------------------
def test_monitor_classifies_pressure():
    cfg = BudgetConfig(max_ram_mb=100.0, soft_threshold_pct=70, hard_threshold_pct=85)
    value = {"rss": 10.0}
    monitor = BudgetMonitor(cfg, probe=lambda: value["rss"])

    value["rss"] = 10.0
    assert monitor.sample().pressure is Pressure.OK
    value["rss"] = 70.0
    assert monitor.sample().pressure is Pressure.SOFT
    value["rss"] = 85.0
    assert monitor.sample().pressure is Pressure.HARD
    assert monitor.peak_rss_mb == 85.0
    assert monitor.samples == 3


def test_budget_config_thresholds():
    cfg = BudgetConfig(max_ram_mb=2400.0)
    assert cfg.soft_bytes == int(2400 * MIB * 0.70)
    assert cfg.hard_bytes == int(2400 * MIB * 0.85)
    assert cfg.soft_bytes < cfg.hard_bytes < cfg.budget_bytes


@pytest.mark.parametrize(
    "kwargs",
    [
        {"max_ram_mb": 0},
        {"soft_threshold_pct": 0},
        {"soft_threshold_pct": 90, "hard_threshold_pct": 80},
        {"hard_threshold_pct": 101},
        {"pinned_sink_tokens": -1},
    ],
)
def test_budget_config_rejects_invalid_values(kwargs):
    with pytest.raises(ValueError):
        BudgetConfig(**kwargs)


def test_budget_config_rejects_unknown_keys():
    with pytest.raises(ValueError, match="unknown config keys"):
        BudgetConfig.from_dict({"budget": {"max_ram_mb": 100, "bogus": 1}})


def test_shipped_config_loads():
    cfg = BudgetConfig.from_yaml("configs/cache_budget.yaml")

    assert cfg.max_ram_mb == 2400.0
    assert cfg.soft_threshold_pct == 70.0
    assert cfg.hard_threshold_pct == 85.0
    assert cfg.pinned_sink_tokens == 128
    assert cfg.recent_window_tokens == 512
    assert cfg.cold_store_dir == "./.kv_pool"


# ----------------------------------------------------------------------
# reporting
# ----------------------------------------------------------------------
def test_stats_and_report_are_consistent(tmp_path):
    manager, _ = make_env(tmp_path, sink=2, block=4)
    feed(manager, 40)
    stats = manager.stats()

    assert stats["policy"] == "adaptive"
    assert stats["blocks"] == stats["hot_blocks"] + stats["warm_blocks"] + stats["cold_blocks"]
    assert stats["tokens_total"] == 40
    assert stats["dropped"] == 0
    assert "policy" in manager.report()
    assert isinstance(manager.blocks[0], KVBlock)

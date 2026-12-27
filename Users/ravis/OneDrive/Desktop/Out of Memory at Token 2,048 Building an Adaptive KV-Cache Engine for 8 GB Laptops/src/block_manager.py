"""Hot / Warm / Cold KV block lifecycle and eviction.

The manager owns every KV block of a session and moves blocks between tiers in
response to memory pressure reported by :class:`src.monitor.BudgetMonitor`:

    Tier 0  HOT   FP16 in RAM   attention sinks (pinned) + the recent window
    Tier 1  WARM  Q4_0 in RAM   compressed mid-session history
    Tier 2  COLD  disk pool     demoted blocks, rehydrated only when recalled

Three eviction policies are implemented so the benchmark can compare them on
identical token streams:

    none      never evict (the baseline that runs out of RAM)
    fifo      drop the oldest blocks past a fixed context window
    sink      pin the attention sinks, FIFO everything else
    adaptive  compress, then demote, then rehydrate on demand

Byte accounting is analytic — a block costs ``tokens x bytes_per_element`` at
its current precision — so a full session can be simulated without allocating
real KV vectors. Call :meth:`BlockManager.materialize` when you need real
payload data flowing through the compressor and the cold store.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, IntEnum
from typing import Iterator

import numpy as np

from .compressor import (
    DEFAULT_KV_BYTES_PER_TOKEN,
    QuantizedBlock,
    compression_ratio,
    kv_block_bytes,
    quantize,
)
from .monitor import BudgetConfig, BudgetMonitor, Pressure
from .rehydrator import ColdStore, Rehydrator


class Tier(IntEnum):
    """Ordered coldest-last so ``block.tier >= Tier.WARM`` reads naturally."""

    HOT = 0
    WARM = 1
    COLD = 2

    @property
    def label(self) -> str:
        return self.name.lower()


class Policy(str, Enum):
    """Eviction policy selector. ``Policy.ADAPTIVE == "adaptive"`` holds."""

    NONE = "none"
    FIFO = "fifo"
    SINK = "sink"
    ADAPTIVE = "adaptive"

    @classmethod
    def parse(cls, value: "str | Policy") -> "Policy":
        if isinstance(value, Policy):
            return value
        try:
            return cls(str(value).lower())
        except ValueError:
            options = ", ".join(p.value for p in cls)
            raise ValueError(f"unknown policy {value!r}; expected one of {options}") from None

    @property
    def label(self) -> str:
        return self.value


@dataclass
class KVBlock:
    """One contiguous run of KV tokens and where it currently lives."""

    block_id: str
    start_token: int
    tokens: int = 0
    tier: Tier = Tier.HOT
    precision: str = "fp16"
    pinned: bool = False
    payload: QuantizedBlock | None = None
    on_disk: bool = False
    last_used: int = 0
    recalls: int = 0
    bytes_per_token_fp16: int = DEFAULT_KV_BYTES_PER_TOKEN

    @property
    def end_token(self) -> int:
        return self.start_token + self.tokens

    @property
    def nbytes(self) -> int:
        """RAM cost. Cold blocks live on disk, so they cost nothing here."""
        if self.tier is Tier.COLD:
            return 0
        return kv_block_bytes(self.tokens, self.precision, self.bytes_per_token_fp16)

    def contains(self, token_index: int) -> bool:
        return self.start_token <= token_index < self.end_token

    def as_dict(self) -> dict[str, object]:
        return {
            "block_id": self.block_id,
            "tokens": self.tokens,
            "start_token": self.start_token,
            "end_token": self.end_token,
            "tier": self.tier.label,
            "precision": self.precision,
            "pinned": self.pinned,
            "on_disk": self.on_disk,
            "ram_mb": round(self.nbytes / (1024 * 1024), 3),
            "recalls": self.recalls,
        }


class BlockManager:
    """Tiered KV block manager. Call :meth:`step` once per token batch."""

    def __init__(
        self,
        config: BudgetConfig | None = None,
        *,
        policy: "Policy | str" = Policy.ADAPTIVE,
        monitor: BudgetMonitor | None = None,
        block_tokens: int = 256,
        bytes_per_token: int = DEFAULT_KV_BYTES_PER_TOKEN,
        context_window_tokens: int | None = 2048,
        cold_store: ColdStore | None = None,
        enable_disk: bool = True,
    ) -> None:
        if block_tokens <= 0:
            raise ValueError(f"block_tokens must be positive, got {block_tokens!r}")
        if bytes_per_token <= 0:
            raise ValueError(f"bytes_per_token must be positive, got {bytes_per_token!r}")

        self.config = config or BudgetConfig()
        self.policy = Policy.parse(policy)
        self.block_tokens = int(block_tokens)
        self.bytes_per_token = int(bytes_per_token)
        self.context_window_tokens = context_window_tokens
        # NB: never use `x or default` here — an empty ColdStore is falsy
        # because it defines __len__, which would silently swap it out.
        self.monitor = monitor if monitor is not None else BudgetMonitor(self.config)
        self.cold_store = (
            cold_store
            if cold_store is not None
            else ColdStore(self.config.cold_store_dir, enabled=enable_disk)
        )
        self.rehydrator = Rehydrator(self.cold_store)

        self._blocks: dict[str, KVBlock] = {}
        self._seq = 0
        self._next_token = 0
        self._step = 0

        # counters
        self.compressions = 0
        self.demotions = 0
        self.rehydrations = 0
        self.dropped = 0
        self.recall_failures = 0
        self.unrelieved_pressure = 0
        self.sink_evictions = 0

    # ------------------------------------------------------------------
    # token intake
    # ------------------------------------------------------------------
    def append(self, n_tokens: int) -> list[KVBlock]:
        """Register ``n_tokens`` new tokens, creating blocks as needed."""
        if n_tokens <= 0:
            return []
        created: list[KVBlock] = []
        remaining = int(n_tokens)
        while remaining > 0:
            tail = self._tail()
            if tail is None or tail.tokens >= self.block_tokens or tail.tier is not Tier.HOT:
                tail = self._new_block()
                created.append(tail)
            take = min(remaining, self.block_tokens - tail.tokens)
            tail.tokens += take
            self._next_token += take
            remaining -= take
        self._refresh_pins()
        return created

    def _new_block(self) -> KVBlock:
        block = KVBlock(
            block_id=f"blk-{self._seq:05d}",
            start_token=self._next_token,
            last_used=self._step,
            bytes_per_token_fp16=self.bytes_per_token,
        )
        self._seq += 1
        self._blocks[block.block_id] = block
        return block

    def _tail(self) -> KVBlock | None:
        if not self._blocks:
            return None
        return next(reversed(self._blocks.values()))

    def _refresh_pins(self) -> None:
        pin_sinks = self.policy in (Policy.SINK, Policy.ADAPTIVE)
        sink = self.config.pinned_sink_tokens
        for block in self._blocks.values():
            block.pinned = bool(pin_sinks and sink > 0 and block.start_token < sink)

    # ------------------------------------------------------------------
    # queries
    # ------------------------------------------------------------------
    @property
    def blocks(self) -> tuple[KVBlock, ...]:
        return tuple(self._blocks.values())

    @property
    def total_tokens(self) -> int:
        return self._next_token

    def retained_tokens(self) -> int:
        """Tokens still occupying context (cold blocks included)."""
        return sum(b.tokens for b in self._blocks.values() if b.tier is not Tier.COLD)

    def total_bytes(self) -> int:
        return sum(b.nbytes for b in self._blocks.values())

    def tier_bytes(self) -> dict[Tier, int]:
        out = {tier: 0 for tier in Tier}
        for block in self._blocks.values():
            out[block.tier] += block.nbytes
        return out

    def tier_counts(self) -> dict[Tier, int]:
        out = {tier: 0 for tier in Tier}
        for block in self._blocks.values():
            out[block.tier] += 1
        return out

    def block_for_token(self, token_index: int) -> KVBlock | None:
        for block in self._blocks.values():
            if block.start_token > token_index:
                break
            if block.contains(token_index):
                return block
        return None

    def get(self, block_id: str) -> KVBlock | None:
        return self._blocks.get(block_id)

    def retains(self, token_index: int) -> bool:
        """True if the token's block is still tracked (in RAM or on disk)."""
        return self.block_for_token(token_index) is not None

    def retains_block(self, block_id: str) -> bool:
        return block_id in self._blocks

    def recall(self, token_index: int) -> bool:
        """Make the token's block resident again, rehydrating it if cold."""
        block = self.block_for_token(token_index)
        if block is None:
            self.recall_failures += 1
            return False
        if block.tier is Tier.COLD:
            return self._rehydrate(block)
        block.last_used = self._step
        return True

    def recall_block(self, block_id: str) -> bool:
        block = self._blocks.get(block_id)
        if block is None:
            self.recall_failures += 1
            return False
        if block.tier is Tier.COLD:
            return self._rehydrate(block)
        block.last_used = self._step
        return True

    def is_pinned(self, block_id: str) -> bool:
        block = self._blocks.get(block_id)
        return bool(block and block.pinned)

    # ------------------------------------------------------------------
    # eviction machinery
    # ------------------------------------------------------------------
    def _sliding_recent(self) -> bool:
        """True when the recent window spans the whole session (window off)."""
        window = self.config.recent_window_tokens
        return window <= 0 or window >= self.total_tokens

    def _is_recent(self, block: KVBlock) -> bool:
        """True when the recent window is off, or this block is inside it."""
        window = self.config.recent_window_tokens
        if window <= 0:
            return False
        return block.end_token > self._next_token - window

    def _sliding_recent(self) -> bool:
        """True when the recent window spans the whole session (window off).

        Off means ``recent_window_tokens <= 0``; a window that is at least as
        long as the session is the same thing once the session is finished.
        """
        window = self.config.recent_window_tokens
        return window <= 0 or window >= self.total_tokens
        return block.end_token > self._next_token - window

    def _evictable(self, tier: Tier) -> Iterator[KVBlock]:
        for block in list(self._blocks.values()):
            if block.tier is not tier:
                continue
            if block.pinned or self._is_recent(block):
                continue
            yield block

    def _compress(self, block: KVBlock) -> bool:
        """HOT -> WARM at Q4_0. No-op if already compressed."""
        if block.precision == "q4_0":
            return False
        if block.payload is not None:
            block.payload = quantize(block.payload.dequantize(), "q4_0")
        block.precision = "q4_0"
        block.tier = Tier.WARM
        self.compressions += 1
        return True

    def _demote(self, block: KVBlock) -> bool:
        """WARM -> COLD, spilling the payload to the disk pool."""
        if not self.cold_store.enabled:
            return False
        self.cold_store.write(
            block.block_id,
            precision=block.precision,
            tokens=block.tokens,
            payload=block.payload,
            declared_nbytes=kv_block_bytes(
                block.tokens, block.precision, self.bytes_per_token
            ),
        )
        block.tier = Tier.COLD
        block.on_disk = True
        block.payload = None  # the RAM copy is released
        self.demotions += 1
        return True

    def _rehydrate(self, block: KVBlock) -> bool:
        """COLD -> WARM, paging the block back in from disk."""
        result = self.rehydrator.rehydrate(block.block_id)
        if not result.ok or result.cold_block is None:
            self.recall_failures += 1
            return False
        block.tier = Tier.WARM
        block.precision = result.cold_block.precision
        block.payload = result.cold_block.payload
        block.on_disk = False
        block.recalls += 1
        block.last_used = self._step
        self.rehydrations += 1
        return True

    def _drop(self, block: KVBlock) -> None:
        """Remove a block entirely — no disk copy, the context is gone."""
        if block.on_disk:
            self.cold_store.delete(block.block_id)
        self._blocks.pop(block.block_id, None)
        self.dropped += 1

    def _compress_one(self) -> bool:
        for block in self._evictable(Tier.HOT):
            if self._compress(block):
                return True
        return False

    def _demote_one(self) -> bool:
        for block in self._evictable(Tier.WARM):
            if self._demote(block):
                return True
        return False

    def _slide_window(self) -> bool:
        """FIFO/sink behaviour: drop the oldest blocks past the context window."""
        limit = self.context_window_tokens
        if limit is None:
            return False
        acted = False
        while self.retained_tokens() > limit:
            victim = next(self._evictable(Tier.HOT), None)
            if victim is None:
                victim = next(self._evictable(Tier.WARM), None)
            if victim is None:
                break
            if victim.pinned:
                self.sink_evictions += 1
            self._drop(victim)
            acted = True
        return acted

    def _relieve(self, pressure: Pressure) -> bool:
        if self.policy is Policy.NONE:
            return False
        if self.policy in (Policy.FIFO, Policy.SINK):
            return self._slide_window()
        if pressure >= Pressure.SOFT and self._compress_one():
            return True
        if pressure >= Pressure.HARD and self._demote_one():
            return True
        return False

    # ------------------------------------------------------------------
    # public driver
    # ------------------------------------------------------------------
    def enforce(self, pressure: Pressure | None = None, max_steps: int = 8192) -> Pressure:
        """Relieve memory pressure until the monitor reports OK.

        ``pressure=None`` re-samples the monitor after every action, so the
        loop stops as soon as the RSS is back inside the budget.
        """
        current = Pressure(pressure) if pressure is not None else None
        steps = 0
        while steps < max_steps:
            if current is None:
                current = self.monitor.sample().pressure
            if current is Pressure.OK:
                return Pressure.OK
            if not self._relieve(current):
                self.unrelieved_pressure += 1
                return current
            current = None
            steps += 1
        return current or Pressure.OK

    def step(self) -> Pressure:
        """Advance one token batch: apply the policy, then report pressure."""
        self._step += 1
        if self.policy in (Policy.NONE, Policy.FIFO, Policy.SINK):
            if self.policy is not Policy.NONE:
                self._slide_window()
            return self.monitor.sample().pressure
        return self.enforce()

    # ------------------------------------------------------------------
    # helpers for real payloads and reporting
    # ------------------------------------------------------------------
    def materialize(self, block_id: str, dim: int = 8, seed: int | None = None) -> QuantizedBlock:
        """Attach a deterministic synthetic tensor to a block.

        Only needed when the actual bytes matter (tests, live sessions); the
        simulated benchmark works purely on analytic byte counts.
        """
        block = self._blocks[block_id]
        rng = np.random.default_rng(self._seq if seed is None else seed)
        tensor = rng.standard_normal((block.tokens, dim)).astype(np.float32)
        block.payload = quantize(tensor, block.precision)
        return block.payload

    def stats(self) -> dict[str, object]:
        tier_bytes = self.tier_bytes()
        tier_counts = self.tier_counts()
        return {
            "policy": self.policy.label,
            "blocks": len(self._blocks),
            "hot_blocks": tier_counts[Tier.HOT],
            "warm_blocks": tier_counts[Tier.WARM],
            "cold_blocks": tier_counts[Tier.COLD],
            "tokens_total": self.total_tokens,
            "tokens_retained": self.retained_tokens(),
            "kv_mb": round(self.total_bytes() / (1024 * 1024), 3),
            "hot_mb": round(tier_bytes[Tier.HOT] / (1024 * 1024), 3),
            "warm_mb": round(tier_bytes[Tier.WARM] / (1024 * 1024), 3),
            "cold_blocks_on_disk": len(self.cold_store),
            "cold_mb": round(
                sum(
                    kv_block_bytes(b.tokens, b.precision, self.bytes_per_token)
                    for b in self._blocks.values()
                    if b.tier is Tier.COLD
                )
                / (1024 * 1024),
                3,
            ),
            "bytes_per_token": self.bytes_per_token,
            "compressions": self.compressions,
            "demotions": self.demotions,
            "rehydrations": self.rehydrations,
            "dropped": self.dropped,
            "recall_failures": self.recall_failures,
            "unrelieved_pressure": self.unrelieved_pressure,
            "warm_compression_ratio": round(compression_ratio("fp16", "q4_0"), 3),
        }

    def report(self) -> str:
        s = self.stats()
        lines = [
            f"policy              : {s['policy']}",
            f"blocks              : {s['blocks']} "
            f"(hot {s['hot_blocks']} / warm {s['warm_blocks']} / cold {s['cold_blocks']})",
            f"tokens              : {s['tokens_retained']} retained of {s['tokens_total']}",
            f"KV in RAM           : {s['kv_mb']:.1f} MB "
            f"(hot {s['hot_mb']:.1f} / warm {s['warm_mb']:.1f})",
            f"KV on disk          : {s['cold_mb']:.1f} MB across {s['cold_blocks_on_disk']} blocks",
            f"compressions        : {s['compressions']}",
            f"demotions           : {s['demotions']}",
            f"rehydrations        : {s['rehydrations']}",
            f"dropped blocks      : {s['dropped']}",
            f"unrelieved pressure : {s['unrelieved_pressure']}",
        ]
        return "\n".join(lines)

    def __len__(self) -> int:
        return len(self._blocks)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"BlockManager(policy={self.policy.label!r}, blocks={len(self)}, "
            f"kv_mb={self.total_bytes() / (1024 * 1024):.1f})"
        )

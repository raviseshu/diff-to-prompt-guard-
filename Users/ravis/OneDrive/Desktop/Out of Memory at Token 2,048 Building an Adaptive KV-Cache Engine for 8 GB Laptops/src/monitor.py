"""Real-time RSS memory and budget watcher.

``BudgetMonitor`` samples the resident set size of the current process and
classifies it into a pressure level:

    OK    below the soft threshold   -> keep everything hot
    SOFT  at/above the soft limit    -> start compressing warm blocks (Q4_0)
    HARD  at/above the hard limit    -> demote cold blocks to the disk pool

The probe is injectable: production runs use :mod:`psutil` (the default), while
the eviction benchmark swaps in a deterministic simulated probe so a whole
session can be replayed without allocating gigabytes of real RAM.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any, Callable, Iterable

MIB = 1024.0 * 1024.0

DEFAULT_CONFIG_PATH = Path("configs") / "cache_budget.yaml"


class Pressure(IntEnum):
    """Ordered so ``state.pressure >= Pressure.SOFT`` reads naturally."""

    OK = 0
    SOFT = 1
    HARD = 2

    @property
    def label(self) -> str:
        return self.name.lower()


@dataclass(frozen=True)
class BudgetConfig:
    """Contents of ``configs/cache_budget.yaml``."""

    max_ram_mb: float = 2400.0
    soft_threshold_pct: float = 70.0
    hard_threshold_pct: float = 85.0
    pinned_sink_tokens: int = 128
    recent_window_tokens: int = 512
    cold_store_dir: str = "./.kv_pool"

    def __post_init__(self) -> None:
        if self.max_ram_mb <= 0:
            raise ValueError(f"max_ram_mb must be positive, got {self.max_ram_mb!r}")
        if not 0 < self.soft_threshold_pct <= 100:
            raise ValueError(
                f"soft_threshold_pct must be in (0, 100], got {self.soft_threshold_pct!r}"
            )
        if not 0 < self.hard_threshold_pct <= 100:
            raise ValueError(
                f"hard_threshold_pct must be in (0, 100], got {self.hard_threshold_pct!r}"
            )
        if self.soft_threshold_pct > self.hard_threshold_pct:
            raise ValueError(
                "soft_threshold_pct "
                f"({self.soft_threshold_pct}) must not exceed hard_threshold_pct "
                f"({self.hard_threshold_pct})"
            )
        if self.pinned_sink_tokens < 0:
            raise ValueError("pinned_sink_tokens must be >= 0")
        if self.recent_window_tokens < 0:
            raise ValueError("recent_window_tokens must be >= 0")

    @property
    def budget_bytes(self) -> int:
        return int(self.max_ram_mb * MIB)

    @property
    def soft_bytes(self) -> int:
        return int(self.budget_bytes * self.soft_threshold_pct / 100.0)

    @property
    def hard_bytes(self) -> int:
        return int(self.budget_bytes * self.hard_threshold_pct / 100.0)

    @classmethod
    def from_dict(cls, raw: dict[str, Any] | None) -> "BudgetConfig":
        raw = raw or {}
        budget = raw.get("budget") or {}
        tiers = raw.get("tiers") or {}
        unknown = (
            set(budget) - {"max_ram_mb", "soft_threshold_pct", "hard_threshold_pct"}
        ) | (
            set(tiers)
            - {"pinned_sink_tokens", "recent_window_tokens", "cold_store_dir"}
        )
        if unknown:
            raise ValueError(f"unknown config keys: {', '.join(sorted(unknown))}")
        return cls(
            max_ram_mb=float(budget.get("max_ram_mb", cls.max_ram_mb)),
            soft_threshold_pct=float(
                budget.get("soft_threshold_pct", cls.soft_threshold_pct)
            ),
            hard_threshold_pct=float(
                budget.get("hard_threshold_pct", cls.hard_threshold_pct)
            ),
            pinned_sink_tokens=int(
                tiers.get("pinned_sink_tokens", cls.pinned_sink_tokens)
            ),
            recent_window_tokens=int(
                tiers.get("recent_window_tokens", cls.recent_window_tokens)
            ),
            cold_store_dir=str(tiers.get("cold_store_dir", cls.cold_store_dir)),
        )

    @classmethod
    def from_yaml(cls, path: str | Path | None) -> "BudgetConfig":
        """Load the config file, falling back to defaults when ``path`` is None."""
        if path is None:
            return cls()
        import yaml

        file = Path(path)
        if not file.is_file():
            raise FileNotFoundError(f"config file not found: {file}")
        with file.open("r", encoding="utf-8") as handle:
            raw = yaml.safe_load(handle) or {}
        if not isinstance(raw, dict):
            raise ValueError(f"{file} must contain a YAML mapping, got {type(raw).__name__}")
        return cls.from_dict(raw)


@dataclass(frozen=True)
class BudgetState:
    """One RSS sample plus the pressure level it implies."""

    rss_mb: float
    budget_mb: float
    soft_mb: float
    hard_mb: float
    pressure: Pressure

    @property
    def utilization_pct(self) -> float:
        if self.budget_mb <= 0:
            return 0.0
        return 100.0 * self.rss_mb / self.budget_mb

    def __str__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"{self.rss_mb:7.1f} MB / {self.budget_mb:.0f} MB "
            f"({self.utilization_pct:5.1f}%) [{self.pressure.label}]"
        )


def _psutil_rss_mb() -> float:
    """RSS of this process plus its children, in MB."""
    try:
        import psutil
    except ImportError as exc:  # pragma: no cover - dependency is pinned
        raise RuntimeError(
            "psutil is required for live RSS sampling; install it with "
            "`pip install -r requirements.txt` or pass an explicit probe"
        ) from exc
    proc = psutil.Process()
    total = proc.memory_info().rss
    for child in proc.children(recursive=True):
        try:
            total += child.memory_info().rss
        except Exception:  # noqa: BLE001 - a child may exit mid-walk
            continue
    return total / MIB


class BudgetMonitor:
    """Samples RSS and reports whether the session is over budget."""

    def __init__(
        self,
        config: BudgetConfig | None = None,
        probe: Callable[[], float] | None = None,
        history: int = 256,
    ) -> None:
        self.config = config or BudgetConfig()
        self._probe = probe or _psutil_rss_mb
        self._history: deque[BudgetState] = deque(maxlen=history)
        self.peak_rss_mb = 0.0
        self.samples = 0

    def read_rss_mb(self) -> float:
        return float(self._probe())

    def classify(self, rss_mb: float) -> BudgetState:
        cfg = self.config
        if rss_mb >= cfg.hard_bytes / MIB:
            pressure = Pressure.HARD
        elif rss_mb >= cfg.soft_bytes / MIB:
            pressure = Pressure.SOFT
        else:
            pressure = Pressure.OK
        return BudgetState(
            rss_mb=rss_mb,
            budget_mb=cfg.max_ram_mb,
            soft_mb=cfg.soft_bytes / MIB,
            hard_mb=cfg.hard_bytes / MIB,
            pressure=pressure,
        )

    def sample(self) -> BudgetState:
        state = self.classify(self.read_rss_mb())
        self.samples += 1
        self.peak_rss_mb = max(self.peak_rss_mb, state.rss_mb)
        self._history.append(state)
        return state

    @property
    def last(self) -> BudgetState | None:
        return self._history[-1] if self._history else None

    def history(self) -> Iterable[BudgetState]:
        return tuple(self._history)

    def over_soft(self) -> bool:
        """True when the latest sample (or a fresh one) is at/above soft."""
        if not self._history:
            self.sample()
        return self._history[-1].pressure >= Pressure.SOFT

    def over_hard(self) -> bool:
        """True when the latest sample (or a fresh one) is at/above hard."""
        if not self._history:
            self.sample()
        return self._history[-1].pressure >= Pressure.HARD

    def headroom_mb(self) -> float:
        state = self.last or self.sample()
        return max(0.0, self.config.max_ram_mb - state.rss_mb)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"BudgetMonitor(max_ram_mb={self.config.max_ram_mb}, "
            f"peak={self.peak_rss_mb:.1f} MB, samples={self.samples})"
        )

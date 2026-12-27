"""Adaptive-KV: budget-aware, tiered KV-cache management for local LLMs.

Public API::

    from src import BlockManager, BudgetConfig, BudgetMonitor

    manager = BlockManager(BudgetConfig.from_yaml("configs/cache_budget.yaml"))
    manager.append(4096)
    manager.step()
    print(manager.report())
"""

from .block_manager import BlockManager, KVBlock, Policy, Tier
from .compressor import QuantizedBlock, bytes_per_element, estimate_bytes, quantize
from .monitor import BudgetConfig, BudgetMonitor, BudgetState, Pressure
from .rehydrator import ColdBlock, ColdStore, RehydrationResult, Rehydrator

__version__ = "0.1.0"

# ``runner`` is imported lazily (PEP 562) so that ``python -m src.runner`` does
# not find the module already loaded, which runpy warns about.
_LAZY_EXPORTS = {
    "AdaptiveKVRunner": "runner",
    "MockBackend": "runner",
    "SessionMetrics": "runner",
}


def __getattr__(name: str):
    module_name = _LAZY_EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    from importlib import import_module

    return getattr(import_module(f".{module_name}", __name__), name)

__all__ = [
    "AdaptiveKVRunner",
    "BlockManager",
    "BudgetConfig",
    "BudgetMonitor",
    "BudgetState",
    "ColdBlock",
    "ColdStore",
    "KVBlock",
    "MockBackend",
    "Policy",
    "Pressure",
    "QuantizedBlock",
    "RehydrationResult",
    "Rehydrator",
    "SessionMetrics",
    "Tier",
    "__version__",
    "bytes_per_element",
    "estimate_bytes",
    "quantize",
]

"""Pytest root conftest.

Exists so that pytest puts the repository root on ``sys.path``; the test suite
imports the engine as ``from src.block_manager import ...``.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

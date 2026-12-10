#!/usr/bin/env python3
"""测试入口：`python3 -I run_tests.py`"""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
for p in (str(ROOT), str(ROOT / "vendor"), "/workspace"):
    if p not in sys.path:
        sys.path.insert(0, p)

if __name__ == "__main__":
    suite = unittest.defaultTestLoader.discover(str(ROOT / "tests"))
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    sys.exit(0 if result.wasSuccessful() else 1)

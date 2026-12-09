#!/usr/bin/env python3
"""Conventional solution entry point for the expression transfer task.

The canonical implementation is :mod:`expression_transfer`.  This module exposes
the required four-argument call under several common names and forwards the CLI.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from expression_transfer import (  # noqa: E402
    ExpressionTransferError,
    TransferResult,
    main,
    transfer_expression_animation,
)

solution = transfer_expression_animation
solve = transfer_expression_animation
transfer = transfer_expression_animation

__all__ = [
    "ExpressionTransferError",
    "TransferResult",
    "solution",
    "solve",
    "transfer",
    "transfer_expression_animation",
    "main",
]


if __name__ == "__main__":
    raise SystemExit(main())

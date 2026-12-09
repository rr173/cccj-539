#!/usr/bin/env python3
"""Convenience entry point for expression animation transfer.

The implementation lives in :mod:`expression_transfer`.  This module exposes
the same callable under the common ``solve`` name and delegates the command
line interface.
"""

from __future__ import annotations

import sys
from pathlib import Path

# ``python -I /workspace/solve.py`` omits the script directory from sys.path.
sys.path.insert(0, str(Path(__file__).resolve().parent))

from expression_transfer import (  # noqa: E402
    ExpressionTransferError,
    TransferResult,
    main,
    transfer_expression,
    transfer_expression_animation,
)

transfer = transfer_expression_animation

__all__ = [
    "ExpressionTransferError",
    "TransferResult",
    "main",
    "solve",
    "transfer",
    "transfer_expression",
    "transfer_expression_animation",
]


def solve(
    donor_glb: str,
    recipient_glb: str,
    animation_name: str,
    output_glb: str,
    *,
    verify_output: bool = True,
) -> TransferResult:
    """Transfer one named weights action; see
    :func:`expression_transfer.transfer_expression_animation`.
    """
    return transfer_expression_animation(
        donor_glb,
        recipient_glb,
        animation_name,
        output_glb,
        verify_output=verify_output,
    )


if __name__ == "__main__":
    raise SystemExit(main())

"""
Sample Factory evaluation script for SM64.

Usage:
    python enjoy_sm64_sf.py --env=sm64_bob --experiment=sm64_sf_run1
"""

from __future__ import annotations

import sys

import numpy as np
import torch

torch.serialization.add_safe_globals([
    np.core.multiarray.scalar,
    np.dtype,
    np.ndarray,
    np.dtypes.Float64DType,
])

from sample_factory.enjoy import enjoy

from train_sm64_sf import parse_args, register_sm64_components


def main():
    register_sm64_components()
    cfg = parse_args(evaluation=True)
    status = enjoy(cfg)
    return status


if __name__ == "__main__":
    sys.exit(main())

# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 nesso-mlx contributors

"""MLX port of Nesso-1 for protein-ligand binding affinity prediction."""

from __future__ import annotations

# Import runtime first so bare-Linux installs without mlx-cpu/mlx-cuda-* surface an actionable hint.
from nesso_mlx.runtime import DeviceProfile, detect_device_profile  # isort: skip
from nesso_mlx.data.schema import pdb_to_seq
from nesso_mlx.model import AffinityPrediction, Nesso, NessoConfig

__version__ = "0.1.0"

__all__ = [
    "AffinityPrediction",
    "DeviceProfile",
    "Nesso",
    "NessoConfig",
    "__version__",
    "detect_device_profile",
    "pdb_to_seq",
]

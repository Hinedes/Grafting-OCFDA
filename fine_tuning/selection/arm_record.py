"""G-SELECT arm record: split identity, arm metadata and the determinism policy the arm training path records."""

from __future__ import annotations

import os
from typing import Any, Mapping, Optional

import torch

from ..foundation.artifacts import sha256_file
from .calibration import split_identity, split_indices


def _gselect_validation_split(dataset: Any, data_path: str, val_set_size: int, val_split_seed: int, gselect_arm: str,
                          support_provenance: Mapping[str, Any]) -> dict:
    """Identity of the split train() is about to hold out. A scored arm's calibration pool excludes one split of one
    source file; the run must hold out that same split of that same file, whatever split its protocol declares."""

    validation_split = split_identity(split_indices(dataset, val_set_size, val_split_seed), val_set_size,
                                      val_split_seed)
    if gselect_arm != "random":
        custody = support_provenance["calibration"]
        if dict(custody["validation"]) != validation_split:
            raise ValueError(f"the training split {validation_split} does not correspond to the calibration custody's "
                             f"split {dict(custody['validation'])}")
        if not os.path.isfile(data_path) or sha256_file(data_path) != custody["source_sha256"]:
            raise ValueError("the training data is not the source file the calibration custody names")
    return validation_split


def _gselect_metadata(gselect_arm: str, support_provenance: Mapping[str, Any], determinism: Mapping[str, Any],
                  validation_split: Mapping[str, Any], admissible_calibration_units: Optional[list]) -> dict:
    """The G-SELECT-specific part of checkpoint metadata (the rest is shared with every OCFDA run)."""

    return {"gselect_arm": gselect_arm, "support_provenance": dict(support_provenance),
            "determinism": dict(determinism), "validation_split": dict(validation_split),
            "admissible_calibration_units": admissible_calibration_units}


def _gselect_determinism() -> dict:
    """G-SELECT training policy (Revision 4 D7): deterministic algorithms on, TF32 off, cuBLAS workspace pinned.

    Set before the model is loaded (no cuBLAS handle exists yet); the B1 path never calls this. Returns the record kept
    in checkpoint metadata."""

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return {"deterministic_algorithms": True, "warn_only": False, "cuda_matmul_tf32": False, "cudnn_tf32": False,
            "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"]}

"""H01-GSELECT checkpoint admission: the arm, custody and support fields the loader enforces (G-SELECT's rules)."""

from __future__ import annotations

from typing import Any

from ..graft.support_format import canonical_support, support_sha256
from .arms import ARMS as GSELECT_ARMS


def _validate_gselect_metadata(metadata: dict[str, Any]) -> None:
    support_hash = metadata.get("support_sha256")
    try:
        valid_hash = (
            isinstance(support_hash, str)
            and len(support_hash) == 64
            and int(support_hash, 16) >= 0
        )
    except (TypeError, ValueError):
        valid_hash = False
    arm = metadata.get("gselect_arm")
    provenance = metadata.get("support_provenance")
    if (
        arm not in GSELECT_ARMS
        or metadata.get("method") != f"h01-{arm}"
        or not isinstance(provenance, dict)
        or provenance.get("arm") != arm
        or provenance.get("support_sha256") != support_hash
        or not isinstance(metadata.get("determinism"), dict)
        or metadata["determinism"].get("deterministic_algorithms") is not True
        or metadata.get("geometry") != "aligned"
        or metadata.get("target_modules") != ["gate_proj", "up_proj", "down_proj"]
        or not isinstance(metadata.get("ocfda_k"), int)
        or isinstance(metadata.get("ocfda_k"), bool)
        or metadata.get("ocfda_k") <= 0
        or metadata.get("support_source") != "explicit"
        or metadata.get("support_seed") is not None
        or not valid_hash
        or metadata.get("l_intended") is not True
        or metadata.get("optimizer_name") != "adamw"
        or metadata.get("weight_decay") != 0.0
        or metadata.get("bf16") is not True
        or not isinstance(metadata.get("training_seed"), int)
    ):
        raise RuntimeError("H01 checkpoint OCFDA metadata does not match the frozen protocol")


def _verify_gselect_support_hash(model: Any, metadata: dict[str, Any]) -> None:
    body = getattr(model, "model", None)
    layers = getattr(body, "layers", None)
    if layers is None:
        layers = getattr(getattr(body, "decoder", None), "layers", None)
    if layers is None:
        raise RuntimeError("cannot resolve model layers for H01 support verification")
    payload = canonical_support(
        model.ocfda_supports,
        num_layers=len(layers),
        hidden_size=int(model.config.hidden_size),
        intermediate_size=int(model.config.intermediate_size),
        k=int(metadata["ocfda_k"]),
        geometry=metadata["geometry"],
    )
    actual = support_sha256(payload)
    if actual != metadata.get("support_sha256"):
        raise RuntimeError(
            f"H01 support hash mismatch: metadata={metadata.get('support_sha256')} "
            f"reconstructed={actual}"
        )

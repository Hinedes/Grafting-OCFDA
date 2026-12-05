"""Training-time requirements that belong to declared scientific protocols (B1-OCFDA, H01-GSELECT), not to the general training mechanism."""

from ..selection.constants import GSELECT_PROTOCOL
from .b1_constants import B1_OCFDA_K, B1_PROTOCOL

OCFDA_PROTOCOLS = (B1_PROTOCOL, GSELECT_PROTOCOL)


def check_ocfda_request(protocol, *, artifact_manifest_path, optimizer_name, weight_decay, ocfda_k) -> None:
    """Refuse an OCFDA request that the declared protocol does not allow. No declared protocol: nothing to refuse."""
    if protocol not in OCFDA_PROTOCOLS:
        return
    if not artifact_manifest_path:
        raise ValueError("B1 OCFDA requires an artifact manifest")
    if optimizer_name.lower() != "adamw" or weight_decay != 0.0:
        raise ValueError("B1 OCFDA fixes AdamW with zero weight decay")
    if ocfda_k != B1_OCFDA_K:
        raise ValueError("B1 OCFDA fixes k=57")


def check_manifest_pin(protocol, artifact_manifest, *, base_model, model_revision, tokenizer_revision) -> None:
    """Refuse a manifest that is not the declared protocol's, or whose model pin the arguments do not match."""
    if protocol not in OCFDA_PROTOCOLS:
        return
    if artifact_manifest is None or artifact_manifest.get("protocol") != B1_PROTOCOL:
        raise ValueError("B1 OCFDA requires a B1 artifact manifest")
    if (
        artifact_manifest.get("model") != base_model
        or artifact_manifest.get("model_revision") != model_revision
        or artifact_manifest.get("tokenizer_revision") != (tokenizer_revision or model_revision)
    ):
        raise ValueError("B1 OCFDA training arguments do not match the artifact manifest model pin")

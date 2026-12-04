"""H01 importance scorer: S2 gradient norms over trainable channel groups.

The scorer runs on the frozen host model, without attaching OCFDA. At zero Graft
correction the gradient with respect to a channel's OCFDA delta group equals the
gradient with respect to the corresponding host weight slice. Per-layer products
are accumulated in FP32 (memory Design A).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import torch

from ..protocol.h01_objective import count_labels, count_shifted
from ..graft.h01_support import (
    PROJECTIONS,
    canonical_support,
    write_support,
)


@dataclass
class ScoreResult:
    scores: torch.Tensor
    total_tokens: int
    fallback_used: bool


def _model_layers(model: Any) -> Any:
    body = getattr(model, "model", None)
    layers = getattr(body, "layers", None)
    if layers is None:
        decoder = getattr(body, "decoder", None)
        layers = getattr(decoder, "layers", None)
    if layers is None:
        raise ValueError("could not find model.model.layers")
    return layers


def _shape(value: Any) -> tuple[int, ...]:
    return tuple(int(item) for item in value.shape)


def score_batches(
    model: Any,
    batches: Iterable[Mapping[str, torch.Tensor]],
    *,
    num_layers: int,
    hidden_size: int,
    intermediate_size: int,
    normalization: str = "num_items_in_batch",
    device: Any = None,
    dtype: torch.dtype = torch.float32,
) -> ScoreResult:
    """Return ``(num_layers, intermediate_size)`` S2 scores on CPU.

    ``batches`` must already be L-intended encoded and collated. The model's
    loss must accept ``labels`` and either ``num_items_in_batch`` or the manual
    ``T_c / T_total`` fallback.
    """

    if normalization not in {"num_items_in_batch", "manual"}:
        raise ValueError(
            f"normalization must be 'num_items_in_batch' or 'manual', got {normalization!r}"
        )
    batches = list(batches)
    if not batches:
        raise ValueError("at least one batch is required")
    layers = _model_layers(model)
    if len(layers) != num_layers:
        raise ValueError(f"model has {len(layers)} layers, expected {num_layers}")
    if device is None:
        device = next(model.parameters()).device

    total_tokens = sum(count_labels(batch["labels"]) for batch in batches)
    if total_tokens <= 0:
        raise ValueError("calibration batches contain no non-ignored labels")

    acc: dict[tuple[int, str], torch.Tensor] = {}
    for layer in range(num_layers):
        for projection in PROJECTIONS:
            if projection in {"gate_proj", "up_proj"}:
                shape = (intermediate_size, hidden_size)
            else:
                shape = (hidden_size, intermediate_size)
            acc[(layer, projection)] = torch.zeros(
                shape, dtype=dtype, device=device
            )

    captured: dict[tuple[int, str], torch.Tensor] = {}
    forward_handles: list[Any] = []

    for layer in range(num_layers):
        mlp = getattr(layers[layer], "mlp")
        for projection in PROJECTIONS:
            module = getattr(mlp, projection)
            expected = (
                (intermediate_size, hidden_size)
                if projection in {"gate_proj", "up_proj"}
                else (hidden_size, intermediate_size)
            )
            if _shape(module.weight) != expected:
                raise ValueError(
                    f"layer {layer} {projection} weight {_shape(module.weight)} "
                    f"!= {expected}"
                )
            key = (layer, projection)

            def forward_hook(module, inputs, output, key=key):
                captured[key] = inputs[0].detach()

                def backward_hook(grad):
                    source = captured.pop(key)
                    grad2d = grad.detach().to(torch.float32).reshape(
                        -1, grad.shape[-1]
                    )
                    source2d = source.to(torch.float32).reshape(
                        -1, source.shape[-1]
                    )
                    acc[key].add_(grad2d.transpose(0, 1) @ source2d)

                output.register_hook(backward_hook)

            forward_handles.append(module.register_forward_hook(forward_hook))

    embedding = model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None
    if embedding is None:
        for handle in forward_handles:
            handle.remove()
        raise ValueError("model must expose get_input_embeddings() for gradient scoring")
    embedding_handle = embedding.register_forward_hook(
        lambda module, inputs, output: output.requires_grad_(True)
    )

    was_training = bool(model.training)
    model.train(False)
    fallback_used = False
    try:
        for batch in batches:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)
            model.zero_grad(set_to_none=True)
            # Only the forward is guarded: a TypeError from backward must not
            # trigger a second backward into the already-accumulated `acc`.
            if normalization == "num_items_in_batch":
                try:
                    output = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                        num_items_in_batch=total_tokens,
                    )
                    scale = 1.0
                except TypeError:
                    fallback_used = True
                    output = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                    )
                    shifted = count_shifted(labels)
                    if shifted <= 0:
                        raise RuntimeError("batch has no shifted labels")
                    scale = shifted / total_tokens
            else:
                output = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )
                shifted = count_shifted(labels)
                if shifted <= 0:
                    raise RuntimeError("batch has no shifted labels")
                scale = shifted / total_tokens
            if not torch.isfinite(output.loss):
                raise RuntimeError("non-finite scorer loss")
            if not output.loss.requires_grad:
                raise RuntimeError("scorer loss does not require grad")
            (output.loss * scale).backward()
    finally:
        embedding_handle.remove()
        for handle in forward_handles:
            handle.remove()
        model.train(was_training)
        model.zero_grad(set_to_none=True)

    scores = torch.empty(
        (num_layers, intermediate_size), dtype=torch.float32, device="cpu"
    )
    for layer in range(num_layers):
        gate_norm = acc[(layer, "gate_proj")].pow(2).sum(dim=1)
        up_norm = acc[(layer, "up_proj")].pow(2).sum(dim=1)
        down_norm = acc[(layer, "down_proj")].pow(2).sum(dim=0)
        scores[layer] = (gate_norm + up_norm + down_norm).sqrt().detach().cpu()
    if not torch.isfinite(scores).all():
        raise RuntimeError("non-finite H01 scores")
    return ScoreResult(
        scores=scores, total_tokens=total_tokens, fallback_used=fallback_used
    )


def select_supports(
    scores: torch.Tensor,
    *,
    num_layers: int,
    hidden_size: int,
    intermediate_size: int,
    k: int,
    geometry: str = "aligned",
) -> dict[str, Any]:
    """Select per-layer top-k channels with a deterministic lowest-index tie-break."""

    if geometry != "aligned":
        raise ValueError("H01 support selection is aligned-only")
    if tuple(scores.shape) != (num_layers, intermediate_size):
        raise ValueError(
            f"scores shape {tuple(scores.shape)} != {(num_layers, intermediate_size)}"
        )
    if not torch.isfinite(scores).all():
        raise ValueError("H01 scores contain non-finite values; refusing to rank supports")
    if not 0 < k <= intermediate_size:
        raise ValueError(f"k must be in (0, {intermediate_size}], got {k}")
    scores_cpu = scores.detach().to("cpu")
    supports: dict[str, dict[str, list[int]]] = {}
    for layer in range(num_layers):
        values = scores_cpu[layer]
        ordered = sorted(
            range(intermediate_size), key=lambda index: (-float(values[index]), index)
        )[:k]
        indices = sorted(ordered)
        supports[str(layer)] = {
            "gate_proj": list(indices),
            "up_proj": list(indices),
            "down_proj": list(indices),
        }
    return canonical_support(
        supports,
        num_layers=num_layers,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        k=k,
        geometry=geometry,
    )


def write_scoring_artifacts(
    output_dir: str | Path,
    scores: torch.Tensor,
    support_payload: Mapping[str, Any],
    *,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Persist scores, support, and a manifest with hashes and provenance."""

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    scores_path = output_dir / "scores.pt"
    support_path = output_dir / "support.json"
    torch.save(scores, scores_path)
    support_hash = write_support(support_path, support_payload)
    scores_hash = hashlib.sha256(scores_path.read_bytes()).hexdigest()
    manifest = {
        "format": "h01-score-manifest-v1",
        "scores_sha256": scores_hash,
        "support_sha256": support_hash,
        "scores_shape": list(scores.shape),
        "support_parameter_count": int(
            3 * support_payload["num_layers"] * support_payload["k"]
            * support_payload["hidden_size"]
        ),
        "metadata": dict(metadata or {}),
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest

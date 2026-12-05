"""G-SELECT support serialization, validation, hashing, and deterministic index mapping.

Pure Python. No torch import, so the support layer can be tested on a CPU-only
host without the training stack.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterable, Mapping

SUPPORT_FORMAT = "h01-support-v1"
PROJECTIONS = ("gate_proj", "up_proj", "down_proj")
GEOMETRIES = ("aligned", "independent")


def _require_int(value: Any, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{field} must be an int, got {type(value).__name__}")
    return value


def _require_positive(value: Any, field: str) -> int:
    value = _require_int(value, field)
    if value <= 0:
        raise ValueError(f"{field} must be positive, got {value}")
    return value


def canonical_support(
    supports: Mapping[str, Mapping[str, Iterable[int]]],
    *,
    num_layers: int,
    hidden_size: int,
    intermediate_size: int,
    k: int,
    geometry: str = "aligned",
) -> dict[str, Any]:
    """Validate and canonicalize a support mapping.

    The returned payload is sorted, duplicate-free, and aligned when required.
    """

    num_layers = _require_positive(num_layers, "num_layers")
    hidden_size = _require_positive(hidden_size, "hidden_size")
    intermediate_size = _require_positive(intermediate_size, "intermediate_size")
    k = _require_positive(k, "k")
    if k > intermediate_size:
        raise ValueError(f"k={k} exceeds intermediate_size={intermediate_size}")
    if geometry not in GEOMETRIES:
        raise ValueError(f"geometry must be one of {GEOMETRIES}, got {geometry!r}")
    if not isinstance(supports, Mapping):
        raise TypeError("supports must be a mapping")

    normalized: dict[str, dict[str, list[int]]] = {}
    for layer in range(num_layers):
        layer_key = str(layer)
        if layer_key not in supports:
            raise ValueError(f"missing support for layer {layer}")
        layer_support = supports[layer_key]
        if not isinstance(layer_support, Mapping):
            raise TypeError(f"layer {layer} support must be a mapping")
        if set(layer_support) != set(PROJECTIONS):
            raise ValueError(
                f"layer {layer} must define exactly {PROJECTIONS}, got {sorted(layer_support)}"
            )
        values: dict[str, list[int]] = {}
        for projection in PROJECTIONS:
            raw = list(layer_support[projection])
            if len(raw) != k:
                raise ValueError(
                    f"layer {layer} {projection} must have k={k} indices, got {len(raw)}"
                )
            indices = [_require_int(value, f"layer {layer} {projection}") for value in raw]
            if len(set(indices)) != len(indices):
                raise ValueError(f"layer {layer} {projection} contains duplicates")
            if min(indices) < 0 or max(indices) >= intermediate_size:
                raise ValueError(
                    f"layer {layer} {projection} index outside [0, {intermediate_size})"
                )
            values[projection] = sorted(indices)
        if geometry == "aligned":
            if len({tuple(values[projection]) for projection in PROJECTIONS}) != 1:
                raise ValueError(f"layer {layer} support is not aligned across projections")
        normalized[layer_key] = values

    if len(supports) != num_layers:
        raise ValueError(f"expected {num_layers} layers, got {len(supports)}")

    return {
        "format": SUPPORT_FORMAT,
        "geometry": geometry,
        "num_layers": num_layers,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "k": k,
        "supports": normalized,
    }


def validate_support_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Validate a canonical payload and return its canonical form."""

    if not isinstance(payload, Mapping):
        raise TypeError("support payload must be a mapping")
    expected = {
        "format",
        "geometry",
        "num_layers",
        "hidden_size",
        "intermediate_size",
        "k",
        "supports",
    }
    if set(payload) != expected:
        raise ValueError(
            f"support payload keys must be {sorted(expected)}, got {sorted(payload)}"
        )
    if payload["format"] != SUPPORT_FORMAT:
        raise ValueError(f"unsupported support format: {payload['format']!r}")
    return canonical_support(
        payload["supports"],
        num_layers=payload["num_layers"],
        hidden_size=payload["hidden_size"],
        intermediate_size=payload["intermediate_size"],
        k=payload["k"],
        geometry=payload["geometry"],
    )


def _canonical_bytes(payload: Mapping[str, Any]) -> bytes:
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")


def support_sha256(payload: Mapping[str, Any]) -> str:
    """SHA256 of the canonical payload (without any hash field)."""

    return hashlib.sha256(_canonical_bytes(payload)).hexdigest()


def write_support(path: str | Path, payload: Mapping[str, Any]) -> str:
    """Write ``{"support": payload, "sha256": ...}`` and return the hash."""

    canonical = validate_support_payload(payload)
    digest = support_sha256(canonical)
    wrapper = {"sha256": digest, "support": canonical}
    Path(path).write_text(
        json.dumps(wrapper, indent=2, sort_keys=True, ensure_ascii=True) + "\n",
        encoding="utf-8",
    )
    return digest


def read_support(path: str | Path) -> dict[str, Any]:
    """Read and verify a support file."""

    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(data, Mapping) or set(data) != {"sha256", "support"}:
        raise ValueError("support file must contain exactly 'support' and 'sha256'")
    payload = validate_support_payload(data["support"])
    actual = support_sha256(payload)
    if actual != data["sha256"]:
        raise ValueError(
            f"support hash mismatch: file={data['sha256']} computed={actual}"
        )
    return payload


def support_parameter_map(payload: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Deterministic parameter-index map for the OCFDA delta tensors.

    Order is layer-major, then gate/up/down. Gate and Up are ``(k, hidden)``;
    Down is ``(hidden, k)``. ``flat_start``/``flat_end`` index the concatenated
    delta scalars in that order.
    """

    canonical = validate_support_payload(payload)
    entries: list[dict[str, Any]] = []
    offset = 0
    for layer in range(canonical["num_layers"]):
        for projection in PROJECTIONS:
            if projection in {"gate_proj", "up_proj"}:
                shape = [canonical["k"], canonical["hidden_size"]]
            else:
                shape = [canonical["hidden_size"], canonical["k"]]
            numel = shape[0] * shape[1]
            entries.append(
                {
                    "name": f"model.layers.{layer}.mlp.{projection}.graft_delta",
                    "layer": layer,
                    "projection": projection,
                    "shape": shape,
                    "numel": numel,
                    "flat_start": offset,
                    "flat_end": offset + numel,
                }
            )
            offset += numel
    expected = canonical["num_layers"] * 3 * canonical["k"] * canonical["hidden_size"]
    if offset != expected:
        raise RuntimeError(f"parameter map totals {offset}, expected {expected}")
    return entries


def support_total_parameters(payload: Mapping[str, Any]) -> int:
    entries = support_parameter_map(payload)
    return entries[-1]["flat_end"] if entries else 0


def assert_support_matches_model(model: Any, payload: Mapping[str, Any]) -> None:
    """Check support dimensions against an attached or host model.

    Uses only attribute/shape access so it works without importing torch.
    """

    canonical = validate_support_payload(payload)
    body = getattr(model, "model", None)
    layers = getattr(body, "layers", None)
    if layers is None:
        decoder = getattr(body, "decoder", None)
        layers = getattr(decoder, "layers", None)
    if layers is None:
        raise ValueError("could not find model layers")
    if len(layers) != canonical["num_layers"]:
        raise ValueError(
            f"model has {len(layers)} layers, support expects {canonical['num_layers']}"
        )
    config = getattr(model, "config", None)
    hidden = int(getattr(config, "hidden_size"))
    intermediate = int(getattr(config, "intermediate_size"))
    if hidden != canonical["hidden_size"]:
        raise ValueError(f"model hidden_size={hidden}, support={canonical['hidden_size']}")
    if intermediate != canonical["intermediate_size"]:
        raise ValueError(
            f"model intermediate_size={intermediate}, support={canonical['intermediate_size']}"
        )
    for layer in range(canonical["num_layers"]):
        mlp = getattr(layers[layer], "mlp")
        for projection in PROJECTIONS:
            weight = getattr(mlp, projection).weight
            shape = tuple(int(value) for value in weight.shape)
            expected = (
                (intermediate, hidden)
                if projection in {"gate_proj", "up_proj"}
                else (hidden, intermediate)
            )
            if shape != expected:
                raise ValueError(
                    f"layer {layer} {projection} weight shape {shape}, expected {expected}"
                )

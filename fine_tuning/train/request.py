"""TRAIN's public training request: ``grafting train MODEL DATASET``.

The caller states what to train on what; this module resolves everything else from established mechanisms, discloses
each resolved choice with its source, refuses contradictions, runs the ordinary Graft training contract
(``graft_train.train_graft``) and stores the resolution with the artifact.

Sources of a setting: "explicit" (the caller), "default" (this contract's operational default), "detected" (the local
environment), "fallback" (a policy admitted a substitute). Declared scientific protocols (B1, G-SELECT) are not served here:
they keep their own entry points and contracts.

Established, non-experimental mechanisms only: supports are OCFDA's seeded draw (or explicit supports the caller
gives); G-SELECT's scored selection is experimental and never chosen by this path.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any, Mapping, Optional

from ..foundation.artifacts import sha256_file
from ..foundation.devices import resolve_device
from ..foundation.hosts import TRUST_REMOTE_CODE
from ..graft.ocfda import OCFDA_DEFAULT_K
from ..gperf.training import capabilities as acceleration_capabilities
from ..gperf.training import resolve_loss_head

DEFAULTS = {
    "k": OCFDA_DEFAULT_K,
    "geometry": "aligned",
    "support_seed": 0,
    "steps": 200,
    "batch_size": 2,
    "learning_rate": 5e-4,
    "seed": 0,
    "max_examples": 256,
    "max_length": 128,
    "loss_on": "response",
}
"""Operational defaults of the ordinary request. k=57 and the seeded support are defaults here, not restrictions."""

SUPPORT_MECHANISM = "ocfda-seeded"


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", os.path.basename(os.path.normpath(text)) or text).strip("-") or "x"


def _setting(value: Any, source: str, note: Optional[str] = None) -> dict[str, Any]:
    entry = {"value": value, "source": source}
    if note:
        entry["note"] = note
    return entry


def _offline(local_files_only: bool) -> bool:
    return bool(local_files_only) or os.environ.get("HF_HUB_OFFLINE", "") not in ("", "0", "false", "False")


def _resolve_host(model: str, revision: Optional[str], local_files_only: bool) -> tuple[dict, str, bool]:
    """Where the host comes from. Returns (record, source passed to from_pretrained, local_files_only)."""
    if os.path.isdir(model):
        return {"model": os.path.abspath(model), "location": "local directory", "revision": revision}, model, True
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    try:
        path = snapshot_download(model, revision=revision, local_files_only=True)
        return {"model": model, "location": "local Hugging Face cache", "snapshot": path,
                "revision": revision or os.path.basename(path)}, model, True
    except (LocalEntryNotFoundError, OSError, ValueError):
        if _offline(local_files_only):
            raise RuntimeError(f"host {model!r} is not available locally and downloads are not permitted "
                               "(offline)") from None
        return {"model": model, "location": "Hugging Face hub download (not cached; downloads permitted)",
                "revision": revision}, model, False


def _resolve_dataset(dataset: str, output_dir: str, local_files_only: bool) -> tuple[dict, str]:
    """The training records as a local JSON list (the format train_graft reads) and the dataset's identity."""
    if os.path.isfile(dataset):
        with open(dataset, "r", encoding="utf-8") as handle:
            records = json.load(handle)
        identity = {"dataset": os.path.abspath(dataset), "location": "local file", "sha256": sha256_file(dataset)}
        path = dataset
    else:  # a Hugging Face dataset id: load_dataset uses its cache offline and fails with its own message if absent
        from datasets import load_dataset

        loaded = load_dataset(dataset, split="train", trust_remote_code=TRUST_REMOTE_CODE)
        records = [dict(row) for row in loaded]
        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(output_dir, "request_dataset.json")
        with open(path, "w", encoding="utf-8") as handle:
            json.dump(records, handle)
        identity = {"dataset": dataset, "location": "Hugging Face datasets", "split": "train",
                    "fingerprint": getattr(loaded, "_fingerprint", None), "materialized": os.path.abspath(path),
                    "sha256": sha256_file(path)}
    if not isinstance(records, list) or not records:
        raise ValueError(f"dataset {dataset!r} must be a non-empty list of records")
    usable = [row for row in records if isinstance(row, dict) and "instruction" in row and "output" in row]
    if not usable:
        raise ValueError(f"dataset {dataset!r} has no records with 'instruction' and 'output' fields")
    identity["records"] = len(records)
    identity["usable_records"] = len(usable)
    return identity, path


def resolve_request(model: str, dataset: str, **explicit: Any) -> dict[str, Any]:
    """Resolve a training request. ``explicit`` holds only what the caller stated (None values are omitted)."""

    from transformers import AutoConfig

    from .graft_train import estimate_host_parameters

    explicit = {key: value for key, value in explicit.items() if value is not None}
    known = set(DEFAULTS) | {"supports_json", "output_dir", "revision", "dtype", "device", "loss_head",
                             "local_files_only"}
    unknown = sorted(set(explicit) - known)
    if unknown:
        raise ValueError(f"unknown training settings: {unknown}")
    if "supports_json" in explicit and "support_seed" in explicit:
        raise ValueError("give either explicit supports (--supports-json) or a support seed, not both")

    settings: dict[str, dict[str, Any]] = {}
    warnings: list[str] = []
    limitations: list[str] = []
    local_files_only = bool(explicit.get("local_files_only", False))

    host, host_source, host_local = _resolve_host(model, explicit.get("revision"), local_files_only)
    config = AutoConfig.from_pretrained(host_source, revision=explicit.get("revision"),
                                        trust_remote_code=TRUST_REMOTE_CODE, local_files_only=host_local)
    for field in ("hidden_size", "intermediate_size", "num_hidden_layers"):
        if getattr(config, field, None) is None:
            raise ValueError(f"host {model!r} is not a dense SwiGLU causal LM (config has no {field})")
    host["model_type"] = getattr(config, "model_type", None)
    host["parameters_estimate"] = estimate_host_parameters(config)
    settings["model"] = _setting(host, "explicit")
    if host["location"].startswith("Hugging Face hub download"):
        warnings.append(f"the host {model!r} will be downloaded from the Hugging Face hub")
    if host.get("revision") is None and host["location"] != "local directory":
        warnings.append("no host revision pinned; the recorded revision is the one actually loaded")

    for name, value in DEFAULTS.items():
        if name == "support_seed" and "supports_json" in explicit:
            continue
        settings[name] = _setting(explicit[name], "explicit") if name in explicit else _setting(value, "default")
    k = settings["k"]["value"]
    if not 0 < int(k) <= int(config.intermediate_size):
        raise ValueError(f"k={k} must satisfy 0 < k <= intermediate_size={config.intermediate_size}")

    if "supports_json" in explicit:
        settings["support"] = _setting({"mechanism": "explicit", "supports_json": os.path.abspath(
            explicit["supports_json"]), "sha256": sha256_file(explicit["supports_json"])}, "explicit")
    else:
        settings["support"] = _setting({"mechanism": SUPPORT_MECHANISM, "adoption": "active"}, "default",
                                       "OCFDA's deterministic seeded draw; G-SELECT selection is experimental and "
                                       "not used unless explicitly requested through its own protocol")

    device = resolve_device(explicit.get("device"), host["parameters_estimate"])
    settings["device"] = _setting(device["device"], device["source"], device["reason"])
    if device["source"] == "fallback":
        warnings.append(f"training on CPU: {device['reason']}")

    if "dtype" in explicit:
        settings["dtype"] = _setting(explicit["dtype"], "explicit")
    else:
        settings["dtype"] = _setting("bf16" if device["device"].startswith("cuda") else "fp32", "default",
                                     "bf16 on an accelerator, fp32 on CPU")

    loss_head = resolve_loss_head(explicit.get("loss_head"))
    capability = acceleration_capabilities(device["device"].split(":")[0])
    settings["loss_head"] = _setting(loss_head, "explicit" if "loss_head" in explicit else "default",
                                     "requested; the artifact records which head actually ran")
    if not capability[loss_head]["eligible_on_device"]:
        limitations.append(f"loss head {loss_head!r}: {capability[loss_head]['reason']} on this device; the eager "
                           "reference loss runs instead")
    settings["optimizer"] = _setting({"name": "adamw", "weight_decay": 0.0}, "default",
                                     "the ordinary Graft training contract")

    output_dir = explicit.get("output_dir") or os.path.join(
        "grafts", f"{_slug(model)}--{_slug(dataset)}--k{k}"
        + (f"-seed{settings['support_seed']['value']}" if "support_seed" in settings else "-explicit"))
    if os.path.isdir(output_dir) and os.listdir(output_dir):
        raise ValueError(f"output directory {output_dir!r} exists and is not empty; choose another --output-dir")
    settings["output_dir"] = _setting(os.path.abspath(output_dir), "explicit" if "output_dir" in explicit
                                      else "default")

    data, data_path = _resolve_dataset(dataset, output_dir, local_files_only)
    settings["dataset"] = _setting(data, "explicit")
    max_examples = settings["max_examples"]["value"]
    if max_examples and data["usable_records"] > max_examples:
        warnings.append(f"only the first {max_examples} of {data['usable_records']} records are used "
                        "(max_examples)")
    for name in ("steps", "learning_rate", "k"):
        if settings[name]["source"] == "default":
            warnings.append(f"{name}={settings[name]['value']} (default)")

    return {"request": {"model": model, "dataset": dataset}, "settings": settings, "warnings": warnings,
            "limitations": limitations, "_execution": {"host_source": host_source, "host_local": host_local,
                                                       "data_path": data_path}}


def disclose(plan: Mapping[str, Any]) -> str:
    """Human-readable disclosure of the resolved request."""
    lines = ["grafting train: resolved request"]
    for name, entry in plan["settings"].items():
        value = entry["value"]
        if isinstance(value, dict):
            value = ", ".join(f"{k}={v}" for k, v in value.items() if k not in ("snapshot",))
        lines.append(f"  {name:<14} {value}  [{entry['source']}]" + (f"  ({entry['note']})" if "note" in entry
                                                                     else ""))
    lines += [f"  warning: {w}" for w in plan["warnings"]]
    lines += [f"  limitation: {w}" for w in plan["limitations"]]
    return "\n".join(lines)


def run_request(plan: Mapping[str, Any]) -> dict[str, Any]:
    """Execute a resolved request through the ordinary Graft training contract and record the resolution."""
    from .graft_train import train_graft

    s = {name: entry["value"] for name, entry in plan["settings"].items()}
    execution = plan["_execution"]
    supports = None
    if s["support"]["mechanism"] == "explicit":
        with open(s["support"]["supports_json"], "r", encoding="utf-8") as handle:
            supports = json.load(handle)
    record = {key: value for key, value in plan.items() if key != "_execution"}
    return train_graft(
        model_id=execution["host_source"], train_data=execution["data_path"], output_dir=s["output_dir"],
        revision=s["model"].get("revision") if s["model"]["location"] != "local directory" else None,
        k=int(s["k"]), geometry=s["geometry"], support_seed=s.get("support_seed"), supports=supports,
        learning_rate=float(s["learning_rate"]), steps=int(s["steps"]), batch_size=int(s["batch_size"]),
        seed=int(s["seed"]), max_examples=s["max_examples"], max_length=int(s["max_length"]), loss_on=s["loss_on"],
        dtype=s["dtype"], device=s["device"], local_files_only=execution["host_local"], loss_head=s["loss_head"],
        resolution=record,
    )


def train(model: str, dataset: str, **explicit: Any) -> dict[str, Any]:
    """Resolve, disclose (returned as ``disclosure``) and run one training request."""
    plan = resolve_request(model, dataset, **explicit)
    result = run_request(plan)
    result["disclosure"] = disclose(plan)
    result["plan"] = {key: value for key, value in plan.items() if key != "_execution"}
    return result

"""B1 checkpoint admission: the frozen B1 field rules a loader applies (PROTOCOL's rules, not the loader's)."""

from __future__ import annotations

import json
import os
from hashlib import sha256
from typing import Any, Optional

from ..foundation.artifacts import sha256_file, sha256_tree
from .b1_constants import (
    B1_MODEL_ID,
    B1_MODEL_REVISION,
    B1_PROTOCOL,
    B1_SUPERTUNING_COMMIT,
    B1_TRAIN_BLOB_SHA,
    B1_TRAIN_BYTES,
)


def _validate_b1_provenance(
    metadata: dict[str, Any], checkpoint_dir: str, requested_base_model: Optional[str]
) -> None:
    if metadata.get("protocol") != B1_PROTOCOL:
        return
    expected = {
        "base_model": B1_MODEL_ID,
        "model_revision": B1_MODEL_REVISION,
        "tokenizer_revision": B1_MODEL_REVISION,
    }
    for key, value in expected.items():
        if metadata.get(key) != value:
            raise RuntimeError(f"B1 checkpoint has invalid {key}: {metadata.get(key)!r}")
    if requested_base_model and requested_base_model != B1_MODEL_ID:
        raise RuntimeError("B1 checkpoint cannot be loaded with a different base model")

    manifest_candidates = [os.path.join(checkpoint_dir, "artifact_manifest.json")]
    if metadata.get("artifact_manifest_path"):
        manifest_candidates.append(metadata["artifact_manifest_path"])
    manifest_path = next((path for path in manifest_candidates if os.path.exists(path)), None)
    if manifest_path is None:
        raise RuntimeError("B1 checkpoint is missing its artifact manifest")
    with open(manifest_path, "rb") as manifest_file:
        manifest_bytes = manifest_file.read()
    expected_manifest_sha256 = metadata.get("artifact_manifest_sha256")
    if not expected_manifest_sha256 or sha256(manifest_bytes).hexdigest() != expected_manifest_sha256:
        raise RuntimeError("B1 artifact manifest digest does not match checkpoint metadata")
    manifest = json.loads(manifest_bytes)
    if (
        manifest.get("protocol") != B1_PROTOCOL
        or manifest.get("model") != B1_MODEL_ID
        or manifest.get("model_revision") != B1_MODEL_REVISION
        or manifest.get("tokenizer_revision") != B1_MODEL_REVISION
    ):
        raise RuntimeError("B1 artifact manifest does not match the frozen model protocol")
    expected_dataset_artifacts = {
        key: manifest[key] for key in ("train_data", "heldout_dataset", "benchmark_source")
    }
    if metadata.get("dataset_artifacts") != expected_dataset_artifacts:
        raise RuntimeError("B1 dataset artifact metadata does not match its manifest")
    code_artifacts = manifest.get("code_artifacts", {})
    model_snapshot = manifest.get("model_snapshot", {})
    if (
        code_artifacts.get("scaffold_commit") != B1_SUPERTUNING_COMMIT
        or not code_artifacts.get("files")
        or not model_snapshot.get("path")
        or not model_snapshot.get("files")
    ):
        raise RuntimeError("B1 artifact manifest is missing code or model snapshot provenance")
    code_files = list(code_artifacts["files"])
    if not all(os.path.isfile(path) for path in code_files) or sha256_tree(code_files) != code_artifacts["files"]:
        raise RuntimeError("B1 source code does not match its artifact manifest")
    if sha256_tree([model_snapshot["path"]]) != model_snapshot["files"]:
        raise RuntimeError("B1 model snapshot does not match its artifact manifest")

    tokenizer_files = metadata.get("tokenizer_files")
    if not isinstance(tokenizer_files, dict) or not tokenizer_files:
        raise RuntimeError("B1 checkpoint is missing tokenizer file hashes")
    for relative_path, expected_digest in tokenizer_files.items():
        path = os.path.join(checkpoint_dir, *str(relative_path).split("/"))
        if not os.path.isfile(path) or sha256_file(path) != expected_digest:
            raise RuntimeError(f"B1 tokenizer artifact does not match checkpoint metadata: {relative_path}")

    train_data = manifest["train_data"]
    if train_data.get("bytes") != B1_TRAIN_BYTES or train_data.get("git_blob_sha1") != B1_TRAIN_BLOB_SHA:
        raise RuntimeError("B1 training data provenance does not match the frozen Super-Tuning artifact")
    if os.path.getsize(train_data["path"]) != train_data["bytes"] or sha256_file(train_data["path"]) != train_data["sha256"]:
        raise RuntimeError("B1 training data does not match its artifact manifest")
    for key in ("heldout_dataset", "benchmark_source"):
        artifact = manifest[key]
        if sha256_tree([artifact["path"]]) != artifact["files"]:
            raise RuntimeError(f"B1 {key} does not match its artifact manifest")


def _validate_b1_host_metadata(metadata: dict[str, Any]) -> dict[str, str]:
    ownership = metadata.get("ocfda_ownership", {})
    expected_host_hashes = ownership.get("host", {}).get("hashes")
    if not isinstance(expected_host_hashes, dict) or not expected_host_hashes:
        raise RuntimeError("B1 checkpoint is missing pretrained host tensor hashes")
    if ownership.get("host", {}).get("after_hashes") != expected_host_hashes:
        raise RuntimeError("B1 checkpoint has inconsistent pretrained host hash reports")
    if ownership.get("detach", {}).get("detached") is not True:
        raise RuntimeError("B1 checkpoint is missing the OCFDA detach integrity result")
    if ownership.get("optimizer", {}).get("only_ocfda") is not True:
        raise RuntimeError("B1 checkpoint is missing the OCFDA optimizer integrity result")
    return expected_host_hashes

"""Negative controls for B1's tree guard after the reviewed G-SELECT/G-PERF paths were admitted to
B1_ALLOWED_TREE_CHANGES: an exact-path allowlist must still reject any other changed or untracked file. Needs a
Git checkout (like tests/test_run_b1.py)."""

import os
import pathlib
import subprocess
from types import SimpleNamespace

import pytest

from fine_tuning.protocol import run_b1

REPO = pathlib.Path(run_b1.__file__).resolve().parents[2]


def _args(tmp_path):
    return SimpleNamespace(output_dir=str(tmp_path / "out"), train_data="unused", benchmark_dir="unused")


def test_allowlist_holds_exact_paths_only():
    assert all("*" not in p and "?" not in p and not p.endswith("/") for p in run_b1.B1_ALLOWED_TREE_CHANGES)


def test_untracked_file_is_still_rejected(tmp_path):
    probe = REPO / "fine_tuning" / "_b1_negative_control_untracked.py"
    assert not probe.exists()
    probe.write_text("# negative control\n")
    try:
        with pytest.raises(RuntimeError, match="Unexpected changes outside the B1 implementation"):
            run_b1.prepare_artifacts(_args(tmp_path))
    finally:
        probe.unlink()
    assert not os.path.exists(tmp_path / "out")  # refused before any artifact was written


def test_modified_unlisted_tracked_file_is_still_rejected(tmp_path):
    tracked = subprocess.check_output(["git", "ls-files"], cwd=REPO, text=True).split()
    target = next(REPO / p for p in sorted(tracked)
                  if p.endswith(".py") and p not in run_b1.B1_ALLOWED_TREE_CHANGES and (REPO / p).is_file())
    original = target.read_bytes()
    target.write_bytes(original + b"\n# negative control\n")
    try:
        with pytest.raises(RuntimeError, match="Unexpected changes outside the B1 implementation"):
            run_b1.prepare_artifacts(_args(tmp_path))
    finally:
        target.write_bytes(original)
    assert target.read_bytes() == original


def test_committed_unlisted_change_is_still_rejected(monkeypatch, tmp_path):
    real = run_b1.committed_tree_paths
    monkeypatch.setattr(run_b1, "committed_tree_paths", lambda d: real(d) | {"fine_tuning/not_reviewed.py"})
    with pytest.raises(RuntimeError, match="not_reviewed.py"):
        run_b1.prepare_artifacts(_args(tmp_path))

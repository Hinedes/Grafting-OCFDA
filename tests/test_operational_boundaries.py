"""Static check of the ordinary training path's Connections: each Pillar is reached through its declared interface.

The ordinary request (TRAIN ``request``, ``graft_train``) may use FD (``foundation``), GRAFT's artifact and OCFDA
contracts, and G-PERF's training capability. It must not reach G-PERF's internals (``gperf.liger_exact`` is the
mechanism behind ``gperf.training``), SELECT (G-SELECT is experimental, explicit selection only) or PROTOCOL.
"""

from __future__ import annotations

import ast
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ALLOWED = {
    "fine_tuning/train/request.py": {"foundation.artifacts", "foundation.devices", "foundation.hosts",
                                     "graft.ocfda", "gperf.training", "train.graft_train"},
    "fine_tuning/train/graft_train.py": {"foundation.devices", "foundation.hosts", "graft.graft_artifact",
                                         "graft.ocfda", "gperf.training"},
}


def _internal_imports(path: str) -> set[str]:
    tree = ast.parse(open(os.path.join(REPO, path), encoding="utf-8").read())
    package = os.path.dirname(path).replace("/", ".")  # fine_tuning.train
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.level:
            base = package.split(".")[: len(package.split(".")) - (node.level - 1)]
            module = ".".join(base + ([node.module] if node.module else []))
            # every imported name, so `from pkg import module` is seen as pkg.module, not as pkg
            found.update(f"{module}.{alias.name}".removeprefix("fine_tuning.") for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("fine_tuning"):
            found.update(f"{node.module}.{a.name}".removeprefix("fine_tuning.") for a in node.names)
        elif isinstance(node, ast.Import):
            found.update(a.name.removeprefix("fine_tuning.") for a in node.names if a.name.startswith("fine_tuning"))
    return found


def _within(name: str, interfaces) -> bool:
    return any(name == i or name.startswith(i + ".") for i in interfaces)


def test_ordinary_training_path_uses_declared_interfaces_only():
    for path, allowed in ALLOWED.items():
        outside = sorted(name for name in _internal_imports(path) if not _within(name, allowed))
        assert not outside, f"{path} reaches {outside} outside its declared Connections"


def test_training_loss_acceleration_is_selected_by_gperf():
    used = _internal_imports("fine_tuning/train/finetune.py")
    assert any(_within(name, {"gperf.training"}) for name in used)
    assert not any(_within(name, {"gperf.liger_exact", "gperf.liger_flce"}) for name in used)

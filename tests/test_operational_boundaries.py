"""Static check of the ordinary training path's Connections: each Pillar is reached through its declared interface.

The ordinary request (TRAIN ``request``, ``graft_train``) may use FD (``foundation``), GRAFT's artifact and OCFDA
contracts, and G-PERF's training capability. It must not reach G-PERF's internals (``train.liger_exact`` is the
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
            names = [module] if node.module else [f"{module}.{alias.name}" for alias in node.names]
            found.update(name.removeprefix("fine_tuning.") for name in names)
        elif isinstance(node, (ast.Import, ast.ImportFrom)) and not getattr(node, "level", 0):
            modules = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
            found.update(m.removeprefix("fine_tuning.") for m in modules if m.startswith("fine_tuning"))
    return found


def test_ordinary_training_path_uses_declared_interfaces_only():
    for path, allowed in ALLOWED.items():
        used = _internal_imports(path)
        assert used <= allowed, f"{path} reaches {sorted(used - allowed)} outside its declared Connections"


def test_training_loss_acceleration_is_selected_by_gperf():
    used = _internal_imports("fine_tuning/train/finetune.py")
    assert "gperf.training" in used
    assert "train.liger_exact" not in used and "train.h01_liger" not in used

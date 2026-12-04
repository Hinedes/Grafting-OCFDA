"""Static check: every ``python -m fine_tuning...`` command the code prints or runs names a module that exists.

R2 moved modules into Pillar packages; a printed run sequence kept the pre-R2 path (competitive_gate plan) and told
the operator to run a module that no longer existed.
"""

from __future__ import annotations

import os
import re

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TARGET = re.compile(r"-m (fine_tuning(?:\.[A-Za-z0-9_]+)+)")


def test_every_module_command_in_the_code_resolves():
    missing = []
    for root, dirs, files in os.walk(os.path.join(REPO, "fine_tuning")):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for name in files:
            if not name.endswith(".py"):
                continue
            path = os.path.join(root, name)
            for number, line in enumerate(open(path, encoding="utf-8"), 1):
                for module in TARGET.findall(line):
                    base = os.path.join(REPO, *module.split("."))
                    if not (os.path.isfile(base + ".py") or os.path.isfile(os.path.join(base, "__init__.py"))):
                        missing.append(f"{os.path.relpath(path, REPO)}:{number} {module}")
    assert not missing, missing

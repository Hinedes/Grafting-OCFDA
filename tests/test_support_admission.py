"""R4a: support coordinates are admitted fail-closed by OCFDA construction and by the Graft artifact record/compare.

These two duties share coordinate admission only.  Set validity (bounds, duplicates, k) stays with construction, and
G-SELECT's canonical_support keeps its own stricter JSON-int format; neither is tested or changed here.
"""

import json
import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from fine_tuning.graft.graft_artifact import GRAFT_MANIFEST_NAME, load_graft, save_graft
from fine_tuning.graft.ocfda import OCFDALinear, get_ocfda_model, support_coordinate


class _Mlp(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gate_proj = torch.nn.Linear(4, 8, bias=False)
        self.up_proj = torch.nn.Linear(4, 8, bias=False)
        self.down_proj = torch.nn.Linear(8, 4, bias=False)


class _Host(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList([torch.nn.Module()])
        self.model.layers[0].mlp = _Mlp()
        self.config = SimpleNamespace(intermediate_size=8, hidden_size=4)


def _wrap(gate, seed=3):
    torch.manual_seed(seed)
    return get_ocfda_model(_Host(), geometry="independent", support_seed=None, k=2,
                           supports={"0": {"gate_proj": gate, "up_proj": [1, 3], "down_proj": [4, 5]}},
                           verify_supports_against_seed=False)


REFUSED = {
    "nonintegral_float": [2.5, 6.5],
    "integral_float": [2.0, 6.0],
    "bool": [False, True],
    "numpy_bool": [np.False_, np.True_],
    "numpy_float": [np.float64(2.0), np.float64(6.0)],
    "string": ["2", "6"],
    "float_tensor": torch.tensor([2.0, 6.0]),
    "bool_tensor": torch.tensor([False, True]),
}
ADMITTED = {
    "int": [6, 2],
    "numpy_int": [np.int64(6), np.int32(2)],
    "long_tensor": torch.tensor([6, 2]),
    "int32_tensor": torch.tensor([6, 2], dtype=torch.int32),
}


@pytest.mark.parametrize("gate", REFUSED.values(), ids=REFUSED.keys())
def test_construction_refuses_non_integer_coordinates(gate):
    with pytest.raises(ValueError, match="integer"):
        _wrap(gate)


@pytest.mark.parametrize("support", REFUSED.values(), ids=REFUSED.keys())
def test_wrapper_refuses_non_integer_coordinates(support):
    with pytest.raises(ValueError, match="integer"):
        OCFDALinear(torch.nn.Linear(4, 8, bias=False), "gate_proj", support)


@pytest.mark.parametrize("gate", ADMITTED.values(), ids=ADMITTED.keys())
def test_construction_admits_integer_coordinates_as_ints(gate):
    model = _wrap(gate)
    recorded = model.ocfda_supports["0"]["gate_proj"]
    assert recorded == [2, 6] and all(type(value) is int for value in recorded)
    assert model.model.layers[0].mlp.gate_proj.graft_support.tolist() == [2, 6]


@pytest.mark.parametrize("value", [2.5, 2.0, True, np.True_, "2", None, torch.tensor(2.0), torch.tensor([2])])
def test_support_coordinate_refuses(value):
    with pytest.raises(ValueError):
        support_coordinate(value)


def test_artifact_refuses_non_integer_manifest_coordinates(tmp_path):
    """A manifest coordinate stored as x + 0.5 used to be truncated back to x and accepted on load."""
    model = _wrap([2, 6])
    path = str(tmp_path / "graft")
    save_graft(model, path, extra_metadata={"base_model": "test/tiny", "model_revision": "r", "training_seed": 1})
    manifest_path = os.path.join(path, GRAFT_MANIFEST_NAME)
    with open(manifest_path, encoding="utf-8") as fh:
        manifest = json.load(fh)
    manifest["supports"]["0"]["gate_proj"] = [value + 0.5 for value in manifest["supports"]["0"]["gate_proj"]]
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh)
    with pytest.raises(ValueError, match="integer"):
        load_graft(_wrap([2, 6]), path)

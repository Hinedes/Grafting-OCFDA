"""save_graft refuses an artifact whose recorded supports and graft_support buffers describe different Grafts.

Covers a buffer reordered in place at the serialization boundary, and a recorded k that disagrees with the buffers.
In-memory detection of an altered buffer before saving is out of scope.
"""

import copy
import os
from types import SimpleNamespace

import pytest
import torch

from fine_tuning.graft.graft_artifact import load_graft, save_graft
from fine_tuning.graft.ocfda import get_ocfda_model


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
        self.model.layers = torch.nn.ModuleList([torch.nn.Module() for _ in range(2)])
        for layer in self.model.layers:
            layer.mlp = _Mlp()
        self.config = SimpleNamespace(intermediate_size=8, hidden_size=4)

    def save_pretrained(self, path: str) -> None:
        from safetensors.torch import save_file

        os.makedirs(path, exist_ok=True)
        save_file({n: t.detach().cpu().contiguous() for n, t in self.state_dict().items()},
                  os.path.join(path, "model.safetensors"))


def _trained():
    torch.manual_seed(3)
    model = get_ocfda_model(_Host(), geometry="aligned", support_seed=7, k=2)
    torch.manual_seed(11)
    with torch.no_grad():
        for wrapper in model.ocfda_wrappers:
            wrapper.graft_delta.copy_(torch.randn_like(wrapper.graft_delta))
    return model


def _meta():
    return {"base_model": "test/tiny", "model_revision": "r", "training_seed": 1}


def _reorder_buffer(model):
    support = model.model.layers[1].mlp.down_proj.graft_support
    with torch.no_grad():
        support.copy_(support.flip(0))


def _alter_recorded_support(model):
    model.ocfda_supports = copy.deepcopy(model.ocfda_supports)
    model.ocfda_supports["0"]["up_proj"] = [value + 1 for value in model.ocfda_supports["0"]["up_proj"]]


def _alter_k(model):
    model.ocfda_k = 3


def _lengthen_recorded_support(model):
    model.ocfda_supports = copy.deepcopy(model.ocfda_supports)
    model.ocfda_supports["0"]["gate_proj"] = model.ocfda_supports["0"]["gate_proj"] + [7]


ALTERATIONS = {
    "buffer_reordered": _reorder_buffer,
    "recorded_support_altered": _alter_recorded_support,
    "k_altered": _alter_k,
    "recorded_support_lengthened": _lengthen_recorded_support,
}


@pytest.mark.parametrize("legacy", [False, True], ids=["v2", "legacy"])
@pytest.mark.parametrize("alter", ALTERATIONS.values(), ids=ALTERATIONS.keys())
def test_save_refuses_inconsistent_artifact_and_writes_nothing(tmp_path, alter, legacy):
    model = _trained()
    alter(model)
    path = tmp_path / "graft"
    with pytest.raises(RuntimeError, match="save_graft"):
        save_graft(model, str(path), extra_metadata=_meta(), legacy_checkpoint=legacy)
    assert not path.exists()


def test_consistent_artifact_still_saves_and_loads(tmp_path):
    model = _trained()
    path = str(tmp_path / "graft")
    save_graft(model, path, extra_metadata=_meta())
    torch.manual_seed(3)
    fresh = get_ocfda_model(_Host(), geometry="aligned", support_seed=7, k=2)
    load_graft(fresh, path)
    for got, want in zip(fresh.ocfda_wrappers, model.ocfda_wrappers):
        assert torch.equal(got.graft_delta, want.graft_delta)
        assert torch.equal(got.graft_support, want.graft_support)

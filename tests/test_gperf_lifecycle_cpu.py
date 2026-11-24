"""CPU tests for fine_tuning.gperf.lifecycle (evaluation_view) and decoder_for's recapture rule."""

from types import MethodType
from unittest.mock import patch

import pytest
import torch
from torch import nn

from fine_tuning.gperf import lifecycle as LC


class Tiny(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(4, 4)
        self.b = nn.Linear(4, 2)
        self.register_buffer("scale", torch.ones(2))

    def forward(self, x):
        return self.b(self.a(x)) * self.scale


def wrapped(model, log):
    """Mimic Accelerate's prepare(): keep the original, install an instance-level wrapper."""
    model._original_forward = model.forward
    orig = model.forward.__func__

    def fwd(self, *a, **k):
        log.append("wrapper")
        return orig(self, *a, **k)
    model.forward = MethodType(fwd, model)
    return model.__dict__["forward"]


def test_view_exposes_original_and_restores_the_same_wrapper_object():
    log = []
    m = Tiny()
    w = wrapped(m, log)
    m.train()
    m.b.eval()  # mixed modes must survive
    with LC.evaluation_view(m) as mv:
        assert mv.__dict__["forward"] == m._original_forward and not torch.is_grad_enabled()
        mv(torch.ones(1, 4))
        assert log == [] and not m.training and not m.a.training
    assert m.__dict__["forward"] is w and torch.is_grad_enabled()
    assert m.training and m.a.training and not m.b.training
    m(torch.ones(1, 4))
    assert log == ["wrapper"]


def test_view_restores_after_exception_and_is_not_reentrant():
    m = Tiny()
    w = wrapped(m, [])
    m.train()
    with pytest.raises(ValueError):
        with LC.evaluation_view(m):
            with pytest.raises(RuntimeError):
                with LC.evaluation_view(m):
                    pass
            raise ValueError("boom")
    assert m.__dict__["forward"] is w and m.training and torch.is_grad_enabled()
    with LC.evaluation_view(m):  # usable again after the failure
        pass
    assert m.__dict__["forward"] is w


def test_unwrapped_model_gets_no_instance_attribute():
    m = Tiny()
    with LC.evaluation_view(m):
        pass
    assert "forward" not in m.__dict__


def test_unknown_wrapper_is_refused_untouched():
    m = Tiny()
    f = MethodType(lambda self, x: x, m)
    m.forward = f
    with pytest.raises(RuntimeError):
        with LC.evaluation_view(m):
            pass
    assert m.__dict__["forward"] is f


def test_real_accelerate_wrapper():
    accelerate = pytest.importorskip("accelerate")
    m = Tiny()
    acc = accelerate.Accelerator(cpu=True, mixed_precision="bf16")
    m = acc.prepare(m)
    w = m.__dict__.get("forward")
    assert w is not None and hasattr(m, "_original_forward")
    seen = []
    h = m.a.register_forward_pre_hook(lambda mod, args: seen.append(torch.is_autocast_enabled("cpu")))
    m(torch.ones(1, 4))
    with LC.evaluation_view(m):
        m(torch.ones(1, 4))
    m(torch.ones(1, 4))
    h.remove()
    assert seen == [True, False, True]
    assert m.__dict__["forward"] is w


def test_decoder_for_reuses_on_inplace_and_recaptures_on_storage_replacement():
    from fine_tuning.gperf.backend import decoder_for

    m = Tiny()
    d0 = decoder_for(m, prep=False)
    with torch.no_grad():
        m.a.weight.add_(1.0)  # in place: same storage, graphs stay valid
        m.scale.mul_(2.0)
    assert decoder_for(m) is d0
    d0.stats["gperf"] += 3
    m.a.weight.data = m.a.weight.data.clone()  # storage replaced
    d1 = decoder_for(m)
    assert d1 is not d0 and d1.options == {"prep": False} and d1.prep is False
    assert d1.stats["recaptures"] == 1 and d1.stats["gperf"] == 3
    m.scale = m.scale.clone()  # buffer replaced
    d2 = decoder_for(m)
    assert d2 is not d1 and d2.stats["recaptures"] == 2
    assert decoder_for(m) is d2


def test_generate_batch_evaluates_a_wrapped_model_through_its_own_forward():
    from fine_tuning.evaluate import _generate_batch

    log, seen = [], []
    m = Tiny()
    w = wrapped(m, log)
    m.train()

    def run(model, inputs, tok, beams, new):
        seen.append((model.__dict__["forward"] == model._original_forward, model.training, torch.is_grad_enabled()))
        model(torch.ones(1, 4))
        return "out"

    with patch("fine_tuning.evaluate._run_generation", run):
        assert _generate_batch(m, {"input_ids": torch.zeros(1, 2, dtype=torch.long)}, None, 4, 8, "auto") == "out"
        with pytest.raises(RuntimeError):
            with patch("fine_tuning.gperf.backend.GPerfDecoder.generate", side_effect=RuntimeError("boom")):
                _generate_batch(m, {"input_ids": torch.zeros(1, 2, dtype=torch.long)}, None, 4, 8, "gperf")
    assert seen == [(True, False, False)] and log == []
    assert m.__dict__["forward"] is w and m.training and torch.is_grad_enabled()

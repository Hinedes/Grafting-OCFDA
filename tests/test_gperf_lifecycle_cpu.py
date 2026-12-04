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


def wrapped(model, log=None):
    """Accelerate's prepare() (native AMP), line for line with accelerate's own functions: keep the original, install
    the instance-level autocast + FP32-output wrapper. log records each call that ran under it."""
    from accelerate.utils.operations import convert_outputs_to_fp32

    model._original_forward = model.forward
    model.forward = MethodType(torch.autocast("cpu", dtype=torch.bfloat16)(model.forward.__func__), model)
    model.forward = MethodType(convert_outputs_to_fp32(model.forward.__func__), model)
    if log is not None:  # on a child: the model's own pre-hooks run before the wrapper enters autocast
        next(model.children()).register_forward_pre_hook(
            lambda m, a: log.append("wrapper") if torch.is_autocast_enabled("cpu") else None)
    return model.__dict__["forward"]


def unsupported(kind, model):
    """Instance forwards the optimized paths must not stand in for; returns the installed forward."""
    if kind == "custom":  # a custom wrapper, no Accelerate
        model.forward = MethodType(lambda self, *a, **k: type(self).forward(self, *a, **k) * 2, model)
    elif kind == "over_accelerate":  # a custom wrapper stacked on Accelerate's: _original_forward is still there
        wrapped(model)
        inner = model.forward
        model.forward = MethodType(lambda self, *a, **k: inner(*a, **k) * 2, model)
    elif kind == "accelerate_over_custom":  # prepare() of a model that already had a custom forward
        unsupported("custom", model)
        wrapped(model)
    elif kind == "double_prepare":
        wrapped(model)
        wrapped(model)
    return model.__dict__["forward"]


KINDS = ("custom", "over_accelerate", "accelerate_over_custom", "double_prepare")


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
    w = wrapped(m)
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


@pytest.mark.parametrize("kind", KINDS)
def test_unsupported_wrapper_stays_in_place_without_an_exception(kind):
    """main 158bc43 review: the view raised for a custom forward under Accelerate's wrapper or a double prepare (an
    exception in auto mode instead of the reference path), and exposed _original_forward under a custom wrapper
    stacked on Accelerate's (bypassing it). Only Accelerate's own wrapper chain is replaced now."""
    m = Tiny()
    f = unsupported(kind, m)
    assert not LC.accelerate_wrapper(m)
    m.train()
    with LC.evaluation_view(m):
        assert m.__dict__["forward"] is f and not m.training and not torch.is_grad_enabled()
    assert m.__dict__["forward"] is f and m.training and LC._ACTIVE == {}


def test_accelerate_wrapper_recognizes_only_accelerates_own_chain(monkeypatch):
    m = Tiny()
    assert not LC.accelerate_wrapper(m)  # no instance forward
    wrapped(m)
    assert LC.accelerate_wrapper(m)
    monkeypatch.setattr(Tiny, "forward", lambda self, x: x)  # the class forward changed after prepare()
    assert not LC.accelerate_wrapper(m)
    monkeypatch.undo()
    assert LC.accelerate_wrapper(m)
    from accelerate.utils.operations import convert_outputs_to_fp32

    w = m.__dict__["forward"]
    m.forward = MethodType(convert_outputs_to_fp32(torch.autocast("cpu")(lambda self, x: x)), m)
    assert not LC.accelerate_wrapper(m)  # Accelerate's layers around another function
    m.forward = w
    assert LC.accelerate_wrapper(m)
    m.__dict__["_original_forward"] = MethodType(Tiny.forward, Tiny())  # another model's forward
    assert not LC.accelerate_wrapper(m)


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
    assert m.__dict__["forward"] is w and LC.accelerate_wrapper(m)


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


def test_generate_batch_rejected_request_runs_like_explicit_reference_accepted_one_through_the_view():
    """A request G-PERF rejects runs the model as an explicit reference request does (Accelerate's prepared forward,
    the caller's modes and grad mode); an accepted one runs through evaluation_view (own forward, eval, no grad).
    Both restore the same wrapper object, modes and grad mode, also after an exception."""
    from fine_tuning.evaluation.evaluate import _generate_batch
    from fine_tuning.gperf.backend import GPerfDecoder

    log, seen = [], []
    m = Tiny()
    w = wrapped(m, log)
    m.train()
    ids = {"input_ids": torch.zeros(1, 2, dtype=torch.long)}

    def run(model, inputs, tok, beams, new):
        seen.append((model.__dict__["forward"] is w, model.training, torch.is_grad_enabled()))
        model(torch.ones(1, 4))
        return "out"

    def accepted(self, inputs, tok, beams, new, run_generation, scorer_hook):
        return run_generation(self.model, inputs, tok, beams, new)

    with patch("fine_tuning.evaluation.evaluate._run_generation", run):
        assert _generate_batch(m, ids, None, 4, 8, "reference") == "out"
        assert _generate_batch(m, ids, None, 4, 8, "auto") == "out"  # rejected on CPU: no_cuda
        assert m._gperf_decoder.last_run["path"] == "reference"
        with patch.object(GPerfDecoder, "unsupported_reason", return_value=None), \
                patch.object(GPerfDecoder, "_generate", accepted):
            assert _generate_batch(m, ids, None, 4, 8, "gperf") == "out"
        assert seen == [(True, True, True), (True, True, True), (False, False, False)]
        assert log == ["wrapper", "wrapper"]
        for exc_patch in (patch("fine_tuning.evaluation.evaluate._run_generation", side_effect=RuntimeError("boom")),
                          patch.object(GPerfDecoder, "generate", side_effect=RuntimeError("boom"))):
            with pytest.raises(RuntimeError), exc_patch:
                _generate_batch(m, ids, None, 4, 8, "auto")
            assert m.__dict__["forward"] is w and m.training and torch.is_grad_enabled() and LC._ACTIVE == {}
    assert m.__dict__["forward"] is w and m.training and torch.is_grad_enabled()


@pytest.mark.parametrize("kind", KINDS)
def test_generate_batch_runs_unsupported_wrappers_on_the_reference_path(kind):
    """auto / gperf requests on a model with an unsupported forward chain: no exception, the reference path, through
    that forward."""
    from fine_tuning.evaluation.evaluate import _generate_batch

    m = Tiny()
    f = unsupported(kind, m)
    seen = []

    def run(model, inputs, tok, beams, new):
        seen.append(model.__dict__["forward"] is f)
        return "out"

    ids = {"input_ids": torch.zeros(1, 2, dtype=torch.long)}
    with patch("fine_tuning.evaluation.evaluate._run_generation", run):
        for backend in ("auto", "gperf"):
            assert _generate_batch(m, ids, None, 4, 8, backend) == "out"
            assert m._gperf_decoder.last_run["path"] == "reference"
    assert seen == [True, True] and m.__dict__["forward"] is f


@pytest.mark.parametrize("kind", (None,) + KINDS)
def test_request_check_rejects_every_forward_chain_but_accelerates_own(kind, monkeypatch):
    from transformers import LlamaConfig, LlamaForCausalLM

    from fine_tuning.gperf import compat, process

    cfg = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=1, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=64)
    m = LlamaForCausalLM(cfg)
    if kind is None:
        wrapped(m)  # Accelerate's own chain: the view exposes the class forward
    else:
        unsupported(kind, m)
    monkeypatch.setattr(process, "active", lambda: True)
    monkeypatch.setattr(torch.utils.deterministic, "fill_uninitialized_memory", False)
    prev = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        assert compat.request_reason(m, {}, 4, 8) == "model"  # training mode
        with LC.evaluation_view(m):
            reason = compat.request_reason(m, {}, 4, 8)
    finally:
        torch.use_deterministic_algorithms(prev)
    assert reason == ("model_config" if kind is None else "model_forward")  # model_config: the tiny shape


def test_outside_view_restores_the_view_after_normal_and_exceptional_exit():
    log = []
    m = Tiny()
    w = wrapped(m, log)
    m.train()
    m.b.eval()  # mixed modes survive
    with LC.evaluation_view(m):
        for fail in (False, True):
            try:
                with LC.outside_view(m):
                    assert m.__dict__["forward"] is w and m.training and not m.b.training and torch.is_grad_enabled()
                    if fail:
                        raise KeyError("x")
            except KeyError:
                pass
            assert m.__dict__["forward"] == m._original_forward and not m.training and not torch.is_grad_enabled()
    assert m.__dict__["forward"] is w and m.training and not m.b.training and LC._ACTIVE == {}
    with LC.outside_view(m):  # no view: no-op
        assert m.__dict__["forward"] is w


def test_auto_fallback_is_bitwise_explicit_reference_under_accelerate_bf16_autocast():
    """Regression (PR #2 review): FP32 parameters + Accelerate BF16 autocast (the SIFT training configuration). The
    rejected auto request used to run inside evaluation_view, i.e. without autocast, and diverged from reference."""
    accelerate = pytest.importorskip("accelerate")
    from types import SimpleNamespace

    from transformers import LlamaConfig, LlamaForCausalLM

    from fine_tuning.evaluation.evaluate import _generate_batch

    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=64)
    m = accelerate.Accelerator(cpu=True, mixed_precision="bf16").prepare(LlamaForCausalLM(cfg))
    assert m.dtype == torch.float32 and "_original_forward" in vars(m)
    m.train()
    from transformers.generation import utils as gu
    from transformers.generation.beam_search import BeamSearchScorer

    from fine_tuning.gperf.validate_cohort import journal_hook

    tok = SimpleNamespace(pad_token_id=0, eos_token_id=1)
    inputs = {"input_ids": torch.randint(2, 64, (2, 5)), "attention_mask": torch.ones(2, 5, dtype=torch.long)}
    jr, jg = [], []  # raw bits of every beam step's scores, tokens and indices
    with patch.object(gu, "BeamSearchScorer", journal_hook(jr)(BeamSearchScorer)):
        ref = _generate_batch(m, inputs, tok, 4, 6, "reference")
    with patch.object(gu, "BeamSearchScorer", journal_hook(jg)(BeamSearchScorer)):
        got = _generate_batch(m, inputs, tok, 4, 6, "auto")
    assert m._gperf_decoder.last_run["path"] == "reference"
    assert jr and jg == jr
    assert torch.equal(got.sequences, ref.sequences)
    assert m.training

"""CPU tests for the training loss-head selection (fine_tuning.liger_exact routing, finetune, train_arm) and the
evaluator's decode-backend resolution. The bitwise gates run on the GPU (LIGER_PROMOTION.md)."""

import sys
from collections import Counter
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import transformers
from transformers.loss.loss_utils import ForCausalLMLoss

from fine_tuning.gperf import liger_exact as LE

KEY = next(iter(LE.VALIDATED))  # (device, torch, transformers, hidden, vocab, weight dtype, chunk_mem_const)


@pytest.fixture
def platform(monkeypatch):
    monkeypatch.setattr(LE.torch.cuda, "get_device_name", lambda device=None: KEY[0])
    monkeypatch.setattr(torch, "__version__", KEY[1])
    monkeypatch.setattr(transformers, "__version__", KEY[2])
    return torch.empty(KEY[4], KEY[3], device="meta", dtype=torch.bfloat16)


@pytest.mark.parametrize("shape,reason", [
    ((16, 256), None), ((16, 248), None), ((1, 8), None), ((4, 64), None), ((8, 136), None),
    ((17, 256), "unvalidated_shape"), ((16, 264), "unvalidated_shape"), ((16, 250), "unvalidated_shape"),
    ((16, 4), "unvalidated_shape"),
])
def test_envelope_shapes(platform, shape, reason):
    assert LE.envelope_reason(platform, torch.zeros(shape, dtype=torch.long), KEY[6]) == reason


def test_envelope_platform(platform, monkeypatch):
    labels = torch.zeros(16, 256, dtype=torch.long)
    assert LE.envelope_reason(platform, labels, KEY[6] + 1) == "unvalidated_platform"
    wide = torch.empty(KEY[4], 4096, device="meta", dtype=torch.bfloat16)
    assert LE.envelope_reason(wide, labels, KEY[6]) == "unvalidated_platform"
    fp16 = torch.empty(KEY[4], KEY[3], device="meta", dtype=torch.float16)  # dtype is part of the platform
    assert LE.envelope_reason(fp16, labels, KEY[6]) == "unvalidated_platform"
    monkeypatch.setattr(LE.torch.cuda, "get_device_name", lambda device=None: "Other GPU")
    assert LE.envelope_reason(platform, labels, KEY[6]) == "unvalidated_platform"


def _trainer(require_validated=True):
    t = object.__new__(LE.ExactChunkedLossTrainer)
    t.accelerator = SimpleNamespace(unwrap_model=lambda m: m)
    t.label_smoother = t.compute_loss_func = None
    t.chunk_mem_const, t.require_validated = 8, require_validated
    t.args = SimpleNamespace(torch_compile=False, n_gpu=1)
    t.model_accepts_loss_kwargs = True
    return t


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.lm_head = torch.nn.Linear(4, 6, bias=False)
        self.lm_head.weight.requires_grad_(False)
        self.config = SimpleNamespace(vocab_size=6)


class LlamaForCausalLM(_Model):  # stands in for HF's: its forward and loss function are the stock ones
    forward = transformers.LlamaForCausalLM.forward
    loss_function = staticmethod(ForCausalLMLoss)


def _bias(m):
    m.lm_head.bias = torch.nn.Parameter(torch.zeros(6))


def _trainable(m):
    m.lm_head.weight.requires_grad_(True)


def _head_hook(m):
    m.lm_head.register_forward_hook(lambda *a: None)


def _model_hook(m):
    m.register_forward_pre_hook(lambda *a: None)


def _override(m):
    m.forward = lambda *a, **k: None


class _ScaledHead(torch.nn.Linear):  # a custom head: the exact path would use .weight and skip this forward
    def forward(self, x):
        return super().forward(x) * 0.5


def _head_subclass(m):
    head = _ScaledHead(4, 6, bias=False)
    head.weight = m.lm_head.weight
    m.lm_head = head


def _head_forward_override(m):
    m.lm_head.forward = lambda x: torch.nn.functional.linear(x, m.lm_head.weight) * 0.5


def _model_backward_hook(m):
    m.register_backward_hook(lambda *a: None)


def _model_full_backward_hook(m):
    m.register_full_backward_hook(lambda *a: None)


def _model_backward_pre_hook(m):
    m.register_full_backward_pre_hook(lambda *a: None)


def _loss_override(m):
    m.loss_function = lambda *a, **k: torch.zeros(())


def _vocab(m):
    m.config.vocab_size = 7


@pytest.mark.parametrize("training,grad,cls,inputs,reason,mutate", [
    (False, True, LlamaForCausalLM, {}, "not_training", None),
    (True, False, LlamaForCausalLM, {}, "not_training", None),
    (True, True, _Model, {}, "model_type", None),
    (True, True, LlamaForCausalLM, {}, "lm_head_bias", _bias),
    (True, True, LlamaForCausalLM, {}, "lm_head_trainable", _trainable),
    (True, True, LlamaForCausalLM, {}, "lm_head_hooks", _head_hook),
    (True, True, LlamaForCausalLM, {}, "loss_function", _loss_override),
    (True, True, LlamaForCausalLM, {}, "vocab_size", _vocab),
    (True, True, LlamaForCausalLM, {}, "lm_head_type", _head_subclass),
    (True, True, LlamaForCausalLM, {}, "lm_head_forward_override", _head_forward_override),
    (True, True, LlamaForCausalLM, {}, "model_hooks", _model_hook),
    (True, True, LlamaForCausalLM, {}, "model_hooks", _model_backward_hook),
    (True, True, LlamaForCausalLM, {}, "model_hooks", _model_full_backward_hook),
    (True, True, LlamaForCausalLM, {}, "model_hooks", _model_backward_pre_hook),
    (True, True, LlamaForCausalLM, {}, "forward_override", _override),
    (True, True, LlamaForCausalLM, {}, "not_cuda", None),
])
def test_compute_loss_routes_to_eager_with_reason(training, grad, cls, inputs, reason, mutate):
    m = cls().train(training)
    if mutate is not None:
        mutate(m)
    batch = {"input_ids": torch.zeros(2, 8, dtype=torch.long), "labels": torch.zeros(2, 8, dtype=torch.long), **inputs}
    LE.STATS.clear()
    with patch.object(transformers.Trainer, "compute_loss", return_value="eager") as sup, \
            torch.set_grad_enabled(grad):
        assert _trainer().compute_loss(m, batch, num_items_in_batch=7) == "eager"
    assert sup.call_args.kwargs["num_items_in_batch"] == 7
    assert LE.STATS == Counter({"fallback:" + reason: 1})


@pytest.mark.parametrize("setup,reason", [
    (lambda t: setattr(t.accelerator, "distributed_type", "MULTI_GPU"), "distributed"),
    (lambda t: setattr(t.args, "n_gpu", 2), "distributed"),
    (lambda t: setattr(t, "model_accepts_loss_kwargs", False), "loss_kwargs"),
    (lambda t: setattr(t.args, "past_index", 0), "past_index"),
])
def test_trainer_level_fallbacks(setup, reason):
    t = _trainer()
    setup(t)
    LE.STATS.clear()
    with patch.object(transformers.Trainer, "compute_loss", return_value="eager"):
        t.compute_loss(LlamaForCausalLM().train(), {"labels": torch.zeros(1, 8, dtype=torch.long)})
    assert LE.STATS == Counter({"fallback:" + reason: 1})


def test_eval_calls_are_counted_as_not_training_first():
    t = _trainer()
    t.label_smoother = object()  # would be custom_loss in training
    LE.STATS.clear()
    with patch.object(transformers.Trainer, "compute_loss", return_value="eager"):
        t.compute_loss(LlamaForCausalLM().eval(), {"labels": torch.zeros(1, 8, dtype=torch.long)})
    assert LE.STATS == Counter({"fallback:not_training": 1})


def test_label_smoothing_routes_to_eager():
    t = _trainer()
    t.label_smoother = object()
    LE.STATS.clear()
    with patch.object(transformers.Trainer, "compute_loss", return_value="eager"):
        t.compute_loss(LlamaForCausalLM().train(), {"labels": torch.zeros(1, 8, dtype=torch.long)})
    assert LE.STATS == Counter({"fallback:custom_loss": 1})


def test_torch_compile_routes_to_eager():
    t = _trainer()
    t.args.torch_compile = True
    LE.STATS.clear()
    with patch.object(transformers.Trainer, "compute_loss", return_value="eager"):
        t.compute_loss(LlamaForCausalLM().train(), {"labels": torch.zeros(1, 8, dtype=torch.long)})
    assert LE.STATS == Counter({"fallback:torch_compile": 1})


def test_loss_head_report():
    from fine_tuning.train.finetune import _loss_head_report

    r = _loss_head_report("auto", Counter({"exact_head": 5, "fallback:not_training": 2,
                                                  "backward_precomputed": 5}), 8)
    assert r["actual"] == "exact_chunked" and r["fallback_reasons"] == {} and r["eval_loss_calls_eager"] == 2
    assert r["training_calls"] == {"exact_chunked": 5, "eager": 0} and isinstance(r["envelope"], dict)
    assert "liger_exact_sha256" in r["source"]
    r = _loss_head_report("auto", Counter({"exact_head": 4, "fallback:unvalidated_shape": 1}), 8)
    assert r["actual"] == "mixed" and r["fallback_reasons"] == {"unvalidated_shape": 1}
    assert _loss_head_report("exact_chunked", Counter({"fallback:global_hooks": 3}), 8)["actual"] == "eager"
    r = _loss_head_report("auto", Counter({"fallback:torch_compile": 2}), 8)
    assert r["actual"] == "eager" and r["fallback_reasons"] == {"torch_compile": 2}
    liger = _loss_head_report("liger", Counter(), 8)
    assert liger["actual"] == "liger" and "non-exact" in liger["exactness"]


def test_loss_head_report_is_session_scoped():
    """A resumed run reports only its own session (the counters are not checkpointed), and says so."""
    from transformers.trainer_callback import ExportableState

    from fine_tuning.train.finetune import _loss_head_report, _SessionStart

    start = _SessionStart()
    start.on_train_begin(None, SimpleNamespace(global_step=2), None)  # HF calls it after loading resumed state
    session = {"resumed_from_checkpoint": "out/checkpoint-2", "start_global_step": start.global_step,
               "end_global_step": 5}
    for head, stats in (("auto", Counter({"exact_head": 3, "backward_precomputed": 3})), ("eager", Counter())):
        r = _loss_head_report(head, stats, 8, session)
        assert r["scope"] == "training_session" and r["session"] == session
    assert r["session"]["start_global_step"] == 2
    assert not isinstance(start, ExportableState)  # adds no checkpoint state


@pytest.mark.parametrize("kw", [dict(use_liger_loss=True, loss_head="auto"), dict(loss_head="fused")])
def test_train_rejects_conflicting_or_unknown_heads(kw):
    from fine_tuning.train.finetune import train

    with pytest.raises(ValueError, match="loss_head"):
        train(base_model="unused", adapter_name="lora", **kw)


@pytest.mark.parametrize("argv,expected", [
    ([], dict(loss_head="auto", use_liger_loss=False)),  # default after the promotion gates passed
    (["--loss-head", "eager"], dict(loss_head="eager", use_liger_loss=False)),
    (["--loss-head", "exact_chunked"], dict(loss_head="exact_chunked", use_liger_loss=False)),
    (["--use-liger-loss"], dict(loss_head="liger", use_liger_loss=True)),  # finetune warns about the legacy flag
    (["--use-liger-loss", "--loss-head", "liger"], dict(loss_head="liger", use_liger_loss=True)),
])
def test_gselect_cli_loss_head(argv, expected, monkeypatch):
    from fine_tuning.selection import train_arm

    seen = {}
    monkeypatch.setattr(train_arm, "train", lambda **kw: seen.update(kw))
    monkeypatch.setattr(train_arm, "load_support_with_provenance",
                        lambda arm, s, m, c, **kw: ({"supports": {}, "geometry": "aligned", "k": 57}, {"arm": arm}))
    base = ["train_arm", "--model", "m", "--train-data", "d", "--artifact-manifest", "a", "--support-json", "s",
            "--support-manifest", "sm", "--calibration-manifest", "cm", "--arm", "importance", "--output-dir", "o",
            "--seed", "1"]
    monkeypatch.setattr(sys, "argv", base + argv)
    train_arm.main()
    assert {k: seen[k] for k in expected} == expected


def test_gselect_cli_rejects_conflict(monkeypatch, capsys):
    from fine_tuning.selection import train_arm

    monkeypatch.setattr(sys, "argv", ["train_arm", "--model", "m", "--train-data", "d", "--artifact-manifest", "a",
                                      "--support-json", "s", "--support-manifest", "sm", "--arm", "importance",
                                      "--output-dir", "o", "--seed", "1", "--use-liger-loss", "--loss-head", "auto"])
    with pytest.raises(SystemExit):
        train_arm.main()
    assert "--use-liger-loss conflicts with --loss-head auto" in capsys.readouterr().err  # not a missing argument


def test_evaluator_default_is_auto(monkeypatch):
    from fine_tuning.evaluation.evaluate_checkpoint import parse_args

    monkeypatch.setattr(sys, "argv", ["evaluate_checkpoint", "--checkpoint", "c"])
    assert parse_args().decode_backend == "auto"


def test_resolve_decode_backend(monkeypatch):
    from fine_tuning.protocol.b1_constants import B1_PROTOCOL
    from fine_tuning.evaluation.evaluate_checkpoint import resolve_decode_backend
    from fine_tuning.gperf import compat

    assert resolve_decode_backend("reference", {}, 16) == ("reference", None)
    # owner-authorized acceptance amendment: unbatched generation never executes G-PERF, so an explicit gperf request
    # resolves to reference before any evaluator scope opens; batched explicit choices are still returned unchanged
    assert resolve_decode_backend("gperf", {"protocol": B1_PROTOCOL}, 1) == ("reference", "unbatched")
    assert resolve_decode_backend("gperf", {"protocol": B1_PROTOCOL}, 16) == ("gperf", None)
    assert resolve_decode_backend("auto", {"protocol": B1_PROTOCOL}, 16) == ("reference", "sealed_b1_protocol")
    assert resolve_decode_backend("auto", {}, 1) == ("reference", "unbatched")
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    assert resolve_decode_backend("auto", {}, 16) == ("reference", "cublas_workspace_config_unset")
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    monkeypatch.setattr(compat, "environment_reason", lambda: "no_cuda")
    assert resolve_decode_backend("auto", {}, 16) == ("reference", "no_cuda")
    monkeypatch.setattr(compat, "environment_reason", lambda: None)
    assert resolve_decode_backend("auto", {"protocol": "H01-GSELECT"}, 16) == ("gperf", None)


def test_b1_path_keeps_frozen_defaults():
    """B1 (run_b1 -> math_experiment_tables -> train / eval_model / parallel_eval) passes neither new option, so it
    trains with the stock eager Trainer and decodes with the reference path."""
    import inspect
    import pathlib
    import re

    from fine_tuning.evaluation import evaluate
    from fine_tuning.train import finetune

    assert inspect.signature(finetune.train).parameters["loss_head"].default == "eager"
    assert inspect.signature(evaluate.eval_model).parameters["decode_backend"].default == "reference"
    option = re.compile(r"""loss_head\s*=|["']loss_head["']|--loss-head|decode_backend|use_liger""")
    pkg = pathlib.Path(finetune.__file__).parent.parent
    for name in ("protocol/run_b1.py", "protocol/math_experiment_tables.py", "evaluation/parallel_eval.py"):
        assert not option.search((pkg / name).read_text()), name


def test_real_model_loss_overrides_are_rejected():
    """The loss-substitution contract on a real (tiny) HF LlamaForCausalLM: anything that changes what
    model(**inputs).loss computes routes to eager with a reason; the stock model reaches the device check."""
    from transformers import LlamaConfig

    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
                      num_key_value_heads=1, max_position_embeddings=16)
    labels = torch.zeros(1, 8, dtype=torch.long)

    def fresh():
        m = transformers.LlamaForCausalLM(cfg)
        m.lm_head.weight.requires_grad_(False)
        return m

    assert LE.ineligible(fresh(), labels) == "not_cuda"  # control: every contract check passes on CPU

    class LlamaForCausalLM(transformers.LlamaForCausalLM):  # same class name, custom forward / loss
        def forward(self, *a, **k):
            out = super().forward(*a, **k)
            out.loss = out.loss * 2
            return out

    sub = LlamaForCausalLM(cfg)
    sub.lm_head.weight.requires_grad_(False)
    assert LE.ineligible(sub, labels) == "model_forward"
    m = fresh()
    m.loss_function = lambda logits, labels, vocab_size, **k: logits.float().mean()  # the HF setter
    assert LE.ineligible(m, labels) == "loss_function"
    m = fresh()
    m.loss_type = "ForTokenClassification"  # a different mapped loss
    assert LE.ineligible(m, labels) == "loss_function"
    m = fresh()
    m.config.vocab_size = 33
    assert LE.ineligible(m, labels) == "vocab_size"


def test_post_import_class_level_forward_patches_are_rejected(monkeypatch):
    """PR #3 review (r4675237653): a class-level patch made after liger_exact's import rebinds the class attribute,
    so a guard comparing against the live class followed the patch. The snapshots must not; restoring re-qualifies."""
    from transformers import LlamaConfig
    from transformers.models.llama import modeling_llama

    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
                      num_key_value_heads=1, max_position_embeddings=16)
    m = transformers.LlamaForCausalLM(cfg)
    m.lm_head.weight.requires_grad_(False)
    labels = torch.zeros(1, 8, dtype=torch.long)
    assert LE.ineligible(m, labels) == "not_cuda"  # control: every contract check passes on CPU
    stock = modeling_llama.LlamaForCausalLM.forward

    def doubled(self, *a, **k):
        out = stock(self, *a, **k)
        out.loss = out.loss * 2
        return out

    monkeypatch.setattr(modeling_llama.LlamaForCausalLM, "forward", doubled)
    assert type(m).forward is doubled
    assert LE.ineligible(m, labels) == "model_forward"
    monkeypatch.undo()
    assert LE.ineligible(m, labels) == "not_cuda"
    linear = torch.nn.Linear.forward
    monkeypatch.setattr(torch.nn.Linear, "forward", lambda self, x: linear(self, x) * 0.5)
    assert LE.ineligible(m, labels) == "lm_head_forward_override"
    monkeypatch.undo()
    assert LE.ineligible(m, labels) == "not_cuda"


@pytest.mark.parametrize("kind", ("over_accelerate", "accelerate_over_custom", "double_prepare"))
def test_exact_head_stands_in_only_for_accelerates_own_wrapper(kind):
    """main 158bc43 review: any instance forward next to an _original_forward passed as Accelerate's wrapper, so the
    exact route (which calls model.model under accelerator.autocast()) bypassed a custom wrapper stacked on
    Accelerate's, Accelerate's wrapper around a custom forward, or a double prepare. Only the exact chain qualifies."""
    from types import MethodType

    from accelerate.utils.operations import convert_outputs_to_fp32
    from transformers import LlamaConfig

    def prepare(model):  # Accelerator.prepare_model's native-AMP lines (accelerate 1.3), with its own functions
        model._original_forward = model.forward
        model.forward = MethodType(torch.autocast("cpu", dtype=torch.bfloat16)(model.forward.__func__), model)
        model.forward = MethodType(convert_outputs_to_fp32(model.forward.__func__), model)

    def custom(model):
        inner = model.forward
        model.forward = MethodType(lambda self, *a, **k: inner(*a, **k), model)

    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
                      num_key_value_heads=1, max_position_embeddings=16)
    m = transformers.LlamaForCausalLM(cfg)
    m.lm_head.weight.requires_grad_(False)
    labels = torch.zeros(1, 8, dtype=torch.long)
    if kind == "accelerate_over_custom":
        custom(m)
    prepare(m)
    if kind == "accelerate_over_custom":
        assert LE.ineligible(m, labels) == "forward_override"
        return
    assert LE.ineligible(m, labels) == "not_cuda"  # control: Accelerate's own chain passes every contract check
    (custom if kind == "over_accelerate" else prepare)(m)
    assert "_original_forward" in vars(m) and LE.ineligible(m, labels) == "forward_override"

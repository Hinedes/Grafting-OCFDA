"""CPU contract tests for G-PERF's training capability (fine_tuning.gperf.training).

The exact chunked head itself never runs here (it requires CUDA, a frozen LM head and a validated envelope): these
tests cover head resolution, adoption state, device eligibility, the Trainer selection, the plain-loop routing's
fallback accounting, and the report built from it.
"""

from collections import Counter
from types import SimpleNamespace

import pytest
import torch
import transformers
from transformers import LlamaConfig
from transformers.models.llama.modeling_llama import LlamaForCausalLM

from fine_tuning.gperf import training


def _tiny():
    torch.manual_seed(0)
    cfg = LlamaConfig(hidden_size=16, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                      num_key_value_heads=2, vocab_size=64)
    model = LlamaForCausalLM(cfg)
    model.lm_head.weight.requires_grad_(False)  # the exact head's precondition (and what adapter training freezes)
    return model.train()


def _batch(rows=3, seq=6, vocab=64, seed=1):
    g = torch.Generator().manual_seed(seed)
    input_ids = torch.randint(0, vocab, (rows, seq), generator=g)
    attention_mask = torch.ones(rows, seq, dtype=torch.long)
    labels = torch.randint(0, vocab, (rows, seq), generator=g)
    labels[:, :2] = -100
    return input_ids, attention_mask, labels


def test_resolve_loss_head():
    assert training.resolve_loss_head() == "auto"
    assert training.resolve_loss_head(None) == "auto"
    for head in ("eager", "exact_chunked"):
        assert training.resolve_loss_head(head) == head
    with pytest.raises(ValueError, match="experimental"):
        training.resolve_loss_head("liger")
    assert training.resolve_loss_head("liger", allow_experimental=True) == "liger"
    with pytest.raises(ValueError, match="loss_head must be one of") as unknown:
        training.resolve_loss_head("fused")
    assert "exact_chunked" in str(unknown.value)


def test_causal_lm_loss_on_cpu_is_eager_and_counted():
    from fine_tuning.gperf import liger_exact as LE

    model = _tiny()
    input_ids, attention_mask, labels = _batch()
    torch.manual_seed(7)
    reference = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels).loss
    reference.backward()
    eager_grads = {name: (p.grad.clone() if p.grad is not None else None) for name, p in model.named_parameters()}

    model.zero_grad(set_to_none=True)
    LE.STATS.clear()
    torch.manual_seed(7)
    loss = training.causal_lm_loss(model, input_ids, attention_mask, labels, "auto")
    assert torch.equal(loss, reference)
    assert LE.STATS == Counter({"fallback:not_cuda": 1})
    loss.backward()
    for name, p in model.named_parameters():  # every parameter, bit for bit against the eager backward
        assert (p.grad is None) == (eager_grads[name] is None), name
        if eager_grads[name] is not None:
            assert torch.equal(p.grad, eager_grads[name]), name

    model.zero_grad(set_to_none=True)
    training.causal_lm_loss(model, input_ids, attention_mask, labels, "auto")
    assert LE.STATS["fallback:not_cuda"] == 2  # one recorded fallback per call

    before = Counter(LE.STATS)
    torch.manual_seed(7)
    eager = training.causal_lm_loss(model, input_ids, attention_mask, labels, "eager")
    assert torch.equal(eager, reference)
    assert LE.STATS == before  # the reference is not counted


def test_causal_lm_loss_liger_is_trainer_only():
    model = _tiny()
    input_ids, attention_mask, labels = _batch()
    with pytest.raises(ValueError, match="plain-loop"):
        training.causal_lm_loss(model, input_ids, attention_mask, labels, "liger")


def test_trainer_for_matches_finetune_selection():
    from fine_tuning.gperf import liger_exact

    cls, kwargs = training.trainer_for("eager")
    assert cls is transformers.Trainer and kwargs == {}
    cls, kwargs = training.trainer_for("auto")
    assert cls is liger_exact.ExactChunkedLossTrainer
    assert kwargs == {"chunk_mem_const": 8, "require_validated": True}
    cls, kwargs = training.trainer_for("exact_chunked", 4)
    assert cls is liger_exact.ExactChunkedLossTrainer
    assert kwargs == {"chunk_mem_const": 4, "require_validated": False}


def _without_git(report):
    return {**report, "source": {k: v for k, v in report["source"].items() if not k.startswith("git_")}}


def test_loss_head_report_reports_what_ran_and_matches_finetune():
    from fine_tuning.train import finetune

    stats = Counter({"fallback:not_cuda": 2})
    report = training.loss_head_report("auto", Counter(stats), 8)
    assert report["requested"] == "auto" and report["actual"] == "eager"
    assert report["fallback_reasons"] == {"not_cuda": 2}
    assert report["training_calls"] == {"exact_chunked": 0, "eager": 2}
    assert report["scope"] == "training_session" and report["session"] is None
    assert report["source"]["liger_exact_sha256"]
    assert _without_git(report) == _without_git(finetune._loss_head_report("auto", Counter(stats), 8))


def test_capabilities_on_cpu():
    caps = training.capabilities("cpu")
    assert set(caps) == set(training.LOSS_HEADS)
    for head in ("auto", "exact_chunked"):
        assert caps[head]["eligible_on_device"] is False and caps[head]["reason"] == "not_cuda"
        assert caps[head]["numerics"] == "exact"
        assert caps[head]["adoption"] == training.ADOPTION[head]
    assert caps["eager"]["eligible_on_device"] is True and caps["eager"]["reason"] is None
    assert caps["auto"]["adoption"] == "active" and caps["exact_chunked"]["adoption"] == "available"
    assert caps["liger"]["numerics"] == "approximate" and caps["liger"]["adoption"] == "experimental"
    assert caps["liger"]["eligible_on_device"] is False and caps["liger"]["reason"] == "not_cuda"


def test_liger_capability_follows_device_and_kernel(monkeypatch):
    exact = training.capabilities("cuda")
    for head in ("auto", "exact_chunked", "eager"):
        assert exact[head]["eligible_on_device"] is True and exact[head]["reason"] is None

    monkeypatch.setattr(training, "importlib", SimpleNamespace(util=SimpleNamespace(find_spec=lambda name: None)))
    liger = training.capabilities("cuda")["liger"]
    assert liger["eligible_on_device"] is False and liger["reason"] == "no_liger_kernel"

    monkeypatch.setattr(training, "importlib", SimpleNamespace(util=SimpleNamespace(find_spec=lambda name: object())))
    liger = training.capabilities("cuda")["liger"]
    assert liger["eligible_on_device"] is True and liger["reason"] is None

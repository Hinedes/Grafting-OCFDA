"""O4: the public request ``grafting train MODEL DATASET`` on CPU, end to end, on a tiny local Llama.

A real run: real optimizer steps through the ordinary path, a Graft parameter that actually changes, the GRAFT
ownership checks, a v2 artifact that reloads onto a fresh host and reproduces the trained logits. Hardware and
backends this machine does not have are not claimed: on CPU the requested G-PERF head falls back to the eager
reference and the record says so.
"""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from fine_tuning.foundation import devices
from fine_tuning.graft.graft_artifact import read_graft_manifest
from fine_tuning.graft.graft_cli import main
from fine_tuning.graft.graft_manage import attach_graft
from fine_tuning.train import request

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RECORDS = [{"instruction": f"what is {i} plus {i}", "input": "", "output": f"the answer is {2 * i}"}
           for i in range(8)]


def _tokenizer() -> PreTrainedTokenizerFast:
    words = sorted({w for r in RECORDS for text in r.values() for w in text.split()}
                   | {"###", "Instruction:", "Input:", "Response:"})
    vocab = {"[UNK]": 0, "[PAD]": 1, "</s>": 2}
    vocab.update({w: i + 3 for i, w in enumerate(words)})
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    return PreTrainedTokenizerFast(tokenizer_object=tok, unk_token="[UNK]", pad_token="[PAD]", eos_token="</s>")


@pytest.fixture
def host(tmp_path):
    tokenizer = _tokenizer()
    config = LlamaConfig(hidden_size=16, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2,
                         num_key_value_heads=2, vocab_size=len(tokenizer), max_position_embeddings=64,
                         pad_token_id=1, eos_token_id=2, bos_token_id=2)
    torch.manual_seed(5)
    model_dir = tmp_path / "tiny-llama"
    LlamaForCausalLM(config).save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)
    data = tmp_path / "records.json"
    data.write_text(json.dumps(RECORDS), encoding="utf-8")
    return str(model_dir), str(data)


def _cli(*args):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        rc = main(list(args))
    return rc, out.getvalue(), err.getvalue()


def _cpu_only():
    return mock.patch.object(torch.cuda, "is_available", return_value=False)


def test_model_and_dataset_alone_train_disclose_record_and_reload(host, tmp_path):
    model_dir, data = host
    out_dir = tmp_path / "graft"
    with _cpu_only():
        result = request.train(model_dir, data, output_dir=str(out_dir), steps=3, k=4, max_length=32,
                               learning_rate=1e-2)
    plan = result["plan"]
    settings = plan["settings"]
    # automatic resolution, each choice with its source
    assert settings["device"] == {"value": "cpu", "source": "fallback", "note": settings["device"]["note"]}
    assert "automatic CPU limit" in settings["device"]["note"]
    assert settings["support"]["value"]["mechanism"] == "ocfda-seeded" and settings["support"]["source"] == "default"
    assert settings["support_seed"] == {"value": 0, "source": "default"}
    assert settings["k"] == {"value": 4, "source": "explicit"}
    assert settings["optimizer"]["value"] == {"name": "adamw", "weight_decay": 0.0}
    assert settings["dtype"]["value"] == "fp32" and settings["loss_head"]["value"] == "auto"
    assert any("training on CPU" in w for w in plan["warnings"])
    assert any("eager reference" in w for w in plan["limitations"])
    assert "[fallback]" in result["disclosure"] and "[default]" in result["disclosure"]
    # a genuine optimizer update and the GRAFT ownership contract
    assert result["graft_parameters_changed"] > 0
    assert result["ocfda_ownership"]["host"]["match"] is True
    assert result["ocfda_ownership"]["detach"]["detached"] is True
    assert result["ocfda_ownership"]["optimizer"]["only_ocfda"] is True
    # requested is not executed: the G-PERF report says what ran
    head = result["loss_head"]
    assert head["requested"] == "auto" and head["actual"] == "eager"
    assert head["fallback_reasons"] == {"not_cuda": 3}
    # the artifact records the resolution and reloads onto a fresh host with identical outputs
    manifest = read_graft_manifest(str(out_dir))
    assert manifest["format_version"] == 2 and manifest["k"] == 4 and manifest["seed"] == 0
    recorded = manifest["extra_metadata"]
    assert recorded["request"]["settings"]["device"]["source"] == "fallback"
    assert recorded["training"]["loss_head"]["actual"] == "eager"
    assert recorded["training"]["graft_parameters_changed"] == result["graft_parameters_changed"]
    trained = result["model"].eval()
    probe = torch.tensor([[3, 4, 5, 6]])
    fresh = LlamaForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float32)
    with torch.no_grad():
        host_logits = fresh(probe).logits
        attached = attach_graft(fresh, str(out_dir)).eval()
        assert torch.equal(attached(probe).logits, trained(probe).logits)
        assert not torch.equal(attached(probe).logits, host_logits)


def test_cli_positional_request(host, tmp_path):
    model_dir, data = host
    out_dir = tmp_path / "cli-graft"
    with _cpu_only():
        rc, out, err = _cli("train", model_dir, data, "--steps", "2", "--k", "4", "--max-length", "32",
                            "--output-dir", str(out_dir))
    assert rc == 0, err
    assert "resolved request" in err and "device         cpu  [fallback]" in err
    summary = json.loads(out)
    assert summary["graft_parameters_changed"] > 0 and summary["steps"] == 2
    assert read_graft_manifest(str(out_dir))["extra_metadata"]["request"]["request"]["dataset"] == data


def test_dry_run_resolves_without_training(host, tmp_path):
    model_dir, data = host
    with _cpu_only():
        rc, out, err = _cli("train", model_dir, data, "--dry-run", "--output-dir", str(tmp_path / "none"))
    assert rc == 0, err
    plan = json.loads(out)
    assert plan["settings"]["k"] == {"value": 57, "source": "default"}
    assert "k=57 (default)" in plan["warnings"]
    assert not (tmp_path / "none").exists()


def test_contradictions_and_unsupported_requests_are_refused(host, tmp_path):
    model_dir, data = host
    supports = tmp_path / "s.json"
    supports.write_text("{}", encoding="utf-8")
    with _cpu_only():
        with pytest.raises(ValueError, match="not both"):
            request.resolve_request(model_dir, data, support_seed=1, supports_json=str(supports))
        with pytest.raises(ValueError, match="intermediate_size=64"):
            request.resolve_request(model_dir, data, k=65)
        (tmp_path / "busy").mkdir()
        (tmp_path / "busy" / "x").write_text("x")
        with pytest.raises(ValueError, match="not empty"):
            request.resolve_request(model_dir, data, output_dir=str(tmp_path / "busy"))
        with pytest.raises(ValueError, match="experimental"):
            request.resolve_request(model_dir, data, loss_head="liger")
        with pytest.raises(ValueError, match="unknown training settings"):
            request.resolve_request(model_dir, data, protocol="B1-OCFDA")
    with mock.patch.object(torch.cuda, "is_available", return_value=False), \
            pytest.raises(RuntimeError, match="no CUDA device"):
        request.resolve_request(model_dir, data, device="cuda")


def test_a_run_that_changes_no_graft_parameter_is_not_reported_as_training(host, tmp_path):
    model_dir, data = host
    with _cpu_only(), pytest.raises(RuntimeError, match="without changing any Graft parameter"):
        request.train(model_dir, data, output_dir=str(tmp_path / "g"), steps=1, k=4, max_length=32,
                      learning_rate=0.0)
    assert not (tmp_path / "g" / "graft_manifest.json").exists()


def test_a_host_tensor_changed_during_training_is_refused(host, tmp_path):
    from fine_tuning.train import graft_train

    real_loss = graft_train.causal_lm_loss

    def tampering_loss(model, *args, **kwargs):
        with torch.no_grad():
            model.get_input_embeddings().weight[0, 0] += 1.0
        return real_loss(model, *args, **kwargs)

    model_dir, data = host
    with _cpu_only(), mock.patch.object(graft_train, "causal_lm_loss", tampering_loss), \
            pytest.raises(RuntimeError, match="Pretrained host tensors changed"):
        request.train(model_dir, data, output_dir=str(tmp_path / "g"), steps=1, k=4, max_length=32)
    assert not (tmp_path / "g" / "graft_manifest.json").exists()


def test_graft_construction_refuses_a_graft_that_is_not_initially_zero(host, tmp_path):
    from fine_tuning.graft import ocfda

    real_attach = ocfda.get_ocfda_model

    def nonzero_attach(model, **kwargs):
        model = real_attach(model, **kwargs)
        with torch.no_grad():
            model.ocfda_wrappers[0].graft_delta.fill_(1.0)
        return model

    model_dir, data = host
    with _cpu_only(), mock.patch.object(ocfda, "get_ocfda_model", nonzero_attach), \
            pytest.raises(RuntimeError, match="Zero-delta check"):
        request.train(model_dir, data, output_dir=str(tmp_path / "g"), steps=1, k=4, max_length=32)


def test_cpu_policy_refuses_a_large_host_unless_cpu_is_explicit():
    with _cpu_only():
        with pytest.raises(RuntimeError, match="automatic CPU limit"):
            devices.resolve_device(None, devices.CPU_FALLBACK_MAX_HOST_PARAMETERS + 1)
        with pytest.raises(RuntimeError, match="host size is unknown"):
            devices.resolve_device(None, None)
        assert devices.resolve_device("cpu", 10 ** 12)["source"] == "explicit"
        assert devices.resolve_device(None, 1000)["source"] == "fallback"
    with mock.patch.object(torch.cuda, "is_available", return_value=True), \
            mock.patch.object(torch.cuda, "get_device_name", return_value="GPU-X"):
        assert devices.resolve_device(None, 10 ** 12) == {"device": "cuda", "source": "detected",
                                                          "reason": "local accelerator: GPU-X"}


def test_ordinary_path_does_not_load_gselect(host, tmp_path):
    model_dir, data = host
    code = ("import sys, torch; from unittest import mock\n"
            "from fine_tuning.graft.graft_cli import main\n"
            "with mock.patch.object(torch.cuda, 'is_available', return_value=False):\n"
            f"    rc = main(['train', {model_dir!r}, {data!r}, '--steps', '1', '--k', '4', '--max-length', '32',"
            f" '--output-dir', {str(tmp_path / 'g')!r}])\n"
            "loaded = sorted(m for m in sys.modules if m.startswith(('fine_tuning.selection', "
            "'fine_tuning.protocol.h01', 'fine_tuning.train.finetune')))\n"
            "print('RC', rc, 'LOADED', loaded)\n")
    run = subprocess.run([sys.executable, "-c", code], cwd=REPO, capture_output=True, text=True,
                         env=dict(os.environ, PYTHONPATH=REPO))
    assert "RC 0 LOADED []" in run.stdout, run.stdout + run.stderr

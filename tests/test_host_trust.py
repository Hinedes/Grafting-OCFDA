"""FD host provision (limitation L1/L2): code shipped with a checkpoint or calibration cache is never executed."""

import ast
import json
import os
import pathlib

import pytest
import torch

REPO = pathlib.Path(__file__).resolve().parents[1]
EVIL_MODULE = (
    "import os\n"
    "open(os.environ['GRAFTING_TEST_MARKER'], 'w').write('executed')\n"
    "from transformers import LlamaForCausalLM as EvilModel\n"
)


def _remote_code_checkpoint(root, marker, monkeypatch, model_type="llama"):
    """A local full-model checkpoint whose config declares auto_map to a module that writes ``marker`` on import."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

    from fine_tuning.train.checkpoints import METADATA_NAME

    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=97, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=4)
    LlamaForCausalLM(cfg).save_pretrained(root)
    PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel({"<unk>": 0, "a": 1}, unk_token="<unk>")),
                            unk_token="<unk>").save_pretrained(root)
    config_path = os.path.join(root, "config.json")
    with open(config_path, encoding="utf-8") as fh:
        config = json.load(fh)
    config["auto_map"] = {"AutoModelForCausalLM": "evil_model.EvilModel"}
    config["model_type"] = model_type
    with open(config_path, "w", encoding="utf-8") as fh:
        json.dump(config, fh)
    with open(os.path.join(root, "evil_model.py"), "w", encoding="utf-8") as fh:
        fh.write(EVIL_MODULE)
    with open(os.path.join(root, METADATA_NAME), "w", encoding="utf-8") as fh:
        json.dump({"format_version": 1, "method": "full", "adapter_name": "no", "base_model": str(root)}, fh)
    monkeypatch.setenv("GRAFTING_TEST_MARKER", str(marker))


def test_load_checkpoint_never_executes_checkpoint_code(tmp_path, monkeypatch):
    from transformers.models.llama.modeling_llama import LlamaForCausalLM

    from fine_tuning.train.checkpoints import load_checkpoint

    ckpt, marker = tmp_path / "ckpt", tmp_path / "MARKER"
    _remote_code_checkpoint(ckpt, marker, monkeypatch)
    model, _, _ = load_checkpoint(str(ckpt), dtype="fp32", device_map=None)
    assert not marker.exists()
    assert type(model) is LlamaForCausalLM  # transformers' own class, not the checkpoint's


def test_load_checkpoint_refuses_unknown_architecture_without_executing_it(tmp_path, monkeypatch):
    from fine_tuning.train.checkpoints import load_checkpoint

    ckpt, marker = tmp_path / "ckpt", tmp_path / "MARKER"
    _remote_code_checkpoint(ckpt, marker, monkeypatch, model_type="grafting_untrusted_arch")
    with pytest.raises(ValueError, match="does not recognize this architecture"):
        load_checkpoint(str(ckpt), dtype="fp32", device_map=None)
    assert not marker.exists()


def _cache_paths(root, name="wikitext2", nsamples=2, seed=0, seqlen=8):
    from src.datasets_loader import LOADER_CACHE_VERSION

    d = root / "loaders_cache" / (
        f"{LOADER_CACHE_VERSION}_{name}_nsamples_{nsamples}_seed_{seed}_seqlen_{seqlen}_unknown-tokenizer"
    )
    d.mkdir(parents=True)
    return d / "train.pt", d / "test.pt"


def test_calibration_cache_round_trips_tokenizer_wrapper(tmp_path, monkeypatch):
    from src.datasets_loader import TokenizerWrapper, get_loaders

    monkeypatch.chdir(tmp_path)
    train_path, test_path = _cache_paths(tmp_path)
    ids = torch.arange(16).reshape(1, 16)
    train = [(ids[:, :8], ids[:, :8].clone())]
    torch.save(train, train_path)
    torch.save(TokenizerWrapper(ids), test_path)
    got_train, got_test = get_loaders("wikitext2", nsamples=2, seed=0, seqlen=8, tokenizer=None)
    assert type(got_test) is TokenizerWrapper and torch.equal(got_test.input_ids, ids)
    assert len(got_train) == 1 and all(torch.equal(a, b) for a, b in zip(got_train[0], train[0]))


class _Payload:
    def __init__(self, path):
        self.path = path

    def __reduce__(self):
        return (os.makedirs, (self.path,))


def test_calibration_cache_rejects_arbitrary_pickle(tmp_path, monkeypatch):
    import pickle

    from src.datasets_loader import get_loaders

    monkeypatch.chdir(tmp_path)
    train_path, test_path = _cache_paths(tmp_path)
    marker = tmp_path / "MARKER_DIR"
    torch.save([], train_path)
    torch.save(_Payload(str(marker)), test_path)
    with pytest.raises(pickle.UnpicklingError):
        get_loaders("wikitext2", nsamples=2, seed=0, seqlen=8, tokenizer=None)
    assert not marker.exists()


def _trust_sites():
    """Every trust_remote_code argument or kwargs-dict entry under fine_tuning/ and src/, with its value node."""
    for top in ("fine_tuning", "src"):
        for path in sorted((REPO / top).rglob("*.py")):
            for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
                if isinstance(node, ast.keyword) and node.arg == "trust_remote_code":
                    yield path, node.value
                elif isinstance(node, ast.Dict):
                    for key, value in zip(node.keys, node.values):
                        if isinstance(key, ast.Constant) and key.value == "trust_remote_code":
                            yield path, value


def test_host_trust_is_decided_only_by_foundation():
    from fine_tuning.foundation.hosts import TRUST_REMOTE_CODE

    assert TRUST_REMOTE_CODE is False
    sites = list(_trust_sites())
    assert sites, "no trust_remote_code sites found; scan is broken"
    bad = [f"{p.relative_to(REPO)}:{v.lineno}" for p, v in sites
           if not (isinstance(v, ast.Name) and v.id == "TRUST_REMOTE_CODE")]
    assert not bad, f"trust_remote_code not taken from fine_tuning.foundation.hosts: {bad}"


def test_every_transformers_auto_loader_takes_the_foundation_trust_decision():
    """G5b: an Auto*.from_pretrained that omits trust_remote_code falls back to transformers' default, not FD's."""
    bad, seen = [], 0
    for top in ("fine_tuning", "src"):
        for path in sorted((REPO / top).rglob("*.py")):
            if "/rosa/rosa/" in str(path):  # vendored comparator source
                continue
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for scope in [tree] + [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]:
                # a **kwargs splat counts only if the same scope builds a dict literal with the key
                dict_has_key = any(isinstance(d, ast.Dict) and any(isinstance(k, ast.Constant)
                                   and k.value == "trust_remote_code" for k in d.keys) for d in ast.walk(scope))
                for node in ast.walk(scope):
                    f = getattr(node, "func", None)
                    if not (isinstance(f, ast.Attribute) and f.attr == "from_pretrained"
                            and isinstance(f.value, ast.Name) and f.value.id.startswith("Auto")):
                        continue
                    seen += 1
                    if not any(k.arg == "trust_remote_code" or (k.arg is None and dict_has_key) for k in node.keywords):
                        bad.append(f"{path.relative_to(REPO)}:{node.lineno}")
    assert seen, "no Auto*.from_pretrained calls found; scan is broken"
    assert not bad, f"Auto*.from_pretrained without trust_remote_code: {sorted(set(bad))}"

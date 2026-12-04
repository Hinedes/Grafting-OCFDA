"""CPU contract tests for the opt-in G-PERF decode backend (run in CI; no CUDA needed).

Ported from the G-PERF CPU gates. Mutation tests reproduce known defects and require the contract test to fail.
"""

from contextlib import contextmanager, nullcontext
from unittest.mock import patch

import pytest
import torch
import transformers
from transformers.cache_utils import DynamicCache

from fine_tuning.gperf import compat, graft_colwrite, kv_fused, process, scorer
from fine_tuning.gperf import segmented as sd

HF_4483 = pytest.mark.skipif(transformers.__version__ != "4.48.3", reason="segment split pinned to transformers 4.48.3")


# ---------------------------------------------------------------- T4 segmented split (tiny random Llama, FP32)

def _tiny():
    from transformers import LlamaConfig
    from transformers.models.llama.modeling_llama import LlamaForCausalLM

    torch.manual_seed(0)
    cfg = LlamaConfig(vocab_size=97, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, head_dim=16, max_position_embeddings=64,
                      attn_implementation="sdpa")
    return LlamaForCausalLM(cfg).eval()


def _step(model, rows=3, past=5, mask=True):
    torch.manual_seed(1)
    cfg = model.config
    h = torch.randn(rows, 1, cfg.hidden_size)
    cos, sin = model.model.rotary_emb(h, torch.full((rows, 1), past))
    caches = []
    for _ in range(2):
        c = DynamicCache()
        for i in range(cfg.num_hidden_layers):
            g = torch.Generator().manual_seed(10 + i)
            c.update(torch.randn(rows, cfg.num_key_value_heads, past, cfg.head_dim, generator=g),
                     torch.randn(rows, cfg.num_key_value_heads, past, cfg.head_dim, generator=g), i)
        caches.append(c)
    m = None
    if mask:
        m = torch.zeros(rows, 1, 1, past + 1)
        m[0, :, :, :2] = torch.finfo(torch.float32).min
    return h, (cos, sin), torch.tensor([past]), m, caches


def _split(layer, h, pe, cpos, mask, cache):
    cos, sin = pe
    q, k, v = sd.seg1(layer, h, cos, sin)
    a = sd.attention_middle(layer, q, k, v, h.shape[:-1], cos, sin, cache, cpos, mask,
                            {"position_ids": None, "output_attentions": False, "use_cache": True})
    return sd.seg2(layer, a, h)


@HF_4483
def test_segment_split_equals_layer_forward():
    model = _tiny()
    for use_mask in (True, False):
        h, pe, cpos, mask, (c_ref, c_seg) = _step(model, mask=use_mask)
        for layer in model.model.layers:
            ref = layer(h, attention_mask=mask, past_key_value=c_ref, use_cache=True, cache_position=cpos,
                        position_embeddings=pe)[0]
            got = _split(layer, h, pe, cpos, mask, c_seg)
            i = layer.self_attn.layer_idx
            assert torch.equal(ref, got)
            assert torch.equal(c_ref.key_cache[i], c_seg.key_cache[i])
            assert torch.equal(c_ref.value_cache[i], c_seg.value_cache[i])


def _attention_via_registry():
    from transformers.models.llama import modeling_llama

    model = _tiny()
    calls = {"n": 0}
    original = modeling_llama.ALL_ATTENTION_FUNCTIONS["sdpa"]

    def counting(*a, **kw):
        calls["n"] += 1
        return original(*a, **kw)

    h, pe, cpos, mask, (_, c) = _step(model)
    with patch.dict(modeling_llama.ALL_ATTENTION_FUNCTIONS, {"sdpa": counting}):
        _split(model.model.layers[0], h, pe, cpos, mask, c)
    assert calls["n"] == 1


@HF_4483
def test_attention_resolved_through_registry():
    _attention_via_registry()


@HF_4483
def test_mutation_direct_import_attention_is_detected():
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    with patch.object(sd, "resolve_attention", lambda attn, kw: sdpa_attention_forward):
        with pytest.raises(AssertionError):
            _attention_via_registry()


def _cache_slot_contract():
    k = torch.randn(2, 2, 1, 4)
    c = DynamicCache()
    assert not sd.cache_slot_ready(c, 0)
    c.update(k, k.clone(), 0)
    assert c.key_cache[0] is k  # the aliasing hazard the guard exists for
    assert sd.cache_slot_ready(c, 0) and not sd.cache_slot_ready(c, 1)
    c2 = DynamicCache()
    c2.update(k, k.clone(), 2)
    assert c2.key_cache[0] == [] and not sd.cache_slot_ready(c2, 0) and sd.cache_slot_ready(c2, 2)
    assert not sd.cache_slot_ready((), 0)


def test_cache_slot_contract():
    _cache_slot_contract()


def test_mutation_no_cache_slot_guard_is_detected():
    with patch.object(sd, "cache_slot_ready", lambda cache, i: True):
        with pytest.raises(AssertionError):
            _cache_slot_contract()


@HF_4483
def test_segmented_scope_falls_back_and_restores():
    model = _tiny()
    block = sd.SegmentedDecode(model)
    tok = torch.tensor([[5, 6, 7, 8]])
    with torch.no_grad():
        ref = model(tok, use_cache=True)
        with block.scope():
            got = model(tok, use_cache=True)
        nxt = torch.tensor([[9]])
        step_ref = model(nxt, past_key_values=ref.past_key_values, use_cache=True).logits
        with block.scope():
            step_got = model(nxt, past_key_values=got.past_key_values, use_cache=True).logits
    assert torch.equal(ref.logits, got.logits) and torch.equal(step_ref, step_got)
    n = len(model.model.layers)
    assert dict(block.fallbacks) == {"not_decode": n, "uncaptured_rows": n}
    assert all("forward" not in layer.__dict__ for layer in model.model.layers)
    with pytest.raises(RuntimeError):
        with block.scope():
            with block.scope():
                pass
    assert all("forward" not in layer.__dict__ for layer in model.model.layers)


@HF_4483
def test_fingerprint_refuses_non_graft_mlp():
    assert sd.fingerprint(_tiny().model.layers[0]) is None


# ---------------------------------------------------------------- lazy fused K/V reorder + append

@contextmanager
def _fused():
    with patch.object(DynamicCache, "reorder_cache", kv_fused.lazy_reorder), \
            patch.object(DynamicCache, "update", kv_fused.fused_update):
        yield


def _kv_build(seed):
    g = torch.Generator().manual_seed(seed)
    c = DynamicCache()
    for i in (0, 2):
        c.update(torch.randn(4, 2, 5, 3, generator=g), torch.randn(4, 2, 5, 3, generator=g), i)
    return c


def _kv_script(c, ctx, steps):
    g = torch.Generator().manual_seed(7)
    with ctx():
        for kind, arg in steps:
            if kind == "reorder":
                c.reorder_cache(torch.tensor(arg))
            else:
                for i in arg:
                    c.update(torch.randn(4, 2, 1, 3, generator=g), torch.randn(4, 2, 1, 3, generator=g), i)
        kv_fused.materialize(c)
    return c


KV_STEPS = [("reorder", [1, 1, 0, 3]), ("update", [0, 2]), ("reorder", [3, 2, 1, 0]), ("update", [0, 2]),
            ("reorder", [0, 0, 0, 0]), ("reorder", [2, 3, 3, 1]), ("update", [0]), ("reorder", [1, 0, 2, 3]),
            ("update", [0, 2]), ("reorder", [3, 1, 2, 0])]


def _kv_matches_original():
    ref = _kv_script(_kv_build(1), contextmanager(lambda: (yield)), KV_STEPS)
    got = _kv_script(_kv_build(1), _fused, KV_STEPS)
    assert ref._seen_tokens == got._seen_tokens
    for x, y in zip(ref.key_cache + ref.value_cache, got.key_cache + got.value_cache, strict=True):
        if isinstance(x, torch.Tensor):
            assert x.shape == y.shape and x.stride() == y.stride() and torch.equal(x, y)
        else:
            assert x == y == []
    assert getattr(got, "_gp_pending", None) is None


def test_kv_fused_matches_original_cache():
    _kv_matches_original()


def test_kv_gather_append_layout():
    old, idx, new = torch.randn(4, 2, 5, 3), torch.tensor([2, 2, 0, 1]), torch.randn(4, 2, 1, 3)
    ref = torch.cat([old.index_select(0, idx), new], dim=-2)
    got = kv_fused.gather_append(old, idx, new)
    assert got.shape == ref.shape and got.stride() == ref.stride() and torch.equal(got, ref)


@pytest.mark.parametrize("mutation", [
    ("gather_append", lambda old, idx, new: torch.cat([old, new], dim=-2)),     # drops the reorder
    ("materialize", lambda c: setattr(c, "_gp_pending", None)),                 # loses a pending reorder
])
def test_kv_mutations_are_detected(mutation):
    with patch.object(kv_fused, *mutation):
        with pytest.raises(AssertionError):
            _kv_matches_original()


# ---------------------------------------------------------------- packed scorer byte packing

def test_packed_scorer_round_trip_is_bit_exact():
    torch.manual_seed(0)
    s = torch.randn(16, 8)
    s[0, :4] = torch.tensor([float("-inf"), float("nan"), -1e9, -0.0])
    t, i = torch.randint(0, 128256, (16, 8)), torch.randint(0, 4, (16, 8))
    for tensors in ((s, t, i), (torch.randn(3), t, i)):
        buf, layout = scorer._pack(tensors)
        assert buf.dtype == torch.uint8 and buf.numel() % scorer.ALIGN == 0
        for a, b in zip(tensors, scorer._unpack(buf.clone(), layout), strict=True):
            assert a.dtype == b.dtype and a.shape == b.shape
            assert torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


# ---------------------------------------------------------------- Graft support-index validity

@pytest.mark.parametrize("support,ok", [
    (torch.tensor([0, 5, 8191]), True),
    (torch.tensor([3, 3]), False),                  # duplicate: a scatter would be order-dependent
    (torch.tensor([-1, 2]), False),
    (torch.tensor([0, 8192]), False),               # out of range
    (torch.tensor([0.0, 1.0]), False),              # not an index tensor
    (torch.tensor([], dtype=torch.long), False),
])
def test_graft_support_validity(support, ok):
    graft_colwrite._VERIFIED.clear()
    assert graft_colwrite._support_ok(support, 8192) is ok


def test_strided_support_is_refused():
    graft_colwrite._VERIFIED.clear()
    s = torch.tensor([1, 9, 2, 9, 3, 9])[::2]  # values [1, 2, 3] are valid, but the kernel reads idx + k
    assert not s.is_contiguous() and not graft_colwrite._support_ok(s, 8192)
    assert graft_colwrite._support_ok(s.contiguous(), 8192)


def test_support_metadata_swap_is_rechecked():
    """Active probe: same tensor, same data_ptr and (possibly) same version, but a different stride via .data."""
    graft_colwrite._VERIFIED.clear()
    store = torch.arange(6)
    s = store[:3].clone()
    s.data = store[:3]                      # contiguous view: [0, 1, 2]
    assert graft_colwrite._support_ok(s, 8192)
    ptr = s.data_ptr()
    s.data = store[::2]                     # same pointer, stride 2: [0, 2, 4] — the kernel would read [0, 1, 2]
    assert s.data_ptr() == ptr and not s.is_contiguous()
    assert graft_colwrite._support_ok(s, 8192) is False


def test_support_verification_dies_with_its_tensor():
    import gc

    graft_colwrite._VERIFIED.clear()
    s = torch.tensor([1, 2, 3])
    assert graft_colwrite._support_ok(s, 8192) and len(graft_colwrite._VERIFIED) == 1
    del s
    gc.collect()
    assert len(graft_colwrite._VERIFIED) == 0  # a later tensor reusing its id/address cannot inherit the result


def test_graft_support_reverified_after_in_place_change():
    graft_colwrite._VERIFIED.clear()
    s = torch.tensor([1, 2, 3])
    assert graft_colwrite._support_ok(s, 8192)
    s[2] = 2  # in-place edit bumps the version counter
    assert not graft_colwrite._support_ok(s, 8192)


# ---------------------------------------------------------------- process scope and compat envelope

def test_evaluator_process_scopes_and_restores_settings():
    det = torch.utils.deterministic
    threads, fill = torch.get_num_threads(), det.fill_uninitialized_memory
    was = torch.are_deterministic_algorithms_enabled()
    try:
        torch.use_deterministic_algorithms(False)
        with pytest.raises(RuntimeError):
            with process.evaluator_process():
                pass
        torch.use_deterministic_algorithms(True)
        with process.evaluator_process():
            assert process.active() and torch.get_num_threads() == 1 and det.fill_uninitialized_memory is False
            with pytest.raises(RuntimeError):
                with process.evaluator_process():
                    pass
        assert not process.active()
        assert torch.get_num_threads() == threads and det.fill_uninitialized_memory == fill
    finally:
        torch.use_deterministic_algorithms(was)


def test_importing_the_backend_changes_no_global_setting():
    import importlib

    import fine_tuning.gperf.backend as backend

    det = torch.utils.deterministic
    before = (torch.get_num_threads(), det.fill_uninitialized_memory, torch.are_deterministic_algorithms_enabled())
    importlib.reload(backend)
    assert (torch.get_num_threads(), det.fill_uninitialized_memory, torch.are_deterministic_algorithms_enabled()) == before


def test_compat_reports_reasons_outside_the_envelope(monkeypatch):
    monkeypatch.setattr(transformers, "__version__", "4.49.0")
    if torch.__version__.startswith(compat.TORCH_PREFIX):
        assert compat.environment_reason() == "transformers_version:4.49.0"
    else:
        assert compat.environment_reason().startswith("torch_version:")


def test_compat_request_requires_evaluator_process():
    assert compat.request_reason(object(), {}, 4, 256) == "not_in_evaluator_process"


@HF_4483
def test_request_rejects_layers_the_capture_contract_refuses(monkeypatch):
    """bd64491 runtime review: a projection forward hook passed request_reason, then LayerGraphs refused the capture
    (fingerprint None) in the middle of the request. The request guard now applies the capture contract itself."""
    from fine_tuning.gperf import state
    from fine_tuning.graft.ocfda import OCFDALinear

    m = _tiny().to(torch.bfloat16)
    for layer in m.model.layers:
        for name in state.PROJECTIONS:
            setattr(layer.mlp, name, OCFDALinear(getattr(layer.mlp, name), name, support=[1, 5, 7]))
    m.eval()  # new OCFDALinear modules start in training mode
    monkeypatch.setattr(process, "active", lambda: True)
    monkeypatch.setattr(compat, "LLAMA", {})  # the tiny shape stands in for the pinned 1B config
    monkeypatch.setattr(torch.utils.deterministic, "fill_uninitialized_memory", False)
    inputs = {"input_ids": torch.zeros(1, 4, dtype=torch.long), "attention_mask": torch.ones(1, 4, dtype=torch.long)}
    prev = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        assert compat.request_reason(m, inputs, 4, 8) == "inputs"  # control: capturable; CPU inputs refused later
        h = m.model.layers[1].self_attn.q_proj.register_forward_hook(lambda *a: None)
        assert sd.fingerprint(m.model.layers[1]) is None  # what LayerGraphs would refuse mid-capture
        assert compat.request_reason(m, inputs, 4, 8) == "layer_state"
        h.remove()
        m.model.layers[0].mlp.down_proj.forward = m.model.layers[0].mlp.down_proj.forward  # instance override
        assert compat.request_reason(m, inputs, 4, 8) == "layer_state"
        del m.model.layers[0].mlp.down_proj.forward
        m.model.layers[0].mlp.act_fn.train()  # a submodule left in training mode under an eval model
        assert compat.request_reason(m, inputs, 4, 8) == "layer_state"
        m.model.layers[0].mlp.act_fn.eval()
        assert compat.request_reason(m, inputs, 4, 8) == "inputs"
    finally:
        torch.use_deterministic_algorithms(prev)


def _capturable():
    """Tiny BF16 Llama whose layers the capture contract accepts (attached OCFDA MLP projections), eval mode."""
    from fine_tuning.gperf import state
    from fine_tuning.graft.ocfda import OCFDALinear

    m = _tiny().to(torch.bfloat16)
    for layer in m.model.layers:
        for name in state.PROJECTIONS:
            setattr(layer.mlp, name, OCFDALinear(getattr(layer.mlp, name), name, support=[1, 5, 7]))
    return m.eval()


@contextmanager
def _request_envelope(monkeypatch):
    monkeypatch.setattr(process, "active", lambda: True)
    monkeypatch.setattr(compat, "LLAMA", {})  # the tiny shape stands in for the pinned 1B config
    monkeypatch.setattr(torch.utils.deterministic, "fill_uninitialized_memory", False)
    prev = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        yield {"input_ids": torch.zeros(1, 4, dtype=torch.long), "attention_mask": torch.ones(1, 4, dtype=torch.long)}
    finally:
        torch.use_deterministic_algorithms(prev)


@HF_4483
def test_decoder_layer_itself_is_part_of_the_capture_contract(monkeypatch):
    """main 158bc43 review: the contract covered the layer's children only. The graph path replaces the layer's own
    forward, so an instance or class-level override of it (functools.wraps included) was silently bypassed, a forward
    hook on it also ran during the capture's extra generation, and post-import class-level patches of a captured
    child's forward or of the RoPE functions SEG1 runs were replayed stale from the graphs."""
    import functools
    from types import MethodType

    from transformers.models.llama import modeling_llama as ml

    m = _capturable()
    layer = m.model.layers[1]
    base = sd.fingerprint(layer)
    assert base is not None and all(sd.fingerprint(x) is not None for x in m.model.layers)
    with sd.SegmentedDecode(m).scope():  # the backend's own scoped replacements are not overrides
        assert "forward" in vars(layer) and sd.fingerprint(layer) == base
    with graft_colwrite.scope():
        assert sd.fingerprint(layer) is not None

    def rejected(install, undo):
        install()
        try:
            return sd.fingerprint(layer) is None
        finally:
            undo()
            assert sd.fingerprint(layer) == base

    orig = ml.LlamaDecoderLayer.forward
    wrapper = functools.wraps(orig)(lambda self, *a, **k: orig(self, *a, **k))
    cases = {
        "layer instance forward": (lambda: setattr(layer, "forward", MethodType(orig, layer)),
                                   lambda: delattr(layer, "forward")),
        "layer class forward (functools.wraps)": (lambda: monkeypatch.setattr(ml.LlamaDecoderLayer, "forward", wrapper),
                                                  monkeypatch.undo),
        "child class forward": (lambda: monkeypatch.setattr(ml.LlamaRMSNorm, "forward", lambda self, h: h),
                                monkeypatch.undo),
        "apply_rotary_pos_emb": (lambda: monkeypatch.setattr(ml, "apply_rotary_pos_emb", lambda *a: a[:2]),
                                 monkeypatch.undo),
        "rotate_half": (lambda: monkeypatch.setattr(ml, "rotate_half", lambda x: x), monkeypatch.undo),
    }
    handles = []
    for reg in ("register_forward_hook", "register_forward_pre_hook"):
        cases["layer " + reg] = (lambda reg=reg: handles.append(getattr(layer, reg)(lambda *a: None)),
                                 lambda: handles.pop().remove())
    q = layer.self_attn.q_proj
    sub = type("LinearSub", (torch.nn.Linear,), {})  # same forward, a type the contract does not know
    cases["child of another type"] = (lambda: setattr(q, "__class__", sub), lambda: setattr(q, "__class__", torch.nn.Linear))
    refused = {name: rejected(*c) for name, c in cases.items()}
    assert refused == {name: True for name in cases}
    with _request_envelope(monkeypatch) as inputs:
        assert compat.request_reason(m, inputs, 4, 8) == "inputs"  # control: CPU inputs refused later
        layer.forward = MethodType(orig, layer)
        assert compat.request_reason(m, inputs, 4, 8) == "layer_state"
        del layer.forward
        h = layer.register_forward_hook(lambda *a: None)
        assert compat.request_reason(m, inputs, 4, 8) == "layer_state"
        h.remove()


@HF_4483
def test_request_rejects_hooks_and_forward_overrides_anywhere_in_the_model(monkeypatch):
    """A capture runs one extra short generation, so a hook or forward override on any module would run once more
    than in reference; the model's own forward must be its class forward (a wrapper would run around G-PERF)."""
    from types import MethodType

    m = _capturable()
    with _request_envelope(monkeypatch) as inputs:
        assert compat.request_reason(m, inputs, 4, 8) == "inputs"
        for mod in (m, m.model, m.model.embed_tokens, m.model.norm, m.lm_head):
            for reg in ("register_forward_hook", "register_forward_pre_hook"):
                h = getattr(mod, reg)(lambda *a: None)
                assert compat.request_reason(m, inputs, 4, 8) == "module_hooks"
                h.remove()
        m.lm_head.forward = MethodType(torch.nn.Linear.forward, m.lm_head)
        assert compat.request_reason(m, inputs, 4, 8) == "module_forward"
        del m.lm_head.forward
        m.forward = MethodType(lambda self, *a, **k: type(self).forward(self, *a, **k), m)
        assert compat.request_reason(m, inputs, 4, 8) == "model_forward"
        m.forward = MethodType(type(m).forward, m)  # what evaluation_view exposes
        assert compat.request_reason(m, inputs, 4, 8) == "inputs"


@HF_4483
def test_source_fingerprints_do_not_read_through_wrappers(monkeypatch):
    """inspect.getsource unwraps functools.wraps, so a wrapped class-level patch hashed as the stock function."""
    import functools

    from transformers.models.llama.modeling_llama import LlamaDecoderLayer, LlamaRotaryEmbedding

    from fine_tuning.gperf import prep_hoist

    assert hasattr(LlamaRotaryEmbedding.forward, "__wrapped__")  # HF's own @torch.no_grad(): still validated
    assert compat.fingerprint_mismatches() == () and prep_hoist.mismatches() == ()
    orig = LlamaDecoderLayer.forward
    monkeypatch.setattr(LlamaDecoderLayer, "forward", functools.wraps(orig)(lambda *a, **k: orig(*a, **k)))
    assert compat.fingerprint_mismatches() == ("LlamaDecoderLayer.forward",)
    rot = LlamaRotaryEmbedding.forward
    monkeypatch.setattr(LlamaRotaryEmbedding, "forward", functools.wraps(rot)(lambda *a, **k: rot(*a, **k)))
    assert prep_hoist.mismatches() == ("LlamaRotaryEmbedding.forward",)


def _settings():  # deterministic, warn_only, matmul TF32, cuDNN TF32, threads, fill_uninitialized_memory
    return (torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled(),
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32, torch.get_num_threads(),
            torch.utils.deterministic.fill_uninitialized_memory)


@contextmanager
def _settings_restored():
    before = _settings()
    try:
        yield before
    finally:
        torch.use_deterministic_algorithms(before[0], warn_only=before[1])
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = before[2], before[3]
        torch.set_num_threads(before[4])
        torch.utils.deterministic.fill_uninitialized_memory = before[5]


def test_dedicated_evaluator_restores_every_setting_after_normal_and_exceptional_exit():
    """main 158bc43 review: evaluate_checkpoint turned deterministic algorithms on and TF32 off for the rest of the
    process. evaluator_process(dedicated=True) owns them now, with the approved evaluator settings."""
    with _settings_restored():
        torch.use_deterministic_algorithms(False)
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = True
        torch.utils.deterministic.fill_uninitialized_memory = True
        before = _settings()
        for fail in (False, True):
            with pytest.raises(KeyError) if fail else nullcontext():
                with process.evaluator_process(dedicated=True):
                    assert _settings() == (True, False, False, False, 1, False) and process.active()
                    if fail:
                        raise KeyError("boom")
            assert _settings() == before and not process.active() and process._STATE["reference"] is None


_PRECISION_PROBE = """
import json, sys, torch
from fine_tuning.gperf import process
b = torch.backends
state = sys.argv[1]
if state == "legacy_on":
    b.cuda.matmul.allow_tf32 = b.cudnn.allow_tf32 = True
elif state == "legacy_off":
    b.cuda.matmul.allow_tf32 = b.cudnn.allow_tf32 = False
elif state == "conv_rnn_ieee":
    b.cudnn.conv.fp32_precision = b.cudnn.rnn.fp32_precision = "ieee"
elif state == "mkldnn_matmul_bf16":
    b.mkldnn.matmul.fp32_precision = "bf16"
elif state == "mkldnn_conv_bf16":  # every legacy getter still readable: only the node clause rejects it
    b.mkldnn.conv.fp32_precision = "bf16"
elif state == "medium":
    torch.set_float32_matmul_precision("medium")
elif state == "new_matmul_tf32":
    b.cuda.matmul.fp32_precision = "tf32"
elif state == "new_global_tf32":
    b.fp32_precision = "tf32"
elif state == "new_cudnn_tf32":
    b.cudnn.fp32_precision = "tf32"
def read(get):
    try:
        return get()
    except RuntimeError:
        return "unreadable"
def snap():
    nodes = (b, b.cuda.matmul, b.cudnn, b.cudnn.conv, b.cudnn.rnn, b.mkldnn, b.mkldnn.matmul, b.mkldnn.conv)
    return [read(torch.get_float32_matmul_precision), read(lambda: b.cuda.matmul.allow_tf32),
            read(lambda: b.cudnn.allow_tf32), [getattr(n, "fp32_precision", None) for n in nodes],
            torch.are_deterministic_algorithms_enabled(), torch.get_num_threads(),
            torch.utils.deterministic.fill_uninitialized_memory, process.active()]
out = {"entry": snap()}
for how in ("normal", "exceptional"):
    try:
        with process.evaluator_process(dedicated=True):
            out["evaluator_" + how] = snap()
            if process.active():  # the capture contract must be able to read the math state it pins
                from fine_tuning.gperf import state as graph_state
                out["math_mode_" + how] = repr(graph_state.math_mode())
            with process.reference_settings():
                out["fallback_" + how] = snap()
            out["after_fallback_" + how] = snap()
            if how == "exceptional":
                raise KeyError(how)
    except KeyError:
        pass
    out["exit_" + how] = snap()
print(json.dumps(out))
"""


ADMITTED = ("defaults", "legacy_on", "legacy_off")  # the precision states the legacy TF32 flags alone produce


@pytest.mark.parametrize("state", ADMITTED + ("medium", "new_matmul_tf32", "new_global_tf32", "new_cudnn_tf32",
                                              "conv_rnn_ieee", "mkldnn_matmul_bf16", "mkldnn_conv_bf16"))
def test_dedicated_evaluator_restores_the_whole_precision_state(state):
    """1ecb4c1 review: the dedicated scope's legacy TF32 writes change the new fp32_precision API state (tf32 -> ieee
    even where torch refuses to read the legacy flag, "none" -> "ieee" from the defaults, "medium" left unreadable),
    and the legacy-flag restore could not undo that. Where the qualified legacy writes cannot turn TF32 off (the new API
    holds cuDNN TF32), the scope stays inactive: every request takes reference under unchanged settings.
    d8939cc closure review: the admission is now a read-only predicate before any write, admitting only the states the
    legacy flags produce (cuDNN conv/RNN ieee changed getter readability; mkldnn matmul bf16 activated a scope whose
    math state the capture contract could not read). A subprocess per state: that API state cannot be reset here."""
    import json
    import subprocess
    import sys

    if state not in ADMITTED + ("medium",) and not hasattr(torch.backends.cuda.matmul, "fp32_precision"):
        pytest.skip("torch without the fp32_precision API")
    p = subprocess.run([sys.executable, "-c", _PRECISION_PROBE, state], capture_output=True, text=True, timeout=300)
    assert p.returncode == 0, p.stderr[-800:]
    r = json.loads(p.stdout)
    entry = r["entry"]
    if state == "medium":
        assert entry[0] == "medium"
    unsupported = state not in ADMITTED
    for how in ("normal", "exceptional"):
        ev = r["evaluator_" + how]
        if unsupported:
            assert ev == entry and not ev[7]  # nothing applied, inactive
        else:  # the validated math, active, and readable by the capture contract
            assert ev[1:3] == [False, False] and ev[4:] == [True, 1, False, True] and "math_mode_" + how in r
        assert r["fallback_" + how][:7] == entry[:7]  # a rejected request: exactly the settings before the scope
        assert r["after_fallback_" + how] == ev  # then the evaluator's again
        assert r["exit_" + how] == entry


def test_rejected_request_runs_under_reference_settings_and_accepted_one_under_the_evaluators():
    from fine_tuning.gperf.backend import GPerfDecoder, decoder_for

    seen = []

    def run(model, inputs, tok, beams, new):
        seen.append(_settings())
        return "out"

    with _settings_restored():
        torch.use_deterministic_algorithms(False)
        torch.backends.cudnn.allow_tf32 = True
        reference = _settings()
        m = torch.nn.Linear(1, 1)
        ids = {"input_ids": torch.zeros(1, 2, dtype=torch.long)}
        with process.evaluator_process(dedicated=True):
            evaluator = _settings()
            assert decoder_for(m).generate(ids, None, 4, 8, run) == "out"  # rejected on CPU
            assert m._gperf_decoder.last_run["path"] == "reference" and _settings() == evaluator
            with patch.object(GPerfDecoder, "unsupported_reason", return_value=None), \
                    patch.object(GPerfDecoder, "_generate", lambda self, i, t, b, n, rg, sh: rg(self.model, i, t, b, n)):
                assert decoder_for(m).generate(ids, None, 4, 8, run) == "out"
            with pytest.raises(KeyError):
                decoder_for(m).generate(ids, None, 4, 8, lambda *a: (_ for _ in ()).throw(KeyError("boom")))
            assert _settings() == evaluator
        assert seen == [reference, evaluator] and _settings() == reference


def test_explicit_gperf_unbatched_never_opens_the_evaluator(monkeypatch, tmp_path):
    """d8939cc closure review: --decode_backend gperf with generation_batch_size=1 entered the dedicated evaluator scope
    although unbatched generation always runs the reference path."""
    from types import SimpleNamespace

    from fine_tuning.evaluation import evaluate_checkpoint as ec

    inside = []
    monkeypatch.setattr(ec, "load_checkpoint", lambda *a, **k: (torch.nn.Linear(1, 1), None, {}))
    monkeypatch.setattr(ec, "_evaluate_all", lambda args, *a: (inside.append((args.decode_backend, process.active(),
                                                                                 _settings())), a[-1].update(x=1.0)))
    args = SimpleNamespace(checkpoint=str(tmp_path), output_dir=str(tmp_path), base_model="", dtype="auto",
                           merge_rosa=True, dataset_dir="", resume_progress=False, no_resume_progress=True,
                           decode_backend="gperf", generation_batch_size=1)
    monkeypatch.setattr(ec, "parse_args", lambda: args)
    before = _settings()
    ec.main()
    assert inside == [("reference", False, before)] and _settings() == before


def test_checkpoint_cli_restores_process_settings_after_normal_and_exceptional_exit(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from fine_tuning.evaluation import evaluate_checkpoint as ec

    inside = []

    def evaluate_all(args, model, tok, out, ds, resume, scores):
        inside.append(_settings())
        if args.fail:
            raise KeyError("boom")
        scores["x"] = 1.0

    monkeypatch.setattr(ec, "load_checkpoint", lambda *a, **k: (torch.nn.Linear(1, 1), None, {}))
    monkeypatch.setattr(ec, "_evaluate_all", evaluate_all)
    with _settings_restored():
        torch.use_deterministic_algorithms(False)
        torch.backends.cudnn.allow_tf32 = True
        before = _settings()
        for fail in (False, True):
            args = SimpleNamespace(checkpoint=str(tmp_path), output_dir=str(tmp_path / str(fail)), base_model="",
                                   dtype="auto", merge_rosa=True, dataset_dir="", resume_progress=False,
                                   no_resume_progress=True, decode_backend="gperf", generation_batch_size=8, fail=fail)
            monkeypatch.setattr(ec, "parse_args", lambda args=args: args)
            with pytest.raises(KeyError) if fail else nullcontext():
                ec.main()
            assert _settings() == before
        assert inside == [(True, False, False, False, 1, False)] * 2


def test_fingerprint_table_names_resolve():
    assert set(compat.FINGERPRINTS) == set(compat._targets())
    assert all(len(v) == 64 for v in compat.FINGERPRINTS.values())


# ---------------------------------------------------------------- evaluator wiring

def test_eval_model_rejects_unknown_backend():
    from fine_tuning.evaluation.evaluate import eval_model

    with pytest.raises(ValueError):
        eval_model("gsm8k", None, None, decode_backend="fast")


def test_gperf_backend_takes_reference_path_outside_envelope():
    from fine_tuning.evaluation.evaluate import _generate_batch
    from fine_tuning.gperf.backend import decoder_for

    calls = []

    class M(torch.nn.Module):
        pass

    m = M()
    out = object()
    with patch("fine_tuning.evaluation.evaluate._run_generation", lambda *a: calls.append(a) or out):
        assert _generate_batch(m, {"input_ids": torch.zeros(1, 2, dtype=torch.long)}, None, 4, 8, "gperf") is out
    dec = decoder_for(m)
    assert dec.last_run["path"] == "reference" and len(calls) == 1
    assert sum(v for k, v in dec.stats.items() if k.startswith("reference:")) == 1


# ---------------------------------------------------------------- prep hoist (decision-independent preparation)

def _generate(model, prompts_ids, prep=None):
    from contextlib import nullcontext

    seen = {"forwards": 0, "decode": 0}

    def count(_m, _a, kwargs, _out):
        seen["forwards"] += 1
        seen["decode"] += int(kwargs["input_ids"].shape[1] == 1)

    h = model.register_forward_hook(count, with_kwargs=True)
    try:
        with (prep.scope() if prep is not None else nullcontext()):
            out = model.generate(**prompts_ids, num_beams=2, max_new_tokens=6, do_sample=False,
                                 pad_token_id=0, eos_token_id=3)
    finally:
        h.remove()
    return out, seen


def _prompts(padded):
    ids = torch.tensor([[5, 6, 7, 8], [9, 10, 11, 12]])
    mask = torch.ones_like(ids)
    if padded:
        ids[0, :2], mask[0, :2] = 0, 0
    return {"input_ids": ids, "attention_mask": mask}


@HF_4483
def test_prep_hoist_fingerprints_match():
    from fine_tuning.gperf import prep_hoist

    assert prep_hoist.mismatches() == ()


@HF_4483
@pytest.mark.parametrize("padded", [True, False])
@torch.no_grad()
def test_prep_hoist_generation_is_identical_and_lifecycle_counted(padded):
    from fine_tuning.gperf.prep_hoist import Prep

    model = _tiny()
    ref, _ = _generate(model, _prompts(padded))
    for check in (False, True):
        p = Prep(model, check=check)
        got, seen = _generate(model, _prompts(padded), p)
        assert torch.equal(got, ref)
        s = p.stats  # counters against independently observed forwards, not assumed formulas
        assert s["computed"] == s["update_calls"] == seen["forwards"]
        assert s["prepare_used"] == s["mask_used"] == s["rotary_used"] == seen["decode"]
        assert s["discarded"] == s["computed"] - s["rotary_used"] == 1
        assert s["mask_original"] == s["rotary_original"] == seen["forwards"] - seen["decode"]
        if check:
            assert s["verified:cos_sin"] == s["verified:causal_mask"] == s["verified:position_ids"] == seen["decode"]


@HF_4483
@torch.no_grad()
def test_prep_hoist_mismatched_objects_take_the_original_path():
    from fine_tuning.gperf.prep_hoist import Prep

    model = _tiny()
    p = Prep(model)
    sentinel = {"mask": torch.ones(2, 5, dtype=torch.long), "cp": torch.tensor([4]), "pkv": DynamicCache(),
                "pos": None, "causal": "precomputed", "cs": "precomputed", "rows": 2, "pos_clone": torch.zeros(2, 1)}
    h = torch.zeros(2, 1, model.config.hidden_size)
    with p.scope():
        p.pending = sentinel
        mask = torch.ones(2, 5, dtype=torch.long)  # equal values, different object
        assert model.model._update_causal_mask(mask, h, torch.tensor([4]), DynamicCache(), False) != "precomputed"
        cs = model.model.rotary_emb(h, torch.zeros(2, 1, dtype=torch.long))  # not the recorded clone
        assert isinstance(cs, tuple) and p.pending is sentinel
        assert p.stats["mask_original"] == 1 and p.stats["rotary_original"] == 1
    assert p.pending is None and p.stats["discarded"] == 1  # nothing outlives the scope


# ---------------------------------------------------------------- safety repairs S1 / S2

def _graft_mlp():
    from fine_tuning.gperf import state
    from fine_tuning.graft.ocfda import OCFDALinear

    mlp = _tiny().model.layers[0].mlp
    for name in state.PROJECTIONS:
        setattr(mlp, name, OCFDALinear(getattr(mlp, name), name, support=[1, 5, 7]))
    return mlp


def test_graph_state_tracks_in_place_support_edits():
    from fine_tuning.gperf import state

    mlp = _graft_mlp()
    before = state.graph_state(mlp)
    assert before is not None and state.graph_state(mlp) == before
    mlp.gate_proj.graft_support[2] = 7  # same storage, same values: only the version counter moves
    assert state.graph_state(mlp) != before


def test_mutation_support_version_ignored_is_detected():
    from fine_tuning.gperf import state

    mlp = _graft_mlp()
    before = state.graph_state(mlp)
    mlp.up_proj.graft_support[0] = 5  # [5, 5, 7]: a duplicate index, the case a captured column write must never replay
    stripped = lambda st: tuple(x[:-1] if isinstance(x, tuple) and len(x) == 10 else x for x in st)  # noqa: E731
    assert stripped(state.graph_state(mlp)) == stripped(before)  # storage identity alone would miss it


def test_global_hooks_refuse_the_graph_paths():
    model = _tiny()
    handle = torch.nn.modules.module.register_module_forward_hook(lambda *a: None)
    was = torch.are_deterministic_algorithms_enabled()
    try:
        assert compat.global_hooks()
        with torch.no_grad():
            assert sd.SegmentedDecode(model)._eligible(0, model.model.layers[0], torch.zeros(4, 1, 64), None,
                                                       False, None) == ("global_hooks", None)
        torch.use_deterministic_algorithms(True)
        with process.evaluator_process():
            assert compat.request_reason(model, {}, 4, 256) == "global_hooks"
    finally:
        handle.remove()
        torch.use_deterministic_algorithms(was)
    assert not compat.global_hooks()


# ---------------------------------------------------------------- release hardening (independent audit of 684f5c0)

def test_decoder_for_does_not_retain_the_model():
    import gc
    import weakref

    from fine_tuning.gperf.backend import decoder_for

    class M(torch.nn.Module):
        pass

    m = M()
    decoder_for(m)
    alive = weakref.ref(m)
    del m
    gc.collect()
    assert alive() is None  # a global cache keyed by the model kept it alive through decoder.model


def test_decoder_for_refuses_different_options():
    from fine_tuning.gperf.backend import decoder_for

    class M(torch.nn.Module):
        pass

    m = M()
    dec = decoder_for(m, prep=False)
    assert decoder_for(m) is dec and decoder_for(m, prep=False) is dec
    with pytest.raises(ValueError):
        decoder_for(m, prep=True)


def test_gperf_generation_is_exclusive_per_process():
    from fine_tuning.gperf.backend import exclusive

    with exclusive():
        with pytest.raises(RuntimeError):
            with exclusive():
                pass
    with exclusive():  # released again
        pass


def test_fallback_path_is_also_exclusive():
    from fine_tuning.gperf.backend import GPerfDecoder, exclusive

    class M(torch.nn.Module):
        pass

    calls = []
    dec = GPerfDecoder(M())
    inputs = {"input_ids": torch.zeros(1, 2, dtype=torch.long)}  # outside the envelope: the reference path
    with exclusive():  # another G-PERF generation is running
        with pytest.raises(RuntimeError):
            dec.generate(inputs, None, 4, 8, lambda *a: calls.append(a))
    assert calls == []  # the fallback never ran while the other generation held the patches
    dec.generate(inputs, None, 4, 8, lambda *a: calls.append(a))
    assert len(calls) == 1 and dec.last_run["path"] == "reference"


@pytest.mark.parametrize("mask,shape,reason", [
    ([[0, 1, 1, 1], [1, 1, 1, 1]], None, None),          # left padding
    ([[1, 1, 1, 0], [1, 1, 1, 1]], None, "mask_layout"),  # right padding
    ([[0, 1, 0, 1], [1, 1, 1, 1]], None, "mask_layout"),  # hole
    ([[0, 0, 0, 0], [1, 1, 1, 1]], None, "mask_layout"),  # empty row
    ([[0, 2, 1, 1], [1, 1, 1, 1]], None, "mask_layout"),  # not 0/1
    ([[0.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0, 1.0]], None, "mask_dtype"),
    ([[1, 1, 1], [1, 1, 1]], None, "mask_shape"),
    (None, (2, 173), "prompt_length"),
])
def test_request_mask_must_match_the_validated_layout(mask, shape, reason):
    ids = torch.zeros(shape or (2, 4), dtype=torch.long)
    m = torch.ones(ids.shape, dtype=torch.long) if mask is None else torch.tensor(mask)
    assert compat.mask_reason(ids, m) == reason
    if reason is None:
        assert compat.mask_reason(ids, m.bool()) is None


@HF_4483
def test_library_fingerprints_are_rechecked_after_a_runtime_patch(monkeypatch):
    from transformers.generation.stopping_criteria import StoppingCriteriaList
    from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding

    from fine_tuning.gperf import prep_hoist

    assert compat.fingerprint_mismatches() == () and prep_hoist.mismatches() == ()
    monkeypatch.setattr(StoppingCriteriaList, "__call__", lambda self, *a, **k: None)
    monkeypatch.setattr(LlamaRotaryEmbedding, "forward", lambda self, x, p: None)
    assert "StoppingCriteriaList.__call__" in compat.fingerprint_mismatches()
    assert prep_hoist.mismatches() == ("LlamaRotaryEmbedding.forward",)


def test_exactness_checks_compare_raw_bits():
    from fine_tuning.gperf.prep_hoist import Prep
    from fine_tuning.gperf.state import bits, bitwise_equal

    pz, nz = torch.tensor([0.0, 1.0]), torch.tensor([-0.0, 1.0])
    assert torch.equal(pz, nz) and not bitwise_equal(pz, nz)  # value equality would hide a sign-bit difference
    assert not Prep(None)._same(pz, nz)
    nan = torch.tensor([float("nan")])
    assert bitwise_equal(nan, nan.clone()) and not torch.equal(nan, nan.clone())
    assert bits(torch.tensor([3])).dtype == torch.long

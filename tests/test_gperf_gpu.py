"""GPU regression gates for the opt-in G-PERF backend (ported from the G-PERF contract gates).

Skipped unless the validated environment is present (compat.environment_reason() is None) and a test endpoint
is configured: GPERF_TEST_ENDPOINT (OCFDA checkpoint directory) and GPERF_TEST_DATASET (directory with
<task>/test.json). Covers numerical parity, storage ownership, graph replay order, support-index validity,
two-pattern allocator poisoning, lifecycle invalidation, reference fallback and process-setting confinement.
"""

import os
import random
from contextlib import contextmanager
from unittest.mock import patch

import pytest
import torch

from fine_tuning.gperf import compat

ENDPOINT, DATASET = os.environ.get("GPERF_TEST_ENDPOINT"), os.environ.get("GPERF_TEST_DATASET")
pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and ENDPOINT and DATASET) or compat.environment_reason() is not None,
    reason="needs the validated CUDA environment and GPERF_TEST_ENDPOINT / GPERF_TEST_DATASET")


def bits(a, b):
    a, b = a.contiguous(), b.contiguous()
    assert a.shape == b.shape and a.dtype == b.dtype
    view = torch.int16 if a.dtype in (torch.bfloat16, torch.float16) else torch.int32
    return int((a.view(view) != b.view(view)).sum())


def poison(byte):
    torch.cuda.synchronize()
    held = []
    for size, n in ((256 * 1024, 400), (2 * 2**20, 100), (16 * 2**20, 30), (128 * 2**20, 4)):
        for _ in range(n):
            t = torch.empty(size, dtype=torch.uint8, device="cuda")
            t.fill_(byte)
            held.append(t)
    torch.cuda.synchronize()
    del held


@pytest.fixture(scope="module")
def setup():
    from fine_tuning.train.checkpoints import load_checkpoint
    from fine_tuning.evaluation.evaluate import generate_prompt, load_data

    was = torch.are_deterministic_algorithms_enabled()
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model, tokenizer, _ = load_checkpoint(ENDPOINT, dtype="bf16", device_map="auto")
    model.eval()
    tokenizer.padding_side = "left"
    prompts = {}
    for task in ("gsm8k", "AddSub"):
        rows = load_data(task, dataset_dir=DATASET)
        prompts[task] = [generate_prompt(r["instruction"], r.get("input")) for r in rows[:16]]
    yield model, tokenizer, prompts
    torch.use_deterministic_algorithms(was)


def encode(tokenizer, model, prompts):
    return {k: v.to(model.device) for k, v in tokenizer(prompts, return_tensors="pt", padding=True).items()}


def test_source_fingerprints_match_the_validated_libraries():
    assert compat.fingerprint_mismatches() == ()


# ---------------------------------------------------------------- Graft column write (R gate)

@torch.no_grad()
def test_graft_column_write_is_bitwise_and_mutations_are_detected(setup):
    from fine_tuning.gperf import graft_colwrite as gc
    from fine_tuning.graft.ocfda import OCFDALinear

    model, tokenizer, prompts = setup
    seen = {}
    def keep(i):
        def hook(_m, a):
            seen.setdefault((i, a[0].shape[1] > 1), a[0].clone())  # returns None: never alters the inputs
        return hook

    hooks = [l.mlp.register_forward_pre_hook(keep(i)) for i, l in enumerate(model.model.layers)]
    try:
        from fine_tuning.evaluation.evaluate import _run_generation

        _run_generation(model, encode(tokenizer, model, prompts["gsm8k"]), tokenizer, 4, 2)
    finally:
        for h in hooks:
            h.remove()

    def check(proj, x, kernel=True):
        gc.STATS.clear()
        ref = gc.ORIGINAL_FORWARD(proj, x)
        with gc.scope():
            got = OCFDALinear.forward(proj, x)
        assert bits(ref, got) == 0
        assert (gc.STATS["kernel"] == 1) == kernel

    for (i, prefill), x in seen.items():
        for name in ("gate_proj", "up_proj"):
            check(getattr(model.model.layers[i].mlp, name), x)
            check(getattr(model.model.layers[i].mlp, name), x[:32] if not prefill else x)
    p, x = model.model.layers[0].mlp.gate_proj, seen[(0, False)]
    xz = x.clone()
    xz.view(-1)[::7] = -0.0
    check(p, xz)
    check(p, x * 64)
    d, orig = p.graft_delta, p.graft_delta.detach().clone()
    try:
        for s in (0.0, 0.5, 1.5, -1.0):
            d.copy_(orig * s)
            check(p, x)
    finally:
        d.copy_(orig)
    with gc.scope(), torch.enable_grad():  # grad -> unmodified forward
        gc.STATS.clear()
        OCFDALinear.forward(p, x)
        assert gc.STATS == {"fallback": 1}
    cw = gc.column_write
    for mutation in (lambda dst, idx, src: cw(dst, idx[:-1], src[..., :-1].contiguous()),
                     lambda dst, idx, src: cw(dst, (idx + 1) % dst.shape[-1], src)):
        with patch.object(gc, "column_write", mutation), pytest.raises(AssertionError):
            check(p, x)


@torch.no_grad()
def test_support_metadata_swap_falls_back_bitwise():
    """Active probe: a validated support swapped (same pointer) to a strided view must take the eager path, bitwise."""
    from fine_tuning.gperf import graft_colwrite as gc
    from fine_tuning.graft.ocfda import OCFDALinear

    torch.manual_seed(0)
    p = OCFDALinear(torch.nn.Linear(64, 256, bias=False).to("cuda", torch.bfloat16), "gate_proj", support=range(57))
    p.graft_delta.normal_()
    store = torch.arange(114, device="cuda")
    p.graft_support.data = store[:57]
    x = torch.randn(8, 64, device="cuda", dtype=torch.bfloat16)
    gc._VERIFIED.clear()
    for strided, kernel in ((False, 1), (True, 0)):
        if strided:
            p.graft_support.data = store[::2]   # same data_ptr, stride 2, valid unique in-range values
            assert not p.graft_support.is_contiguous()
        gc.STATS.clear()
        ref = gc.ORIGINAL_FORWARD(p, x)
        with gc.scope():
            got = OCFDALinear.forward(p, x)
        assert bits(ref, got) == 0
        assert gc.STATS["kernel"] == kernel and gc.STATS["fallback"] == 1 - kernel


@torch.no_grad()
def test_strided_support_takes_the_reference_path(setup):
    from fine_tuning.evaluation.evaluate import _run_generation
    from fine_tuning.gperf import process
    from fine_tuning.gperf.backend import GPerfDecoder

    model, tokenizer, prompts = setup
    inputs = encode(tokenizer, model, prompts["AddSub"][:8])
    ref = _run_generation(model, inputs, tokenizer, 4, 16).sequences
    s = model.model.layers[0].mlp.gate_proj.graft_support
    original = s.data
    store = torch.empty(2 * original.numel(), dtype=original.dtype, device=original.device)
    store[::2] = original
    s.data = store[::2]  # identical values, not contiguous
    try:
        with process.evaluator_process():
            dec = GPerfDecoder(model)
            got = dec.generate(inputs, tokenizer, 4, 16, _run_generation).sequences
        assert dec.last_run == {"path": "reference", "reason": "graft_state"} and torch.equal(got, ref)
    finally:
        s.data = original


# ---------------------------------------------------------------- graph pool ownership (D gate)

class _PlainSharedPool:
    """Negative control only: one shared pool with outputs left inside it (the hazard OwnedGraph removes)."""

    def __init__(self):
        self.handle = torch.cuda.graph_pool_handle()

    def __call__(self, fn, examples, stream, capture_stream=None):
        class Plain:
            def __init__(g):
                g.static = [t.clone() for t in examples]
                warm = capture_stream if capture_stream is not None else torch.cuda.Stream(device=examples[0].device)
                warm.wait_stream(stream)
                with torch.cuda.stream(warm):
                    for _ in range(3):
                        fn(*g.static)
                stream.wait_stream(warm)
                g.graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g.graph, pool=self.handle, stream=warm):
                    g.out = fn(*g.static)
                g.replays = 0

            def __call__(g, *args):
                for s, a in zip(g.static, args, strict=True):
                    s.copy_(a)
                g.graph.replay()
                g.replays += 1
                return g.out
        return Plain()


@torch.no_grad()
@pytest.mark.parametrize("variant,expect_mismatch", [("control", False), ("plain", True), ("owned", False)])
def test_graph_pool_ownership_under_shuffled_replay(setup, variant, expect_mismatch):
    from fine_tuning.evaluation.evaluate import _run_generation
    from fine_tuning.gperf import graph_pool, process
    from fine_tuning.gperf import segmented as sd

    model, tokenizer, prompts = setup
    with process.evaluator_process():
        seg = sd.SegmentedDecode(model, capture_stream=torch.cuda.Stream())
        inputs = encode(tokenizer, model, prompts["gsm8k"])
        ex = sd.decode_examples(model, tokenizer, inputs, _run_generation, 4, step=3)
        factory = {"control": None, "plain": _PlainSharedPool(), "owned": graph_pool.SharedPool()}[variant]
        seg.capture(sd.decode_examples(model, tokenizer, inputs, _run_generation, 4), graph_factory=factory)
        bank = seg.graphs[64]
        spans = sorted((t.data_ptr(), t.data_ptr() + t.untyped_storage().nbytes())
                       for g in bank for t in (*g.g1.out, g.g2.out, *g.g1.static, *g.g2.static))
        assert all(b[0] >= a[1] for a, b in zip(spans, spans[1:]))  # outputs/inputs storage-disjoint
        jobs = []
        for i, (g, (h, cos, sin)) in enumerate(zip(bank, ex, strict=True)):
            layer = model.model.layers[i]
            jobs.append((g.g1, (h, cos, sin), sd.seg1(layer, h, cos, sin)))
            jobs.append((g.g2, (h, h), sd.seg2(layer, h, h)))
        rng, bad = random.Random(0), 0
        for _ in range(3):
            order = list(range(len(jobs)))
            rng.shuffle(order)
            for k in order:
                jobs[k][0](*jobs[k][1])
            for k in order:  # after the whole pass: ownership
                g, _, ref = jobs[k]
                outs = g.out if isinstance(g.out, tuple) else (g.out,)
                refs = ref if isinstance(ref, tuple) else (ref,)
                bad += sum(bits(o, r) for o, r in zip(outs, refs, strict=True)) > 0
        seg.release()
    assert (bad > 0) == expect_mismatch


# ---------------------------------------------------------------- T4 lifecycle (gate_t4 subset)

@torch.no_grad()
def test_segmented_lifecycle_guards(setup):
    from transformers.cache_utils import DynamicCache

    from fine_tuning.evaluation.evaluate import _run_generation
    from fine_tuning.graft.graft_manage import detach_graft, enable_graft
    from fine_tuning.gperf import process
    from fine_tuning.gperf import segmented as sd

    model, tokenizer, prompts = setup
    with process.evaluator_process():
        inputs = encode(tokenizer, model, prompts["gsm8k"])
        store, seen = {}, {"s": 0}

        def pre(i):
            def f(_m, args, kw):
                h = args[0] if args else kw["hidden_states"]
                if h.shape[1] != 1:
                    return
                if i == 0:
                    seen["s"] += 1
                if seen["s"] == 3 and i == 0:
                    c = kw["past_key_value"]
                    cos, sin = kw["position_embeddings"]
                    store.update(h=h.clone(), cos=cos.clone(), sin=sin.clone(), cpos=kw["cache_position"].clone(),
                                 mask=kw["attention_mask"].clone(), k=c.key_cache[0].clone(), v=c.value_cache[0].clone())
            return f

        hk = model.model.layers[0].register_forward_pre_hook(pre(0), with_kwargs=True)
        try:
            _run_generation(model, inputs, tokenizer, 4, 4)
        finally:
            hk.remove()
        block = sd.SegmentedDecode(model, capture_stream=torch.cuda.Stream())
        block.capture(sd.decode_examples(model, tokenizer, inputs, _run_generation, 4))
        layer, g = model.model.layers[0], block.graphs[64][0]

        def cache():
            c = DynamicCache()
            c.key_cache, c.value_cache = [[] for _ in range(16)], [[] for _ in range(16)]
            c.key_cache[0], c.value_cache[0] = store["k"].clone(), store["v"].clone()
            return c

        def call(c, h=None):
            return layer(store["h"] if h is None else h, attention_mask=store["mask"], past_key_value=c,
                         use_cache=True, cache_position=store["cpos"], position_embeddings=(store["cos"], store["sin"]))[0]

        def case(reason=None):
            r0, f0 = g.g2.replays, dict(block.fallbacks)
            ref = call(cache())
            with block.scope():
                got = call(cache())
            assert bits(ref, got) == 0
            fb = {k: v - f0.get(k, 0) for k, v in block.fallbacks.items() if v - f0.get(k, 0)}
            assert (g.g2.replays - r0, fb) == ((1, {}) if reason is None else (0, {reason: 1}))

        case()
        detach_graft(model)
        case("state")
        enable_graft(model)
        case()
        proj = layer.mlp.gate_proj
        old = proj.graft_delta
        try:
            proj.graft_delta = torch.nn.Parameter(old.detach().clone() * 0.5)
            case("state")
            with patch.object(sd, "fingerprint", lambda l: g.state), pytest.raises(AssertionError):
                case("state")  # mutation: no state guard -> stale graph must be detected
        finally:
            proj.graft_delta = old
        case()
        hook = layer.self_attn.o_proj.register_forward_hook(lambda m, a, o: None)
        try:
            case("state")
        finally:
            hook.remove()
        c = DynamicCache()
        with block.scope():
            call(c)
        assert all(c.key_cache[0].data_ptr() != t.data_ptr() for t in g.g1.out)  # no static K in the cache
        with block.scope():
            a = call(cache())
            a_copy = a.clone()
            call(cache(), h=store["h"] * 0.5)
        assert a.data_ptr() != g.g2.out.data_ptr() and bits(a, a_copy) == 0  # owned output
        assert all("forward" not in l.__dict__ for l in model.model.layers)


# ---------------------------------------------------------------- backend parity, poisoning, fallback

def _logits(model, run):
    seen = []
    h = model.register_forward_hook(lambda m, a, o: seen.append(o.logits.detach().clone()))
    try:
        seq = run().sequences
    finally:
        h.remove()
    return seen, seq


@torch.no_grad()
@pytest.mark.parametrize("task,n", [("gsm8k", 16), ("AddSub", 8)])
def test_backend_parity_with_reference(setup, task, n):
    from fine_tuning.evaluation.evaluate import _run_generation
    from fine_tuning.gperf import process
    from fine_tuning.gperf.backend import GPerfDecoder

    model, tokenizer, prompts = setup
    inputs = encode(tokenizer, model, prompts[task][:n])
    ref = _run_generation(model, inputs, tokenizer, 4, 96).sequences  # reference: default process settings
    ref_logits = _logits(model, lambda: _run_generation(model, inputs, tokenizer, 4, 5))
    with process.evaluator_process():
        dec = GPerfDecoder(model, check=True, strict=True)
        assert torch.equal(dec.generate(inputs, tokenizer, 4, 96, _run_generation).sequences, ref)
        assert dec.last_run["path"] == "gperf" and dec.last_run["accounting_ok"]
        dec.check = False
        for byte in (0xA5, 0x5A):
            poison(byte)
            assert torch.equal(dec.generate(inputs, tokenizer, 4, 96, _run_generation).sequences, ref)
        got_logits = _logits(model, lambda: dec.generate(inputs, tokenizer, 4, 5, _run_generation))
    assert len(got_logits[0]) == len(ref_logits[0]) == 5
    assert all(bits(a, b) == 0 for a, b in zip(ref_logits[0], got_logits[0], strict=True))
    assert torch.equal(ref_logits[1], got_logits[1])


@torch.no_grad()
def test_unsupported_rows_take_the_reference_path(setup):
    from fine_tuning.evaluation.evaluate import _run_generation
    from fine_tuning.gperf import process
    from fine_tuning.gperf.backend import GPerfDecoder

    model, tokenizer, prompts = setup
    inputs = encode(tokenizer, model, prompts["gsm8k"][:2])  # 8 rows: outside the validated envelope
    ref = _run_generation(model, inputs, tokenizer, 4, 32).sequences
    with process.evaluator_process():
        dec = GPerfDecoder(model)
        assert torch.equal(dec.generate(inputs, tokenizer, 4, 32, _run_generation).sequences, ref)
    assert dec.last_run == {"path": "reference", "reason": "rows"}


@torch.no_grad()
def test_backend_outside_evaluator_process_is_reference_and_settings_are_confined(setup):
    from fine_tuning.evaluation.evaluate import _run_generation
    from fine_tuning.gperf import process
    from fine_tuning.gperf.backend import GPerfDecoder

    model, tokenizer, prompts = setup
    det = torch.utils.deterministic
    before = (torch.get_num_threads(), det.fill_uninitialized_memory)
    dec = GPerfDecoder(model)
    inputs = encode(tokenizer, model, prompts["gsm8k"])
    dec.generate(inputs, tokenizer, 4, 8, _run_generation)
    assert dec.last_run == {"path": "reference", "reason": "not_in_evaluator_process"}
    with process.evaluator_process():
        dec.generate(inputs, tokenizer, 4, 8, _run_generation)
        assert dec.last_run["path"] == "gperf"
    assert (torch.get_num_threads(), det.fill_uninitialized_memory) == before


@torch.no_grad()
def test_prep_hoist_on_off_parity(setup):
    from fine_tuning.evaluation.evaluate import _run_generation
    from fine_tuning.gperf import process
    from fine_tuning.gperf.backend import GPerfDecoder

    model, tokenizer, prompts = setup
    inputs = encode(tokenizer, model, prompts["gsm8k"][:16])
    with process.evaluator_process():
        off = GPerfDecoder(model, strict=True, prep=False)
        on = GPerfDecoder(model, strict=True)
        ref = off.generate(inputs, tokenizer, 4, 96, _run_generation).sequences
        assert off.last_run["prep"] is None
        assert torch.equal(on.generate(inputs, tokenizer, 4, 96, _run_generation).sequences, ref)
        it = on.last_run["iterations"]
        assert on.last_run["accounting_ok"] and on.last_run["prep"]["discarded"] == 1
        assert on.last_run["prep"]["rotary_used"] == it - 1
        lo = _logits(model, lambda: off.generate(inputs, tokenizer, 4, 5, _run_generation))
        ln = _logits(model, lambda: on.generate(inputs, tokenizer, 4, 5, _run_generation))
    assert all(bits(a, b) == 0 for a, b in zip(lo[0], ln[0], strict=True)) and torch.equal(lo[1], ln[1])


@torch.no_grad()
def test_in_place_support_edit_invalidates_captured_graphs(setup):
    from fine_tuning.evaluation.evaluate import _run_generation
    from fine_tuning.gperf import process
    from fine_tuning.gperf.backend import GPerfDecoder

    model, tokenizer, prompts = setup
    inputs = encode(tokenizer, model, prompts["AddSub"][:8])
    with process.evaluator_process():
        dec = GPerfDecoder(model)
        ref = dec.generate(inputs, tokenizer, 4, 16, _run_generation).sequences  # captures the 32-row bank
        s = model.model.layers[0].mlp.gate_proj.graft_support
        s.copy_(s.clone())  # same values, new version: the captured layer-0 graphs must not replay
        assert torch.equal(dec.generate(inputs, tokenizer, 4, 16, _run_generation).sequences, ref)
        assert dec.last_run["t4_fallbacks"].get("state", 0) > 0 and not dec.last_run["accounting_ok"]

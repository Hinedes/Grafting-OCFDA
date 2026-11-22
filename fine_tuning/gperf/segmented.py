"""T4 block: segmented decode-layer CUDA graphs for an unchanged HF 4.48.3 Llama (G-PERF, opt-in).

One reversible scope; nothing persists after it exits. Ported from the validated G-PERF Pass-2 block
(segmented_decode.py sha256 ed47674a...); the only changes are the in-package state import, an optional
graph_factory (default: this module's _Graph) and decode_examples taking tokenized inputs.

Per decoder layer and per captured row count:
  SEG1 graph   input_layernorm -> q/k/v projections -> view/transpose -> RoPE
  eager middle DynamicCache.update -> attention resolved exactly as HF resolves it -> reshape
  SEG2 graph   o_proj -> residual add -> post_attention_layernorm -> MLP -> residual add
Every op and its order is transformers 4.48.3 LlamaDecoderLayer.forward / LlamaAttention.forward.
The graphs replace C's MLP graph bank (SEG2 contains the MLP); they never stack on it.

Contract (graph path; anything else runs the original layer forward and counts the reason):
- decode only: hidden_states [rows, 1, D] with a captured row count, same dtype/device/stride as
  captured, position embeddings with the captured signature;
- grad disabled, output_attentions False, current stream == capture stream;
- past_key_value is a DynamicCache whose slot for this layer already holds a tensor, so update()
  concatenates into a new tensor and no static graph buffer can enter the cache;
- the layer fingerprint equals the capture fingerprint: module identity and type, training flags,
  no hooks and no instance-level forward override on any captured submodule, storage identity of
  every parameter and buffer, the OCFDA MLP state of graph_mlp.graph_state, attention fields the
  segments read, and the deterministic-math settings. In-place writes to the same storage are
  visible on replay, as in C.
- SEG1 outputs are static storage consumed inside the same layer call. The returned layer output is
  a clone when own_outputs=True (the default): callers own it, as with C.
"""

from collections import Counter
from contextlib import ExitStack, contextmanager
import time
from unittest.mock import patch

import torch
from transformers.cache_utils import DynamicCache
from transformers.models.llama import modeling_llama
from transformers.models.llama.modeling_llama import LlamaDecoderLayer, LlamaMLP, apply_rotary_pos_emb

from . import state as graph_mlp
from .compat import global_hooks as _global_hooks

# Submodules whose code runs inside SEG1/SEG2. The attention module itself only contributes fields.
CAPTURED = ("input_layernorm", "self_attn", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
            "self_attn.o_proj", "post_attention_layernorm", "mlp", "mlp.gate_proj", "mlp.up_proj",
            "mlp.down_proj", "mlp.act_fn")
PROFILE_RANGES = False  # set by the profiling driver only


def _mark(name):
    return torch.profiler.record_function(name) if PROFILE_RANGES else _NULL


class _Null:
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


_NULL = _Null()


# ---- literal segments of transformers 4.48.3 -------------------------------------------------

def seg1(layer, hidden_states, cos, sin):
    attn = layer.self_attn
    hidden_states = layer.input_layernorm(hidden_states)
    input_shape = hidden_states.shape[:-1]
    hidden_shape = (*input_shape, -1, attn.head_dim)
    query_states = attn.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    key_states = attn.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    value_states = attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
    query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
    return query_states, key_states, value_states


def resolve_attention(attn, kwargs):
    """LlamaAttention.forward's dispatch, evaluated at call time (so registry patches apply)."""
    interface = modeling_llama.eager_attention_forward
    if attn.config._attn_implementation != "eager":
        if attn.config._attn_implementation == "sdpa" and kwargs.get("output_attentions", False):
            pass  # HF warns and falls back to eager; the graph path never takes output_attentions
        else:
            interface = modeling_llama.ALL_ATTENTION_FUNCTIONS[attn.config._attn_implementation]
    return interface


def attention_middle(layer, query_states, key_states, value_states, input_shape, cos, sin, cache,
                     cache_position, attention_mask, kwargs):
    attn = layer.self_attn
    cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
    key_states, value_states = cache.update(key_states, value_states, attn.layer_idx, cache_kwargs)
    interface = resolve_attention(attn, kwargs)
    attn_output, _ = interface(attn, query_states, key_states, value_states, attention_mask,
                               dropout=0.0 if not attn.training else attn.attention_dropout,
                               scaling=attn.scaling, **kwargs)
    return attn_output.reshape(*input_shape, -1).contiguous()


def seg2(layer, attn_output, residual):
    hidden_states = layer.self_attn.o_proj(attn_output)
    hidden_states = residual + hidden_states
    residual = hidden_states
    hidden_states = layer.post_attention_layernorm(hidden_states)
    hidden_states = layer.mlp(hidden_states)
    return residual + hidden_states


# ---- state contract ------------------------------------------------------------------------

def _storage(t):
    return None if t is None else (id(t), t.data_ptr(), t.device, t.dtype, tuple(t.shape), t.stride())


def _resolve(layer, path):
    m = layer
    for part in path.split("."):
        m = getattr(m, part, None)
        if m is None:
            return None
    return m


def fingerprint(layer):
    """Hashable state the captured segments depend on, or None if the layer is not capturable."""
    if type(layer) is not LlamaDecoderLayer or layer.training or type(layer.mlp) is not LlamaMLP:
        return None
    mlp_state = graph_mlp.graph_state(layer.mlp)  # OCFDA flags, Graft storage, act_fn, math mode
    if mlp_state is None:
        return None
    state = [mlp_state]
    for path in CAPTURED:
        m = _resolve(layer, path)
        if (m is None or m.training or m._forward_hooks or m._forward_pre_hooks
                or "forward" in m.__dict__):
            return None
        state.append((path, id(m), type(m),
                      tuple((n, _storage(p)) for n, p in m._parameters.items()),
                      tuple((n, _storage(b)) for n, b in m._buffers.items())))
    attn = layer.self_attn
    state.append((attn.layer_idx, attn.head_dim, attn.scaling, attn.config._attn_implementation,
                  layer.input_layernorm.variance_epsilon, layer.post_attention_layernorm.variance_epsilon))
    return tuple(state)


def cache_slot_ready(cache, layer_idx):
    return (type(cache) is DynamicCache and len(cache.key_cache) > layer_idx
            and isinstance(cache.key_cache[layer_idx], torch.Tensor)
            and isinstance(cache.value_cache[layer_idx], torch.Tensor))


def _sig(t):
    return (tuple(t.shape), t.stride(), t.dtype, t.device)


# ---- graphs --------------------------------------------------------------------------------

class _Graph:
    """One captured function (graph_mlp.py pattern): static inputs, side-stream warm-up, private pool."""

    def __init__(self, fn, examples, stream, capture_stream=None):
        self.static = [t.clone() for t in examples]
        # Each capture side stream gets its own cuBLAS workspace (CUBLAS_WORKSPACE_CONFIG), which the
        # graph keeps referencing. capture_stream shares one stream (one workspace) across graphs;
        # safe because replays are serialized on the replay stream.
        warm = capture_stream if capture_stream is not None else torch.cuda.Stream(device=examples[0].device)
        warm.wait_stream(stream)
        with torch.cuda.stream(warm):
            for _ in range(3):
                fn(*self.static)
        stream.wait_stream(warm)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=warm):
            self.out = fn(*self.static)
        self.replays = 0

    def __call__(self, *args):
        for s, a in zip(self.static, args, strict=True):
            s.copy_(a)
        self.graph.replay()
        self.replays += 1
        return self.out


class LayerGraphs:
    """SEG1 and SEG2 graphs of one layer for one row count."""

    def __init__(self, layer, hidden, cos, sin, capture_stream=None, graph_factory=None):
        if (hidden.ndim != 3 or hidden.shape[1] != 1 or not hidden.is_cuda or hidden.dtype != torch.bfloat16
                or not hidden.is_contiguous() or torch.is_grad_enabled()
                or not torch.are_deterministic_algorithms_enabled() or torch.is_autocast_enabled("cuda")):
            raise ValueError("capture needs contiguous CUDA BF16 [rows,1,D], no grad, deterministic math")
        self.state = fingerprint(layer)
        if self.state is None or any(getattr(layer.mlp, n).fast_path or not getattr(layer.mlp, n).graft_enabled
                                     for n in graph_mlp.PROJECTIONS):
            raise ValueError("capture needs an unpatched eval layer with the attached deterministic Graft path")
        self.keepalive = tuple(layer.parameters()) + tuple(layer.buffers())
        self.stream = torch.cuda.current_stream(hidden.device)
        self.signature = (_sig(hidden), _sig(cos), _sig(sin))
        make = graph_factory if graph_factory is not None else _Graph
        self.g1 = make(lambda h, c, s: seg1(layer, h, c, s), [hidden, cos, sin], self.stream, capture_stream)
        self.g2 = make(lambda a, r: seg2(layer, a, r), [hidden, hidden], self.stream, capture_stream)


class SegmentedDecode:
    """Bank of per-layer segment graphs keyed by row count, plus a reversible forward scope."""

    def __init__(self, model, own_outputs=True, capture_stream=None):
        self.model = model
        self.capture_stream = capture_stream
        self.layers = list(model.model.layers)
        self.own_outputs = own_outputs
        self.graphs = {}  # rows -> [LayerGraphs] * n_layers
        self.fallbacks = Counter()
        self.active = False
        self.allowed = None

    @torch.no_grad()
    def capture(self, examples, graph_factory=None):
        """examples: per layer (hidden, cos, sin) from one real decode step; returns setup cost.

        graph_factory(fn, examples, stream, capture_stream) builds each graph (default _Graph; see graph_pool).
        """
        if self.active:
            raise RuntimeError("capture outside the scope (layers must run their original forward)")
        rows = examples[0][0].shape[0]
        if rows in self.graphs:
            raise ValueError(f"rows {rows} already captured")
        torch.cuda.synchronize()
        before = _memory()
        start = time.perf_counter()
        bank = [LayerGraphs(layer, *ex, capture_stream=self.capture_stream, graph_factory=graph_factory)
                for layer, ex in zip(self.layers, examples, strict=True)]
        torch.cuda.synchronize()
        self.graphs[rows] = bank
        return {"rows": rows, "graphs": 2 * len(bank), "seconds": time.perf_counter() - start,
                "before": before, "after": _memory()}

    def replays(self, rows=None):
        banks = self.graphs.values() if rows is None else [self.graphs.get(rows, [])]
        return sum(g.g2.replays for bank in banks for g in bank)

    def release(self):
        if self.active:
            raise RuntimeError("release outside the scope")
        self.graphs.clear()

    @contextmanager
    def scope(self, rows=None):
        """Route every decoder layer through the block; rows limits which captured banks may replay."""
        if self.active:
            raise RuntimeError("scope is not reentrant")
        with ExitStack() as stack:
            for i, layer in enumerate(self.layers):
                stack.enter_context(patch.object(layer, "forward", self._forward(i, layer, layer.forward)))
            self.active, self.allowed = True, None if rows is None else set(rows)
            try:
                yield self
            finally:
                self.active, self.allowed = False, None

    def _forward(self, i, layer, eager):
        def forward(hidden_states, attention_mask=None, position_ids=None, past_key_value=None,
                    output_attentions=False, use_cache=False, cache_position=None, position_embeddings=None,
                    **kwargs):
            reason, g = self._eligible(i, layer, hidden_states, past_key_value, output_attentions,
                                       position_embeddings)
            if reason is not None:
                self.fallbacks[reason] += 1
                return eager(hidden_states, attention_mask=attention_mask, position_ids=position_ids,
                             past_key_value=past_key_value, output_attentions=output_attentions,
                             use_cache=use_cache, cache_position=cache_position,
                             position_embeddings=position_embeddings, **kwargs)
            cos, sin = position_embeddings
            residual = hidden_states
            with _mark("gp/t4_seg1"):
                q, k, v = g.g1(hidden_states, cos, sin)
            # LlamaAttention.forward passes everything except its named parameters on to attention.
            attn_kwargs = {"position_ids": position_ids, "output_attentions": output_attentions,
                           "use_cache": use_cache, **kwargs}
            with _mark("gp/t4_middle"):
                attn = attention_middle(layer, q, k, v, hidden_states.shape[:-1], cos, sin, past_key_value,
                                        cache_position, attention_mask, attn_kwargs)
            with _mark("gp/t4_seg2"):
                out = g.g2(attn, residual)
                if self.own_outputs:
                    out = out.clone()
            return (out,)
        return forward

    def _eligible(self, i, layer, h, cache, output_attentions, position_embeddings):
        with _mark("gp/t4_guard"):
            if torch.is_grad_enabled():
                return "grad", None
            if _global_hooks():  # S2: registered mid-request; graph replay would skip them
                return "global_hooks", None
            if output_attentions:
                return "output_attentions", None
            if h.ndim != 3 or h.shape[1] != 1:
                return "not_decode", None
            rows = h.shape[0]
            bank = self.graphs.get(rows)
            if bank is None or (self.allowed is not None and rows not in self.allowed):
                return "uncaptured_rows", None
            g = bank[i]
            if position_embeddings is None:
                return "no_position_embeddings", None
            cos, sin = position_embeddings
            if (_sig(h), _sig(cos), _sig(sin)) != g.signature:
                return "input_signature", None
            if torch.cuda.current_stream(h.device) != g.stream:
                return "stream", None
            if not cache_slot_ready(cache, layer.self_attn.layer_idx):
                return "cache_slot", None
            if fingerprint(layer) != g.state:
                return "state", None
            return None, g


def _memory():
    return {k: getattr(torch.cuda, k)() / 2**20 for k in ("memory_allocated", "memory_reserved")}


@torch.no_grad()
def decode_examples(model, tokenizer, inputs, run_generation, beams, step=1):
    """Per-layer (hidden, cos, sin) clones from decode step `step` of a short real generation."""
    out = [None] * len(model.model.layers)
    seen = {"step": 0}

    def make(i):
        def pre(_m, args, kwargs):
            h = args[0] if args else kwargs["hidden_states"]
            if h.shape[1] != 1:
                return None
            if i == 0:
                seen["step"] += 1
            if seen["step"] == step and out[i] is None:
                cos, sin = kwargs["position_embeddings"]
                out[i] = (h.detach().clone(), cos.detach().clone(), sin.detach().clone())
            return None
        return pre

    handles = [layer.register_forward_pre_hook(make(i), with_kwargs=True)
               for i, layer in enumerate(model.model.layers)]
    try:
        run_generation(model, inputs, tokenizer, beams, step + 1)
    finally:
        for hd in handles:
            hd.remove()
    assert all(x is not None for x in out), "decode step not reached"
    torch.cuda.synchronize()
    return out

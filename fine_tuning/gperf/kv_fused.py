"""K/V block (G-PERF, opt-in; ported verbatim from the validated Pass-2 kv_fused.py 8d56a642...): lazy beam reorder fused into the next K/V append (HF 4.48.3 DynamicCache).

Original per decode step and layer (two full traversals and materializations of the cache):
    reorder_cache:  K = K.index_select(0, beam_idx)            (after the beam decision, 32 dispatches)
    update:         K = torch.cat([K, k_new], dim=-2)            (inside the next forward)
Fused (one traversal, inside the forward):
    reorder_cache:  record beam_idx as pending; no kernels
    update:         out = empty(B, H, L+n, D); index_select(K, 0, beam_idx, out=out[:, :, :L]); out[:, :, L:] = k_new
The result has the same values, shape, dtype and (contiguous) layout as index_select followed by cat.
Contract:
  - applies only to non-empty slots present at reorder time; anything else runs the original update;
  - a second reorder before every pending layer has been updated first materializes the pending one exactly;
  - after _beam_search returns, a still-pending reorder is materialized, so a returned cache is identical;
  - check=True also computes the original result for every fused update and compares bitwise.
Installed by scope(model): class-level patch of DynamicCache.reorder_cache/update (type stays DynamicCache).
"""

from collections import Counter
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import torch
from transformers.cache_utils import DynamicCache

ORIGINAL_UPDATE = DynamicCache.update
ORIGINAL_REORDER = DynamicCache.reorder_cache
STATS = Counter()
CHECK = {"on": False}


def gather_append(old, idx, new):
    B, H, L, D = old.shape
    out = old.new_empty((idx.shape[0], H, L + new.shape[-2], D))
    torch.index_select(old, 0, idx, out=out[:, :, :L])
    out[:, :, L:].copy_(new)
    return out


def materialize(cache):
    pend = getattr(cache, "_gp_pending", None)
    if pend is None:
        return
    idx, layers = pend
    cache._gp_pending = None
    for i in sorted(layers):  # exactly DynamicCache.reorder_cache, for the layers not yet consumed
        dev = cache.key_cache[i].device
        cache.key_cache[i] = cache.key_cache[i].index_select(0, idx.to(dev))
        dev = cache.value_cache[i].device
        cache.value_cache[i] = cache.value_cache[i].index_select(0, idx.to(dev))
    STATS["materialized_layers"] += len(layers)


def lazy_reorder(self, beam_idx):
    materialize(self)
    layers = {i for i in range(len(self.key_cache))
              if isinstance(self.key_cache[i], torch.Tensor) and isinstance(self.value_cache[i], torch.Tensor)}
    self._gp_pending = (beam_idx, layers)
    STATS["deferred"] += 1


def fused_update(self, key_states, value_states, layer_idx, cache_kwargs=None):
    pend = getattr(self, "_gp_pending", None)
    if pend is None or key_states is None or layer_idx not in pend[1]:
        if pend is not None:
            STATS["original_while_pending"] += 1
        return ORIGINAL_UPDATE(self, key_states, value_states, layer_idx, cache_kwargs)
    idx, layers = pend
    if layer_idx == 0:  # DynamicCache.update bookkeeping
        self._seen_tokens += key_states.shape[-2]
    K, V = self.key_cache[layer_idx], self.value_cache[layer_idx]
    k = gather_append(K, idx.to(K.device), key_states)
    v = gather_append(V, idx.to(V.device), value_states)
    if CHECK["on"]:
        rk = torch.cat([K.index_select(0, idx.to(K.device)), key_states], dim=-2)
        rv = torch.cat([V.index_select(0, idx.to(V.device)), value_states], dim=-2)
        ok = (rk.shape == k.shape and rk.stride() == k.stride() and torch.equal(rk, k)
              and rv.shape == v.shape and rv.stride() == v.stride() and torch.equal(rv, v))
        STATS["verified"] += 1
        if not ok:
            raise AssertionError(f"fused K/V update diverged at layer {layer_idx}")
    self.key_cache[layer_idx], self.value_cache[layer_idx] = k, v
    layers.discard(layer_idx)
    if not layers:
        self._gp_pending = None
    STATS["fused"] += 1
    return k, v


@contextmanager
def scope(model, check=False):
    search = model._beam_search

    def beam_search(*a, **kw):
        out = search(*a, **kw)
        cache = getattr(out, "past_key_values", None)
        if isinstance(cache, DynamicCache):
            materialize(cache)
        cache = kw.get("past_key_values")
        if isinstance(cache, DynamicCache):
            materialize(cache)
        return out

    with ExitStack() as st:
        st.enter_context(patch.object(DynamicCache, "reorder_cache", lazy_reorder))
        st.enter_context(patch.object(DynamicCache, "update", fused_update))
        st.enter_context(patch.object(model, "_beam_search", beam_search))
        st.enter_context(patch.dict(CHECK, {"on": check}))
        yield STATS

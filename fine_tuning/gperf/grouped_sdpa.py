"""T5 block (G-PERF, opt-in; ported verbatim from the validated Pass-2 grouped_sdpa.py 7c15b584...): zero-copy grouped decode SDPA for q_len == 1 (runtime patch only).

The function below is copied verbatim from frontier-20261122/t5/src/t5_run.py (sha256 91682eb2...).
scope() must be entered OUTSIDE probe_decode.chunk_run: attention_scope captures registry["sdpa"]
when it starts and forwards to it.
"""
from contextlib import contextmanager
from unittest.mock import patch

import torch
import torch.nn.functional as F
from transformers.integrations.sdpa_attention import repeat_kv
from transformers.models.llama import modeling_llama

STATS = {"calls": 0, "grouped": 0}


def grouped_sdpa_attention_forward(module, query, key, value, attention_mask, dropout=0.0, scaling=None,
                                   is_causal=None, **kwargs):
    # Literal copy of transformers 4.48.3 integrations/sdpa_attention.py::sdpa_attention_forward.
    # One change: for decode (q_len == 1) the 8 native KV heads are not repeated. The 4 query heads of
    # each KV group (head h = kv*4 + r) are regrouped into the query-length dim, and the output is
    # reshaped back to [B, 32, 1, D]. Prefill (q_len > 1) takes the unchanged repeat_kv path.
    STATS["calls"] += 1
    bsz, heads, q_len, head_dim = query.shape
    groups = getattr(module, "num_key_value_groups", 1)
    grouped = q_len == 1 and groups > 1 and key.shape[1] * groups == heads
    if grouped:
        STATS["grouped"] += 1
    if hasattr(module, "num_key_value_groups") and not grouped:
        key = repeat_kv(key, module.num_key_value_groups)
        value = repeat_kv(value, module.num_key_value_groups)

    causal_mask = attention_mask
    if attention_mask is not None:
        causal_mask = causal_mask[:, :, :, : key.shape[-2]]

    query = query.contiguous()
    key = key.contiguous()
    value = value.contiguous()

    # is_causal must be decided from the ORIGINAL q_len (1 for decode), before the regroup changes shape.
    if is_causal is None:
        is_causal = causal_mask is None and q_len > 1

    if torch.jit.is_tracing() and isinstance(is_causal, torch.Tensor):
        is_causal = is_causal.item()

    if grouped:
        query = query.reshape(bsz, key.shape[1], groups, head_dim).contiguous()

    attn_output = torch.nn.functional.scaled_dot_product_attention(
        query,
        key,
        value,
        attn_mask=causal_mask,
        dropout_p=dropout,
        scale=scaling,
        is_causal=is_causal,
    )
    if grouped:
        attn_output = attn_output.reshape(bsz, heads, q_len, head_dim)
    attn_output = attn_output.transpose(1, 2).contiguous()

    return attn_output, None


GROUPED = {"sdpa": grouped_sdpa_attention_forward}


@contextmanager
def scope():
    with patch.dict(modeling_llama.ALL_ATTENTION_FUNCTIONS, GROUPED):
        assert modeling_llama.ALL_ATTENTION_FUNCTIONS["sdpa"] is grouped_sdpa_attention_forward
        yield
    assert modeling_llama.ALL_ATTENTION_FUNCTIONS["sdpa"] is not grouped_sdpa_attention_forward


def reset():
    STATS["calls"] = STATS["grouped"] = 0

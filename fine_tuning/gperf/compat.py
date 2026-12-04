"""Validated-environment and request checks for the G-PERF backend.

Anything outside the validated envelope returns a reason, and the backend then runs the unmodified reference
path instead of an unverified optimization. The envelope is what the G-PERF gates and the 120-prompt cohort
validation covered: torch 2.11.x (CUDA), transformers 4.48.3, compute capability 12.0, Triton available,
Llama 16 layers / 32 query heads / 8 KV heads / head_dim 64 with SDPA, BF16, every MLP projection an attached
OCFDALinear on the deterministic (non-fast) path with a contiguous support, the model's own forward (inside
lifecycle.evaluation_view: its class forward, exposed in place of Accelerate's wrapper), no forward hooks or instance
forward overrides on any module, decoder layers the segmented capture contract accepts, eval mode, beam search with
4 beams over 32 or 64 rows, at most 256 new tokens, a left-padded 2-D 0/1 mask, padded prompts of at most
MAX_PROMPT_TOKENS, inside process.evaluator_process(), one G-PERF generation at a time per process. Library functions
that blocks copy or depend on are pinned by source fingerprint (sha256 of the dedented, right-stripped
inspect.getsource text; a function wrapped by anything but HF's own @torch.no_grad() mismatches, since getsource
would read through the wrapper).
"""

import hashlib
import inspect
import textwrap

import torch
import transformers

from . import process

TORCH_PREFIX = "2.11."
TRANSFORMERS = "4.48.3"
CAPABILITY = (12, 0)
BEAMS = 4
ROWS = (32, 64)
MAX_NEW_TOKENS = 256
MAX_PROMPT_TOKENS = 172  # longest padded prompt in the frozen 120-prompt validation cohort
LLAMA = {"num_hidden_layers": 16, "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 64}

FINGERPRINTS = {
    "GenerationMixin.prepare_inputs_for_generation": "2febca8cdad43750abe40efc60f500100f2a322f1149c5d830d1e30e4a5cc2ce",
    "GenerationMixin._update_model_kwargs_for_generation": "368a391ed9edd32165944d57fa0f93a53e569fa4c121560669d9883bbd2540bf",
    "GenerationMixin._get_initial_cache_position": "35b22a47af8463a62fffaaeca1572cf1fbfb9c4cdd20fa629af783d23c9ef6a0",
    "GenerationMixin._beam_search": "99e7902f524718be5ffd2655fc6c4793ad7b406410f521de79293c64242044e7",
    "DynamicCache.update": "d100118ef05385d3546f4e6cc5c256d5fe3dfad7e45bdfe2a1957417158106ad",
    "Cache.reorder_cache": "b9295b8b824a6703ed9cf31b617c1259d89e938b9611b0632e8405a83d65b0fb",
    "LlamaAttention.forward": "54c3acc24dc6264336d2449d7de65b3b086313a378121be693afb49e4b165c9f",
    "LlamaDecoderLayer.forward": "5f267340cd7547b2d86c43e2fe84715e22b5e744c638a53f51716d3f73d97ab8",
    "sdpa_attention_forward": "e05305ddaef45b6693617b2c5246202d102f23f51ad599defe993cab144058df",
    "AttentionMaskConverter._ignore_causal_mask_sdpa": "24d8d528c7982d3f057f79c372b5669a41a30ad2bf8d2412ef691cb57cab7b76",
    "StoppingCriteriaList.__call__": "1ab96941fb0ae84fd2626dc7639eea1fee3fd4ca8bc4788c8db1ac879d37c143",
    "BeamSearchScorer.process": "5d5d5ba09f8bd2b41cd132a27ef57c723f5d0de5d03f44cdd6c0dd3d1094dbc2",
    "OCFDALinear.forward": "97aa16bb7b464785f8f0da29f99fb5bf1416eb76d21d177215feb5b996456a06",
}


_DECORATORS = (torch.no_grad()(lambda: None).__code__,)  # HF's own @torch.no_grad() (LlamaRotaryEmbedding.forward)


def source_sha(obj):
    f = obj
    while hasattr(f, "__wrapped__"):  # getsource unwraps: a functools.wraps patch would hash as the function it wraps
        if getattr(f, "__code__", None) not in _DECORATORS:
            raise TypeError(f"{getattr(obj, '__qualname__', obj)} is wrapped by an unvalidated decorator")
        f = f.__wrapped__
    return hashlib.sha256(textwrap.dedent(inspect.getsource(obj)).rstrip().encode()).hexdigest()


def _targets():
    from transformers.cache_utils import Cache, DynamicCache
    from transformers.generation.beam_search import BeamSearchScorer
    from transformers.generation.stopping_criteria import StoppingCriteriaList
    from transformers.generation.utils import GenerationMixin
    from transformers.integrations.sdpa_attention import sdpa_attention_forward
    from transformers.modeling_attn_mask_utils import AttentionMaskConverter
    from transformers.models.llama.modeling_llama import LlamaAttention, LlamaDecoderLayer

    from fine_tuning.graft.ocfda import OCFDALinear

    return {
        "GenerationMixin.prepare_inputs_for_generation": GenerationMixin.prepare_inputs_for_generation,
        "GenerationMixin._update_model_kwargs_for_generation": GenerationMixin._update_model_kwargs_for_generation,
        "GenerationMixin._get_initial_cache_position": GenerationMixin._get_initial_cache_position,
        "GenerationMixin._beam_search": GenerationMixin._beam_search,
        "DynamicCache.update": DynamicCache.update,
        "Cache.reorder_cache": Cache.reorder_cache,
        "LlamaAttention.forward": LlamaAttention.forward,
        "LlamaDecoderLayer.forward": LlamaDecoderLayer.forward,
        "sdpa_attention_forward": sdpa_attention_forward,
        "AttentionMaskConverter._ignore_causal_mask_sdpa": AttentionMaskConverter._ignore_causal_mask_sdpa,
        "StoppingCriteriaList.__call__": StoppingCriteriaList.__call__,
        "BeamSearchScorer.process": BeamSearchScorer.process,
        "OCFDALinear.forward": OCFDALinear.forward,
    }


def fingerprint_mismatches():
    """Names whose current source differs from the validated one. Checked on every request (not cached), so a
    runtime monkeypatch of a pinned library function made after an earlier request is still detected."""
    bad = []
    for name, obj in _targets().items():
        try:
            if source_sha(obj) != FINGERPRINTS[name]:
                bad.append(name)
        except (OSError, TypeError):
            bad.append(name)
    return tuple(bad)


def environment_reason():
    if not torch.__version__.startswith(TORCH_PREFIX):
        return f"torch_version:{torch.__version__}"
    if transformers.__version__ != TRANSFORMERS:
        return f"transformers_version:{transformers.__version__}"
    if not torch.cuda.is_available():
        return "no_cuda"
    if torch.cuda.get_device_capability() != CAPABILITY:
        return f"device_capability:{torch.cuda.get_device_capability()}"
    from . import graft_colwrite

    if graft_colwrite.triton is None:
        return "no_triton"
    bad = fingerprint_mismatches()
    if bad:
        return "source_changed:" + ",".join(bad)
    return None


def global_hooks():
    """S2: global module forward hooks would silently not run for submodules replayed inside a graph."""
    from torch.nn.modules import module

    return bool(module._global_forward_hooks or module._global_forward_pre_hooks)


def mask_reason(ids, mask):
    """The validated input layout: a 2-D 0/1 integer or bool mask of the ids' shape, left padding only (each row
    zeros then ones, last position attended), padded prompt length within the validation cohort."""
    if mask.dim() != 2 or tuple(mask.shape) != tuple(ids.shape):
        return "mask_shape"
    if mask.dtype not in (torch.long, torch.int32, torch.bool):
        return "mask_dtype"
    if ids.shape[1] > MAX_PROMPT_TOKENS:
        return "prompt_length"
    m = mask.to("cpu", torch.long)
    if not bool(((m == 0) | (m == 1)).all()) or not bool((m[:, 1:] >= m[:, :-1]).all()) or not bool(m[:, -1].all()):
        return "mask_layout"
    return None


def request_reason(model, inputs, num_beams, max_new_tokens):
    from fine_tuning.graft.ocfda import OCFDALinear

    if not process.active():
        return "not_in_evaluator_process"
    if not torch.are_deterministic_algorithms_enabled() or torch.utils.deterministic.fill_uninitialized_memory:
        return "process_settings"
    if global_hooks():
        return "global_hooks"
    if torch.is_autocast_enabled("cuda"):
        return "autocast"
    if type(model).__name__ != "LlamaForCausalLM" or model.training:
        return "model"
    fwd = vars(model).get("forward")  # inside lifecycle.evaluation_view: the model's own forward, bound to it
    if fwd is not None and (getattr(fwd, "__self__", None) is not model
                            or getattr(fwd, "__func__", None) is not type(model).forward):
        return "model_forward"  # a wrapper G-PERF would run its blocks under (Accelerate's autocast, or unknown)
    cfg = model.config
    if cfg._attn_implementation != "sdpa" or any(getattr(cfg, k, None) != v for k, v in LLAMA.items()):
        return "model_config"
    if model.dtype != torch.bfloat16:
        return "dtype"
    for layer in model.model.layers:
        for name in ("gate_proj", "up_proj", "down_proj"):
            p = getattr(layer.mlp, name)
            if (type(p) is not OCFDALinear or not p.graft_enabled or p.fast_path
                    or not p.graft_support.is_contiguous()):  # the validated envelope: contiguous supports only
                return "graft_state"
    from .segmented import fingerprint  # the capture contract itself (hooks, forward overrides, modes, types)

    if any(fingerprint(layer) is None for layer in model.model.layers):
        return "layer_state"
    for m in model.modules():  # the capture's extra generation would run these once more than reference does
        if m._forward_hooks or m._forward_pre_hooks:
            return "module_hooks"
        if m is not model and "forward" in vars(m):
            return "module_forward"
    ids = inputs.get("input_ids")
    if ids is None or not ids.is_cuda or inputs.get("attention_mask") is None or "inputs_embeds" in inputs:
        return "inputs"
    if num_beams != BEAMS:
        return "num_beams"
    if ids.shape[0] * num_beams not in ROWS:
        return "rows"
    reason = mask_reason(ids, inputs["attention_mask"])
    if reason is not None:
        return reason
    if not 1 <= max_new_tokens <= MAX_NEW_TOKENS:
        return "max_new_tokens"
    return None

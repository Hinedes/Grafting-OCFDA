"""CPU-only check that the G-SELECT scorer matches real OCFDA delta gradients.

A tiny randomly initialised Llama is used. At zero Graft correction, the
autograd gradient of OCFDA's graft_delta parameters must equal the matching
host weight slices, and the scorer must equal the norms of those gradients.
"""

import copy
import sys
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import LlamaConfig, LlamaForCausalLM
from transformers.models.llama import modeling_llama

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fine_tuning.selection.objective import count_labels, mask_first_real_label
from fine_tuning.selection.importance_scorer import score_batches
from fine_tuning.graft.ocfda import OCFDA_PROJECTIONS, get_ocfda_model

HIDDEN = 16
INTERMEDIATE = 24
LAYERS = 2
K = 5
# Unsorted on purpose; aligned across projections within each layer.
SUPPORTS = {
    "0": {p: [7, 1, 20, 3, 12] for p in OCFDA_PROJECTIONS},
    "1": {p: [0, 23, 5, 9, 14] for p in OCFDA_PROJECTIONS},
}
# Left-padded (pad id 0); real-token counts differ per row and per batch.
RAW_BATCHES = [
    [[0, 0, 0, 5, 9, 12, 33], [7, 1, 2, 3, 4, 5, 6]],
    [[0, 0, 0, 0, 21, 50, 2], [0, 30, 31, 32, 33, 34, 35]],
]
# score_batches casts grads to float32 and returns float32 scores.
F32_RTOL, F32_ATOL = 1e-6, 1e-7


def make_batch(rows):
    input_ids = torch.tensor(rows, dtype=torch.long)
    mask = (input_ids != 0).long()
    labels = input_ids.clone()
    labels[mask == 0] = -100
    labels = mask_first_real_label(labels, mask)
    return {"input_ids": input_ids, "attention_mask": mask, "labels": labels}


def build_host():
    config = LlamaConfig(
        vocab_size=64,
        hidden_size=HIDDEN,
        intermediate_size=INTERMEDIATE,
        num_hidden_layers=LAYERS,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        # eager gives NaN on left-padded rows in float64 (softmax upcasts the mask min to -inf); sdpa does not.
        attn_implementation="sdpa",
        tie_word_embeddings=False,
    )
    torch.manual_seed(0)
    return LlamaForCausalLM(config).double().eval()


def attach_ocfda(host):
    model = get_ocfda_model(
        copy.deepcopy(host),
        geometry="aligned",
        support_seed=None,
        k=K,
        supports=SUPPORTS,
        verify_supports_against_seed=False,
    )
    return model.double()


def wrappers(model):
    return {
        (layer, proj): getattr(model.model.layers[layer].mlp, proj)
        for layer in range(LAYERS)
        for proj in OCFDA_PROJECTIONS
    }


def loss_for(model, batch, total=None):
    return model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        labels=batch["labels"],
        num_items_in_batch=total,
    ).loss


def objective(model, batches, total):
    """J = sum_b loss_b(num_items_in_batch=total), the global token mean."""
    loss = 0.0
    for batch in batches:
        loss = loss + loss_for(model, batch, total)
    return loss


_ORIG_RMS_FORWARD = modeling_llama.LlamaRMSNorm.forward


def _rms_norm_float64(self, hidden_states):
    # transformers' RMSNorm computes in float32 even for float64 models; that
    # rounding noise (~1e-9 in J) swamps finite differences at h=1e-6.
    variance = hidden_states.pow(2).mean(-1, keepdim=True)
    return self.weight * (hidden_states * torch.rsqrt(variance + self.variance_epsilon))


def setUpModule():
    modeling_llama.LlamaRMSNorm.forward = _rms_norm_float64


def tearDownModule():
    modeling_llama.LlamaRMSNorm.forward = _ORIG_RMS_FORWARD


def manual_sum(model, batch):
    """Float64 cross-entropy summed over shifted non-ignored labels."""
    hidden = model.model(
        input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]
    ).last_hidden_state
    logits = model.lm_head(hidden)[:, :-1]
    labels = batch["labels"][:, 1:]
    valid = labels != -100
    return F.cross_entropy(logits[valid], labels[valid], reduction="sum")


def objective64(model, batches, total):
    """Float64 twin of objective(): same global-mean normalisation, no float32 loss."""
    return sum(manual_sum(model, batch) for batch in batches) / total


def delta_grads(model, batches, total):
    model.zero_grad(set_to_none=True)
    objective(model, batches, total).backward()
    return {key: w.graft_delta.grad.detach().clone() for key, w in wrappers(model).items()}


def host_grads(host, batches, total):
    model = copy.deepcopy(host)
    for param in model.parameters():
        param.requires_grad_(True)
    objective(model, batches, total).backward()
    return {
        (layer, proj): getattr(model.model.layers[layer].mlp, proj).weight.grad.detach().clone()
        for layer in range(LAYERS)
        for proj in OCFDA_PROJECTIONS
    }


def scorer_norms(host_g, layer):
    """Per-channel sqrt(gate_row^2 + up_row^2 + down_col^2) from host weight grads."""
    gate = host_g[(layer, "gate_proj")]
    up = host_g[(layer, "up_proj")]
    down = host_g[(layer, "down_proj")]
    return (gate.pow(2).sum(dim=1) + up.pow(2).sum(dim=1) + down.pow(2).sum(dim=0)).sqrt()


class OcfdaCouplingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.host = build_host()
        cls.batches = [make_batch(rows) for rows in RAW_BATCHES]
        cls.total = sum(count_labels(b["labels"]) for b in cls.batches)
        cls.scores = score_batches(
            cls.host,
            cls.batches,
            num_layers=LAYERS,
            hidden_size=HIDDEN,
            intermediate_size=INTERMEDIATE,
            normalization="num_items_in_batch",
        ).scores

    def test_zero_graft_is_noop_with_float64_deltas(self):
        attached = attach_ocfda(self.host)
        for (layer, proj), w in wrappers(attached).items():
            self.assertEqual(w.graft_delta.dtype, torch.float64)
            shape = (HIDDEN, K) if proj == "down_proj" else (K, HIDDEN)
            self.assertEqual(tuple(w.graft_delta.shape), shape)
            self.assertEqual(int(torch.count_nonzero(w.graft_delta)), 0)
            expected = torch.tensor(sorted(SUPPORTS[str(layer)][proj]))
            self.assertTrue(torch.equal(w.graft_support, expected))
        trainable = [n for n, p in attached.named_parameters() if p.requires_grad]
        self.assertTrue(trainable and all("graft_delta" in n for n in trainable))
        with torch.no_grad():
            for batch in self.batches:
                torch.testing.assert_close(
                    attached(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits,
                    self.host(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits,
                    rtol=0,
                    atol=1e-12,
                )

    def test_scores_match_ocfda_delta_grads(self):
        attached = attach_ocfda(self.host)
        grads = delta_grads(attached, self.batches, self.total)
        actual, expected = [], []
        for layer in range(LAYERS):
            # graft_support is the index order the forward pass really uses (sorted).
            support = wrappers(attached)[(layer, "gate_proj")].graft_support.tolist()
            self.assertEqual(support, sorted(SUPPORTS[str(layer)]["gate_proj"]))
            for row, channel in enumerate(support):
                sq = (
                    grads[(layer, "gate_proj")][row].pow(2).sum()
                    + grads[(layer, "up_proj")][row].pow(2).sum()
                    + grads[(layer, "down_proj")][:, row].pow(2).sum()
                )
                expected.append(sq.sqrt())
                actual.append(self.scores[layer, channel].double())
        actual = torch.stack(actual)
        expected = torch.stack(expected)
        err = (actual - expected).abs()
        print(f"\n[coupling] support scores vs delta-grad norms: max abs {err.max():.3e}, "
              f"max rel {(err / expected).max():.3e}")
        torch.testing.assert_close(actual, expected, rtol=F32_RTOL, atol=F32_ATOL)

        # The scorer covers all channels, not only the supports.
        host_g = host_grads(self.host, self.batches, self.total)
        full = torch.stack([scorer_norms(host_g, layer) for layer in range(LAYERS)])
        full_err = (self.scores.double() - full).abs().max()
        print(f"[coupling] all-channel scores vs host-weight grad norms: max abs {full_err:.3e}")
        torch.testing.assert_close(self.scores.double(), full, rtol=F32_RTOL, atol=F32_ATOL)

    def test_signed_delta_grads_match_host_weight_slices(self):
        attached = attach_ocfda(self.host)
        dgrads = delta_grads(attached, self.batches, self.total)
        hgrads = host_grads(self.host, self.batches, self.total)
        max_abs = 0.0
        for layer in range(LAYERS):
            rows = wrappers(attached)[(layer, "gate_proj")].graft_support
            pairs = [
                (dgrads[(layer, "gate_proj")], hgrads[(layer, "gate_proj")][rows]),
                (dgrads[(layer, "up_proj")], hgrads[(layer, "up_proj")][rows]),
                (dgrads[(layer, "down_proj")], hgrads[(layer, "down_proj")][:, rows]),
            ]
            for got, want in pairs:
                self.assertGreater(float(got.abs().max()), 1e-6)
                max_abs = max(max_abs, float((got - want).abs().max()))
                torch.testing.assert_close(got, want, rtol=0, atol=1e-12)
        print(f"\n[coupling] signed delta grad vs host weight slice: max abs {max_abs:.3e}")

    def finite_difference(self, model, wrapper, index, h=1e-6):
        values = []
        with torch.no_grad():
            for sign in (1.0, -1.0):
                wrapper.graft_delta[index] = sign * h
                values.append(objective64(model, self.batches, self.total).item())
            wrapper.graft_delta[index] = 0.0
        return (values[0] - values[1]) / (2 * h)

    def test_finite_differences_match_delta_grads(self):
        attached = attach_ocfda(self.host)
        grads = delta_grads(attached, self.batches, self.total)
        wr = wrappers(attached)
        hidden_by_layer = {0: (0, 7, 15), 1: (3, 9, 12)}
        entries = []
        for layer in range(LAYERS):
            for proj in OCFDA_PROJECTIONS:
                for pos, hidden in zip((0, K // 2, K - 1), hidden_by_layer[layer]):
                    # gate/up delta is (k, hidden); down delta is (hidden, k).
                    index = (hidden, pos) if proj == "down_proj" else (pos, hidden)
                    entries.append((layer, proj, index))
        signs = set()
        max_err = 0.0
        for layer, proj, index in entries:
            grad = grads[(layer, proj)][index].item()
            fd = self.finite_difference(attached, wr[(layer, proj)], index)
            err = abs(fd - grad)
            max_err = max(max_err, err)
            self.assertGreater(abs(grad), 1e-6, msg=f"{layer} {proj} {index}")
            self.assertLessEqual(err, 1e-7 + 1e-5 * abs(grad), msg=f"{layer} {proj} {index}")
            signs.add(grad > 0)
        self.assertEqual(signs, {True, False})
        print(f"\n[coupling] {len(entries)} finite-difference checks: max abs err {max_err:.3e}")

    def test_objective_uses_global_token_mean(self):
        counts = [count_labels(b["labels"]) for b in self.batches]
        self.assertEqual(sum(counts), self.total)
        self.assertNotEqual(counts[0], counts[1])
        with torch.no_grad():
            j64 = objective64(self.host, self.batches, self.total).item()
            lib = objective(self.host, self.batches, self.total).item()
            naive = sum(loss_for(self.host, b).item() for b in self.batches)
            per_batch64 = [(manual_sum(self.host, b) / c).item() for b, c in zip(self.batches, counts)]
        token_weighted = sum(m * c for m, c in zip(per_batch64, counts)) / self.total
        print(f"\n[coupling] J64 {j64:.12f}, library(num_items) {lib:.12f}, "
              f"token-weighted {token_weighted:.12f}, naive per-batch sum {naive:.12f}")
        self.assertLessEqual(abs(j64 - token_weighted), 1e-12)
        # The library loss is float32 (ForCausalLMLoss upcasts), hence the 1e-6 tolerance.
        self.assertLessEqual(abs(lib - j64), 1e-6)
        self.assertGreater(abs(naive - lib) / abs(lib), 1e-3)


if __name__ == "__main__":
    unittest.main()

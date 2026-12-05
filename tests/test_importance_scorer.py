"""CPU-only tests for the G-SELECT scorer hooks, accumulation, and selection."""

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from transformers.loss.loss_utils import ForCausalLMLoss

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fine_tuning.selection.objective import count_labels, mask_first_real_label
from fine_tuning.selection.importance_scorer import (
    score_batches,
    select_supports,
    write_scoring_artifacts,
)


class TinyMlp(torch.nn.Module):
    def __init__(self, hidden, intermediate):
        super().__init__()
        self.gate_proj = torch.nn.Linear(hidden, intermediate, bias=False)
        self.up_proj = torch.nn.Linear(hidden, intermediate, bias=False)
        self.down_proj = torch.nn.Linear(intermediate, hidden, bias=False)


class TinyLayer(torch.nn.Module):
    def __init__(self, hidden, intermediate):
        super().__init__()
        self.mlp = TinyMlp(hidden, intermediate)

    def forward(self, x):
        mlp = self.mlp
        return x + mlp.down_proj(F.silu(mlp.gate_proj(x)) * mlp.up_proj(x))


class TinyCausal(torch.nn.Module):
    def __init__(self, vocab=12, hidden=4, intermediate=6, layers=2):
        super().__init__()
        self.vocab = vocab
        self.hidden = hidden
        self.intermediate = intermediate
        self.embed = torch.nn.Embedding(vocab, hidden)
        self.layers = torch.nn.ModuleList(
            [TinyLayer(hidden, intermediate) for _ in range(layers)]
        )
        self.head = torch.nn.Linear(hidden, vocab, bias=False)
        self.model = SimpleNamespace(layers=self.layers)
        self.config = SimpleNamespace(
            hidden_size=hidden, intermediate_size=intermediate
        )

    def get_input_embeddings(self):
        return self.embed

    def forward(self, input_ids, attention_mask=None, labels=None, num_items_in_batch=None):
        x = self.embed(input_ids)
        for layer in self.layers:
            x = layer(x)
        logits = self.head(x)
        loss = None
        if labels is not None:
            loss = ForCausalLMLoss(
                logits=logits,
                labels=labels,
                vocab_size=self.vocab,
                num_items_in_batch=num_items_in_batch,
            )
        return SimpleNamespace(logits=logits, loss=loss)


class WrapperModel(torch.nn.Module):
    """Delegates to a TinyCausal; subclasses change the forward contract."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner
        self.model = inner.model
        self.config = inner.config

    def get_input_embeddings(self):
        return self.inner.embed


class NoItemsKwargModel(WrapperModel):
    def forward(self, input_ids, attention_mask=None, labels=None, num_items_in_batch=None):
        if num_items_in_batch is not None:
            raise TypeError("num_items_in_batch not supported")
        return self.inner(input_ids, attention_mask=attention_mask, labels=labels)


class BackwardTypeErrorModel(WrapperModel):
    """Raises TypeError once, during backward, after earlier layers accumulated."""

    def __init__(self, inner):
        super().__init__(inner)
        self.armed = True
        inner.layers[0].register_forward_hook(self._arm_backward_error)

    def _arm_backward_error(self, module, inputs, output):
        def boom(grad):
            if self.armed:
                self.armed = False
                raise TypeError("backward failure")
        output.register_hook(boom)

    def forward(self, input_ids, attention_mask=None, labels=None, num_items_in_batch=None):
        return self.inner(
            input_ids, attention_mask=attention_mask, labels=labels,
            num_items_in_batch=num_items_in_batch,
        )


def make_batch(input_ids):
    mask = (input_ids != 0).long()
    labels = input_ids.clone()
    labels[mask == 0] = -100
    labels = mask_first_real_label(labels, mask)
    return {
        "input_ids": input_ids,
        "attention_mask": mask,
        "labels": labels,
    }


class ImportanceScorerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        self.model = TinyCausal()
        self.batches = [
            make_batch(
                torch.tensor(
                    [
                        [0, 0, 1, 4, 5, 2],
                        [0, 1, 6, 7, 2, 8],
                    ],
                    dtype=torch.long,
                )
            ),
            make_batch(
                torch.tensor(
                    [
                        [1, 9, 5, 2, 7, 3],
                        [0, 1, 4, 8, 2, 6],
                    ],
                    dtype=torch.long,
                )
            ),
        ]

    def test_scores_match_host_weight_gradients(self):
        result = score_batches(
            self.model,
            self.batches,
            num_layers=2,
            hidden_size=4,
            intermediate_size=6,
            normalization="num_items_in_batch",
        )
        total = sum(count_labels(batch["labels"]) for batch in self.batches)

        for layer in self.model.layers:
            for projection in ("gate_proj", "up_proj", "down_proj"):
                getattr(layer.mlp, projection).weight.requires_grad_(True)
        self.model.zero_grad(set_to_none=True)
        for batch in self.batches:
            output = self.model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
                num_items_in_batch=total,
            )
            output.loss.backward()
        expected = []
        for layer in self.model.layers:
            gate = layer.mlp.gate_proj.weight.grad
            up = layer.mlp.up_proj.weight.grad
            down = layer.mlp.down_proj.weight.grad
            expected.append(
                (
                    gate.pow(2).sum(dim=1)
                    + up.pow(2).sum(dim=1)
                    + down.pow(2).sum(dim=0)
                ).sqrt()
            )
        expected = torch.stack(expected)
        self.assertTrue(
            torch.allclose(result.scores, expected, atol=1e-5, rtol=1e-4),
            msg=f"max diff {(result.scores - expected).abs().max().item()}",
        )

    def test_manual_normalization_matches(self):
        auto = score_batches(
            self.model, self.batches, num_layers=2, hidden_size=4,
            intermediate_size=6, normalization="num_items_in_batch",
        )
        manual = score_batches(
            self.model, self.batches, num_layers=2, hidden_size=4,
            intermediate_size=6, normalization="manual",
        )
        self.assertTrue(torch.allclose(auto.scores, manual.scores, atol=1e-6))

    def test_select_supports_tie_break(self):
        scores = torch.tensor(
            [
                [3.0, 2.0, 2.0, 0.0, 0.0, 0.0],
                [5.0, 4.0, 3.0, 2.0, 1.0, 0.0],
            ]
        )
        payload = select_supports(
            scores, num_layers=2, hidden_size=4, intermediate_size=6, k=2
        )
        self.assertEqual(payload["supports"]["0"]["gate_proj"], [0, 1])
        self.assertEqual(payload["supports"]["1"]["gate_proj"], [0, 1])
        self.assertEqual(payload["supports"]["0"]["up_proj"], [0, 1])

    def test_select_supports_rejects_non_finite(self):
        for bad in (float("nan"), float("inf")):
            with self.subTest(bad=bad):
                scores = torch.tensor(
                    [
                        [3.0, 2.0, 1.0, 0.0, 0.0, 0.0],
                        [5.0, 4.0, 3.0, 2.0, 1.0, 0.0],
                    ]
                )
                scores[1, 2] = bad
                with self.assertRaisesRegex(ValueError, "non-finite"):
                    select_supports(
                        scores, num_layers=2, hidden_size=4, intermediate_size=6, k=2
                    )

    def test_score_batches_rejects_non_finite_scores(self):
        with torch.no_grad():
            self.model.layers[0].mlp.gate_proj.weight[0, 0] = float("inf")
        with self.assertRaisesRegex(RuntimeError, "non-finite"):
            score_batches(
                self.model, self.batches, num_layers=2, hidden_size=4,
                intermediate_size=6, normalization="manual",
            )

    def test_type_error_in_forward_uses_fallback_once_per_batch(self):
        fallback = score_batches(
            NoItemsKwargModel(self.model), self.batches, num_layers=2, hidden_size=4,
            intermediate_size=6, normalization="num_items_in_batch",
        )
        manual = score_batches(
            self.model, self.batches, num_layers=2, hidden_size=4,
            intermediate_size=6, normalization="manual",
        )
        self.assertTrue(fallback.fallback_used)
        self.assertTrue(torch.allclose(fallback.scores, manual.scores, atol=1e-6))

    def test_type_error_in_backward_is_not_swallowed(self):
        with self.assertRaises(TypeError):
            score_batches(
                BackwardTypeErrorModel(self.model), self.batches, num_layers=2,
                hidden_size=4, intermediate_size=6,
                normalization="num_items_in_batch",
            )

    def test_artifacts_hashes(self):
        result = score_batches(
            self.model, self.batches, num_layers=2, hidden_size=4,
            intermediate_size=6, normalization="num_items_in_batch",
        )
        payload = select_supports(
            result.scores, num_layers=2, hidden_size=4, intermediate_size=6, k=2
        )
        with tempfile.TemporaryDirectory() as tmp:
            manifest = write_scoring_artifacts(
                tmp, result.scores, payload, metadata={"seed": 1}
            )
            self.assertEqual(len(manifest["scores_sha256"]), 64)
            self.assertEqual(len(manifest["support_sha256"]), 64)
            self.assertTrue((Path(tmp) / "scores.pt").exists())
            self.assertTrue((Path(tmp) / "support.json").exists())


if __name__ == "__main__":
    unittest.main()

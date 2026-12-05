"""CPU-only tests for the G-SELECT L-intended objective and library loss path."""

import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from fine_tuning.selection.objective import (
    LIntendedCollator,
    count_labels,
    count_shifted,
    encode_calibration_examples,
    generate_prompt,
    mask_first_real_label,
)
from transformers.loss.loss_utils import ForCausalLMLoss


class StubTokenizer:
    eos_token_id = 2
    pad_token_id = 0

    def __init__(self):
        self.vocab = {}
        self.next_id = 10

    def _ids(self, text):
        out = []
        for word in text.split():
            if word not in self.vocab:
                self.vocab[word] = self.next_id
                self.next_id += 1
            out.append(self.vocab[word])
        return out

    def __call__(self, text, truncation=True, max_length=256, padding=False,
                 return_tensors=None, add_special_tokens=True):
        ids = self._ids(text)
        if truncation and len(ids) > max_length - 1:
            ids = ids[: max_length - 1]
        if add_special_tokens:
            ids = [1] + ids
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


class DummyPadCollator:
    def __call__(self, features):
        length = max(len(item["input_ids"]) for item in features)
        ids, mask, labels = [], [], []
        for item in features:
            pad = length - len(item["input_ids"])
            ids.append([0] * pad + list(item["input_ids"]))
            mask.append([0] * pad + list(item["attention_mask"]))
            labels.append([-100] * pad + list(item["labels"]))
        return {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "attention_mask": torch.tensor(mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }


class LIntendedObjectiveTests(unittest.TestCase):
    def test_mask_first_real_label(self):
        labels = [
            [-100, -100, 5, 6, 2],
            [-100, 5, 6, 2, 7],
            [5, 6, 2, 7, 8],
        ]
        mask = [
            [0, 0, 1, 1, 1],
            [0, 1, 1, 1, 1],
            [1, 1, 1, 1, 1],
        ]
        out = mask_first_real_label(labels, mask)
        self.assertEqual(out[0][2], -100)
        self.assertEqual(out[1][1], -100)
        self.assertEqual(out[2][0], -100)
        self.assertEqual(out[0][3:], [6, 2])
        self.assertEqual(mask_first_real_label(out, mask), out)

    def test_mask_tensor(self):
        labels = torch.tensor([[-100, -100, 5, 6], [-100, 5, 6, 7]], dtype=torch.long)
        mask = torch.tensor([[0, 0, 1, 1], [0, 1, 1, 1]], dtype=torch.long)
        out = mask_first_real_label(labels, mask)
        self.assertEqual(out[0, 2].item(), -100)
        self.assertEqual(out[1, 1].item(), -100)
        self.assertEqual(out[0, 3].item(), 6)

    def test_encode_matches_prompt_and_labels(self):
        tokenizer = StubTokenizer()
        data = {"instruction": "Add 2 and 3.", "input": "", "output": "5"}
        encoded = encode_calibration_examples(tokenizer, [data], max_length=256)[0]
        self.assertEqual(encoded["labels"], encoded["input_ids"])
        self.assertEqual(encoded["input_ids"][-1], tokenizer.eos_token_id)
        self.assertEqual(len(encoded["attention_mask"]), len(encoded["input_ids"]))
        self.assertIn("### Response:", generate_prompt(data))
        try:
            from fine_tuning.train.finetune import generate_prompt as historical
        except Exception:
            historical = None
        if historical is not None:
            self.assertEqual(generate_prompt(data), historical(data))

    def test_collator_masks_after_padding(self):
        tokenizer = StubTokenizer()
        encoded = encode_calibration_examples(
            tokenizer,
            [
                {"instruction": "a", "input": "", "output": "b"},
                {"instruction": "a longer instruction", "input": "", "output": "b"},
            ],
        )
        batch = LIntendedCollator(DummyPadCollator())(encoded)
        for row in range(batch["labels"].shape[0]):
            first = int((batch["attention_mask"][row] != 0).nonzero()[0].item())
            self.assertEqual(batch["labels"][row, first].item(), -100)

    def test_library_loss_full_chunk_fallback(self):
        vocab, hidden = 12, 5
        raw = torch.tensor(
            [
                [0, 0, 1, 4, 5, 2],
                [0, 1, 6, 7, 2, 8],
                [1, 9, 5, 2, 7, 3],
            ],
            dtype=torch.long,
        )
        attention_mask = (raw != 0).long()
        labels = raw.clone()
        labels[attention_mask == 0] = -100
        labels = mask_first_real_label(labels, attention_mask)
        total = count_labels(labels)
        shifted = count_shifted(labels)
        self.assertEqual(total, shifted)
        h = torch.randn(3, labels.shape[1], hidden)
        weight = torch.nn.Parameter(torch.randn(hidden, vocab))
        chunks = [torch.tensor([0, 1]), torch.tensor([2])]

        def loss_fn(logits, lab, n):
            return ForCausalLMLoss(
                logits=logits, labels=lab, vocab_size=vocab, num_items_in_batch=n
            )

        weight.grad = None
        full = loss_fn(h @ weight, labels, total)
        full.backward()
        grad_full = weight.grad.clone()

        weight.grad = None
        chunk_loss = 0.0
        for rows in chunks:
            value = loss_fn(h[rows] @ weight, labels[rows], total)
            value.backward()
            chunk_loss += value.item()
        grad_chunk = weight.grad.clone()

        weight.grad = None
        fallback_loss = 0.0
        for rows in chunks:
            value = loss_fn(h[rows] @ weight, labels[rows], None)
            count = count_shifted(labels[rows])
            (value * (count / total)).backward()
            fallback_loss += (value * (count / total)).item()
        grad_fallback = weight.grad.clone()

        self.assertLess(abs(full.item() - chunk_loss), 1e-6)
        self.assertLess(abs(full.item() - fallback_loss), 1e-6)
        self.assertLess((grad_full - grad_chunk).abs().max().item(), 1e-6)
        self.assertLess((grad_full - grad_fallback).abs().max().item(), 1e-6)

    def test_trainer_token_count(self):
        try:
            from transformers import Trainer, TrainingArguments
        except Exception as exc:
            self.skipTest(f"Trainer unavailable: {exc}")
        labels = torch.tensor(
            [
                [-100, -100, 1, 4, 5, 2],
                [-100, 1, 6, 7, 2, 8],
                [1, 9, 5, 2, 7, 3],
            ],
            dtype=torch.long,
        )
        with tempfile.TemporaryDirectory() as tmp:
            try:
                args = TrainingArguments(output_dir=tmp, report_to=[], use_cpu=True)
            except TypeError:
                args = TrainingArguments(output_dir=tmp, report_to=[])
            trainer = Trainer(model=torch.nn.Linear(1, 1), args=args)
            batches = [{"labels": labels[rows]} for rows in
                       (torch.tensor([0, 1]), torch.tensor([2]))]
            _, count = trainer.get_batch_samples(iter(batches), num_batches=len(batches))
        self.assertEqual(count, count_labels(labels))


if __name__ == "__main__":
    unittest.main()

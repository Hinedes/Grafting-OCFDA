"""G-SELECT objective: prompt encoding and L-intended label masking.

The prompt format and tokenization copy the historical ``finetune.py`` path so
the scorer sees the same sequences as training. The only objective change is
the first-real-label mask: for every row, including an unpadded row, the first
real label is set to ``-100``. This removes the left-pad -> BOS target and makes
the Trainer's unshifted token count equal the shifted count.
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence

IGNORE_INDEX = -100


def generate_prompt(data_point: dict[str, Any]) -> str:
    """Exact copy of ``fine_tuning.finetune.generate_prompt``."""

    if data_point["input"]:
        return f"""Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request. 

                ### Instruction:
                {data_point["instruction"]}
                
                ### Input:
                {data_point["input"]}
                
                ### Response:
                {data_point["output"]}"""
    return f"""Below is an instruction that describes a task. Write a response that appropriately completes the request.  

                ### Instruction:
                {data_point["instruction"]}
                
                ### Response:
                {data_point["output"]}"""


def mask_first_real_label(labels: Any, attention_mask: Any) -> Any:
    """Mask the first real label of every row.

    Accepts 2-D torch tensors or nested Python sequences. The operation is
    idempotent: a label already at ``-100`` stays ``-100``. ``attention_mask``
    must have the same 2-D shape as ``labels``.
    """

    if labels is None or attention_mask is None:
        raise ValueError("labels and attention_mask are required")
    if hasattr(labels, "clone") and hasattr(labels, "shape"):
        if tuple(labels.shape) != tuple(attention_mask.shape):
            raise ValueError(
                f"labels shape {tuple(labels.shape)} != attention_mask shape "
                f"{tuple(attention_mask.shape)}"
            )
        out = labels.clone()
        for row in range(out.shape[0]):
            positions = (attention_mask[row] != 0).nonzero(as_tuple=False)
            if positions.numel():
                pos = int(positions[0].item())
                out[row, pos] = IGNORE_INDEX
        return out

    rows = [list(row) for row in labels]
    masks = [list(row) for row in attention_mask]
    if len(rows) != len(masks):
        raise ValueError(f"labels rows {len(rows)} != attention_mask rows {len(masks)}")
    out = []
    for row, mask in zip(rows, masks):
        if len(row) != len(mask):
            raise ValueError("labels and attention_mask row lengths differ")
        masked = list(row)
        first = next((index for index, value in enumerate(mask) if value), None)
        if first is not None:
            masked[first] = IGNORE_INDEX
        out.append(masked)
    return out


def count_labels(labels: Any) -> int:
    """Count non-ignored labels before the causal shift (Trainer convention)."""

    if hasattr(labels, "sum"):
        return int((labels != IGNORE_INDEX).sum())
    return sum(1 for row in labels for value in row if value != IGNORE_INDEX)


def count_shifted(labels: Any) -> int:
    """Count non-ignored labels after the causal shift."""

    if hasattr(labels, "shape"):
        return int((labels[:, 1:] != IGNORE_INDEX).sum())
    return sum(1 for row in labels for value in row[1:] if value != IGNORE_INDEX)


def encode_calibration_examples(
    tokenizer: Any,
    examples: Iterable[dict[str, Any]],
    *,
    max_length: int = 256,
) -> list[dict[str, Any]]:
    """Tokenize examples exactly as the historical full-sequence path.

    ``train_on_inputs`` is True for G-SELECT: labels include the prompt and the
    response. The first real label is masked later, after padding, by
    :class:`LIntendedCollator`.
    """

    encoded: list[dict[str, Any]] = []
    for data_point in examples:
        prompt = generate_prompt(data_point)
        tokenized = tokenizer(
            prompt,
            truncation=True,
            max_length=max_length,
            padding=False,
            return_tensors=None,
        )
        input_ids = list(tokenized["input_ids"])
        attention_mask = list(tokenized.get("attention_mask", [1] * len(input_ids)))
        if (
            input_ids
            and input_ids[-1] != tokenizer.eos_token_id
            and len(input_ids) < max_length
        ):
            input_ids.append(int(tokenizer.eos_token_id))
            attention_mask.append(1)
        encoded.append(
            {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": list(input_ids),
            }
        )
    return encoded


class LIntendedCollator:
    """Wrap a sequence collator and mask the first real label after padding."""

    def __init__(self, base_collator: Any) -> None:
        self.base_collator = base_collator

    def __call__(self, features: Sequence[dict[str, Any]]) -> dict[str, Any]:
        batch = self.base_collator(features)
        if "labels" in batch:
            if "attention_mask" not in batch:
                raise ValueError("L-intended collator requires an attention_mask")
            batch["labels"] = mask_first_real_label(
                batch["labels"], batch["attention_mask"]
            )
        return batch

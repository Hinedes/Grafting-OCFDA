"""Exact-answer evaluation for the six arithmetic benchmarks."""

from __future__ import annotations

import copy
from contextlib import nullcontext
import json
import os
import re
from typing import Optional

import torch
from tqdm import tqdm
from transformers import GenerationConfig


def _model_device(model) -> torch.device:
    for parameter in model.parameters():
        if parameter.device.type != "meta":
            return parameter.device
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _response_from_decoded(decoded: str) -> str:
    if "### Response:" in decoded:
        return decoded.split("### Response:", 1)[1].strip()
    return decoded.strip()


def _run_generation(model, inputs, tokenizer, num_beams: int, max_new_tokens: int):
    generation_config = GenerationConfig(
        num_beams=num_beams,
        do_sample=False,
        pad_token_id=(
            tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
        ),
        eos_token_id=tokenizer.eos_token_id,
    )
    previous_use_cache = getattr(model.config, "use_cache", None)
    model.config.use_cache = True
    try:
        with torch.no_grad():
            return model.generate(
                **inputs,
                generation_config=generation_config,
                return_dict_in_generate=True,
                output_scores=False,
                max_new_tokens=max_new_tokens,
                use_cache=True,
            )
    finally:
        if previous_use_cache is not None:
            model.config.use_cache = previous_use_cache


DECODE_BACKENDS = ("auto", "reference", "gperf")


def _generate_batch(model, inputs, tokenizer, num_beams: int, max_new_tokens: int, decode_backend: str = "reference"):
    """Batched generation. "reference" is the unmodified path (the comparison oracle); "gperf" and "auto" use the
    G-PERF backend, which itself takes the reference path for any request outside its validated envelope (auto and
    gperf differ only in how evaluate_checkpoint sets up the process). A model prepared by Accelerate inside a
    training process is evaluated through lifecycle.evaluation_view: its own forward, restored afterwards."""
    if decode_backend == "reference":
        return _run_generation(model, inputs, tokenizer, num_beams, max_new_tokens)
    from .gperf.backend import decoder_for
    from .gperf.lifecycle import evaluation_view

    scope = evaluation_view(model) if "_original_forward" in vars(model) else nullcontext()
    with scope:
        return decoder_for(model).generate(inputs, tokenizer, num_beams, max_new_tokens, _run_generation)


def eval_model(
    dataset_name: str,
    model,
    tokenizer,
    dataset_dir: Optional[str] = None,
    max_examples: Optional[int] = None,
    max_new_tokens: int = 256,
    num_beams: int = 4,
    verbose: bool = False,
    progress_path: Optional[str] = None,
    resume_progress: bool = True,
    generation_batch_size: int = 1,
    decode_backend: str = "reference",
) -> float:
    if decode_backend not in DECODE_BACKENDS:
        raise ValueError(f"decode_backend must be one of {DECODE_BACKENDS}, got {decode_backend!r}")
    device = _model_device(model)

    def generate(instruction: str, input_text: Optional[str] = None) -> str:
        prompt = generate_prompt(instruction, input_text)
        inputs = tokenizer(prompt, return_tensors="pt")
        inputs = {name: tensor.to(device) for name, tensor in inputs.items()}
        output = _run_generation(model, inputs, tokenizer, num_beams, max_new_tokens)
        decoded = tokenizer.decode(output.sequences[0], skip_special_tokens=True)
        return _response_from_decoded(decoded)

    dataset = load_data(dataset_name, dataset_dir=dataset_dir)
    if max_examples is not None:
        dataset = dataset[:max_examples]

    total = len(dataset)
    completed = _load_eval_progress(progress_path, total) if resume_progress else {}
    state = {
        "correct": sum(1 for row in completed.values() if row.get("flag")),
        "completed_count": len(completed),
    }

    def record(index: int, prediction_text: str, progress) -> None:
        record_value = dataset[index]
        label = record_value.get("answer")
        prediction, is_correct = score_prediction(dataset_name, prediction_text, label)

        state["correct"] += int(is_correct)
        state["completed_count"] += 1
        accuracy = state["correct"] / state["completed_count"]
        result = copy.deepcopy(record_value)
        result.update(
            output_pred=prediction_text,
            pred=prediction,
            flag=is_correct,
            idx=index,
            dataset=dataset_name,
            total=total,
        )
        _append_eval_progress(progress_path, result)
        if verbose:
            print(f"\n{dataset_name} #{index}: prediction={prediction!r}, label={label!r}")
            print(prediction_text)
        progress.set_postfix(accuracy=f"{accuracy:.4f}")
        progress.update(1)

    pending = [index for index in range(total) if index not in completed]
    with tqdm(total=total, initial=state["completed_count"], desc=dataset_name) as progress:
        if generation_batch_size <= 1:
            for index in pending:
                prediction_text = generate(dataset[index].get("instruction", ""), dataset[index].get("input"))
                record(index, prediction_text, progress)
        else:
            previous_padding_side = getattr(tokenizer, "padding_side", "right")
            tokenizer.padding_side = "left"
            try:
                for start in range(0, len(pending), generation_batch_size):
                    chunk = pending[start : start + generation_batch_size]
                    prompts = [
                        generate_prompt(dataset[index].get("instruction", ""), dataset[index].get("input"))
                        for index in chunk
                    ]
                    inputs = tokenizer(prompts, return_tensors="pt", padding=True)
                    inputs = {name: tensor.to(device) for name, tensor in inputs.items()}
                    output = _generate_batch(model, inputs, tokenizer, num_beams, max_new_tokens, decode_backend)
                    for row, index in enumerate(chunk):
                        decoded = tokenizer.decode(output.sequences[row], skip_special_tokens=True)
                        record(index, _response_from_decoded(decoded), progress)
            finally:
                tokenizer.padding_side = previous_padding_side

    return state["correct"] / total if total else float("nan")


def _load_eval_progress(progress_path: Optional[str], total: int) -> dict[int, dict]:
    completed = {}
    if not progress_path or not os.path.exists(progress_path):
        return completed
    with open(progress_path, "r", encoding="utf-8") as progress_file:
        for line in progress_file:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            index = row.get("idx")
            if isinstance(index, int) and 0 <= index < total and "flag" in row:
                completed[index] = row
    return completed


def _append_eval_progress(progress_path: Optional[str], row: dict) -> None:
    if not progress_path:
        return
    directory = os.path.dirname(progress_path)
    if directory:
        os.makedirs(directory, exist_ok=True)
    with open(progress_path, "a", encoding="utf-8") as progress_file:
        progress_file.write(json.dumps(row, sort_keys=True) + "\n")
        progress_file.flush()


def generate_prompt(instruction: str, input_text: Optional[str] = None) -> str:
    if input_text:
        return f"""Below is an instruction that describes a task, paired with an input that provides further context. Write a response that appropriately completes the request.

                ### Instruction:
                {instruction}

                ### Input:
                {input_text}

                ### Response:
                """
    return f"""Below is an instruction that describes a task. Write a response that appropriately completes the request.

                ### Instruction:
                {instruction}

                ### Response:
                """


def load_data(dataset: str, dataset_dir: Optional[str] = None) -> list[dict]:
    dataset_dir = dataset_dir or os.path.join(os.path.dirname(os.path.abspath(__file__)), "dataset")
    path = os.path.join(dataset_dir, dataset, "test.json")
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset file not found: {path}")
    with open(path, "r", encoding="utf-8") as dataset_file:
        return json.load(dataset_file)


def extract_answer_number(dataset_name: str, sentence: str) -> float:
    if dataset_name.lower() not in {"multiarith", "addsub", "singleeq", "gsm8k", "svamp"}:
        raise NotImplementedError(f"Unsupported numeric benchmark: {dataset_name}")
    matches = re.findall(r"-?\d+\.?\d*", sentence.replace(",", ""))
    return float(matches[-1]) if matches else float("inf")


def extract_answer_letter(sentence: str) -> str:
    explicit = re.findall(
        r"(?:final\s+answer|answer|option|choice)\s*(?:is|:|=)?\s*[\(\[]?\s*([A-E])\b",
        sentence,
        flags=re.IGNORECASE,
    )
    if explicit:
        return explicit[-1].upper()
    matches = re.findall(r"\b([A-E])\b", sentence, flags=re.IGNORECASE)
    return matches[-1].upper() if matches else ""


def score_prediction(dataset_name: str, prediction_text: str, label):
    """Single source of truth for benchmark scoring used by serial and parallel evaluation."""

    if dataset_name.lower() == "aqua":
        prediction = extract_answer_letter(prediction_text)
        is_correct = str(label) == prediction
    else:
        prediction = extract_answer_number(dataset_name, prediction_text)
        is_correct = abs(float(label) - prediction) <= 0.001
    return prediction, is_correct

"""Prompt tokenization for a training run.

``make_tokenize`` returns the ``tokenize`` closure a training run binds over its tokenizer, cutoff length and
base-model name: it truncates the prompt to the cutoff, appends the EOS token unless the prompt already ends with
it or the cutoff is reached, and copies the ids into ``labels`` (a ChatGLM base model gets no attention mask and
only ``input_ids``/``labels`` back).
"""


def make_tokenize(tokenizer, cutoff_len, base_model):
    def tokenize(prompt, add_eos_token=True):
        # there's probably a way to do this with the tokenizer settings
        # but again, gotta move fast
        result = tokenizer(
            prompt,
            truncation=True,
            max_length=cutoff_len,
            padding=False,
            return_tensors=None,
        )
        if (
                result["input_ids"][-1] != tokenizer.eos_token_id
                and len(result["input_ids"]) < cutoff_len
                and add_eos_token
        ):
            result["input_ids"].append(tokenizer.eos_token_id)
            if "chatglm" not in base_model:
                result["attention_mask"].append(1)

        result["labels"] = result["input_ids"].copy()

        if "chatglm" in base_model:
            return {"input_ids": result["input_ids"], "labels": result["labels"]}
        else:
            return result

    return tokenize

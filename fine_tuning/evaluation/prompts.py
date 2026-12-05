"""The Alpaca prompt template the evaluator scores.

``generate_prompt`` renders an instruction and an optional input as the ``### Instruction:`` (with ``### Input:``
when an input is given) and ``### Response:`` prompt used by exact-answer evaluation.
"""

from typing import Optional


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

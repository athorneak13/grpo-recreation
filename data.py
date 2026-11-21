"""GSM8K loading and prompt construction."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Iterator

from reward import parse_gsm8k_answer

PROMPT_TEMPLATE = "{question}\nPlease reason step by step, and put your final answer within \\boxed{{}}."


@dataclass(frozen=True)
class Example:
    question: str
    answer: str  # normalized ground-truth number (after '####')
    idx: int


def load_gsm8k(split: str = "train", limit: int | None = None) -> list[Example]:
    from datasets import load_dataset

    ds = load_dataset("openai/gsm8k", "main", split=split)
    out = []
    for i, row in enumerate(ds):
        if limit is not None and i >= limit:
            break
        out.append(Example(question=row["question"], answer=parse_gsm8k_answer(row["answer"]), idx=i))
    return out


def user_message(question: str) -> str:
    return PROMPT_TEMPLATE.format(question=question)


def build_prompt(tokenizer, question: str) -> str:
    """Chat-templated prompt string, ending with the assistant generation prefix."""
    messages = [{"role": "user", "content": user_message(question)}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def batches(examples: list[Example], batch_size: int, seed: int = 0, epochs: int = 1) -> Iterator[list[Example]]:
    """Shuffled batches of questions; drops the last partial batch of each epoch."""
    rng = random.Random(seed)
    for _ in range(epochs):
        order = list(range(len(examples)))
        rng.shuffle(order)
        for start in range(0, len(order) - batch_size + 1, batch_size):
            yield [examples[j] for j in order[start : start + batch_size]]

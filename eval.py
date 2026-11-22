"""Evaluation: greedy accuracy, Pass@K, Maj@K (paper Fig. 7) + the pre-training baseline check.

    python eval.py baseline --model Qwen/Qwen2.5-1.5B-Instruct
    python eval.py eval --model runs/x/checkpoints/step_000100 --ks 1 4 8 16
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import Counter

import torch

from data import Example, build_prompt, load_gsm8k
from reward import extract_answer, normalize_answer
from rollout import generate_rollouts


# ---------------------------------------------------------------- pure metrics

def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased Pass@k (Chen et al. 2021): 1 - C(n-c, k) / C(n, k), from n samples with c correct."""
    if k > n:
        raise ValueError(f"k={k} > n={n}")
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def majority_vote(answers: list[str | None], rng: random.Random | None = None) -> str | None:
    """Most common non-None answer; ties broken uniformly at random (first-seen if rng is None)."""
    valid = [a for a in answers if a is not None and a != ""]
    if not valid:
        return None
    counts = Counter(valid)
    top = max(counts.values())
    tied = [a for a in counts if counts[a] == top]  # Counter preserves first-seen order
    return rng.choice(tied) if rng is not None else tied[0]


def maj_at_k(answers: list[str | None], ground_truth: str, k: int, n_resamples: int = 32, seed: int = 0) -> float:
    """Expected Maj@k accuracy: majority vote over random size-k subsets of the n samples."""
    n = len(answers)
    if k > n:
        raise ValueError(f"k={k} > n={n}")
    gt = normalize_answer(ground_truth)
    rng = random.Random(seed)
    if k == n:
        n_resamples = 1
    hits = 0
    for _ in range(n_resamples):
        subset = rng.sample(answers, k)
        hits += majority_vote(subset, rng) == gt
    return hits / n_resamples


# ---------------------------------------------------------------- model-driven eval

def _sample_answers(model, tokenizer, examples: list[Example], n: int, temperature: float, do_sample: bool,
                    max_new_tokens: int, batch_questions: int, label: str = "") -> tuple[list[list[str | None]], list[list[str]], list[list[bool]]]:
    """Returns per-question lists of extracted answers, raw texts, and truncated flags."""
    answers, texts, truncs = [], [], []
    t0 = time.time()
    for s in range(0, len(examples), batch_questions):
        if label:
            print(f"[{label}] {s}/{len(examples)} questions, {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
        chunk = examples[s : s + batch_questions]
        prompts = [build_prompt(tokenizer, ex.question) for ex in chunk]
        ro = generate_rollouts(model, tokenizer, prompts, group_size=n, max_new_tokens=max_new_tokens,
                               temperature=temperature, do_sample=do_sample)
        for i in range(len(chunk)):
            rows = range(i * n, (i + 1) * n)
            answers.append([extract_answer(ro.completion_texts[r]) for r in rows])
            texts.append([ro.completion_texts[r] for r in rows])
            truncs.append([bool(ro.truncated[r]) for r in rows])
    return answers, texts, truncs


def greedy_accuracy(model, tokenizer, examples: list[Example], max_new_tokens: int = 512, batch_questions: int = 64,
                    per_question: dict[int, dict] | None = None) -> dict:
    """Greedy accuracy. If `per_question` is given, fills per_question[ex.idx] with this question's greedy result."""
    answers, texts, truncs = _sample_answers(model, tokenizer, examples, n=1, temperature=1.0, do_sample=False,
                                             max_new_tokens=max_new_tokens, batch_questions=batch_questions, label="greedy")
    correct = [a[0] == ex.answer for a, ex in zip(answers, examples)]
    if per_question is not None:
        for ex, a, t, tr, c in zip(examples, answers, texts, truncs, correct):
            row = per_question.setdefault(ex.idx, {"idx": ex.idx, "question": ex.question, "answer": ex.answer})
            row.update(greedy_pred=a[0], greedy_correct=c, greedy_truncated=tr[0], greedy_text=t[0])
    return {
        "eval/greedy_acc": sum(correct) / len(examples),
        "eval/greedy_format_hit": sum(a[0] is not None for a in answers) / len(examples),
        "eval/greedy_truncated": sum(t[0] for t in truncs) / len(examples),
    }


def sampled_metrics(model, tokenizer, examples: list[Example], ks: list[int], temperature: float = 0.7,
                    max_new_tokens: int = 512, batch_questions: int = 16, seed: int = 0,
                    per_question: dict[int, dict] | None = None) -> dict:
    """Pass@K / Maj@K from n = max(ks) samples. If `per_question` is given, stores each question's sampled answers."""
    n = max(ks)
    answers, _, _ = _sample_answers(model, tokenizer, examples, n=n, temperature=temperature, do_sample=True,
                                    max_new_tokens=max_new_tokens, batch_questions=batch_questions, label=f"sampled n={n}")
    if per_question is not None:
        for ex, ans in zip(examples, answers):
            row = per_question.setdefault(ex.idx, {"idx": ex.idx, "question": ex.question, "answer": ex.answer})
            row.update(sample_preds=ans, n_samples=n, n_correct=sum(a == ex.answer for a in ans))
    out = {}
    for k in ks:
        p = [pass_at_k(n, sum(a == ex.answer for a in ans), k) for ans, ex in zip(answers, examples)]
        mj = [maj_at_k(ans, ex.answer, k, seed=seed + i) for i, (ans, ex) in enumerate(zip(answers, examples))]
        out[f"eval/pass@{k}"] = sum(p) / len(p)
        out[f"eval/maj@{k}"] = sum(mj) / len(mj)
    return out


def baseline_check(model, tokenizer, train_examples: list[Example], group_size: int = 8, temperature: float = 1.0,
                   max_new_tokens: int = 512, batch_questions: int = 32) -> dict:
    """Spec 'Before training': how much GRPO signal the starting model will see on train questions."""
    answers, texts, truncs = _sample_answers(model, tokenizer, train_examples, n=group_size, temperature=temperature,
                                             do_sample=True, max_new_tokens=max_new_tokens, batch_questions=batch_questions)
    rewards = torch.tensor([[float(a == ex.answer) for a in ans] for ans, ex in zip(answers, train_examples)])
    flat = [a for ans in answers for a in ans]
    return {
        "baseline/mean_reward": rewards.mean().item(),
        "baseline/all_correct_frac": (rewards.min(1).values == 1).float().mean().item(),
        "baseline/all_wrong_frac": (rewards.max(1).values == 0).float().mean().item(),
        "baseline/zero_std_frac": (rewards.std(1, unbiased=False) == 0).float().mean().item(),
        "baseline/format_hit_frac": sum(a is not None for a in flat) / len(flat),
        "baseline/truncated_frac": sum(t for tr in truncs for t in tr) / len(flat),
    }


# ---------------------------------------------------------------- CLI

def _load(model_name: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16, device_map="cuda" if torch.cuda.is_available() else None)
    return model, tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["baseline", "eval"])
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--n-train", type=int, default=200)
    ap.add_argument("--n-test", type=int, default=None, help="default: full test split (1319)")
    ap.add_argument("--G", type=int, default=8)
    ap.add_argument("--ks", type=int, nargs="+", default=[1, 4, 8, 16])
    ap.add_argument("--temperature", type=float, default=0.7, help="sampling temp for Pass@K / Maj@K")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--no-sampled", action="store_true", help="eval mode: greedy only")
    ap.add_argument("--out", default=None, help="write results JSON here (+ <out>.per_question.jsonl in eval mode)")
    ap.add_argument("--seed", type=int, default=0, help="seeds sampling, so sampled evals are reproducible")
    args = ap.parse_args()

    from utils import set_seed

    set_seed(args.seed)
    model, tok = _load(args.model)
    results = {"model": args.model, "seed": args.seed, "temperature": args.temperature}
    per_question: dict[int, dict] = {}
    test = load_gsm8k("test", limit=args.n_test)
    if args.mode == "baseline":
        train = load_gsm8k("train", limit=args.n_train)
        results.update(baseline_check(model, tok, train, group_size=args.G, max_new_tokens=args.max_new_tokens))
        results.update(greedy_accuracy(model, tok, test, max_new_tokens=args.max_new_tokens))
    else:
        results.update(greedy_accuracy(model, tok, test, max_new_tokens=args.max_new_tokens, per_question=per_question))
        if not args.no_sampled:
            results.update(sampled_metrics(model, tok, test, args.ks, temperature=args.temperature,
                                           max_new_tokens=args.max_new_tokens, seed=args.seed, per_question=per_question))
    print(json.dumps(results, indent=2))
    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)
        if per_question:
            write_per_question(per_question_path(args.out), per_question)


def per_question_path(out: str) -> str:
    return out[: -len(".json")] + ".per_question.jsonl" if out.endswith(".json") else out + ".per_question.jsonl"


def write_per_question(path: str, per_question: dict[int, dict]) -> None:
    with open(path, "w") as f:
        for idx in sorted(per_question):
            f.write(json.dumps(per_question[idx]) + "\n")


def read_per_question(path: str) -> dict[int, dict]:
    with open(path) as f:
        return {row["idx"]: row for row in map(json.loads, f)}


if __name__ == "__main__":
    main()

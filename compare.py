"""Paired comparison of eval runs on the same GSM8K test questions.

    python compare.py runs/eval/base.json runs/eval/grpo-s0.json runs/eval/grpo-s1.json ...

The first file is the reference; every other file is compared to it question by question, using the
<name>.per_question.jsonl written next to each <name>.json by `eval.py eval --out <name>.json`.

- greedy / maj@n / pass@n (one yes/no per question): McNemar exact test on the discordant questions
  (fixed = ref wrong -> new right, broken = ref right -> new wrong).
- pass@1 (a fraction per question, n_correct / n): paired bootstrap 95% CI of the mean difference.
- With 2+ non-reference runs, also mean +- std of each aggregate metric across them (e.g. seeds).
"""

from __future__ import annotations

import argparse
import json
import math
import random
import statistics

from eval import majority_vote, per_question_path, read_per_question
from reward import normalize_answer


# ---------------------------------------------------------------- pure stats

def mcnemar_exact(fixed: int, broken: int) -> float:
    """Two-sided exact McNemar p-value: binomial test of `fixed` vs `broken` discordant pairs at p = 0.5."""
    n = fixed + broken
    if n == 0:
        return 1.0
    k = min(fixed, broken)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * tail)


def paired_bootstrap_ci(diffs: list[float], n_boot: int = 10_000, seed: int = 0, alpha: float = 0.05) -> tuple[float, float, float]:
    """Mean of per-question differences with a percentile bootstrap CI (resampling questions)."""
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    lo = means[int(alpha / 2 * n_boot)]
    hi = means[int((1 - alpha / 2) * n_boot) - 1]
    return sum(diffs) / n, lo, hi


def paired_binary(ref: list[bool], new: list[bool]) -> dict:
    assert len(ref) == len(new)
    fixed = sum((not a) and b for a, b in zip(ref, new))
    broken = sum(a and (not b) for a, b in zip(ref, new))
    n = len(ref)
    return {
        "ref_acc": sum(ref) / n,
        "new_acc": sum(new) / n,
        "diff": (sum(new) - sum(ref)) / n,
        "fixed": fixed,
        "broken": broken,
        "p_value": mcnemar_exact(fixed, broken),
    }


# ---------------------------------------------------------------- per-question extraction

def _greedy(rows: dict[int, dict], ids: list[int]) -> list[bool]:
    return [bool(rows[i]["greedy_correct"]) for i in ids]


def _maj_full(rows: dict[int, dict], ids: list[int]) -> list[bool]:
    """Maj@n using all n samples (deterministic: ties -> first-seen answer)."""
    return [majority_vote(rows[i]["sample_preds"]) == normalize_answer(rows[i]["answer"]) for i in ids]


def _any_correct(rows: dict[int, dict], ids: list[int]) -> list[bool]:
    return [rows[i]["n_correct"] > 0 for i in ids]


def _frac_correct(rows: dict[int, dict], ids: list[int]) -> list[float]:
    return [rows[i]["n_correct"] / rows[i]["n_samples"] for i in ids]


def compare_runs(ref: dict[int, dict], new: dict[int, dict]) -> dict:
    ids = sorted(set(ref) & set(new))
    if len(ids) != len(ref) or len(ids) != len(new):
        raise ValueError(f"runs cover different questions: {len(ref)} vs {len(new)}, {len(ids)} shared")
    out = {"n_questions": len(ids), "greedy": paired_binary(_greedy(ref, ids), _greedy(new, ids))}
    if all("sample_preds" in ref[i] and "sample_preds" in new[i] for i in ids):
        n = ref[ids[0]]["n_samples"]
        out[f"maj@{n}"] = paired_binary(_maj_full(ref, ids), _maj_full(new, ids))
        out[f"pass@{n}"] = paired_binary(_any_correct(ref, ids), _any_correct(new, ids))
        diffs = [b - a for a, b in zip(_frac_correct(ref, ids), _frac_correct(new, ids))]
        mean, lo, hi = paired_bootstrap_ci(diffs)
        out["pass@1"] = {"ref_acc": sum(_frac_correct(ref, ids)) / len(ids),
                         "new_acc": sum(_frac_correct(new, ids)) / len(ids),
                         "diff": mean, "ci95": [lo, hi]}
    return out


def across_runs(summaries: list[dict]) -> dict:
    """mean / std / per-run values of each numeric aggregate metric across runs (e.g. seeds)."""
    keys = [k for k in summaries[0] if k.startswith("eval/") and all(k in s for s in summaries)]
    return {k: {"mean": statistics.mean(s[k] for s in summaries),
                "std": statistics.stdev(s[k] for s in summaries) if len(summaries) > 1 else 0.0,
                "runs": [s[k] for s in summaries]} for k in keys}


# ---------------------------------------------------------------- CLI

def _pct(x: float) -> str:
    return f"{100 * x:5.1f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref", help="reference eval JSON (e.g. the base model)")
    ap.add_argument("others", nargs="+", help="eval JSONs to compare against the reference")
    ap.add_argument("--out", default=None, help="write the full comparison as JSON here")
    args = ap.parse_args()

    ref_rows = read_per_question(per_question_path(args.ref))
    result = {"ref": args.ref, "paired": {}}
    for path in args.others:
        cmp = compare_runs(ref_rows, read_per_question(per_question_path(path)))
        result["paired"][path] = cmp
        print(f"\n{path}  vs  {args.ref}   ({cmp['n_questions']} questions)")
        for metric, r in cmp.items():
            if metric == "n_questions":
                continue
            if "p_value" in r:
                print(f"  {metric:<8} {_pct(r['ref_acc'])} -> {_pct(r['new_acc'])}  ({100 * r['diff']:+.1f})"
                      f"   fixed {r['fixed']:>3}  broken {r['broken']:>3}   McNemar p = {r['p_value']:.3g}")
            else:
                print(f"  {metric:<8} {_pct(r['ref_acc'])} -> {_pct(r['new_acc'])}  ({100 * r['diff']:+.1f})"
                      f"   95% CI [{100 * r['ci95'][0]:+.1f}, {100 * r['ci95'][1]:+.1f}]")

    if len(args.others) >= 2:
        summaries = [json.load(open(p)) for p in args.others]
        result["across_runs"] = across_runs(summaries)
        print(f"\nacross {len(args.others)} runs (mean +- std)")
        for k, v in result["across_runs"].items():
            print(f"  {k:<22} {_pct(v['mean'])} +- {100 * v['std']:.1f}   runs: " + ", ".join(_pct(x) for x in v["runs"]))

    if args.out:
        with open(args.out, "w") as f:
            json.dump(result, f, indent=2)


if __name__ == "__main__":
    main()

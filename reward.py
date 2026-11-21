"""Rule-based reward: last \\boxed{...} in the completion vs. GSM8K ground truth.

reward(completion, ground_truth) -> 1.0 if the normalized answers match, else 0.0.
"""

from __future__ import annotations

import re
from fractions import Fraction

_BOXED_RE = re.compile(r"\\(?:boxed|fbox)\s*\{")


def extract_last_boxed(text: str) -> str | None:
    """Return the content of the last \\boxed{...} (brace-balanced), or None."""
    starts = [m.end() for m in _BOXED_RE.finditer(text)]
    for start in reversed(starts):
        depth = 1
        i = start
        while i < len(text):
            c = text[i]
            if c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    return text[start:i]
            i += 1
        # unbalanced (e.g. truncated at max length): try an earlier box
    return None


_TEXT_RE = re.compile(r"\\(?:text|textbf|mathrm|mbox)\s*\{([^{}]*)\}")
_FRAC_RE = re.compile(r"\\[dt]?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}")
_NUM_RE = re.compile(r"^-?\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?$")


def normalize_answer(s: str) -> str:
    """Canonicalize an answer string. Numbers become a canonical decimal/fraction string.

    Strips: $, \\$, commas, spaces, \\text{...} wrappers (keeps inner text),
    \\%, %, \\!, \\, (thin spaces), trailing '.', leading '+', and trailing unit words
    after a number (e.g. '18 dollars' -> 18).
    """
    s = s.strip()
    s = _TEXT_RE.sub(r"\1", s)
    s = _FRAC_RE.sub(r"(\1)/(\2)", s)
    for tok in ("\\$", "$", "\\%", "%", "\\!", "\\,", "\\;", "\\ ", "\\left", "\\right"):
        s = s.replace(tok, "")
    s = s.replace(",", "").replace(" ", "")
    s = s.rstrip(".")
    s = s.lstrip("+")
    # "(3)/(4)" -> "3/4" for simple numeric fractions
    s = re.sub(r"^\((-?\d+(?:\.\d+)?)\)/\((\d+(?:\.\d+)?)\)$", r"\1/\2", s)
    # trailing unit words after a leading number: "18dollars" -> "18"
    m = re.match(r"^(-?\d+(?:\.\d+)?)([a-zA-Z]+)$", s)
    if m:
        s = m.group(1)
    if _NUM_RE.match(s):
        try:
            return _canonical_number(s)
        except (ValueError, ZeroDivisionError):
            pass
    return s


def _canonical_number(s: str) -> str:
    if "/" in s:
        num, den = s.split("/")
        val = Fraction(num) / Fraction(den)
    else:
        val = Fraction(s)
    if val.denominator == 1:
        return str(val.numerator)
    return f"{val.numerator}/{val.denominator}"


def parse_gsm8k_answer(answer_field: str) -> str:
    """GSM8K 'answer' field -> normalized number after '####'."""
    if "####" not in answer_field:
        raise ValueError(f"no '####' in GSM8K answer: {answer_field[-80:]!r}")
    return normalize_answer(answer_field.split("####")[-1])


def extract_answer(completion: str) -> str | None:
    """Normalized content of the last \\boxed{} in the completion, or None."""
    boxed = extract_last_boxed(completion)
    if boxed is None:
        return None
    return normalize_answer(boxed)


def reward(completion: str, ground_truth: str) -> float:
    pred = extract_answer(completion)
    if pred is None or pred == "":
        return 0.0
    return 1.0 if pred == normalize_answer(ground_truth) else 0.0


def rewards(completions: list[str], ground_truths: list[str]) -> list[float]:
    assert len(completions) == len(ground_truths)
    return [reward(c, g) for c, g in zip(completions, ground_truths)]

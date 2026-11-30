"""Verifiable rewards for GRPO on closed radiology questions.

TRL passes completions plus every extra dataset column as keyword arguments.
With conversational prompts each completion is a list of messages.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import first_yes_no, normalize  # noqa: E402


def _text(completion) -> str:
    if isinstance(completion, str):
        return completion
    content = completion[0]["content"]
    if isinstance(content, list):
        return " ".join(c.get("text", "") for c in content if isinstance(c, dict))
    return content


def accuracy_reward(completions, answer, **kwargs) -> list[float]:
    """1 if the answer matches the reference, else 0."""
    out = []
    for c, ref in zip(completions, answer):
        pred, ref_n = _text(c), normalize(ref)
        if ref_n in {"yes", "no"}:
            out.append(1.0 if first_yes_no(pred) == ref_n else 0.0)
        else:
            out.append(1.0 if normalize(pred) == ref_n else 0.0)
    return out


def format_reward(completions, answer, **kwargs) -> list[float]:
    """Short, direct answers: yes/no questions must start with yes or no."""
    out = []
    for c, ref in zip(completions, answer):
        words = normalize(_text(c)).split()
        if normalize(ref) in {"yes", "no"}:
            ok = bool(words) and words[0] in {"yes", "no"} and len(words) <= 3
        else:
            ok = 0 < len(words) <= 8
        out.append(0.2 if ok else 0.0)
    return out


def contradiction_penalty(completions, answer, **kwargs) -> list[float]:
    """Penalize answers that say both yes and no (hedging)."""
    out = []
    for c in completions:
        words = set(normalize(_text(c)).split())
        out.append(-0.5 if {"yes", "no"} <= words else 0.0)
    return out


REWARDS = [accuracy_reward, format_reward, contradiction_penalty]

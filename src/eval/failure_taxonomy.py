"""Tag wrong predictions with clinical failure codes (see docs/modos-de-falla.md).

Heuristic first pass; the manual review on day 5 corrects it.

Usage:
  python src/eval/failure_taxonomy.py --tags base sft grpo --task vqa --split test
Writes results/failure_modes_{task}_{split}.md and results/{tag}/review_{task}_{split}.csv
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import ROOT, first_yes_no, normalize, read_jsonl  # noqa: E402
from eval.evaluate import present_findings  # noqa: E402

CODES = ["LAT", "NEG", "YN", "MOD", "ORG", "HAL", "OMI", "FMT", "OTHER"]
SIDES = {"left", "right", "bilateral"}
MODALITIES = {"ct", "mri", "mr", "x ray", "xray", "radiograph", "ultrasound", "pet"}
ORGANS = {"chest", "lung", "lungs", "abdomen", "brain", "head", "neck", "pelvis", "heart", "liver", "kidney", "spine"}
NEG_WORDS = re.compile(r"\b(no|not|without|negative|absent|normal)\b")


def words(text: str) -> set[str]:
    return set(normalize(text).split())


def tag(row: dict) -> list[str]:
    ref, pred = row["answer"], row.get("prediction", "")
    rw, pw = words(ref), words(pred)
    codes = []
    if row["task"] == "report":
        rf, pf = present_findings(ref), present_findings(pred)
        if pf - rf:
            codes.append("HAL")
        if rf - pf:
            codes.append("OMI")
        if (rw & SIDES) and (pw & SIDES) and (rw & SIDES) != (pw & SIDES):
            codes.append("LAT")
        return codes
    if normalize(ref) in {"yes", "no"}:
        yn = first_yes_no(pred)
        if yn is None:
            codes.append("FMT")
        elif yn != normalize(ref):
            codes.append("YN")
        if len(pw) > 6:
            codes.append("FMT")
        return codes
    if (rw & SIDES) and (pw & SIDES) and (rw & SIDES) != (pw & SIDES):
        codes.append("LAT")
    if (rw & MODALITIES) and (pw & MODALITIES) and not (rw & pw & MODALITIES):
        codes.append("MOD")
    if (rw & ORGANS) and (pw & ORGANS) and not (rw & pw & ORGANS):
        codes.append("ORG")
    if bool(NEG_WORDS.search(normalize(ref))) != bool(NEG_WORDS.search(normalize(pred))):
        codes.append("NEG")
    return codes or ["OTHER"]


def is_wrong(row: dict) -> bool:
    s = row.get("score", {})
    if "correct" in s:
        return not s["correct"]
    return s.get("fp", 0) + s.get("fn", 0) > 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--task", default="vqa")
    ap.add_argument("--split", default="test")
    args = ap.parse_args()

    table = {}
    for t in args.tags:
        rows = read_jsonl(ROOT / "results" / t / f"predictions_{args.task}_{args.split}.jsonl")
        wrong = [r for r in rows if is_wrong(r)]
        counts = Counter()
        review = ROOT / "results" / t / f"review_{args.task}_{args.split}.csv"
        with open(review, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id", "source", "modality", "question", "answer", "prediction", "auto_codes", "manual_code", "comment"])
            for r in wrong:
                c = tag(r)
                counts.update(c)
                w.writerow([r["id"], r["source"], r.get("modality"), r.get("question"), r["answer"], r.get("prediction"), " ".join(c), "", ""])
        table[t] = (len(rows), len(wrong), counts)
        print(f"{t}: {len(wrong)}/{len(rows)} wrong -> {review}")

    lines = ["| Code | " + " | ".join(args.tags) + " |", "|---|" + "---|" * len(args.tags)]
    lines.append("| wrong / total | " + " | ".join(f"{w}/{n}" for n, w, _ in table.values()) + " |")
    for code in CODES:
        lines.append(f"| {code} | " + " | ".join(str(c[code]) for _, _, c in table.values()) + " |")
    out = ROOT / "results" / f"failure_modes_{args.task}_{args.split}.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

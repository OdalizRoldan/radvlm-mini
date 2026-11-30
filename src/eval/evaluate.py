"""Batched evaluation of a VLM (base or fine tuned checkpoint).

Writes:
  results/{tag}/predictions_{task}_{split}.jsonl
  results/{tag}/metrics_{task}_{split}.json

Metrics
  VQA closed: exact match after normalization (yes/no extracted from the answer).
  VQA open:   exact match and token recall of the reference answer.
  Report:     ROUGE-L F1 and a heuristic finding-level F1 that respects negation.

Example:
  python src/eval/evaluate.py --model Qwen/Qwen2.5-VL-3B-Instruct --tag base --split test
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DATA_DIR, ROOT, first_yes_no, image_path, normalize, read_jsonl, user_message, write_jsonl  # noqa: E402

FINDINGS = [
    "cardiomegaly", "effusion", "pneumothorax", "consolidation", "edema", "atelectasis",
    "pneumonia", "nodule", "mass", "fracture", "opacity", "emphysema", "granuloma",
]
NEGATION = re.compile(r"\b(no|without|negative for|free of|clear of|resolved)\b[^.]{0,60}$")


def present_findings(text: str) -> set[str]:
    """Findings mentioned without a preceding negation in the same sentence."""
    found = set()
    for sentence in re.split(r"[.\n]", text.lower()):
        for f in FINDINGS:
            idx = sentence.find(f)
            if idx >= 0 and not NEGATION.search(sentence[:idx]):
                found.add(f)
    return found


def lcs(a: list[str], b: list[str]) -> int:
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b):
            cur.append(prev[j] + 1 if x == y else max(prev[j + 1], cur[j]))
        prev = cur
    return prev[-1]


def rouge_l(pred: str, ref: str) -> float:
    p, r = normalize(pred).split(), normalize(ref).split()
    if not p or not r:
        return 0.0
    l = lcs(p, r)
    prec, rec = l / len(p), l / len(r)
    return 0.0 if l == 0 else 2 * prec * rec / (prec + rec)


def score_row(row: dict, pred: str) -> dict:
    if row["answer_type"] == "closed" and normalize(row["answer"]) in {"yes", "no"}:
        return {"correct": first_yes_no(pred) == normalize(row["answer"])}
    if row["task"] == "vqa":
        ref, hyp = normalize(row["answer"]), normalize(pred)
        ref_toks = ref.split()
        recall = sum(t in hyp.split() for t in ref_toks) / max(len(ref_toks), 1)
        return {"correct": hyp == ref, "recall": recall}
    ref_f, hyp_f = present_findings(row["answer"]), present_findings(pred)
    tp = len(ref_f & hyp_f)
    return {"rouge_l": rouge_l(pred, row["answer"]), "tp": tp, "fp": len(hyp_f - ref_f), "fn": len(ref_f - hyp_f)}


def aggregate(rows: list[dict]) -> dict:
    groups = defaultdict(list)
    for r in rows:
        groups["all"].append(r)
        groups[f"source={r['source']}"].append(r)
        groups[f"type={r['answer_type']}"].append(r)
        if not r.get("leaked"):
            groups["all_without_leaked"].append(r)
        if r.get("modality"):
            groups[f"modality={r['modality']}"].append(r)
    out = {}
    for name, g in sorted(groups.items()):
        m = {"n": len(g)}
        s = [r["score"] for r in g]
        if "correct" in s[0]:
            m["accuracy"] = sum(x["correct"] for x in s) / len(s)
        if any("recall" in x for x in s):
            rec = [x["recall"] for x in s if "recall" in x]
            m["open_recall"] = sum(rec) / len(rec)
        if "rouge_l" in s[0]:
            m["rouge_l"] = sum(x["rouge_l"] for x in s) / len(s)
            tp, fp, fn = (sum(x[k] for x in s) for k in ("tp", "fp", "fn"))
            m["finding_f1"] = 2 * tp / max(2 * tp + fp + fn, 1)
            m["finding_fp_per_report"] = fp / len(s)
        out[name] = m
    return out


def image_budget(model_name: str, max_pixels: int) -> dict:
    """Processor kwargs that cap visual tokens per image (the main cost driver)."""
    name = model_name.lower()
    config = Path(model_name) / "config.json"
    if config.exists():  # local checkpoint, e.g. checkpoints/sft: use its model_type
        name += " " + json.loads(config.read_text(encoding="utf-8")).get("model_type", "")
    if "qwen" in name:
        return {"max_pixels": max_pixels}
    if "smolvlm" in name or "idefics" in name:
        return {"do_image_splitting": False}  # one global view instead of up to 17 crops
    return {}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True, help="name for the results folder, e.g. base, sft, grpo")
    ap.add_argument("--task", choices=["vqa", "report"], default="vqa")
    ap.add_argument("--split", default="test")
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-samples", type=int)
    ap.add_argument("--attn", default="sdpa", help="sdpa or flash_attention_2")
    ap.add_argument("--dtype", default="bfloat16", help="bfloat16, or float16 on GPUs without bf16 (e.g. GTX 1650)")
    ap.add_argument("--max-pixels", type=int, default=512 * 28 * 28,
                    help="Qwen: pixel budget per image (512*28*28 is about 512 visual tokens)")
    args = ap.parse_args()

    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    rows = read_jsonl(args.data_dir / f"{args.task}_{args.split}.jsonl")
    if args.max_samples:
        rows = rows[: args.max_samples]

    processor = AutoProcessor.from_pretrained(args.model, **image_budget(args.model, args.max_pixels))
    processor.tokenizer.padding_side = "left"
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, dtype=getattr(torch, args.dtype), attn_implementation=args.attn, device_map="auto"
    ).eval()
    max_new = 32 if args.task == "vqa" else 256

    start = time.time()
    for i in range(0, len(rows), args.batch_size):
        batch = rows[i : i + args.batch_size]
        texts = [processor.apply_chat_template(user_message(r), add_generation_prompt=True, tokenize=False) for r in batch]
        images = [[Image.open(image_path(r, args.data_dir)).convert("RGB")] for r in batch]
        inputs = processor(text=texts, images=images, padding=True, return_tensors="pt").to(model.device)
        with torch.inference_mode():
            out = model.generate(**inputs, max_new_tokens=max_new, do_sample=False)
        preds = processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        for r, p in zip(batch, preds):
            r["prediction"] = p.strip()
            r["score"] = score_row(r, r["prediction"])
        print(f"{min(i + args.batch_size, len(rows))}/{len(rows)}", end="\r")
    elapsed = time.time() - start

    metrics = aggregate(rows)
    metrics["_meta"] = {
        "model": args.model, "split": args.split, "task": args.task,
        "seconds": round(elapsed, 1), "samples_per_second": round(len(rows) / max(elapsed, 1e-6), 2),
    }
    out_dir = ROOT / "results" / args.tag
    write_jsonl(rows, out_dir / f"predictions_{args.task}_{args.split}.jsonl")
    (out_dir / f"metrics_{args.task}_{args.split}.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

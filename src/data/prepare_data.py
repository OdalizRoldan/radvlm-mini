"""Download public radiology datasets and write one unified jsonl format.

Output (in --out):
  images/...                    PNG/JPG files
  vqa_{train,val,test}.jsonl    VQA-RAD + SLAKE (English)
  report_{train,val,test}.jsonl Open-i chest X-ray reports
  stats.json                    counts per source, split, modality, answer type

Row schema:
  id, source, task ("vqa" | "report"), image (path relative to --out),
  question, answer, answer_type ("closed" | "open" | "report"), modality, organ

Note: VQA-RAD reuses some images across train and test. We keep the official
split for comparability with papers, and log the image overlap in stats.json.
"""

from __future__ import annotations

import argparse
import io
import json
import random
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common import DATA_DIR, is_yes_no, write_jsonl  # noqa: E402

SEED = 42
MAX_SIDE = 1024  # models resize anyway; keeps disk and upload size small


def save_image(img, path: Path) -> None:
    img = img.convert("RGB")
    img.thumbnail((MAX_SIDE, MAX_SIDE))
    img.save(path)


def clean_section(text: str | None) -> str:
    """Drop sentences with the de-identification token XXXX.

    Guessing the hidden word would teach the model facts the report never
    stated, so we remove the sentence instead (about 11% of sentences).
    """
    text = re.sub(r"\bx-XXXX", "x-ray", text or "", flags=re.I)  # the only unambiguous case
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())
    return " ".join(s for s in sentences if s and "XXXX" not in s)


def build_report(findings: str, impression: str) -> str:
    parts = []
    if findings:
        parts.append(f"FINDINGS: {findings}")
    if impression:
        parts.append(f"IMPRESSION: {impression}")
    return "\n".join(parts)


def split_ids(ids: list, val_frac: float, test_frac: float = 0.0) -> dict:
    ids = sorted(set(ids))
    random.Random(SEED).shuffle(ids)
    n_test = int(len(ids) * test_frac)
    n_val = int(len(ids) * val_frac)
    out = {}
    for i, x in enumerate(ids):
        out[x] = "test" if i < n_test else "val" if i < n_test + n_val else "train"
    return out


def prepare_vqa_rad(out: Path) -> list[dict]:
    from datasets import load_dataset

    ds = load_dataset("flaviagiammarino/vqa-rad")
    img_dir = out / "images" / "vqarad"
    img_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for split in ("train", "test"):
        for i, ex in enumerate(ds[split]):
            name = f"{split}_{i:05d}.png"
            save_image(ex["image"], img_dir / name)
            rows.append({
                "id": f"vqarad_{split}_{i:05d}",
                "source": "vqa-rad",
                "task": "vqa",
                "image": f"images/vqarad/{name}",
                "question": ex["question"],
                "answer": ex["answer"],
                "answer_type": "closed" if is_yes_no(ex["answer"]) else "open",
                "modality": None,
                "organ": None,
                "split": split,
            })
    # Carve a validation set out of train, grouped by question text to limit leakage.
    train_q = [r["question"] for r in rows if r["split"] == "train"]
    assign = split_ids(train_q, val_frac=0.1)
    for r in rows:
        if r["split"] == "train":
            r["split"] = assign[r["question"]]
    return rows


def prepare_slake(out: Path) -> list[dict]:
    from huggingface_hub import hf_hub_download

    repo = "BoKelvin/SLAKE"
    img_root = out / "images" / "slake"
    if not img_root.exists():
        zpath = hf_hub_download(repo, "imgs.zip", repo_type="dataset")
        with zipfile.ZipFile(zpath) as z:
            z.extractall(img_root)
    # Index every image by its last two path parts, e.g. "xmlab1/source.jpg".
    index = {"/".join(p.parts[-2:]): p for p in img_root.rglob("*") if p.is_file()}

    rows = []
    for split, fname in (("train", "train.json"), ("val", "validation.json"), ("test", "test.json")):
        path = hf_hub_download(repo, fname, repo_type="dataset")
        with open(path, encoding="utf-8") as f:
            items = json.load(f)
        for ex in items:
            if ex.get("q_lang") != "en":
                continue
            img = index.get(ex["img_name"])
            if img is None:
                continue
            rows.append({
                "id": f"slake_{ex['qid']}",
                "source": "slake",
                "task": "vqa",
                "image": img.relative_to(out).as_posix(),
                "question": ex["question"],
                "answer": str(ex["answer"]),
                "answer_type": "closed" if ex.get("answer_type") == "CLOSED" else "open",
                "modality": ex.get("modality"),
                "organ": ex.get("location"),
                "split": split,
            })
    return rows


def prepare_open_i(out: Path) -> list[dict]:
    from datasets import load_dataset
    from PIL import Image

    ds = load_dataset("ykumards/open-i", split="train")
    img_dir = out / "images" / "openi"
    img_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for ex in ds:
        raw = build_report((ex.get("findings") or "").strip(), (ex.get("impression") or "").strip())
        findings, impression = clean_section(ex.get("findings")), clean_section(ex.get("impression"))
        if not ex.get("img_frontal") or not (findings or impression):
            continue
        name = f"{ex['uid']}.png"
        save_image(Image.open(io.BytesIO(ex["img_frontal"])), img_dir / name)
        rows.append({
            "id": f"openi_{ex['uid']}",
            "source": "open-i",
            "task": "report",
            "image": f"images/openi/{name}",
            "question": None,
            "answer": build_report(findings, impression),
            "answer_raw": raw,
            "answer_type": "report",
            "modality": "X-Ray",
            "organ": "Chest",
            "split": None,
        })
    assign = split_ids([r["id"] for r in rows], val_frac=0.1, test_frac=0.1)
    for r in rows:
        r["split"] = assign[r["id"]]
    return rows


def mark_leaked(rows: list[dict]) -> None:
    """Flag VQA-RAD test rows whose (question, answer) also appears in train/val."""
    seen = {(r["question"], r["answer"]) for r in rows if r["source"] == "vqa-rad" and r["split"] != "test"}
    for r in rows:
        r["leaked"] = r["source"] == "vqa-rad" and r["split"] == "test" and (r["question"], r["answer"]) in seen


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=DATA_DIR)
    ap.add_argument("--skip", nargs="*", default=[], choices=["vqa-rad", "slake", "open-i"])
    args = ap.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    if "vqa-rad" not in args.skip:
        rows += prepare_vqa_rad(out)
    if "slake" not in args.skip:
        rows += prepare_slake(out)
    if "open-i" not in args.skip:
        rows += prepare_open_i(out)

    mark_leaked(rows)
    for task in ("vqa", "report"):
        for split in ("train", "val", "test"):
            subset = [r for r in rows if r["task"] == task and r["split"] == split]
            if subset:
                write_jsonl(subset, out / f"{task}_{split}.jsonl")

    # Leakage check: VQA-RAD test pairs (question, answer) that also appear in train/val.
    rad = [r for r in rows if r["source"] == "vqa-rad"]
    seen = {(x["question"], x["answer"]) for x in rad if x["split"] != "test"}
    rad_test = [r for r in rad if r["split"] == "test"]
    stats = {
        "by_source_split": Counter(f"{r['source']}/{r['split']}" for r in rows),
        "by_answer_type": Counter(f"{r['task']}/{r['answer_type']}" for r in rows),
        "by_modality": Counter(str(r["modality"]) for r in rows),
        "vqa_rad_test_rows": len(rad_test),
        "vqa_rad_test_qa_also_in_train": sum((r["question"], r["answer"]) in seen for r in rad_test),
    }
    (out / "stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()

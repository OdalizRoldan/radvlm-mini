"""Shared helpers: paths, jsonl IO, prompts and answer normalization."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "processed"

VQA_INSTRUCTION = (
    "You are a radiology assistant. Answer the question about the image. "
    "For yes/no questions answer only 'yes' or 'no'. Otherwise answer in a few words."
)
REPORT_INSTRUCTION = (
    "You are a radiology assistant. Write the FINDINGS and IMPRESSION "
    "for this chest X-ray in the style of a radiology report."
)


def read_jsonl(path: str | Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(rows: list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def user_text(row: dict) -> str:
    if row["task"] == "report":
        return REPORT_INSTRUCTION
    return f"{VQA_INSTRUCTION}\nQuestion: {row['question']}"


def user_message(row: dict) -> list[dict]:
    """Conversational user turn with one image placeholder (TRL vision format)."""
    return [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": user_text(row)}]}]


def image_path(row: dict, data_dir: Path = DATA_DIR) -> str:
    return str((data_dir / row["image"]).resolve())


_PUNCT = re.compile(r"[^\w\s]")


def normalize(text: str) -> str:
    text = text.strip().lower()
    text = _PUNCT.sub(" ", text)
    text = re.sub(r"\s+", " ", text).strip()
    for article in ("the ", "a ", "an "):
        if text.startswith(article):
            text = text[len(article):]
    return text


def is_yes_no(answer: str) -> bool:
    return normalize(answer) in {"yes", "no"}


def first_yes_no(text: str) -> str | None:
    m = re.search(r"\b(yes|no)\b", normalize(text))
    return m.group(1) if m else None

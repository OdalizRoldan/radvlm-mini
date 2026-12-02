---
license: other
base_model: Qwen/Qwen2.5-VL-3B-Instruct
tags: [radiology, medical-vqa, vision-language, grpo, research-only]
datasets: [flaviagiammarino/vqa-rad, BoKelvin/SLAKE, ykumards/open-i]
---

<!-- Draft, not uploaded: the project publishes no weights because of the Open-i license (docs/decisiones.md, 2026-12-02). -->

# RadVLM mini (Qwen2.5-VL-3B, SFT + GRPO)

> **Not for clinical use.** A one week research and learning project. It gets left and right wrong on about 7 of every 10 laterality questions and writes the same normal report for every chest X-ray.

## What it is

Qwen2.5-VL-3B-Instruct after:
1. **Full supervised fine tuning** (no LoRA, 3.75 B trainable parameters including the vision encoder) on VQA-RAD, SLAKE (English) and Open-i reports: 2 epochs, lr 1e-5 cosine, effective batch 32, FSDP full shard on 2x H100, bf16, activation checkpointing, FlashAttention 2.
2. **GRPO** on closed (yes/no and choice) VQA questions: 1 epoch, 8 samples per question, accuracy and format rewards, no KL term.

Code, data preparation and every number below: https://github.com/OdalizRoldan/radvlm-mini

## Results (VQA-RAD + SLAKE test, 1,512 questions)

| | Base | SFT | SFT + GRPO |
|---|---|---|---|
| Overall accuracy | 45.6% | 63.9% | 64.4% |
| Closed questions | 72.9% | 72.1% | 72.0% |
| Open questions (exact match) | 24.1% | 57.4% | 58.3% |
| Questions not seen in train (439) | 44.4% | 48.5% | 49.9% |
| Answers containing left or right (127) | 10.2% | 28.3% | 29.1% |

A blind baseline that never looks at the image scores 47.0% overall.

Report generation (Open-i test, 366 studies): the SFT model produces **one identical normal report for every study** (ROUGE-L 0.325, finding F1 0). Do not use it for reports.

## Known failure modes

- Laterality: names the wrong side for pneumonia, pneumothorax and line positions.
- Answers from training priors instead of the image (for example T1 vs T2 weighting).
- Worse than the base model at organ presence and modality questions.
- Report generation has collapsed to a single normal template, so every abnormal study is missed.

Details: `docs/modos-de-falla.md` in the repository.

## Data and license

| Dataset | License |
|---|---|
| VQA-RAD | CC0 1.0 |
| SLAKE | CC BY 4.0 |
| Open-i (Indiana University CXR) | CC BY-ND 4.0 |

**Open question before release:** CC BY-ND forbids sharing adapted material. Whether model weights fine tuned on Open-i count as adapted material is unsettled. The cautious options are to publish only a model trained without Open-i (VQA only), or to publish code and results without weights.

## Intended use

Research and education on medical VLM training and evaluation. Not for diagnosis, triage or any decision about a patient.

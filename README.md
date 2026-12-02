# RadVLM mini

A one week project: full fine tuning and post training of a small vision language model (VLM) for radiology, with distributed training and a clinical failure mode analysis.

> **Not for clinical use.** This is a research and learning project trained on small public datasets.

## Goal

Show, end to end and in public, the work a radiology foundation model team does every day:

1. Curate and unify public radiology datasets (VQA and report generation).
2. Measure a baseline VLM before touching it.
3. **Full supervised fine tuning** (no LoRA) with **FSDP**, **bf16 mixed precision**, **activation checkpointing** and **FlashAttention 2** on multiple GPUs.
4. **Post training with GRPO** using verifiable rewards on closed questions.
5. Study **clinical failure modes** (laterality, hallucinated findings, negation, wrong modality), not only test set numbers.
6. Handle **DICOM** input (windowing, photometric interpretation) before it reaches the model.

## Data

| Dataset | Task | Size | License |
|---|---|---|---|
| [VQA-RAD](https://huggingface.co/datasets/flaviagiammarino/vqa-rad) | VQA (CT, MRI, X-ray) | 1,793 train / 451 test | CC0 1.0 |
| [SLAKE](https://huggingface.co/datasets/BoKelvin/SLAKE) (English only) | VQA with organ and modality labels | about 14k QA pairs (en + zh) | CC BY 4.0 |
| [Open-i, Indiana University CXR](https://huggingface.co/datasets/ykumards/open-i) | Report generation | 3,851 studies | CC BY-ND 4.0 (check before releasing weights trained on it) |

## DICOM preprocessing

`src/data/dicom_utils.py` turns raw DICOM into model input: rescale to Hounsfield units, apply a clinical window, invert MONOCHROME1. Same CT slice with three windows:

| Soft tissue (40/400) | Lung (-600/1500) | Bone (400/1800) |
|---|---|---|
| ![](docs/img/dicom_demo_soft_tissue.png) | ![](docs/img/dicom_demo_lung.png) | ![](docs/img/dicom_demo_bone.png) |

## Model

Default: `Qwen/Qwen2.5-VL-3B-Instruct`. Fallback for small budgets: `HuggingFaceTB/SmolVLM-Instruct`.

## Repository layout

```
configs/         accelerate FSDP config
docs/            plan, daily log, decisions, failure modes (Spanish)
scripts/         GPU pod setup and launch scripts
src/data/        dataset preparation and DICOM utilities
src/eval/        evaluation and failure taxonomy
src/train/       SFT and GRPO training
results/         metrics and predictions (committed), checkpoints (ignored)
```

## Quickstart

```bash
pip install -r requirements.txt
python src/data/prepare_data.py --out data/processed
python src/data/dicom_utils.py --demo
python src/eval/evaluate.py --model Qwen/Qwen2.5-VL-3B-Instruct --split test --tag base
bash scripts/run_sft.sh          # multi GPU, FSDP
bash scripts/run_grpo.sh
python src/eval/evaluate.py --model checkpoints/sft --split test --tag sft
```

## Results

| Model | VQA closed acc | VQA open recall | Report metrics | Notes |
|---|---|---|---|---|
| Base (Qwen2.5-VL-3B) | 72.9% | 36.8% (exact 24.1%) | ROUGE-L 0.119, finding F1 0.04, 0.84 false findings per report | 1x L40S, 10.3 VQA samples/s |
| Blind (question only, no image) | 61.2% | exact 35.9% | n/a | lower bound: answers from train priors |
| SFT (full, FSDP, 2 epochs) | 72.1% | 65.0% (exact 57.4%) | ROUGE-L 0.325 but **mode collapse**: one identical normal report for all 366 studies | 2x H100, FSDP full shard, FlashAttention 2, 30 min |
| SFT + GRPO (closed questions, 1 epoch) | 72.0% | 66.0% (exact 58.3%) | not trained on reports | 2x H100, 29 min, 8 samples per question. Yes/no errors became balanced (83 vs 82, was 95 vs 63) but closed accuracy did not move; by the end 90% of sample groups had equal rewards (no gradient) |

Training curves: W&B link TBD. Weights: Hugging Face link TBD.

## Clinical failure modes

Full analysis in Spanish: [docs/modos-de-falla.md](docs/modos-de-falla.md). It combines automatic tags with a manual review of 66 VQA errors and 6 abnormal reports.

- **Most of the SFT gain comes from questions seen in train.** 1,073 of 1,512 test questions appear word for word in train, with a different image. On those, accuracy went from 46% to 70%. On the 439 new questions it only went from 44% to 49%. In 14 of the 66 reviewed errors, the model gave the most frequent train answer for that question instead of reading the image.
- **Laterality is the most serious error and was not fixed.** On questions whose answer contains left or right, accuracy is 10% for base, 28% for SFT and 29% for GRPO. Examples include pneumonia, pneumothorax and a line tip reported on the opposite side. SLAKE labels appear to mix the image side and the patient side.
- **Fine tuning also broke things the base model did right.** The base was correct and SFT wrong on 105 questions, mostly modality, main organ and organ presence. Organ presence accuracy fell from 73% to 66% to 63%.
- **GRPO barely changed the model.** It gave the same answer as SFT on 91% of questions, fixing 44 and breaking 37.
- **Exact match is strict.** Some errors are right in substance, for example "right sided pleural effusion" against the reference "right side".
- **Reports: the base model invents findings and the SFT model omits them.** The base writes a generic template that misses effusions, a fracture and cardiomegaly. The SFT model writes the same normal report for every study, so every abnormal study is missed, even though its ROUGE looks better.

"""DICOM to model input: rescale, windowing, photometric handling.

Raw DICOM pixels are not images yet. Before a VLM sees them we need to:
  1. Apply RescaleSlope / RescaleIntercept (CT values become Hounsfield units).
  2. Apply a window (center/width) so the relevant tissue uses the 0..255 range.
  3. Invert MONOCHROME1 images, where higher values mean darker.

Usage:
  python src/data/dicom_utils.py --demo                 # pydicom sample CT
  python src/data/dicom_utils.py --file scan.dcm --preset lung --out lung.png
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

# Common CT windows (center, width) in Hounsfield units.
WINDOWS = {
    "soft_tissue": (40, 400),
    "lung": (-600, 1500),
    "bone": (400, 1800),
    "brain": (40, 80),
}


def to_hu(ds) -> np.ndarray:
    arr = ds.pixel_array.astype(np.float32)
    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    return arr * slope + intercept


def _first(value) -> float:
    try:
        return float(value[0])
    except (TypeError, IndexError):
        return float(value)


def window(arr: np.ndarray, center: float, width: float) -> np.ndarray:
    lo, hi = center - width / 2, center + width / 2
    out = np.clip(arr, lo, hi)
    return ((out - lo) / max(hi - lo, 1e-6) * 255.0).astype(np.uint8)


def dicom_to_image(path: str | Path, preset: str | None = None):
    """Return a PIL RGB image ready for the VLM processor, plus metadata."""
    import pydicom
    from PIL import Image

    ds = pydicom.dcmread(str(path))
    arr = to_hu(ds)
    if arr.ndim == 3:  # multi frame: take the middle frame
        arr = arr[arr.shape[0] // 2]

    if preset:
        center, width = WINDOWS[preset]
    elif "WindowCenter" in ds and "WindowWidth" in ds:
        center, width = _first(ds.WindowCenter), _first(ds.WindowWidth)
    else:  # fall back to the 1st..99th percentile range
        lo, hi = np.percentile(arr, [1, 99])
        center, width = (lo + hi) / 2, hi - lo

    img = window(arr, center, width)
    if getattr(ds, "PhotometricInterpretation", "") == "MONOCHROME1":
        img = 255 - img

    meta = {
        "modality": getattr(ds, "Modality", None),
        "body_part": getattr(ds, "BodyPartExamined", None),
        "window": (center, width),
        "shape": arr.shape,
    }
    return Image.fromarray(img).convert("RGB"), meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--file", type=Path)
    ap.add_argument("--demo", action="store_true", help="use pydicom's sample CT")
    ap.add_argument("--preset", choices=list(WINDOWS))
    ap.add_argument("--out", type=Path, default=Path("results/dicom_demo.png"))
    args = ap.parse_args()

    if args.demo:
        from pydicom.data import get_testdata_file

        path = get_testdata_file("CT_small.dcm")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        for preset in ("soft_tissue", "lung", "bone"):
            img, meta = dicom_to_image(path, preset)
            target = args.out.with_name(f"{args.out.stem}_{preset}.png")
            img.save(target)
            print(f"{preset}: {meta} -> {target}")
        return

    if not args.file:
        ap.error("pass --file or --demo")
    img, meta = dicom_to_image(args.file, args.preset)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    img.save(args.out)
    print(meta, "->", args.out)


if __name__ == "__main__":
    main()

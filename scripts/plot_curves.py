"""Draw the SFT and GRPO training curves as standalone SVG files for the README.

  python scripts/plot_curves.py

Reads results/sft/curves.json and results/grpo/curves.json, writes
docs/img/curves_sft.svg and docs/img/curves_grpo.svg. No plotting library needed;
the SVGs switch to dark colors when the viewer prefers a dark theme.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

STYLE = """<style>
  .bg{fill:#ffffff} .t1{fill:#191919} .t2{fill:#666666} .grid{stroke:#e6e6e6} .axis{stroke:#bdbdbd}
  .s1{stroke:#257de0;fill:#257de0} .s2{stroke:#f47230;fill:#f47230}
  @media (prefers-color-scheme: dark){
    .bg{fill:#191919} .t1{fill:#efefef} .t2{fill:#9c9c9c} .grid{stroke:#2e2e2e} .axis{stroke:#555555}
    .s1{stroke:#338ced;fill:#338ced} .s2{stroke:#e76624;fill:#e76624}
  }
  text{font-family:-apple-system,"Segoe UI",Helvetica,Arial,sans-serif}
</style>"""


def nice_ticks(lo: float, hi: float, n: int = 4) -> list[float]:
    import math

    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    s = next(m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw)
    first = math.ceil(lo / s - 1e-9) * s
    return [round(first + i * s, 6) for i in range(int((hi - first) / s + 1e-9) + 1)]


def panel(x0, y0, w, h, series, title, y_range, y_fmt, x_label="epoch", note=None):
    """One chart panel. series: list of (css_class, label, [(x, y)], show_dots)."""
    out = []
    pl, pr, pt, pb = 44, 14, 46, 34  # inner padding
    ix0, iy0, iw, ih = x0 + pl, y0 + pt, w - pl - pr, h - pt - pb
    lo, hi = y_range
    xs = [x for _, _, pts, _ in series for x, _ in pts]
    xmax = max(xs)

    def sx(x):
        return ix0 + iw * x / xmax

    def sy(y):
        return iy0 + ih * (1 - (y - lo) / (hi - lo))

    out.append(f'<text class="t1" x="{x0 + 4}" y="{y0 + 16}" font-size="13" font-weight="600">{title}</text>')
    if note:
        out.append(f'<text class="t2" x="{x0 + 4}" y="{y0 + 29}" font-size="11">{note}</text>')
    for t in nice_ticks(lo, hi):
        y = sy(t)
        out.append(f'<line class="grid" x1="{ix0}" x2="{ix0 + iw}" y1="{y:.1f}" y2="{y:.1f}" stroke-width="1"/>')
        out.append(f'<text class="t2" x="{ix0 - 6}" y="{y + 4:.1f}" font-size="10" text-anchor="end">{y_fmt(t)}</text>')
    out.append(f'<line class="axis" x1="{ix0}" x2="{ix0 + iw}" y1="{iy0 + ih}" y2="{iy0 + ih}" stroke-width="1"/>')
    for t in nice_ticks(0, xmax, 4):
        x = sx(t)
        out.append(f'<text class="t2" x="{x:.1f}" y="{iy0 + ih + 14}" font-size="10" text-anchor="middle">{t:g}</text>')
    out.append(f'<text class="t2" x="{ix0 + iw}" y="{iy0 + ih + 28}" font-size="10" text-anchor="end">{x_label}</text>')
    for cls, label, pts, dots in series:
        d = " ".join(f"{'M' if i == 0 else 'L'}{sx(x):.1f},{sy(y):.1f}" for i, (x, y) in enumerate(pts))
        out.append(f'<path class="{cls}" d="{d}" stroke-width="2" stroke-linejoin="round" style="fill:none"/>')
        if dots:
            for x, y in pts:
                out.append(f'<circle class="bg" cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="5.5"/>')
                out.append(f'<circle class="{cls}" cx="{sx(x):.1f}" cy="{sy(y):.1f}" r="3.5" stroke-width="0"/>')
        if label:  # direct label at the line end
            x, y = pts[-1]
            out.append(f'<text class="t1" x="{sx(x) - 4:.1f}" y="{sy(y) - 8:.1f}" font-size="11" text-anchor="end">{label}</text>')
    return out


def svg(width, height, body, desc):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}" role="img">'
            f"<title>{desc}</title>{STYLE}"
            f'<rect class="bg" width="{width}" height="{height}"/>' + "".join(body) + "</svg>\n")


def main() -> None:
    sft = json.loads((ROOT / "results/sft/curves.json").read_text())
    grpo = json.loads((ROOT / "results/grpo/curves.json").read_text())
    out_dir = ROOT / "docs/img"

    train = [(p["epoch"], p["loss"]) for p in sft["train"]]
    val = [(p["epoch"], p["loss"]) for p in sft["eval"]]
    hi = max(y for _, y in train + val)
    body = panel(0, 0, 560, 260, [("s1", None, train, False), ("s2", None, val, True)],
                 "SFT loss (full fine tuning, 2x H100, FSDP)", (0, hi * 1.05), lambda v: f"{v:.1f}",
                 note="validation loss falls at every evaluation: no visible overfitting")
    body += [  # legend, top right
        '<rect class="s1" x="392" y="8" width="12" height="3" rx="1.5"/>',
        '<text class="t2" x="408" y="13" font-size="11">train</text>',
        '<circle class="s2" cx="455" cy="10" r="3.5"/>',
        '<text class="t2" x="463" y="13" font-size="11">validation</text>',
    ]
    (out_dir / "curves_sft.svg").write_text(svg(560, 260, body, "SFT train and validation loss by epoch"), encoding="utf-8")

    pts = grpo["train"]
    panels = [
        ("Sampled answer accuracy", [(p["epoch"], p["accuracy"]) for p in pts], (0.5, 1.0), lambda v: f"{v:.0%}", "reward does not climb"),
        ("Groups with no learning signal", [(p["epoch"], p["zero_std"]) for p in pts], (0, 1.0), lambda v: f"{v:.0%}", "all 8 answers got the same reward"),
        ("Policy entropy", [(p["epoch"], p["entropy"]) for p in pts], (0, 0.25), lambda v: f"{v:.2f}", "the model grows overconfident"),
    ]
    body = []
    for k, (title, series, rng, fmt, note) in enumerate(panels):
        body += panel(k * 300, 0, 300, 240, [("s1", None, series, False)], title, rng, fmt, note=note)
    (out_dir / "curves_grpo.svg").write_text(svg(900, 240, body, "GRPO training: accuracy, share of zero variance groups, entropy"), encoding="utf-8")
    print("wrote", out_dir / "curves_sft.svg", "and", out_dir / "curves_grpo.svg")


if __name__ == "__main__":
    main()

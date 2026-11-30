#!/usr/bin/env python3
"""Workflow diagram of the ELReweighter package.

Adapted for this report from the flowchart in the package documentation
(multih_models/docs/content/tools/elreweighter.md), redrawn as a single
left-to-right chain so that it occupies about a quarter of a page.

The layout carries the argument of the text: the chain runs from the samples an
analysis already owns to the shapes it already feeds to its fit, the coefficients
published with this report enter from above as a file rather than as code, and
the statistical analysis at the end is untouched.

Usage:
    source /cvmfs/sft.cern.ch/lcg/views/LCG_107/x86_64-el9-gcc13-opt/setup.sh
    python3 elr_workflow.py [--outdir ../../Figures]
"""

import argparse
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

# Petroff-derived palette, as elsewhere in the report suite.
C_SRC = "#5790fc"     # inputs
C_PROC = "#9c9ca1"    # steps performed by the tool
C_RES = "#7a9a01"     # what the tool hands back
C_EXT = "#f89c20"     # the statistical analysis, left untouched
INK = "#1a1a1a"
SUB = "#55555c"

W, H = 1.88, 1.04     # box size; tall enough for a wrapped title plus subtitle
GAP = 0.20            # horizontal gap between boxes
Y = 0.0               # main chain baseline


def box(ax, x, y, title, sub=None, edge=C_PROC, fill="#f5f5f6", dashed=False,
        w=W, h=H, mono=False):
    """A box whose text is laid out to fit, not to overflow.

    Title and subtitle may both be multi-line; the block is centred vertically
    from the actual line counts rather than from fixed offsets, which is what
    kept the earlier version from fitting.
    """
    ax.add_patch(FancyBboxPatch(
        (x - w / 2, y - h / 2), w, h,
        boxstyle="round,pad=0.03,rounding_size=0.07",
        linewidth=0.9, edgecolor=edge, facecolor=fill,
        linestyle=(0, (3.5, 2)) if dashed else "solid", zorder=3))

    fs_t, fs_s = 7.0, 6.2
    lh_t, lh_s = 0.150, 0.145
    tl = title.split("\n")
    sl = sub.split("\n") if sub else []
    total = len(tl) * lh_t + (len(sl) * lh_s + 0.05 if sl else 0.0)
    cur = y + total / 2 - lh_t / 2

    fam = "monospace" if mono else "sans-serif"
    for line in tl:
        ax.text(x, cur, line, ha="center", va="center", fontsize=fs_t,
                color=INK, fontweight="semibold", family=fam, zorder=4)
        cur -= lh_t
    if sl:
        cur -= 0.05 - (lh_t - lh_s) / 2
        for line in sl:
            ax.text(x, cur, line, ha="center", va="center", fontsize=fs_s,
                    color=SUB, zorder=4)
            cur -= lh_s
    return (x, y, w, h)


def arrow(ax, a, b, vertical=False):
    (xa, ya, wa, ha), (xb, yb, wb, hb) = a, b
    if vertical:
        start, end = (xa, ya - ha / 2), (xb, yb + hb / 2)
    else:
        start, end = (xa + wa / 2, ya), (xb - wb / 2, yb)
    ax.add_patch(FancyArrowPatch(
        start, end, arrowstyle="-|>", mutation_scale=7.5,
        linewidth=0.9, color="#6a6a70", shrinkA=1.2, shrinkB=1.2, zorder=2))


def make(outdir):
    fig, ax = plt.subplots(figsize=(6.6, 2.25))

    step = W + GAP
    margin = 0.16
    xs = [margin + W / 2 + i * step for i in range(5)]

    samples = box(ax, xs[0], Y, "Samples after last\nanalysis stage",
                  "ROOT trees at the\ngenerated points",
                  edge=C_SRC, fill="#eef3fe")
    weight = box(ax, xs[1], Y, "Event list",
                 "$m_{HH}$, $p_T^{HH}$, $\\cos\\theta^{*}$;\n"
                 "$w_i$ and $\\sigma_{w_i}$\nper event")
    comb = box(ax, xs[2], Y, "Shapes per target",
               "nominal / up / down,\nweighted average\nover inputs")
    shapes = box(ax, xs[3], Y, "Reweighted shapes",
                 "any number of\ntarget points", edge=C_RES, fill="#f2f7e6")
    fit = box(ax, xs[4], Y, "Statistical analysis",
              "only adding templates", edge=C_EXT, fill="#fef4e6", dashed=True)

    # the coefficients enter from above, as a file
    coeff = box(ax, xs[1], Y + 1.30, "$A$-coefficients $\\to$ correctionlib file",
                "published with this report", edge=C_SRC, fill="#eef3fe",
                w=2 * W + GAP, h=0.62)

    for a, b in ((samples, weight), (weight, comb), (comb, shapes),
                 (shapes, fit)):
        arrow(ax, a, b)
    arrow(ax, coeff, weight, vertical=True)

    # the region the tool is responsible for
    x0 = xs[1] - W / 2 - 0.16
    x1 = xs[2] + W / 2 + 0.16
    y0, y1 = Y - H / 2 - 0.28, Y + H / 2 + 0.14
    ax.add_patch(FancyBboxPatch(
        (x0, y0), x1 - x0, y1 - y0,
        boxstyle="round,pad=0.02,rounding_size=0.08",
        linewidth=0.9, edgecolor="#c9c9cf", facecolor="none",
        linestyle=(0, (4, 2.5)), zorder=1))
    ax.text((x0 + x1) / 2, y0 + 0.11, "ELReweighter", ha="center", va="center",
            fontsize=6.6, style="italic", color="#8a8a92", family="monospace",
            zorder=4)

    ax.set_xlim(0, xs[-1] + W / 2 + margin)
    ax.set_ylim(y0 - 0.18, Y + 1.30 + 0.62 / 2 + 0.14)
    ax.set_aspect("equal")
    ax.axis("off")
    fig.tight_layout(pad=0.12)

    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, "elr_workflow.pdf")
    fig.savefig(out)
    plt.close(fig)
    print("wrote", out)
    return out


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser()
    p.add_argument("--outdir", default=os.path.join(here, "..", "..", "Figures"))
    make(p.parse_args().outdir)

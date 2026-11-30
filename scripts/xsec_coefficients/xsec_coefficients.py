#!/usr/bin/env python3
"""Total cross section A-coefficients from the 3D differential ELR fit.

The reweighting coefficients released with this report are differential: one set
of 23 HEFT A-coefficients per cell of the (pT^HH, theta*, m_HH) grid, together
with the 23x23 covariance of the fit in that cell.  The total cross section
parameterisation is the sum of those cells,

    A_i^tot = sum_cells A_i^cell ,

and, treating the cells as statistically independent -- they are disjoint sets of
events, each fitted on its own,

    Cov^tot = sum_cells Cov^cell ,      sigma(A_i^tot) = sqrt(Cov^tot_ii) .

The independence assumption is the only approximation here.  It is not exact: all
cells are fitted against the same basis samples, so a fluctuation in the
normalisation of one basis point moves every cell in the same direction.  That
residual correlation is not captured by the per-cell covariances, which is why
the uncertainties below should be read as the fit uncertainty of the summed
coefficients and not as the full uncertainty of the predicted cross section.

Coefficient ordering
--------------------
The JSON files store the 23 coefficients in the order used by the POWHEG/CMS
implementation (kt^4, c2^2, kt^2 kl^2, ...), which is *not* the order of Eq. (2)
of this report.  MONOMIALS below is the JSON order and REPORT_ORDER maps it onto
the report's A_1 ... A_23, so the tables can be read against the main text.  The
mapping was verified to be a bijection of the 23 monomials.

Usage
-----
    source /cvmfs/sft.cern.ch/lcg/views/LCG_107/x86_64-el9-gcc13-opt/setup.sh
    python3 xsec_coefficients.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPORT = os.path.abspath(os.path.join(HERE, "..", ".."))
DEFAULT_JSONDIR = os.path.join(REPORT, "json_files_placeholder")

STEM = "IRLS_3D_theta_pthh_1000mhhrange_HEFT_{energy}"
ENERGIES = [("13TeV", "13"), ("13p6TeV", "13.6")]

# Order in which the coefficients sit inside the JSON files, as (python monomial,
# LaTeX monomial).  This is the POWHEG/CMS ordering.
MONOMIALS = [
    ("kt**4",            r"\kappa_t^4"),
    ("c2**2",            r"c_2^2"),
    ("kt**2*kl**2",      r"\kappa_\lambda^2\kappa_t^2"),
    ("cg**2*kl**2",      r"\kappa_\lambda^2 c_g^2"),
    ("c2g**2",           r"c_{2g}^2"),
    ("c2*kt**2",         r"\kappa_t^2 c_2"),
    ("kl*kt**3",         r"\kappa_\lambda\kappa_t^3"),
    ("kt*kl*c2",         r"\kappa_\lambda\kappa_t c_2"),
    ("cg*kl*c2",         r"\kappa_\lambda c_2 c_g"),
    ("c2*c2g",           r"c_2 c_{2g}"),
    ("cg*kl*kt**2",      r"\kappa_\lambda\kappa_t^2 c_g"),
    ("c2g*kt**2",        r"\kappa_t^2 c_{2g}"),
    ("kl**2*cg*kt",      r"\kappa_\lambda^2\kappa_t c_g"),
    ("c2g*kt*kl",        r"\kappa_\lambda\kappa_t c_{2g}"),
    ("cg*c2g*kl",        r"\kappa_\lambda c_g c_{2g}"),
    ("kt**3*cg",         r"\kappa_t^3 c_g"),
    ("kt*c2*cg",         r"\kappa_t c_2 c_g"),
    ("kt*cg**2*kl",      r"\kappa_\lambda\kappa_t c_g^2"),
    ("cg*kt*c2g",        r"\kappa_t c_g c_{2g}"),
    ("kt**2*cg**2",      r"\kappa_t^2 c_g^2"),
    ("c2*cg**2",         r"c_2 c_g^2"),
    ("cg**3*kl",         r"\kappa_\lambda c_g^3"),
    ("cg**2*c2g",        r"c_g^2 c_{2g}"),
]

# Position of each JSON coefficient in the numbering of Eq. (2) of the report.
# REPORT_ORDER[j] = i means JSON coefficient j is the report's A_i.
REPORT_ORDER = [1, 6, 3, 12, 7, 4, 2, 5, 15, 14, 11, 8, 13, 10, 9,
                19, 23, 21, 17, 18, 22, 20, 16]

# The three monomials that survive at the SM point (c2 = cg = c2g = 0).
SM_JSON_INDICES = [0, 2, 6]          # kt^4, kt^2 kl^2, kl kt^3

PB_TO_FB = 1000.0


# Above this m_HH the fit is one dimensional: the (pT^HH, theta*) cells are not
# fitted separately, and the single 1D result is written into all 36 of them.
# Summing over cells there would multiply those bins by 36.  The threshold is the
# one named in the file stem (1000mhhrange) and is verified on load.
MHH_1D_THRESHOLD = 1000.0


def bin_low_edge(mbin: str) -> float:
    return float(mbin.split("-")[0])


def load_energy(jsondir: str, energy: str):
    """Summed coefficient vector and summed covariance for one energy."""
    stem = os.path.join(jsondir, STEM.format(energy=energy))
    with open(stem + "_coeffs.json") as fh:
        coeffs = json.load(fh)
    with open(stem + "_cov.json") as fh:
        cov = json.load(fh)

    cells = list(coeffs)
    first = cells[0]

    total = np.zeros(23)
    total_cov = np.zeros((23, 23))
    n2d = n1d = 0
    for mbin in coeffs[first]:
        onedim = bin_low_edge(mbin) >= MHH_1D_THRESHOLD
        # In the 1D regime every cell holds the same fit, so take one of them.
        use = [first] if onedim else cells
        for cell in use:
            total += np.asarray(coeffs[cell][mbin]["fitted_parameters"], dtype=float)
            try:
                c = cov[cell][mbin]["covariance"]
            except KeyError:
                sys.exit(f"covariance missing for cell {cell}, bin {mbin}")
            total_cov += np.asarray(c, dtype=float)
        n1d += onedim
        n2d += not onedim
    return total, total_cov, (n2d, n1d, len(cells))


def check_1d_regime(jsondir: str, energy: str, tol: float = 5e-2) -> None:
    """Verify the 1D/2D split actually present in the file, and complain if not.

    Below the threshold the cells must genuinely differ; at and above it they must
    agree to within solver noise.  A file that violates either is not the layout
    this script assumes and silently summing it would be wrong.
    """
    stem = os.path.join(jsondir, STEM.format(energy=energy))
    with open(stem + "_coeffs.json") as fh:
        coeffs = json.load(fh)
    cells = list(coeffs)
    bad = []
    for mbin in coeffs[cells[0]]:
        A = np.array([coeffs[c][mbin]["fitted_parameters"] for c in cells], dtype=float)
        mean = A.mean(axis=0)
        spread = np.max(np.abs(A - mean) / (np.abs(mean) + 1e-300))
        onedim = bin_low_edge(mbin) >= MHH_1D_THRESHOLD
        if onedim and spread > tol:
            bad.append(f"{mbin}: expected replicated cells, spread {spread:.2e}")
        if not onedim and spread < tol:
            bad.append(f"{mbin}: expected distinct cells, spread {spread:.2e}")
    if bad:
        print(f"  [warn] {energy}: m_HH cell structure not as assumed:")
        for b in bad:
            print(f"         {b}")


def sm_xsec(total: np.ndarray, total_cov: np.ndarray):
    """SM cross section and its fit uncertainty, in fb."""
    idx = SM_JSON_INDICES
    val = float(total[idx].sum())
    sub = total_cov[np.ix_(idx, idx)]
    err = float(np.sqrt(sub.sum()))
    return PB_TO_FB * val, PB_TO_FB * err


def fmt(value: float, error: float) -> str:
    """value +- error in fb, with a sensible number of digits."""
    if error > 0 and np.isfinite(error):
        digits = max(0, int(np.floor(np.log10(abs(value)))) - int(np.floor(np.log10(error))) + 1)
        digits = min(max(digits, 2), 6)
    else:
        digits = 4
    return "%.*g \\pm %.*g" % (digits, value, 2, error)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--jsondir", default=DEFAULT_JSONDIR)
    ap.add_argument("--outdir", default=HERE)
    args = ap.parse_args()

    data = {}
    for tag, label in ENERGIES:
        check_1d_regime(args.jsondir, tag)
        total, total_cov, (n2d, n1d, ncell) = load_energy(args.jsondir, tag)
        data[label] = (total, total_cov)
        val, err = sm_xsec(total, total_cov)
        print(f"{label} TeV: {n2d} bins x {ncell} cells below "
              f"{MHH_1D_THRESHOLD:.0f} GeV + {n1d} one-dimensional bins above, "
              f"sigma_SM = ({val:.3f} +- {err:.3f}) fb")

    # ---- closure against the published NLO parameterisation ---------------- #
    # Reference NLO coefficients at 13 TeV in fb (POWHEG/CMS ordering), the set
    # used by the CMS HH combination; a useful yardstick, not an expectation.
    ref13 = np.array([62.5088, 345.604, 9.63451, 4.34841, 39.0143, -268.644,
                      -44.2924, 96.5595, 53.515, -155.793, -23.678, 54.5601,
                      12.2273, -26.8654, -19.3723, -0.0904439, 0.321092,
                      0.452381, -0.0190758, -0.607163, 1.27408, 0.364487,
                      -0.499263])
    ours13 = PB_TO_FB * data["13"][0]
    print("\nclosure against the published 13 TeV NLO coefficients (fb)")
    print(f"  {'A (report)':>12}  {'monomial':<28} {'this fit':>12} {'published':>12}  ratio")
    for j in range(23):
        r = ours13[j] / ref13[j] if ref13[j] != 0 else float("nan")
        flag = "  <-- sign" if ours13[j] * ref13[j] < 0 else ""
        print(f"  {'A_%d' % REPORT_ORDER[j]:>12}  {MONOMIALS[j][0]:<28} "
              f"{ours13[j]:12.4g} {ref13[j]:12.4g} {r:7.2f}{flag}")
    print(f"  sigma_SM: this fit {PB_TO_FB * data['13'][0][SM_JSON_INDICES].sum():.2f} fb, "
          f"published {ref13[SM_JSON_INDICES].sum():.2f} fb")

    # ---- outputs ----------------------------------------------------------- #
    os.makedirs(args.outdir, exist_ok=True)

    rows = sorted(range(23), key=lambda j: REPORT_ORDER[j])

    csv_path = os.path.join(args.outdir, "xsec_coefficients.csv")
    with open(csv_path, "w") as fh:
        fh.write("A_index,monomial,")
        fh.write(",".join(f"value_fb_{l}TeV,error_fb_{l}TeV" for _, l in ENERGIES))
        fh.write("\n")
        for j in rows:
            fh.write(f"{REPORT_ORDER[j]},{MONOMIALS[j][0]}")
            for _, label in ENERGIES:
                tot, cv = data[label]
                fh.write(f",{PB_TO_FB * tot[j]:.6g},{PB_TO_FB * np.sqrt(cv[j, j]):.6g}")
            fh.write("\n")

    tex_path = os.path.join(args.outdir, "xsec_coefficients_table.tex")
    with open(tex_path, "w") as fh:
        fh.write("%% Generated by xsec_coefficients.py -- do not edit by hand.\n")
        fh.write("\\begin{tabular}{llrr}\n\\toprule\n")
        fh.write(" & & \\multicolumn{2}{c}{$A_i$ [fb]} \\\\\n")
        fh.write("\\cmidrule(lr){3-4}\n")
        fh.write("$i$ & Monomial & $13$~TeV & $13.6$~TeV \\\\\n\\midrule\n")
        for j in rows:
            cells = []
            for _, label in ENERGIES:
                tot, cv = data[label]
                cells.append("$" + fmt(PB_TO_FB * tot[j],
                                       PB_TO_FB * np.sqrt(cv[j, j])) + "$")
            fh.write("$%d$ & $%s$ & %s \\\\\n"
                     % (REPORT_ORDER[j], MONOMIALS[j][1], " & ".join(cells)))
        fh.write("\\midrule\n")
        sm_cells = []
        for _, label in ENERGIES:
            v, e = sm_xsec(*data[label])
            sm_cells.append("$%s$" % fmt(v, e))
        fh.write("\\multicolumn{2}{l}{$\\sigma_{\\text{SM}} = A_1+A_2+A_3$} & %s \\\\\n"
                 % " & ".join(sm_cells))
        fh.write("\\bottomrule\n\\end{tabular}\n")

    print(f"\nwrote {csv_path}\nwrote {tex_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

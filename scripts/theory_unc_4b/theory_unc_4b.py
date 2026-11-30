#!/usr/bin/env python3
"""Theory uncertainty on ggHH in the 4b resolved and boosted regions.

The LHC HH working group recommendation of arXiv:LHCHWG-INT-2026-001 provides,
in its Section 7.5, the m_HH spectrum with a bin-by-bin uncertainty band (the
7-point scale variation of the NNLO_FTapprox calculation, propagated through the
multiplicative K3 x KEW rescaling).  That band is distributed as a correctionlib
file.  This script turns it into three numbers per kappa_lambda point:

  * inclusive  -- the band integrated over the whole spectrum, i.e. simply the
                  sum of the correctionlib bins with no selection at all;
  * resolved   -- the same band folded with the m_HH spectrum of the events that
                  land in the experimental resolved 4b region;
  * boosted    -- likewise for the boosted (merged) region.

The folding is the usual acceptance-weighted average.  Writing N_b for the yield
the region collects from bin b and r_b for the relative variation of that bin,

    delta_region = ( sum_b N_b (1 + r_b) ) / ( sum_b N_b ) - 1 ,

with N_b taken from the generator-level m_HH of the selected events.  Because the
correctionlib band is derived for the Standard Model only, the same r_b are used
for every kappa_lambda point; only N_b changes.  That approximation is the point
of the exercise and is discussed in the report appendix -- it is good to the
extent that the scale uncertainty is a property of the QCD dynamics at a given
m_HH rather than of the Born-level coupling structure, which is true for the
overall normalisation but not exactly for the region near the top threshold where
the box/triangle interference moves with kappa_lambda.

Usage
-----
    source /cvmfs/sft.cern.ch/lcg/views/LCG_107/x86_64-el9-gcc13-opt/setup.sh
    python3 theory_unc_4b.py

By default the m_HH correctionlib file is picked up from the same directory as
the ROOT files (``root_files_4b/``).  Point ``--corr`` elsewhere to override, and
use ``--inspect`` to print the structure of a correctionlib file whose schema is
not recognised automatically.
"""

from __future__ import annotations

import argparse
import glob
import gzip
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPORT5 = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
DEFAULT_ROOTDIR = os.path.join(REPORT5, "root_files_4b")

# Region name -> file-name prefix in the ROOT directory.  "merged" is the boosted
# category: the two Higgs bosons are each reconstructed as a single large-radius
# jet.
REGIONS = [("resolved", "resolved"), ("boosted", "merged")]

MH = 125.0


# --------------------------------------------------------------------------- #
# correctionlib input
# --------------------------------------------------------------------------- #

def load_json(path: str) -> dict:
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt") as fh:
        return json.load(fh)


def find_corr_file(rootdir: str, explicit: str | None) -> str:
    if explicit:
        if not os.path.exists(explicit):
            sys.exit(f"correctionlib file not found: {explicit}")
        return explicit
    cands = sorted(
        glob.glob(os.path.join(rootdir, "*.json"))
        + glob.glob(os.path.join(rootdir, "*.json.gz"))
    )
    if not cands:
        sys.exit(
            "No correctionlib file found in %s.\n"
            "Download the m_HH file of Section 7.5 of LHCHWG-INT-2026-001 from the\n"
            "LHC Higgs WG4 twiki and drop it next to the ROOT files, or pass --corr."
            % rootdir
        )
    if len(cands) > 1:
        print(f"[warn] several JSON files in {rootdir}, taking {cands[0]}")
    return cands[0]


def _walk(node, hit):
    """Depth-first walk of a correctionlib schema-v2 content tree."""
    if isinstance(node, dict):
        hit(node)
        for v in node.values():
            _walk(v, hit)
    elif isinstance(node, list):
        for v in node:
            _walk(v, hit)


def bin_edges_from_schema(corr: dict) -> np.ndarray | None:
    """First Binning node found in the correction, as an edge array."""
    found = []

    def hit(node):
        if node.get("nodetype") == "binning" and isinstance(node.get("edges"), list):
            found.append(node["edges"])

    _walk(corr.get("data", {}), hit)
    if not found:
        return None
    return np.asarray(found[0], dtype=float)


def classify_inputs(corr: dict):
    """Return (mhh_input_name, syst_input_name_or_None, syst_values)."""
    mhh_name, syst_name, syst_values = None, None, []
    for inp in corr.get("inputs", []):
        name = inp.get("name", "")
        low = name.lower()
        if inp.get("type") == "real" and mhh_name is None and re.search(r"m_?hh|mass", low):
            mhh_name = name
        elif inp.get("type") == "string" and syst_name is None:
            syst_name = name
    if mhh_name is None:
        reals = [i["name"] for i in corr.get("inputs", []) if i.get("type") == "real"]
        if len(reals) == 1:
            mhh_name = reals[0]
    if syst_name is not None:
        keys = []

        def hit(node):
            if node.get("nodetype") == "category":
                for c in node.get("content", []):
                    if isinstance(c, dict) and "key" in c:
                        keys.append(c["key"])

        _walk(corr.get("data", {}), hit)
        seen = []
        for k in keys:
            if isinstance(k, str) and k not in seen:
                seen.append(k)
        syst_values = seen
    return mhh_name, syst_name, syst_values


def pick_variations(syst_values):
    """Map the file's own systematic labels onto (nominal, up, down)."""
    def match(*pats):
        for v in syst_values:
            if v.lower() in pats:
                return v
        for v in syst_values:
            if any(p in v.lower() for p in pats):
                return v
        return None

    nom = match("nominal", "central", "nom", "default")
    up = match("up", "scaleup", "hi", "high")
    dn = match("down", "dn", "scaledown", "lo", "low")
    return nom, up, dn


def inspect(path: str) -> None:
    cs = load_json(path)
    print(f"file: {path}")
    print(f"schema_version: {cs.get('schema_version')}")
    for corr in cs.get("corrections", []):
        print(f"\ncorrection: {corr['name']}")
        if corr.get("description"):
            print(f"  description: {corr['description']}")
        for inp in corr.get("inputs", []):
            print(f"  input: {inp['name']} ({inp.get('type')}) {inp.get('description','')}")
        mhh_name, syst_name, syst_values = classify_inputs(corr)
        print(f"  -> m_HH input: {mhh_name}")
        print(f"  -> syst input: {syst_name} values={syst_values}")
        edges = bin_edges_from_schema(corr)
        if edges is not None:
            print(f"  -> {len(edges) - 1} bins, {edges[0]:g} .. {edges[-1]:g} GeV")


class MhhBand:
    """The recommended spectrum and its band, evaluated on the file's own bins."""

    def __init__(self, path: str, corr_name: str | None = None):
        import correctionlib

        self.path = path
        cs_json = load_json(path)
        names = [c["name"] for c in cs_json.get("corrections", [])]
        if corr_name is None:
            # Prefer a correction that actually depends on m_HH.
            for c in cs_json["corrections"]:
                if classify_inputs(c)[0] is not None:
                    corr_name = c["name"]
                    break
            else:
                sys.exit(f"No m_HH-dependent correction in {path} (have {names})")
        self.name = corr_name
        raw = next(c for c in cs_json["corrections"] if c["name"] == corr_name)

        self.mhh_input, self.syst_input, self.syst_values = classify_inputs(raw)
        self.edges = bin_edges_from_schema(raw)
        if self.edges is None:
            sys.exit(f"Could not read m_HH bin edges from {path}; run with --inspect")
        self.centers = 0.5 * (self.edges[:-1] + self.edges[1:])
        self.widths = np.diff(self.edges)

        cset = correctionlib.CorrectionSet.from_file(path)
        corr = cset[corr_name]
        self.other_inputs = [
            i["name"]
            for i in raw.get("inputs", [])
            if i["name"] not in (self.mhh_input, self.syst_input)
        ]
        if self.other_inputs:
            sys.exit(
                "Correction %s needs extra inputs %s; extend the script to supply them"
                % (corr_name, self.other_inputs)
            )

        if self.syst_input is None:
            # No systematic axis: the correction is the band itself, so there is
            # nothing to vary and the script cannot proceed blind.
            sys.exit(
                "Correction %s has no string (systematic) input; run --inspect and "
                "select the right correction with --corr-name" % corr_name
            )

        nom_k, up_k, dn_k = pick_variations(self.syst_values)
        if None in (nom_k, up_k, dn_k):
            sys.exit(
                "Could not identify nominal/up/down among %s; use --keys nom,up,down"
                % self.syst_values
            )
        self.keys = (nom_k, up_k, dn_k)

        def ev(key):
            return np.array([corr.evaluate(float(m), key) for m in self.centers])

        self.nominal = ev(nom_k)
        self.up = ev(up_k)
        self.down = ev(dn_k)

    def set_keys(self, keys):
        import correctionlib

        cset = correctionlib.CorrectionSet.from_file(self.path)
        corr = cset[self.name]
        self.keys = tuple(keys)
        self.nominal, self.up, self.down = (
            np.array([corr.evaluate(float(m), k) for m in self.centers]) for k in keys
        )

    # -- derived quantities -------------------------------------------------- #

    @property
    def is_differential(self) -> bool:
        """True if the stored quantity looks like dsigma/dm rather than a ratio."""
        return not np.all(np.isclose(self.nominal, 1.0, rtol=0.2))

    def rel_up(self) -> np.ndarray:
        return self.up / self.nominal - 1.0

    def rel_down(self) -> np.ndarray:
        return self.down / self.nominal - 1.0

    def inclusive(self):
        """Band of the integrated spectrum: sum the bins, no selection."""
        w = self.nominal * self.widths
        return (
            float(np.sum(self.up * self.widths) / np.sum(w) - 1.0),
            float(np.sum(self.down * self.widths) / np.sum(w) - 1.0),
        )

    def folded(self, yields: np.ndarray):
        """Band of a region whose per-bin yields are `yields`."""
        tot = float(np.sum(yields))
        if tot <= 0:
            return float("nan"), float("nan")
        return (
            float(np.sum(yields * (1.0 + self.rel_up())) / tot - 1.0),
            float(np.sum(yields * (1.0 + self.rel_down())) / tot - 1.0),
        )


# --------------------------------------------------------------------------- #
# events
# --------------------------------------------------------------------------- #

BRANCHES = ["h1_pt", "h1_eta", "h1_phi", "h1_mass",
            "h2_pt", "h2_eta", "h2_phi", "h2_mass", "gen_weight"]


class CorruptFile(Exception):
    """A branch of the input file cannot be decompressed."""


def mhh_of(path: str):
    """Generator-level m_HH and per-event weight from one of the 4b ROOT files.

    Read with uproot rather than PyROOT: one of the delivered files has a broken
    basket, and uproot raises where ROOT segfaults, so the caller can skip it and
    still produce the rest of the table.
    """
    import uproot

    br = {}
    with uproot.open(path) as f:
        t = f["Events"]
        for name in BRANCHES:
            try:
                br[name] = np.asarray(t[name].array(library="np"), dtype=np.float64)
            except Exception as exc:  # corrupt basket
                raise CorruptFile(f"{os.path.basename(path)}: branch {name} "
                                  f"unreadable ({type(exc).__name__}: {exc})") from exc

    def p4(tag):
        pt, eta = br[f"{tag}_pt"], br[f"{tag}_eta"]
        phi, m = br[f"{tag}_phi"], br[f"{tag}_mass"]
        px, py, pz = pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)
        return np.sqrt(px * px + py * py + pz * pz + m * m), px, py, pz

    e1, x1, y1, z1 = p4("h1")
    e2, x2, y2, z2 = p4("h2")
    e, x, y, z = e1 + e2, x1 + x2, y1 + y2, z1 + z2
    m2 = e * e - x * x - y * y - z * z
    return np.sqrt(np.clip(m2, 0.0, None)), br["gen_weight"]


def discover_points(rootdir: str):
    """kappa_lambda values present, ordered, from the file names."""
    vals = set()
    for p in glob.glob(os.path.join(rootdir, "*_klambda_*_kt_1.root")):
        m = re.search(r"_klambda_([0-9p.\-]+)_kt_1\.root$", os.path.basename(p))
        if m:
            vals.add(float(m.group(1).replace("p", ".")))
    return sorted(vals)


# --------------------------------------------------------------------------- #
# how kappa_lambda dependent is the inclusive band really?
# --------------------------------------------------------------------------- #
#
# The previous LHC HH working group recommendation (Baglio et al., 2003.13867)
# parametrises the *inclusive* band -- scale plus top-mass scheme, combined --
# directly as a function of kappa_lambda, in fb, at 13 TeV.  It is the
# parametrisation used by the CMS Run 2 HH combination (AN-20-245, Eq. 6.1), and
# it is the only public statement of how much the band itself moves with the
# coupling.  We use it here purely as a yardstick for the SM-only approximation.

def sigma_kl_fb(kl: float) -> float:
    return 70.3874 - 50.4111 * kl + 11.0595 * kl * kl


def band_kl_fb(kl: float):
    up = max(76.6075 - 56.4818 * kl + 12.6350 * kl * kl,
             75.4617 - 56.3164 * kl + 12.7135 * kl * kl)
    dn = min(57.6809 - 42.9905 * kl + 9.58474 * kl * kl,
             58.3769 - 43.9657 * kl + 9.87094 * kl * kl)
    return up, dn


def band_kl_rel(kl: float):
    s = sigma_kl_fb(kl)
    up, dn = band_kl_fb(kl)
    return up / s - 1.0, dn / s - 1.0


def kl_tag(kl: float) -> str:
    s = ("%g" % kl)
    return s


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rootdir", default=DEFAULT_ROOTDIR)
    ap.add_argument("--corr", default=None,
                    help="correctionlib file; default: the JSON in --rootdir")
    ap.add_argument("--corr-name", default=None, help="correction to use inside it")
    ap.add_argument("--keys", default=None,
                    help="comma-separated nominal,up,down systematic labels")
    ap.add_argument("--inspect", action="store_true",
                    help="print the structure of the correctionlib file and exit")
    ap.add_argument("--outdir", default=HERE)
    args = ap.parse_args()

    corr_path = find_corr_file(args.rootdir, args.corr)
    if args.inspect:
        inspect(corr_path)
        return 0

    band = MhhBand(corr_path, args.corr_name)
    if args.keys:
        band.set_keys([k.strip() for k in args.keys.split(",")])

    print(f"correctionlib : {corr_path}")
    print(f"correction    : {band.name}  keys={band.keys}")
    print(f"m_HH bins     : {len(band.centers)}  "
          f"[{band.edges[0]:g}, {band.edges[-1]:g}] GeV")
    inc_up, inc_dn = band.inclusive()
    print(f"inclusive band: {100 * inc_up:+.2f}% / {100 * inc_dn:+.2f}%\n")

    kls = discover_points(args.rootdir)
    rows, missing = [], []
    for kl in kls:
        row = {"kl": kl, "inclusive": (inc_up, inc_dn)}
        for region, prefix in REGIONS:
            path = os.path.join(args.rootdir, f"{prefix}_klambda_{kl_tag(kl)}_kt_1.root")
            if not os.path.exists(path):
                row[region] = None
                missing.append(f"{os.path.basename(path)} (absent)")
                continue
            try:
                mhh, w = mhh_of(path)
            except CorruptFile as exc:
                row[region] = None
                missing.append(str(exc))
                continue
            yields, _ = np.histogram(mhh, bins=band.edges, weights=w)
            over = float(np.sum(w[mhh >= band.edges[-1]]))
            under = float(np.sum(w[mhh < band.edges[0]]))
            row[region] = band.folded(yields)
            row[f"{region}_n"] = float(np.sum(w))
            row[f"{region}_mean"] = float(np.average(mhh, weights=w))
            row[f"{region}_out"] = (under + over) / max(float(np.sum(w)), 1e-30)
        rows.append(row)

    # ---- terminal summary -------------------------------------------------- #
    hdr = f"{'kappa_lambda':>12} | {'inclusive':>16} | {'resolved':>16} | {'boosted':>16}"
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        cells = []
        for key in ("inclusive", "resolved", "boosted"):
            v = r.get(key)
            cells.append("        n/a     " if v is None
                         else f"{100 * v[0]:+6.2f} / {100 * v[1]:+6.2f}")
        print(f"{r['kl']:>12g} | " + " | ".join(cells))
    print("\n(up / down in %, relative to the nominal yield of each region)")

    print("\nsize of the SM-only approximation")
    print("  inclusive band from the kappa_lambda-dependent parametrisation of")
    print("  Baglio et al. (2003.13867), 13 TeV, scale + m_t scheme combined:")
    ref_sm = band_kl_rel(1.0)
    for r in rows:
        u, d = band_kl_rel(r["kl"])
        print(f"    kl={r['kl']:<5g} sigma = {sigma_kl_fb(r['kl']):7.2f} fb, "
              f"band = {100 * u:+6.2f} / {100 * d:+6.2f} %"
              f"   (SM: {100 * ref_sm[0]:+.2f} / {100 * ref_sm[1]:+.2f})")

    if missing:
        print("\nmissing inputs (cells left blank above)")
        for m in missing:
            print(f"  ! {m}")

    print("\nspectrum diagnostics")
    for r in rows:
        for region, _ in REGIONS:
            if r.get(region) is None:
                continue
            print(f"  kl={r['kl']:<5g} {region:<9s} <m_HH> = {r[region + '_mean']:6.1f} GeV, "
                  f"{100 * r[region + '_out']:.2f}% of the yield outside the "
                  f"correctionlib range")

    # ---- outputs ----------------------------------------------------------- #
    os.makedirs(args.outdir, exist_ok=True)

    csv_path = os.path.join(args.outdir, "theory_unc_4b.csv")
    with open(csv_path, "w") as fh:
        fh.write("kappa_lambda,region,up_percent,down_percent\n")
        for r in rows:
            for key in ("inclusive", "resolved", "boosted"):
                v = r.get(key)
                if v is None:
                    continue
                fh.write(f"{r['kl']:g},{key},{100 * v[0]:.3f},{100 * v[1]:.3f}\n")

    tex_path = os.path.join(args.outdir, "theory_unc_4b_table.tex")
    with open(tex_path, "w") as fh:
        fh.write("%% Generated by theory_unc_4b.py -- do not edit by hand.\n")
        fh.write("%% source: %s\n" % os.path.basename(corr_path))
        fh.write("\\begin{tabular}{lccc}\n\\toprule\n")
        fh.write("$\\klambda$ & Inclusive & Resolved & Boosted \\\\\n\\midrule\n")
        for r in rows:
            cells = []
            for key in ("inclusive", "resolved", "boosted"):
                v = r.get(key)
                cells.append("\\textcolor{red}{---}" if v is None
                             else "$^{%+.1f}_{%+.1f}$" % (100 * v[0], 100 * v[1]))
            fh.write("$%g$ & %s \\\\\n" % (r["kl"], " & ".join(cells)))
        fh.write("\\bottomrule\n\\end{tabular}\n")

    print(f"\nwrote {csv_path}\nwrote {tex_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

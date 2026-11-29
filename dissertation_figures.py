#!/usr/bin/env python3
"""
The two injection figures for Chapter 4, from Figs 4.7 - 4.10.

    python fig4_injection.py             build both figures
    python fig4_injection.py --refresh   re-recover from the PNGs, ignoring
                                         anything already cached
    python fig4_injection.py --scan      list the data files it can find
    python fig4_injection.py --probe     list the colours in the source PNGs

WHY TWO FIGURES AND NOT ONE
---------------------------
The old Figs 4.7-4.10 mixed two different questions. One varies ENERGY on
the perfect machine; the other varies LATTICE STATE at the chosen energy.
Those are different comparisons and should not share a grid.

  fig4_energy         (a) efficiency across the energy scan
                      (b) survival against turns at the three candidates
                      -> answers "where should the ring sit"

  fig4_imperfections  (a) misaligned, (b) corrected, perfect dotted in both
                      -> answers "what do the imperfections cost"

That is four old figures down to two, each with one job, in the order the
section argues: choose the energy, then show what imperfections cost at it.

THE LOG TURN AXIS
-----------------
~94 % of a linear 0-7000 turn axis shows nothing happening. A log axis
spends the ink where the physics is, and turns "the losses are early" from
a sentence in a table caption into something the reader can see. It also
shows what the old linear axis could not: under misalignment the losses
are NOT over by turn 1000.

THE SPIN RESONANCES
-------------------
nu = a*gamma, so the integer spin resonances nu = 6 and nu = 7 sit at
2644 and 3085 MeV. Both are inside the scanned range, and both land in
the collapsed regions of the scan -- the usable acceptance window lies
entirely between them. That is the figure where the polarisation
requirement and the acceptance requirement meet, so it is marked.

WHERE THE DATA COMES FROM
-------------------------
.npz, then .json, then the source PNGs -- whose curves are recovered from
pixels and CACHED as .npz, so the pixel work happens once. Recovery is
re-run automatically whenever a curve the figures need is missing.

    *** If the tracking kept `at_turn`, the survival curves are exact and
        free, and better than anything here:
            lost = part.at_turn[part.state <= 0]
            surv = n0 - np.cumsum(np.bincount(lost, minlength=n_turns))
        Add this where each run finishes so it never recurs:
            np.savez(f"{outdir}/survival_seed{seed}_{state}.npz",
                     counts=counts, energy_mev=energy, seed=seed)      ***

Requires: numpy, matplotlib, pillow, scipy.
"""

from __future__ import annotations

import json
import os
import re
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import ndimage

REPO = os.environ.get("PRS_REPO", os.path.expanduser("~/Documents/laughing-octo-bassoon"))
RUN = os.path.join(REPO, "Results", "D1", "C9", "90deg_FDF")
OUT = os.path.join(REPO, "Figures", "chapter4")
INJ = os.path.join(RUN, "InjectionEfficiency")
CACHE = os.path.join(INJ, "SeedStudy", "recovered")

WIDTH = 6.3
N_TURNS = 7000
ENERGY = 2825.3                       # the optimal energy
ENERGIES = (2825.3, 2833.2, 2860.0)   # the three candidates of Fig 4.8

# Start the log axis here, not at turn 1: on a linear 0-7000 source image
# one pixel is ~7 turns, so a recovered curve has no resolution below this.
# Set to 1 once the curves come from arrays rather than pixels.
T_MIN = 10

# False -> each panel scales to its own data, as the original figures did,
#          with the span printed in the panel header so the difference is
#          visible while the shapes are being read, not only in the caption.
# True  -> one shared 0-100 % axis.
SHARE_Y = False

# A curve visible across less than this fraction of the panel is taken to
# be OCCLUDED -- drawn under a sibling on the same path -- and rebuilt from
# its known endpoints. See _reconstruct.
MIN_COVERAGE = 0.25

# nu = a*gamma. Anomalous moment and electron mass, for the resonance marks.
A_ELECTRON = 1.15965218e-3
M_E_MEV = 0.51099895
WP_QY = 13.69          # vertical tune, for the intrinsic resonance family

# Which families to mark on the scan:
#   imperfection  nu = k          -- driven by the closed-orbit distortion
#   intrinsic     nu = k +- Q_y   -- driven by the vertical betatron motion,
#                                    which is why it is the VERTICAL tune
SHOW_RESONANCES = ("imperfection", "intrinsic")

SEED_HUE = {100: 288.5, 200: 222.4, 300: 177.8, 400: 122.0, 500: 53.8}
SEED_COLOUR = {100: "#440154", 200: "#3B528B", 300: "#21918C",
               400: "#5EC962", 500: "#FDE725"}
FALLBACK = list(SEED_COLOUR.values()) + ["#C94F7C", "#8C6D31", "#4D4D4D"]

# --- source images -------------------------------------------------------
#   ylim   : the y limits OF THE IMAGE, read off its axis
#   finals : the final count per seed, from the legend percentages
#            (round(pct/100 * n0)). These pin the tail of every curve.
PNG_SOURCES = {
    "misaligned": dict(
        file=os.path.join(INJ, "SeedStudy",
                          "survival_vs_turns_overlay_misaligned.png"),
        xlim=(0, 7000), ylim=(0, 500), n0=500,
        finals={100: 46, 200: 0, 300: 446, 400: 251, 500: 197}),
    "corrected": dict(
        file=os.path.join(INJ, "SeedStudy",
                          "survival_vs_turns_overlay_corrected.png"),
        xlim=(0, 7000), ylim=(481, 500), n0=500,
        finals={100: 481, 200: 488, 300: 488, 400: 488, 500: 488}),
}

# The energy scan. Calibrated from the GRIDLINES rather than assumed limits,
# because matplotlib pads the axis past the data and the padding is unknown.
SCAN = dict(
    file=os.path.join(INJ, "perfect", "MPD_energy_scan.png"),
    cache=os.path.join(CACHE, "energy_scan.npz"),
    xticks=[2500, 2600, 2700, 2800, 2900, 3000, 3100, 3200],
    yticks=[0, 20, 40, 60, 80, 100],
    hue=180.0,          # the teal scan curve; --probe prints what is there
)

COUNT_KEYS = ("survival_counts", "counts", "n_surviving", "surviving",
              "survival", "n_alive")
SEED_KEYS = ("seed", "seed_label", "seed_id", "seed_number", "label", "name")
ENERGY_KEYS = ("energy_mev", "energy_MeV", "energy", "e_mev")

_SEED_RE = re.compile(r"seed[\s_\-]*(\d+)", re.I)
_STATE_RE = {"corrected": re.compile(r"correct", re.I),
             "misaligned": re.compile(r"misalign|seeded|errors?", re.I),
             "perfect": re.compile(r"perfect|ideal|nominal", re.I)}


def resonance_energy(nu: float) -> float:
    """Beam energy at which the spin tune nu = a*gamma takes this value."""
    return nu / A_ELECTRON * M_E_MEV


def spin_resonances(emin: float, emax: float) -> list[tuple]:
    """Every depolarising resonance inside an energy window.

    Returns (energy, nu, label, family), sorted by energy.

    Two first-order families matter here. The IMPERFECTION resonances sit
    at integer spin tune, nu = k, and are driven by the vertical closed
    orbit. The INTRINSIC ones sit at nu = k +- Q_y and are driven by the
    vertical betatron motion -- vertical in both cases, because that is
    the plane the invariant spin axis tilts in.
    """
    out = {}
    if "imperfection" in SHOW_RESONANCES:
        for k in range(1, 200):
            E = resonance_energy(k)
            if emin <= E <= emax:
                out[round(E, 1)] = (E, float(k), rf"$\nu={k}$", "imperfection")
    if "intrinsic" in SHOW_RESONANCES:
        for k in range(-400, 400):
            for sign in (1, -1):
                nu = k + sign * WP_QY
                if nu <= 0:
                    continue
                E = resonance_energy(nu)
                if emin <= E <= emax:
                    out.setdefault(round(E, 1),
                                   (E, nu, rf"$\nu={nu:.2f}$", "intrinsic"))
    return sorted(out.values())


# ============================================================ reading files

def _first(d, keys):
    for k in keys:
        if k in d:
            return d[k]
    return None


def _state_of(text: str) -> str:
    """Order matters: 'corrected' paths often also contain 'misaligned'."""
    for state in ("corrected", "misaligned", "perfect"):
        if _STATE_RE[state].search(text):
            return state
    return "perfect"


def _seed_of(text):
    m = _SEED_RE.search(str(text))
    return int(m.group(1)) if m else None


def _from_json(obj, path: str) -> list[dict]:
    """Every survival series in one decoded JSON.

    Handles one series per file, a list of series, or a dict keyed by seed.
    """
    out = []

    def take(d: dict, hint: str = ""):
        counts = _first(d, COUNT_KEYS)
        if not isinstance(counts, (list, tuple)) or len(counts) < 2:
            return
        seed = _first(d, SEED_KEYS)
        out.append({
            "counts": np.asarray(counts, dtype=float),
            "seed": (_seed_of(seed) if seed is not None else None)
                    or _seed_of(hint) or _seed_of(path),
            "state": _state_of(f"{path} {hint} "
                               f"{_first(d, ('state', 'branch')) or ''}"),
            "energy": _first(d, ENERGY_KEYS), "path": path})

    if isinstance(obj, dict):
        if any(k in obj for k in COUNT_KEYS):
            take(obj)
        else:
            for key, val in obj.items():
                if isinstance(val, dict):
                    take(val, hint=str(key))
                elif isinstance(val, (list, tuple)) and len(val) > 2 \
                        and all(isinstance(v, (int, float)) for v in val):
                    take({"counts": val}, hint=str(key))
    elif isinstance(obj, list):
        for item in obj:
            if isinstance(item, dict):
                take(item)
    return out


def find_records(root: str = INJ) -> list[dict]:
    """Every survival series under root, from .npz or .json."""
    recs = []
    for dirpath, _, files in os.walk(root):
        for fn in files:
            full = os.path.join(dirpath, fn)
            rel = os.path.relpath(full, RUN)
            if fn.endswith(".npz"):
                try:
                    z = np.load(full, allow_pickle=True)
                except Exception:
                    continue
                key = next((k for k in COUNT_KEYS if k in z.files), None)
                if key is None:
                    continue
                recs.append({
                    "counts": np.asarray(z[key], dtype=float),
                    "seed": int(z["seed"]) if "seed" in z.files else _seed_of(rel),
                    "state": _state_of(rel + " " + (str(z["state"])
                                                    if "state" in z.files else "")),
                    "energy": float(z["energy_mev"]) if "energy_mev" in z.files
                              else None,
                    "path": rel})
            elif fn.endswith(".json"):
                try:
                    with open(full) as fh:
                        obj = json.load(fh)
                except Exception:
                    continue
                recs.extend(_from_json(obj, rel))
    return recs


def missing_pairs(recs: list[dict]) -> list[tuple[str, int]]:
    """(state, seed) that PNG_SOURCES expects but the stored files lack.

    Checked per curve, not per branch: an earlier run that managed only
    some seeds leaves a PARTIAL cache, and a per-branch test would see
    that cache, decide there was data, and skip the recovery that would
    have filled the gaps.
    """
    have = {(r["state"], r["seed"]) for r in recs}
    return [(st, s) for st, cfg in PNG_SOURCES.items()
            for s in sorted(cfg["finals"]) if (st, s) not in have]


def as_percent(rec: dict):
    n = rec["counts"]
    return np.arange(1, n.size + 1), 100.0 * n / n[0]


# ====================================================== recovering from PNG

def _axes_box(img):
    """(left, right, top, bottom) of the plot frame, in pixels."""
    g = np.asarray(img.convert("L"), dtype=int)
    dark = g < 120
    h, w = dark.shape
    rows = np.flatnonzero(dark.sum(axis=1) > 0.55 * w)
    cols = np.flatnonzero(dark.sum(axis=0) > 0.55 * h)
    if rows.size < 2 or cols.size < 2:
        raise RuntimeError("could not find the axes frame")
    return int(cols[0]), int(cols[-1]), int(rows[0]), int(rows[-1])


def _gridlines(img, box, axis: str) -> np.ndarray:
    """Pixel positions of the dotted gridlines inside the axes.

    Used instead of assuming the axis limits: matplotlib pads the axis
    past the data by an unknown amount, so the frame edges are NOT the
    first and last tick. The gridlines are.
    """
    l, r, t, b = box
    g = np.asarray(img.convert("L"), dtype=int)[t + 2:b - 1, l + 2:r - 1]
    grey = (g > 140) & (g < 235)
    prof = grey.sum(axis=1 if axis == "y" else 0)
    if prof.max() == 0:
        return np.asarray([])
    lab, n = ndimage.label(prof > 0.30 * prof.max())
    pos = [float(np.mean(np.flatnonzero(lab == i + 1))) for i in range(n)]
    return np.asarray(pos) + (t + 2 if axis == "y" else l + 2)


def _calibrate(pix: np.ndarray, values) -> callable:
    """Linear pixel -> data map from the first and last gridline."""
    if pix.size < 2:
        raise RuntimeError("not enough gridlines to calibrate")
    if pix.size != len(values):
        # more or fewer lines than ticks: use the extremes and hope the
        # spacing is uniform, which it is for a linear axis
        values = np.linspace(values[0], values[-1], pix.size)
    p0, p1, v0, v1 = pix[0], pix[-1], values[0], values[-1]
    return lambda p: v0 + (np.asarray(p, dtype=float) - p0) * (v1 - v0) / (p1 - p0)


def _hues(sub: np.ndarray):
    a = sub.astype(float) / 255.0
    mx, mn = a.max(axis=2), a.min(axis=2)
    delta = mx - mn
    h = np.zeros_like(mx)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    with np.errstate(invalid="ignore", divide="ignore"):
        i = (mx == r) & (delta > 0); h[i] = (60 * ((g - b) / delta))[i]
        i = (mx == g) & (delta > 0); h[i] = (60 * ((b - r) / delta) + 120)[i]
        i = (mx == b) & (delta > 0); h[i] = (60 * ((r - g) / delta) + 240)[i]
    return h % 360, delta, mx


def _hue_mask(sub, hue, tol=14.0):
    h, delta, mx = _hues(sub)
    d = np.abs(h - hue)
    d = np.minimum(d, 360 - d)
    # the saturation and value cuts drop the grey frame, grid and text
    return (d < tol) & (delta > 0.18) & (mx > 0.20)


def _drop_legend(m: np.ndarray) -> np.ndarray:
    """Remove the legend swatches without eating the curve.

    A swatch is SHORT, FLAT and HIGH in the panel. All three conditions
    are needed: a steep initial collapse is also short, and dropping it on
    width alone removes the first ~150 turns of every seed that loses beam
    quickly -- the part of the curve that matters most. Occlusion can split
    that collapse into its own component, so it must survive on height.
    """
    h, w = m.shape
    lab, n = ndimage.label(m, structure=np.ones((3, 3), int))
    if n <= 1:
        return m
    keep = []
    for i in range(1, n + 1):
        ys, xs = np.nonzero(lab == i)
        if not ((xs.max() - xs.min() < 0.20 * w)
                and (ys.max() - ys.min() < 0.05 * h)
                and (ys.max() < 0.30 * h)):
            keep.append(i)
    return np.isin(lab, keep) if keep else m


def list_pngs() -> list[str]:
    return sorted(os.path.relpath(os.path.join(d, f), RUN)
                  for d, _, fs in os.walk(INJ) for f in fs
                  if f.lower().endswith(".png"))


def find_png(state: str) -> str | None:
    """The overlay image for one branch.

    PNG_SOURCES holds a guess at the filename; if that guess is wrong,
    search for a PNG whose name mentions survival and this lattice state,
    so the script does not depend on the guess being right.
    """
    cfg = PNG_SOURCES[state]
    if os.path.exists(cfg["file"]):
        return cfg["file"]
    cands = [os.path.join(RUN, p) for p in list_pngs()
             if "surv" in os.path.basename(p).lower() and _state_of(p) == state]
    if not cands:
        return None
    pick = min(cands, key=len)
    print(f"    ({state}: PNG_SOURCES points at a file that does not exist;"
          f" using {os.path.relpath(pick, RUN)})")
    return pick


def _recover_one(img, box, cfg, seed):
    """One survival curve, pinned at both ends and forced monotone.

    The recovery is over-constrained, which is why it works: the curve can
    only decrease, the first value is the launched population, and the last
    is printed in the legend. Only the shape between them is recovered.
    """
    l, r, t, b = box
    sub = np.asarray(img.convert("RGB"))[t:b + 1, l:r + 1]
    m = _drop_legend(_hue_mask(sub, SEED_HUE[seed]))
    cols = np.flatnonzero(m.any(axis=0))
    coverage = cols.size / m.shape[1]
    if cols.size < 4:
        return None, 0.0

    # topmost pixel per column: for a decreasing step curve this is the
    # value just before the drop, which the monotone pass then tidies
    rows = np.array([np.flatnonzero(m[:, c])[0] for c in cols], dtype=float)
    y0, y1 = cfg["ylim"]
    vals = y1 + (rows / (m.shape[0] - 1)) * (y0 - y1)
    x0, x1 = cfg["xlim"]
    turns = x0 + (cols / (m.shape[1] - 1)) * (x1 - x0)

    grid = np.arange(1, N_TURNS + 1)
    y = np.interp(grid, turns, vals, left=vals[0], right=vals[-1])

    # Left of the first measured column the image has no resolution. Ramp
    # from the known launch population rather than leaving a flat plateau.
    t_first = max(int(np.ceil(turns[0])), 1)
    if t_first > 1:
        y[:t_first] = np.linspace(cfg["n0"], vals[0], t_first)

    y = np.minimum.accumulate(y)
    y[0] = cfg["n0"]
    end = cfg["finals"].get(seed)
    if end is not None:
        last = int(np.argmax(y <= y.min() + 0.5))
        y[last:] = end
        y = np.minimum.accumulate(np.maximum(y, end))
    return np.round(y), coverage


def _reconstruct(donor: np.ndarray, n0: float, end: float) -> np.ndarray:
    """A curve hidden under another, rebuilt from its endpoints.

    Used only where a seed is OCCLUDED. In the corrected branch four of
    the five seeds end on the same count, so matplotlib draws them on top
    of each other and only the last one plotted survives in the image.

    Both endpoints are known exactly, so the only thing borrowed is the
    SHAPE, from the best-resolved curve in the same branch -- which is the
    right assumption precisely because the curve is invisible: it is
    invisible because it coincides with the donor.

    Flagged `reconstructed` in the .npz. Say so in the caption, or re-run
    the seed study and use --refresh.
    """
    span = donor[0] - donor[-1]
    shape = np.ones_like(donor) if span <= 0 else (donor - donor[-1]) / span
    return np.round(end + shape * (n0 - end))


def recover_from_png(verbose: bool = True) -> None:
    """Recover both overlays and cache the result as .npz."""
    from PIL import Image
    os.makedirs(CACHE, exist_ok=True)
    for state, cfg in PNG_SOURCES.items():
        path = find_png(state)
        if path is None:
            print(f"  ! no overlay image found for {state}")
            print(f"    looked for: {cfg['file']}")
            continue
        img = Image.open(path)
        box = _axes_box(img)

        got = {s: _recover_one(img, box, cfg, s) for s in sorted(SEED_HUE)}
        donor_seed = max(got, key=lambda s: got[s][1])
        donor = got[donor_seed][0]

        for seed in sorted(SEED_HUE):
            y, coverage = got[seed]
            rebuilt = False
            if y is None or coverage < MIN_COVERAGE:
                end = cfg["finals"].get(seed)
                if donor is None or end is None:
                    print(f"  ! {state} seed {seed}: not visible and no final"
                          f" count to rebuild from -- run --probe")
                    continue
                y = _reconstruct(donor, cfg["n0"], end)
                rebuilt = True
            np.savez(os.path.join(CACHE, f"survival_seed{seed}_{state}.npz"),
                     counts=y, seed=seed, state=state, energy_mev=ENERGY,
                     reconstructed=rebuilt, source=os.path.basename(path))
            if verbose:
                note = (f"  occluded, shape borrowed from seed {donor_seed}"
                        if rebuilt else "")
                print(f"    {state:<11} seed {seed}: {int(y[0])} -> "
                      f"{int(y[-1])}  ({100 * y[-1] / y[0]:.1f} %){note}")
    print(f"  cached -> {CACHE}")


def recover_scan(refresh: bool = False):
    """The energy scan curve, from .npz if cached, else from the PNG."""
    from PIL import Image
    if not refresh and os.path.exists(SCAN["cache"]):
        z = np.load(SCAN["cache"])
        return z["energy"], z["efficiency"]
    if not os.path.exists(SCAN["file"]):
        print(f"  ! no energy scan image at {SCAN['file']}")
        return None, None

    img = Image.open(SCAN["file"])
    box = _axes_box(img)
    try:
        fx = _calibrate(_gridlines(img, box, "x"), SCAN["xticks"])
        # y ticks REVERSED: gridline rows come back top-to-bottom, tick
        # values go bottom-to-top. Getting this wrong flips the curve and
        # nothing complains -- the scan comes out as its own mirror image.
        fy = _calibrate(_gridlines(img, box, "y"), SCAN["yticks"][::-1])
    except RuntimeError as exc:
        print(f"  ! energy scan: {exc} -- the grid may be off in that figure")
        return None, None

    l, r, t, b = box
    sub = np.asarray(img.convert("RGB"))[t:b + 1, l:r + 1]
    m = _drop_legend(_hue_mask(sub, SCAN["hue"]))
    cols = np.flatnonzero(m.any(axis=0))
    if cols.size < 10:
        print("  ! energy scan: curve not found by hue -- run --probe")
        return None, None

    # median row per column: the scan rises and falls, so the topmost pixel
    # would be wrong, and the markers make each column a short vertical run
    rows = np.array([np.median(np.flatnonzero(m[:, c])) for c in cols])
    e, eff = fx(cols + l), fy(rows + t)
    order = np.argsort(e)
    e, eff = e[order], np.clip(eff[order], 0, 100)

    os.makedirs(CACHE, exist_ok=True)
    np.savez(SCAN["cache"], energy=e, efficiency=eff,
             source=os.path.basename(SCAN["file"]))
    print(f"    energy scan: {e.min():.0f}-{e.max():.0f} MeV, "
          f"peak {eff.max():.1f} % at {e[int(np.argmax(eff))]:.0f} MeV")
    return e, eff


# =============================================================== diagnostics

def scan_files() -> None:
    print(f"\nrun directory: {RUN}\nsearching:     {INJ}\n")
    if not os.path.isdir(INJ):
        print("  !! that directory does not exist -- check PRS_REPO\n")

    found = [os.path.relpath(os.path.join(d, f), RUN)
             for d, _, fs in os.walk(INJ) for f in fs
             if f.endswith((".json", ".npz"))]
    print(f"{len(found)} data file(s):")
    for p in sorted(found)[:40]:
        try:
            full = os.path.join(RUN, p)
            if p.endswith(".npz"):
                keys = list(np.load(full, allow_pickle=True).files)[:8]
            else:
                with open(full) as fh:
                    obj = json.load(fh)
                keys = list(obj)[:8] if isinstance(obj, dict) else f"list[{len(obj)}]"
        except Exception as exc:
            keys = f"unreadable: {exc}"
        print(f"   {p}\n      keys: {keys}")

    recs = find_records()
    print(f"\n{len(recs)} survival series from files:\n")
    print(f"   {'state':<11} {'seed':>6} {'energy':>9} {'N0':>6} {'end':>6}   path")
    for r in sorted(recs, key=lambda r: (r["state"], str(r["seed"]))):
        e = f"{r['energy']:.1f}" if isinstance(r["energy"], (int, float)) else "--"
        print(f"   {r['state']:<11} {str(r['seed']):>6} {e:>9} "
              f"{int(r['counts'][0]):>6} {int(r['counts'][-1]):>6}   {r['path']}")

    miss = missing_pairs(recs)
    if miss:
        print(f"\n   !! {len(miss)} seed curve(s) missing: "
              + ", ".join(f"{st} {s}" for st, s in miss))

    print(f"\n{len(list_pngs())} PNG(s) under InjectionEfficiency:")
    for p in list_pngs()[:30]:
        print(f"   {p}")
    print("\nPNG fallback would use:")
    for state in PNG_SOURCES:
        path = find_png(state)
        print(f"   {state:<11} "
              f"{os.path.relpath(path, RUN) if path else 'NOTHING FOUND'}")
    ok = os.path.exists(SCAN["file"])
    print(f"   {'energy scan':<11} "
          f"{os.path.relpath(SCAN['file'], RUN) if ok else 'NOT FOUND'}")
    print("\n   if those are wrong, correct PNG_SOURCES / SCAN -- and check"
          "\n   ylim and finals there too, they pin every curve\n")


def probe() -> None:
    """The saturated colours actually present inside each source frame."""
    from PIL import Image
    targets = [(st, cfg["file"]) for st, cfg in PNG_SOURCES.items()]
    targets.append(("energy scan", SCAN["file"]))
    for name, path in targets:
        print(f"\n{name}: {path}")
        if not os.path.exists(path):
            print("  ! missing"); continue
        img = Image.open(path)
        l, r, t, b = _axes_box(img)
        sub = np.asarray(img.convert("RGB"))[t:b + 1, l:r + 1]
        h, delta, mx = _hues(sub)
        sel = (delta > 0.18) & (mx > 0.20)
        if not sel.any():
            print("  no saturated pixels inside the frame"); continue
        counts, edges = np.histogram(h[sel], bins=72, range=(0, 360))
        print(f"  {int(sel.sum())} coloured pixels; strongest hues:")
        for i in np.argsort(counts)[::-1][:8]:
            if counts[i] < 50:
                continue
            print(f"     hue {edges[i]:6.1f}-{edges[i+1]:6.1f}   {counts[i]:7d} px")
    print()


# ===================================================================== build

def _style():
    plt.rcParams.update({
        "font.family": "serif", "mathtext.fontset": "cm",
        "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
        "legend.fontsize": 8, "xtick.labelsize": 8, "ytick.labelsize": 8,
        "savefig.bbox": "tight", "savefig.facecolor": "white"})


def end_label(ax, value, colour, fmt="{:.0f}"):
    """Final value, right-aligned INSIDE the panel.

    Hanging it off the right edge with offset points pushes it into the
    gutter and, on a narrow layout, into the next panel's axis.
    """
    ax.annotate(fmt.format(value), xy=(0.97, value),
                xycoords=("axes fraction", "data"), ha="right", va="center",
                fontsize=7, color=colour,
                bbox=dict(boxstyle="square,pad=0.1", fc="white",
                          ec="none", alpha=0.75))


def _scale(ax, state, low):
    """Per-panel y limits, with the span stated in the panel header."""
    if SHARE_Y:
        ax.set_ylim(-3, 103)
        ax.set_yticks([0, 25, 50, 75, 100])
        return
    pad = max(0.06 * (100.0 - low), 0.3)
    ax.set_ylim(max(low - pad, -2.0), 100 + pad)
    ax.set_title(f"y: {max(low - pad, 0):.1f}–100 %", loc="right",
                 fontsize=7, color="0.45")


def _save(fig, name):
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{name}.{ext}"), dpi=300)
    plt.close(fig)
    print(f"  wrote {name}.pdf / .png -> {OUT}")


def _ensure(refresh: bool) -> list[dict]:
    recs = find_records()
    miss = missing_pairs(recs)
    if refresh or miss:
        if refresh:
            print("  --refresh: re-recovering from the source PNGs")
        else:
            print(f"  {len(miss)} seed curve(s) missing from the stored data"
                  f" -- recovering from the overlay PNGs")
            for st, s in miss[:12]:
                print(f"      missing: {st} seed {s}")
        recover_from_png()
        recs = find_records()
    return recs


# --------------------------------------------------- figure 1: the energy

def build_energy(recs: list[dict], refresh: bool = False) -> None:
    """(a) the scan, (b) survival against turns at the three candidates."""
    _style()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(WIDTH, WIDTH * 0.62))
    fig.subplots_adjust(hspace=0.45)

    # --- (a) the scan, with the integer spin resonances marked
    e, eff = recover_scan(refresh)
    if e is not None:
        ax1.plot(e, eff, lw=1.4, color="#21918C")
        ax1.set_xlim(e.min(), e.max())

        # the depolarising resonances, dotted, one style per family
        style = {"imperfection": dict(color="#C94F7C", lw=1.1, ls=(0, (1, 1.6))),
                 "intrinsic": dict(color="#3B6EA5", lw=0.9, ls=(0, (1, 3)))}
        seen = set()
        for E, nu, label, family in spin_resonances(e.min(), e.max()):
            ax1.axvline(E, zorder=0, alpha=0.85, **style[family])
            ax1.annotate(label, xy=(E, 1.01),
                         xycoords=("data", "axes fraction"), ha="center",
                         va="bottom", fontsize=6, color=style[family]["color"])
            seen.add(family)
            print(f"      {family:<13} nu = {nu:6.2f} at {E:7.1f} MeV")
        for family in sorted(seen):
            ax1.plot([], [], label={"imperfection": r"imperfection, $\nu=k$",
                                    "intrinsic": r"intrinsic, $\nu=k\pm Q_y$"}
                     [family], **style[family])
        if seen:
            # white-backed, because the resonance lines run the full height
            # of the panel and would otherwise strike through the text
            ax1.legend(loc="upper left", handlelength=2.2, fontsize=7,
                       frameon=True, facecolor="white", edgecolor="none",
                       framealpha=0.85)

    ax1.axvline(ENERGY, ls="--", lw=1.0, color="0.35", zorder=0)
    ax1.annotate(f"{ENERGY:.0f} MeV", xy=(ENERGY, 0.52),
                 xycoords=("data", "axes fraction"), rotation=90,
                 ha="right", va="center", fontsize=7, color="0.35")
    ax1.set_ylim(-3, 103)
    ax1.set_yticks([0, 25, 50, 75, 100])
    ax1.set_xlabel("beam energy [MeV]")
    ax1.set_ylabel("surviving beam [%]")
    # padded, to clear the resonance labels sitting just above the frame
    ax1.set_title("(a) acceptance across energy", loc="left", pad=16)
    ax1.grid(True, ls=":", alpha=0.4)

    # --- (b) survival against turns at the three candidates
    shades = ["#2E1A47", "#21918C", "#9BC53D"]
    low = 100.0
    for i, en in enumerate(ENERGIES):
        r = next((x for x in recs if x["state"] == "perfect"
                  and isinstance(x["energy"], (int, float))
                  and abs(x["energy"] - en) < 2), None)
        if r is None:
            print(f"      ! no perfect curve near {en} MeV"); continue
        t, s = as_percent(r)
        # descending line width, so that if two candidates give identical
        # histories the earlier one still shows either side of the later
        ax2.plot(t, s, lw=2.0 - 0.5 * i, drawstyle="steps-post",
                 color=shades[i], label=f"{en:.0f} MeV  ({s[-1]:.1f} %)")
        low = min(low, s.min())
    ax2.set_xscale("log")
    ax2.set_xlim(T_MIN, N_TURNS)
    ax2.grid(True, which="major", ls=":", alpha=0.4)
    ax2.set_xlabel("turn")
    ax2.set_ylabel("surviving beam [%]")
    ax2.set_title("(b) loss history at the candidates", loc="left")
    ax2.legend(frameon=False, loc="lower left", handlelength=1.4)
    _scale(ax2, "perfect", low)

    _save(fig, "fig4_energy")


# ---------------------------------------- figure 2: what imperfections cost

def build_imperfections(recs: list[dict]) -> None:
    """(a) misaligned, (b) corrected, perfect dotted in both."""
    _style()
    seeds = sorted({r["seed"] for r in recs
                    if r["state"] != "perfect" and r["seed"] is not None})
    colour = {s: SEED_COLOUR.get(s, FALLBACK[i % len(FALLBACK)])
              for i, s in enumerate(seeds)}

    fig, axes = plt.subplots(2, 1, figsize=(WIDTH, WIDTH * 0.56),
                             sharex=True, sharey=SHARE_Y)
    fig.subplots_adjust(hspace=0.42 if not SHARE_Y else 0.30)

    ref = next((r for r in recs if r["state"] == "perfect"
                and isinstance(r["energy"], (int, float))
                and abs(r["energy"] - ENERGY) < 2), None)

    for ax, (state, title) in zip(axes, [("misaligned", "(a) misaligned"),
                                         ("corrected", "(b) corrected")]):
        ax.set_title(title, loc="left")
        low = 100.0
        if ref is not None:
            t, s = as_percent(ref)
            ax.plot(t, s, ls=":", lw=1.0, color="0.25", zorder=1)
            low = min(low, s.min())
        for seed in seeds:
            r = next((x for x in recs if x["state"] == state
                      and x["seed"] == seed), None)
            if r is None:
                print(f"      ! no {state} curve for seed {seed}"); continue
            t, s = as_percent(r)
            ax.plot(t, s, lw=1.2, drawstyle="steps-post", color=colour[seed],
                    zorder=2, label=f"seed {seed}" if state == "misaligned"
                    else None)
            end_label(ax, s[-1], colour[seed],
                      fmt="{:.0f}" if state == "misaligned" else "{:.1f}")
            low = min(low, s.min())
        ax.set_xscale("log")
        ax.set_xlim(T_MIN, N_TURNS)
        ax.grid(True, which="major", ls=":", alpha=0.4)
        _scale(ax, state, low)

    axes[0].set_ylabel("surviving beam [%]")
    axes[1].set_ylabel("surviving beam [%]")
    axes[1].set_xlabel("turn")

    handles, labels = axes[0].get_legend_handles_labels()
    ref_line = plt.Line2D([], [], ls=":", lw=1.0, color="0.25")
    fig.legend([ref_line] + handles, ["perfect"] + labels,
               loc="lower center", ncol=max(len(labels) + 1, 3), frameon=False,
               bbox_to_anchor=(0.5, -0.08), handlelength=1.6, columnspacing=1.4)

    _save(fig, "fig4_imperfections")


def build(refresh: bool = False) -> None:
    recs = _ensure(refresh)
    if not recs:
        print(f"  nothing found under {INJ} -- run with --scan")
        return
    build_energy(recs, refresh)
    build_imperfections(recs)


if __name__ == "__main__":
    if "--scan" in sys.argv:
        scan_files()
    elif "--probe" in sys.argv:
        probe()
    else:
        build(refresh="--refresh" in sys.argv)

 
#%%


'''#!/usr/bin/env python3
"""
make_figures.py -- Chapter 4's combined figures.

Two routes, and the first is always better:

  REPLOT   build the figure from the saved numbers. True overlays (several
           series on one set of axes) are only possible this way, and the
           result is vector, resizable and exact.

  COMPOSE  lay existing PNGs out as labelled panels. Lossless but it cannot
           overlay, so it is the fallback for the plots whose arrays were
           never saved -- currently DA and MA.

Run:
    python make_figures.py                 # everything
    python make_figures.py fig4_14 fig4_22 # named figures only
    python make_figures.py --list

Requires: numpy, matplotlib, pillow.
"""

from __future__ import annotations

import json
import os
import sys
import csv

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image
from scipy import ndimage

# ---------------------------------------------------------------------------
# paths -- edit RUN to point at the result set you are writing up
# ---------------------------------------------------------------------------

REPO = os.environ.get("PRS_REPO", os.path.expanduser("~/Documents/laughing-octo-bassoon"))
RUN = os.path.join(REPO, "Results", "D1", "C9", "90deg_FDF")
OUT = os.path.join(REPO, "Figures", "chapter4")

DPI = 300
WIDTH = 6.3          # \textwidth in inches
plt.rcParams.update({
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "legend.fontsize": 8,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "figure.dpi": DPI,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})
 
 
def save(fig, key: str) -> None:
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"{key}.{ext}"), dpi=DPI)
    plt.close(fig)
    print(f"  wrote {key}.pdf / .png")
 
 
def panel_label(ax, letter: str) -> None:
    ax.text(0.015, 0.975, f"({letter})", transform=ax.transAxes,
            ha="left", va="top", fontweight="bold", fontsize=10,
            bbox=dict(facecolor="white", edgecolor="none", alpha=0.75, pad=1.5))
 
 
# ===========================================================================
# REPLOT -- from saved data
# ===========================================================================
 
def load_survival() -> list[dict]:
    """Every survival_curve.json under InjectionEfficiency, sorted by energy."""
    root = os.path.join(RUN, "InjectionEfficiency")
    out = []
    for dirpath, _, files in os.walk(root):
        if "survival_curve.json" in files:
            with open(os.path.join(dirpath, "survival_curve.json")) as fh:
                d = json.load(fh)
            d["state"] = os.path.basename(os.path.dirname(dirpath))
            out.append(d)
    return sorted(out, key=lambda d: d["energy_mev"])
 
 
def fig4_14(energies=(2825, 2833, 2860)) -> None:
    """Survival against turns for the three operating energies, one axes.
 
    Style follows InjectionEfficiency/SeedStudy/survival_vs_turns_overlay_*
    -- particle counts, viridis, final efficiency in the legend -- with two
    changes without which the figure shows nothing:
 
    Axes follow the same convention as the seed overlays: turns left to
    autoscale, counts from a little below the largest loss up to the
    launched population. The caption should say the count axis is cut.
    """
    have = load_survival()
    curves = []
    for e in energies:
        match = [c for c in have if abs(c["energy_mev"] - e) < 2]
        if match:
            curves.append(match[0])
        else:
            print(f"      ! no survival curve near {e} MeV")
    if not curves:
        print("  fig4_14: nothing matched", energies); return
 
    cmap = plt.get_cmap("viridis")
    fig, ax = plt.subplots(figsize=(WIDTH, WIDTH * 0.52))
 
    lo = 1e9
    for i, c in enumerate(curves):
        n = np.asarray(c["survival_counts"], dtype=float)
        turns = np.arange(1, n.size + 1)
        eff = 100.0 * n[-1] / n[0]
        lo = min(lo, n.min())
        ax.plot(turns, n, lw=1.4, drawstyle="steps-post",
                color=cmap(i / max(len(curves) - 1, 1) * 0.85),
                label=f"{c['label']} {c['energy_mev']:.1f} MeV ({eff:.1f}%)")
        print(f"      {c['label']:>8s}  {c['energy_mev']:7.1f} MeV  "
              f"{int(n[0])} -> {int(n[-1])}  ({eff:.1f}%)")
 
    n0 = float(np.asarray(curves[0]["survival_counts"])[0])
    ax.set_ylim(np.floor(lo) - 1.5, n0)
 
    ax.set_xlabel("Turn Number")
    ax.set_ylabel("Number of Surviving Particles")
    ax.set_title("Particle Survival over Turns -- perfect machine")
    ax.grid(True, ls=":", alpha=0.5)
    ax.legend(fontsize=8, loc="lower right")
 
    save(fig, "fig4_14_survival")
 
 
def load_spin() -> list[dict]:
    p = os.path.join(RUN, "Spin", "Scan",
                     "SpinTrackingResults_MisalignedVsCorrected.dat")
    with open(p) as fh:
        return list(csv.DictReader(fh))
 
 
def _dist_to_integer_spin_resonance(spin_tune: float, qy: float) -> float:
    """Smallest distance of nu +/- Q_y from an integer -- the first-order
    spin-orbit resonance condition nu = k +/- Q_y."""
    d = []
    for s in (+1.0, -1.0):
        v = spin_tune + s * qy
        d.append(abs(v - round(v)))
    return min(d)
 
 
def fig4_22_23() -> None:
    """(a) paired P_DKM per seed, misaligned vs corrected.
       (b) P_DKM against distance from the first-order spin-orbit resonance.
 
    One colour per seed across both panels, so the worst seed can be followed
    from one to the other. That is what makes this one figure, not two.
    """
    rows = load_spin()
    by_seed: dict[str, dict[str, dict]] = {}
    for r in rows:
        by_seed.setdefault(r["Seed"], {})[r["Mode"]] = r
    seeds = [s for s, m in by_seed.items() if "misaligned" in m and "corrected" in m]
    if not seeds:
        print("  fig4_22_23: no paired seeds"); return
 
    mis = np.array([float(by_seed[s]["misaligned"]["P_DKM"]) for s in seeds])
    cor = np.array([float(by_seed[s]["corrected"]["P_DKM"]) for s in seeds])
    order = np.argsort(mis)                       # worst first, for colouring
    cmap = plt.get_cmap("viridis")
    colours = {seeds[i]: cmap(j / max(len(seeds) - 1, 1))
               for j, i in enumerate(order)}
 
    fig, axes = plt.subplots(1, 2, figsize=(WIDTH, WIDTH * 0.44))
 
    # --- (a) paired -------------------------------------------------------
    ax = axes[0]
    for s in seeds:
        m = float(by_seed[s]["misaligned"]["P_DKM"])
        c = float(by_seed[s]["corrected"]["P_DKM"])
        ax.plot([0, 1], [m, c], "-", color=colours[s], lw=0.9, alpha=0.85)
        ax.plot([0, 1], [m, c], "o", color=colours[s], ms=3.5)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["misaligned", "corrected"])
    ax.set_xlim(-0.25, 1.25)
    ax.set_ylabel(r"$P_{\mathrm{DKM}}$ [%]")
    panel_label(ax, "a")
 
    # --- (b) mechanism ----------------------------------------------------
    ax = axes[1]
    for mode, marker in (("misaligned", "o"), ("corrected", "s")):
        for s in seeds:
            r = by_seed[s][mode]
            d = _dist_to_integer_spin_resonance(float(r["spin_tune"]),
                                                float(r["qy"]))
            ax.plot(d, float(r["P_DKM"]), marker, color=colours[s],
                    ms=4, mfc="none" if mode == "corrected" else None, mew=1.1)
    ax.set_xlabel(r"distance of $\nu \pm Q_y$ from an integer")
    ax.set_ylabel(r"$P_{\mathrm{DKM}}$ [%]")
    ax.legend(handles=[
        Line2D([], [], ls="", marker="o", color="0.3", label="misaligned"),
        Line2D([], [], ls="", marker="s", color="0.3", mfc="none",
               label="corrected")],
        frameon=False, loc="lower right")
    panel_label(ax, "b")
 
    fig.tight_layout()
    save(fig, "fig4_22_23_polarisation")
 
    print(f"      misaligned  {mis.min():.2f} - {mis.max():.2f} %  "
          f"(median {np.median(mis):.2f})")
    print(f"      corrected   {cor.min():.2f} - {cor.max():.2f} %  "
          f"(median {np.median(cor):.2f})")
    print(f"      seeds paired: {len(seeds)}   "
          f"ALL fits flagged unreliable: "
          f"{all(r['fit_reliable'] == 'False' for r in rows)}")
 
 
def fig4_5() -> None:
    """Min-DA tune scan with the chosen working point marked."""
    p = os.path.join(RUN, "WorkingPoint", "tune_scan_data.npz")
    if not os.path.exists(p):
        print("  fig4_5: tune_scan_data.npz not found"); return
    z = np.load(p, allow_pickle=True)
    QX, QY, DA = z["QX"], z["QY"], z["DA_map"]
 
    fig, ax = plt.subplots(figsize=(WIDTH * 0.62, WIDTH * 0.52))
    pc = ax.pcolormesh(QX, QY, np.ma.masked_invalid(DA), shading="auto")
    fig.colorbar(pc, ax=ax, label=r"min DA [$\sigma$]")
    ax.plot(float(z["current_qx"]), float(z["current_qy"]), "r*", ms=13,
            mec="white", mew=0.8, label="chosen point")
    ax.set_xlabel(r"$Q_x$"); ax.set_ylabel(r"$Q_y$")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(False)
    save(fig, "fig4_5_tune_scan")
    print(f"      chosen ({float(z['current_qx']):.3f}, "
          f"{float(z['current_qy']):.3f})   "
          f"grid {DA.shape[0]}x{DA.shape[1]}   "
          f"max {np.nanmax(DA):.2f} sigma")
 
 
def table4_2() -> None:
    """Pole-tip fields against limits -- prints a LaTeX tabular."""
    p = os.path.join(RUN, "PhysicalAperture", "perfect",
                     "pole_tip_fields_perfect.csv")
    if not os.path.exists(p):
        print("  table4_2: csv not found"); return
    with open(p) as fh:
        rows = list(csv.DictReader(fh))
    print("      columns:", ", ".join(rows[0]))
    print("      rows   :", len(rows))
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "table4_2_pole_tips.tex"), "w") as fh:
        cols = list(rows[0])
        fh.write("\\begin{tabular}{" + "l" * len(cols) + "}\n\\hline\n")
        fh.write(" & ".join(c.replace("_", " ") for c in cols) + " \\\\\n\\hline\n")
        for r in rows:
            fh.write(" & ".join(str(r[c]) for c in cols) + " \\\\\n")
        fh.write("\\hline\n\\end{tabular}\n")
    print("      wrote table4_2_pole_tips.tex")
 
 
# ===========================================================================
# COMPOSE -- panel layouts from existing PNGs
# ===========================================================================
 
def autocrop(img: Image.Image, tol: int = 8) -> Image.Image:
    a = np.asarray(img.convert("RGBA"))
    content = (a[..., 3] > 0) & ~(a[..., :3] > (255 - tol)).all(axis=-1)
    if not content.any():
        return img
    rows = np.flatnonzero(content.any(axis=1))
    cols = np.flatnonzero(content.any(axis=0))
    t, b = rows[[0, -1]]; l, r = cols[[0, -1]]
    if b - t < 10 or r - l < 10:
        return img
    m = 2
    return img.convert("RGBA").crop(
        (max(l - m, 0), max(t - m, 0),
         min(r + 1 + m, img.width), min(b + 1 + m, img.height)))
 
 
def compose(key: str, panels: list[list[str]],
            col_headers: list[str] | None = None,
            row_headers: list[str] | None = None,
            width_in: float = WIDTH) -> None:
    """Lay PNGs out as a labelled grid. Paths are relative to RUN."""
    imgs = []
    for row in panels:
        out = []
        for name in row:
            p = os.path.join(RUN, name)
            if not os.path.exists(p):
                print(f"    MISSING {name}"); out.append(None)
            else:
                out.append(autocrop(Image.open(p)))
        imgs.append(out)
 
    present = [i for row in imgs for i in row if i is not None]
    if not present:
        print(f"  {key}: nothing to compose"); return
 
    base_w = min(i.width for i in present)
    scaled = [[None if i is None else
               i.resize((base_w, max(1, round(i.height * base_w / i.width))),
                        Image.LANCZOS) for i in row] for row in imgs]
    cell_h = max(i.height for row in scaled for i in row if i is not None)
 
    nrow, ncol = len(panels), max(len(r) for r in panels)
    lm = 0.085 if row_headers else 0.0
    tm = 0.055 if col_headers else 0.0
    pad = 0.012
    pw = (1 - lm - pad * (ncol - 1)) / ncol
    panel_w_in = width_in * pw
    panel_h_in = panel_w_in * cell_h / base_w
    height_in = (panel_h_in * nrow + pad * width_in * (nrow - 1)) / (1 - tm)
    ph = (1 - tm - (pad * width_in / height_in) * (nrow - 1)) / nrow
    pad_y = pad * width_in / height_in
 
    fig = plt.figure(figsize=(width_in, height_in))
    fig.patch.set_facecolor("white")
    letters = "abcdefghijkl"
    k = 0
    for r in range(nrow):
        for c in range(ncol):
            im = scaled[r][c] if c < len(scaled[r]) else None
            if im is None:
                continue
            ax = fig.add_axes([lm + c * (pw + pad),
                               1 - tm - (r + 1) * ph - r * pad_y, pw, ph])
            ax.imshow(np.asarray(im), interpolation="none", aspect="auto")
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            panel_label(ax, letters[k]); k += 1
        if row_headers and r < len(row_headers):
            fig.text(lm * 0.42, 1 - tm - (r + 0.5) * ph - r * pad_y,
                     row_headers[r], rotation=90, ha="center", va="center",
                     fontsize=9)
    if col_headers:
        for c, h in enumerate(col_headers[:ncol]):
            fig.text(lm + (c + 0.5) * pw + c * pad, 1 - tm * 0.45, h,
                     ha="center", va="center", fontsize=9)
    save(fig, key)
 
 
WP = "WP(15.11, 13.69)"
DA_MA_DIR = os.path.join(RUN, "DA_MA")
 
 
# ---------------------------------------------------------------------------
# DA / MA acceptance grid -- recovered from the PNGs and REPLOTTED
# (merged in from the former da_ma_figure.py so there is exactly one script
#  and no way to run a stale copy that composites the images instead)
# ---------------------------------------------------------------------------
 
# scan vertices. DA steps in whole sigma; MA uses 51 momentum points across
# the scanned range (num_delta_steps=51 in analysis.py).
DA_GRID = np.arange(-20, 21, 1.0)
MA_GRID = np.linspace(-7.0, 7.0, 51)
 
# this figure carries six panels and is the one the acceptance result is read
# off, so it gets more than \textwidth and is placed landscape or full width
FIG19_WIDTH = 8.0
 
SEED_HUES = {               # degrees
    "seed 100": 350.0,
    "seed 200": 66.0,
    "seed 300": 144.0,
    "seed 400": 222.0,
    "seed 500": 300.0,
}
 
 
 
def _drop_legend(mask: np.ndarray, keep_frac: float = 0.10) -> np.ndarray:
    """Remove legend swatches.
 
    Legend entries are short isolated line segments; a real boundary curve
    spans most of the axes. Label the mask and keep only components whose
    horizontal extent is a decent fraction of the widest one.
    """
    lab, n = ndimage.label(mask, structure=np.ones((3, 3), int))
    if n <= 1:
        return mask
    widths = []
    for i in range(1, n + 1):
        cols = np.flatnonzero((lab == i).any(axis=0))
        widths.append(cols[-1] - cols[0] + 1 if cols.size else 0)
    widths = np.asarray(widths)
    h = mask.shape[0]
    keep = []
    for i in range(1, n + 1):
        rows = np.flatnonzero((lab == i).any(axis=1))
        # a legend swatch sits entirely in the top strip of the axes
        in_legend_strip = rows.size and rows[-1] < 0.15 * h
        if widths[i - 1] >= keep_frac * widths.max() and not in_legend_strip:
            keep.append(i)
    return np.isin(lab, keep) if keep else np.zeros_like(mask)
 
# ---------------------------------------------------------------- recovery --
 
def find_axes_box(img: Image.Image) -> tuple[int, int, int, int]:
    """(left, right, top, bottom) pixel columns/rows of the axes frame."""
    g = np.asarray(img.convert("L"), dtype=int)
    dark = g < 120
    h, w = dark.shape
    rows = np.flatnonzero(dark.sum(axis=1) > 0.55 * w)
    cols = np.flatnonzero(dark.sum(axis=0) > 0.55 * h)
    if rows.size < 2 or cols.size < 2:
        raise RuntimeError("could not locate the axes frame")
    return int(cols[0]), int(cols[-1]), int(rows[0]), int(rows[-1])
 
 
 
def _top_edge(colmask: np.ndarray) -> float:
    """Row index of the CENTRE of the topmost stroke in one pixel column.
 
    matplotlib centres a line on its data value, so the first coloured pixel
    sits about half a linewidth above the true value. Taking the centre of
    the topmost contiguous run removes that bias -- worth doing because it is
    systematic, and on the MA baseline (a flat line at zero) it is the whole
    of the visible jitter.
    """
    idx = np.flatnonzero(colmask)
    if idx.size == 0:
        return np.nan
    first = idx[0]
    end = first
    while end + 1 < colmask.size and colmask[end + 1]:
        end += 1
    return 0.5 * (first + end)
 
 
def curve_from_colour(img: Image.Image, hue: float,
                      xlim: tuple[float, float], ylim: tuple[float, float],
                      box: tuple[int, int, int, int],
                      tol: float = 22.0) -> tuple[np.ndarray, np.ndarray]:
    """Topmost pixel of a given hue in each column -> (x, y) in data units."""
    hsv = np.asarray(img.convert("HSV"), dtype=float)
    l, r, t, b = box
    sub = hsv[t:b + 1, l:r + 1]
    H = sub[..., 0] * 360.0 / 255.0
    S = sub[..., 1]
    V = sub[..., 2]
    dh = np.abs((H - hue + 180.0) % 360.0 - 180.0)
    m = (dh <= tol) & (S > 110) & (V > 90)
    m = _drop_legend(m)
    if not m.any():
        return np.array([]), np.array([])
 
    cols = np.flatnonzero(m.any(axis=0))
    top = np.array([_top_edge(m[:, c]) for c in cols])
 
    x0, x1 = xlim; y0, y1 = ylim
    W = (r - l); H = (b - t)
    x = x0 + cols * (x1 - x0) / W
    y = y1 - top * (y1 - y0) / H
    return x, y, (x1 - x0) / W
 
 
def tidy(x, y, dx_px=None, grid=None, y_round=1.0, win_px=2.0):
    """Sample the curve AT its scan vertices.
 
    The earlier version took the highest pixel within half a grid step of
    each vertex. On a polyline that window also contains the diagonal
    climbing to the NEXT vertex, so every rising step was read one point
    early -- which is what made the recovered curves look ragged and
    non-monotonic where the real scan is a clean staircase.
 
    Sampling in a narrow window around each vertex instead reads the vertex
    itself. Points with no coloured pixel near them are dropped, so a curve
    is not extended into territory it never covered.
    """
    if x.size == 0 or grid is None:
        return x, y
    tol = (dx_px or 0.0) * win_px
    out_x, out_y = [], []
    for v in grid:
        sel = np.abs(x - v) <= tol
        if not sel.any():
            continue
        yy = float(y[sel].max())
        out_x.append(float(v))
        out_y.append(round(yy / y_round) * y_round if y_round else yy)
    return np.asarray(out_x), np.asarray(out_y)
 
 
def red_curve(path: str, xlim, ylim, **kw):
    """The perfect-machine boundary: a pure red line over a viridis map.
    Viridis yellow is also red-rich, so require a LOW green channel."""
    img = Image.open(path)
    box = find_axes_box(img)
    a = np.asarray(img.convert("RGB"), dtype=int)
    l, r, t, b = box
    sub = a[t:b + 1, l:r + 1]
    m = (sub[..., 0] > 170) & (sub[..., 1] < 90) & (sub[..., 2] < 90)
    m = _drop_legend(m)
    if not m.any():
        return np.array([]), np.array([])
    cols = np.flatnonzero(m.any(axis=0))
    top = np.array([_top_edge(m[:, c]) for c in cols])
    x0, x1 = xlim; y0, y1 = ylim
    x = x0 + cols * (x1 - x0) / (r - l)
    y = y1 - top * (y1 - y0) / (b - t)
    return tidy(x, y, dx_px=(x1 - x0) / (r - l), **kw)
 
 
# ------------------------------------------------------------------- figure --
 
def _build_acceptance_grid() -> None:
    perfect = {
        # the _zoom perfect plot is clipped at y=12; the _full one is not,
        # and its limits are clean (-20..20, 0..50), so recover from that
        # DA is scanned on integer amplitudes; MA on 51 momentum points
        "DA": red_curve(os.path.join(DA_MA_DIR, f"DA_plot_perfect_{WP}_full.png"),
                        (-20, 20), (0, 50), grid=DA_GRID, y_round=1.0),
        "MA": red_curve(os.path.join(DA_MA_DIR, f"MA_plot_perfect_{WP}_zoom.png"),
                        (-7, 7), (0, 12), grid=MA_GRID, y_round=None),
    }
 
    limits = {"DA": ((-16, 16), (0, 12)), "MA": ((-7, 7), (0, 12))}
    # row y-limits, set so the whole perfect boundary fits with a little air
    YMAX = {q: (float(np.ceil(perfect[q][1].max())) + 1.0
                if perfect[q][1].size else 12.0) for q in ("DA", "MA")}
    seeds: dict[tuple[str, str], dict] = {}
    for q in ("DA", "MA"):
        for state in ("misaligned", "corrected"):
            p = os.path.join(DA_MA_DIR, f"{q}_overlay_{state}.png")
            if not os.path.exists(p):
                print(f"  missing {os.path.basename(p)}"); continue
            img = Image.open(p)
            box = find_axes_box(img)
            xl, yl = limits[q]
            got = {}
            for name, hue in SEED_HUES.items():
                x, y, dx = curve_from_colour(img, hue, xl, yl, box)
                x, y = tidy(x, y, dx_px=dx,
                            grid=DA_GRID if q == "DA" else MA_GRID,
                            y_round=1.0 if q == "DA" else None)
                if x.size:
                    got[name] = (x, y)
                else:
                    print(f"      ! {q} {state}: {name} not recovered "
                          f"(hidden under another seed, or clipped)")
            seeds[(q, state)] = got
            print(f"  {q} {state}: recovered {len(got)} seed curves")
 
    fig, axes = plt.subplots(
        2, 3, figsize=(FIG19_WIDTH, FIG19_WIDTH * 0.60),
        sharex="row", sharey="row")
 
    states = ["perfect", "misaligned", "corrected"]
    letters = "abcdef"
    k = 0
    for i, q in enumerate(("DA", "MA")):
        for j, state in enumerate(states):
            ax = axes[i, j]
            px, py = perfect[q]
 
            # the dotted perfect-machine reference, on every panel
            if px.size:
                ax.plot(px, py, ":", color="0.25", lw=1.3, zorder=5,
                        label="perfect" if (i, j) == (0, 1) else None)
 
            if state == "perfect":
                if px.size:
                    ax.plot(px, py, "-", color="C3", lw=1.5, zorder=6)
                    ax.fill_between(px, 0, py, color="C3", alpha=0.10)
            else:
                for name, (x, y) in seeds.get((q, state), {}).items():
                    ax.plot(x, y, "-", lw=1.0, alpha=0.9,
                            label=name if (i, j) == (0, 1) else None)
 
            ax.set_xlim(*limits[q][0])
            ax.set_ylim(0, YMAX[q])
            ax.text(0.03, 0.93, f"({letters[k]})", transform=ax.transAxes,
                    ha="left", va="top", fontweight="bold", fontsize=9)
            k += 1
            if i == 0:
                ax.set_title(state)
            if i == 1:
                ax.set_xlabel(r"$\delta$ [%]" if q == "MA"
                              else r"$\hat{x}$ [$\sqrt{\varepsilon_x}$]")
            if i == 0:
                ax.set_xlabel(r"$\hat{x}$ [$\sqrt{\varepsilon_x}$]")
            if j == 0:
                ax.set_ylabel(r"$\hat{y}$ [$\sqrt{\varepsilon_y}$]" if q == "DA"
                              else r"$\hat{x}$ [$\sqrt{\varepsilon_x}$]")
 
    handles, labels = axes[0, 1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncols=6, frameon=False,
               bbox_to_anchor=(0.5, -0.045))
 
    fig.tight_layout()
    os.makedirs(OUT, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(OUT, f"fig4_19_acceptance.{ext}"), dpi=DPI)
    plt.close(fig)
    print(f"  wrote fig4_19_acceptance.pdf / .png -> {OUT}")
 
    for q in ("DA", "MA"):
        px, py = perfect[q]
        if px.size:
            print(f"      perfect {q}: max {py.max():.2f}, "
                  f"min over scan {py[py > 0].min():.2f}")
 
 
def fig4_19() -> None:
    """DA and MA for the three lattice states: the 2x3 acceptance grid."""
    _build_acceptance_grid()
 
 
def fig4_1() -> None:
    compose("fig4_1_optics",
            [["LatticeOptics/RingOptics.png"],
             ["LatticeOptics/PeriodOptics.png"]])
 
 
def fig4_12() -> None:
    compose("fig4_12_aperture",
            [["PhysicalAperture/perfect/beam_envelope_chamber_perfect.png",
              "PhysicalAperture/perfect/aperture_cross_section_perfect.png"]])
 
 
NOTE_ON_DA_MA = """
  fig4_19 recovers the DA and MA boundary curves from the rendered PNGs,
  because the arrays themselves are never saved: Results/.../DA_MA holds only
  images. The recovery is sound here -- the axis limits are set explicitly in
  analysis.py, the seeds are distinguishable by hue, and the scan is on an
  integer grid -- but it has two costs. A seed hidden entirely beneath another
  cannot be separated, and no requirement line can be drawn across the panels,
  which is the thing that would make that figure argue rather than display.
 
  One change fixes both, permanently. Next to each DA/MA savefig in
  analysis.py add
 
      np.savez(f"{folder2}/DA_{mode}_WP{current_wp}.npz",
               x=x_DA, y=y_DA, requirement=<the required aperture>)
 
  and point red_curve/curve_from_colour at the npz instead. Only the DA/MA
  block needs re-running, not the whole analysis.
"""
 
 
FIGURES = {
    "fig4_1":     (fig4_1,     "COMPOSE  ring + period optics, stacked"),
    "fig4_5":     (fig4_5,     "REPLOT   min-DA tune scan, chosen point marked"),
    "fig4_12":    (fig4_12,    "COMPOSE  envelope along s + beam's-eye section"),
    "fig4_14":    (fig4_14,    "REPLOT   survival curves overlaid, one axes"),
    "fig4_19":    (fig4_19,    "REPLOT   DA/MA 2x3 grid, three states"),
    "fig4_22":    (fig4_22_23, "REPLOT   paired P_DKM + resonance distance"),
    "table4_2":   (table4_2,   "REPLOT   pole-tip fields -> LaTeX tabular"),
}
 
 
STALE = ["fig4_19_acceptance_grid.png", "fig4_19_acceptance_grid.pdf"]
 
 
def warn_stale() -> None:
    """Earlier versions of this script composited the DA/MA PNGs and wrote
    fig4_19_acceptance_grid.*. That file is not produced any more; if a copy
    is still lying in the output folder it is the wrong figure."""
    found = [f for f in STALE if os.path.exists(os.path.join(OUT, f))]
    if found:
        print("\n  !! stale output in", OUT)
        for f in found:
            print(f"     {f}  <- composited version, DELETE IT")
        print("     the current figure is fig4_19_acceptance.pdf / .png\n")
 
 
def main(argv: list[str]) -> int:
    if "--list" in argv:
        for k, (_, d) in FIGURES.items():
            print(f"  {k:10s} {d}")
        return 0
    keys = [a for a in argv[1:] if not a.startswith("-")] or list(FIGURES)
    bad = [k for k in keys if k not in FIGURES]
    if bad:
        print("unknown:", ", ".join(bad)); return 2
    print(f"run    : {RUN}")
    print(f"output : {OUT}\n")
    warn_stale()
    for k in keys:
        print(f"{k}  [{FIGURES[k][1]}]")
        FIGURES[k][0]()
    print(NOTE_ON_DA_MA)
    return 0
 
 
if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
 
'''
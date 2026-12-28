# -*- coding: utf-8 -*-
"""
GS STARR – Track 1 SEMDB | starr_reference_boundary.py
Spatialised Reference Area: ONE delimited area derived from the distribution of
the matched reference pixels (STARR v1.0 §5.1.2.2, §7.3.3(a), §15.7.3, A1.4.3).

Shared by the V5 pipeline (Step 04) and the ArcGIS toolbox: numpy / scipy /
pandas only, no raster or vector library. The callers write the vector files.
Keep the two copies (STARR_Scripts_V5/ and STARR_ArcGISPro/steps/) identical.

Method (on the native raster grid of the donor pool)
  1. Density of the matched pixels: Gaussian kernel, weighted by the matching
     weights (the same weights as ΔC_ref, A1.5.1). BANDWIDTH_M = kernel SD.
  2. Core = land whose density is at least the level that encloses
     CORE_WEIGHT_PCT % of the matching weight.
  3. Core land enters the area only when it is an eligible donor pixel, so the
     Activity Area, the Leakage Monitoring Zone, forest and every other masked
     area stay out, as holes when needed. It must also lie within the elevation,
     slope and precipitation range, and in the soil / tenure / ecoregion / woody
     classes, of the matched pixels.
  4. Every matched pixel is always inside: those outside the core are kept as
     their own pixel cell ("isolated" zones). None is dropped, because removing
     pixels after the tests is not permitted (A1.3.5).
  5. Patches of core land without any matched pixel are discarded.

What the area is NOT: it does not feed the baseline. ΔC_ref is computed only on
the matched pixels, which stay fixed for 10 years (§7.3.3(e), §7.3.4.11). The
land between them is reported as unmatched area and never sampled by Step 05.
"""

import os
import sys

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, label

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import starr_preregistration as prereg  # noqa: E402

# 500 m = the spatial-correlation block already used for the Step 05 standard error.
BANDWIDTH_M = 500.0
CORE_WEIGHT_PCT = 95.0
KERNEL_TRUNCATE_SD = 3.0
SENSITIVITY_BANDWIDTHS_M = (250.0, 500.0, 1000.0)
SENSITIVITY_CORE_PCT = (90.0, 95.0, 99.0)

CELL_COLUMNS = ["cell_xmin", "cell_ymin", "cell_xmax", "cell_ymax"]
ENVELOPE_CONTINUOUS = ["elevation", "slope_deg", "precip_mm_yr"]
ENVELOPE_CATEGORICAL = ["WRB2_CODE", "TEXTURE_USDA", "tenure", "tenure_status", "Tenure", "TENURE",
                        "ecoregion", "ECO_ID", "eco_id", "ECO_NAME", "eco_name",
                        "woody_class", "woody_cover_class", "lc_woody_class", "woody_type"]

# Values of the class raster
CLASS_OUTSIDE, CLASS_MATCHED, CLASS_UNMATCHED = 0, 1, 2


def donor_columns(available, continuous=()):
    """Columns of the donor table needed here (to read the parquet in low RAM)."""
    want = CELL_COLUMNS + ENVELOPE_CONTINUOUS + ENVELOPE_CATEGORICAL + list(continuous or [])
    return [c for c in dict.fromkeys(want) if c in set(available)]


class _Grid:
    """Regular north-up grid covering the donor pool."""

    def __init__(self, donor_df):
        b = donor_df[CELL_COLUMNS].to_numpy(np.float64)
        self.px = float(np.median(b[:, 2] - b[:, 0]))
        self.py = float(np.median(b[:, 3] - b[:, 1]))
        self.x0 = float(b[:, 0].min())
        self.y0 = float(b[:, 3].max())
        self.shape = (int(np.rint((self.y0 - b[:, 1].min()) / self.py)),
                      int(np.rint((b[:, 2].max() - self.x0) / self.px)))

    @property
    def geotransform(self):
        return (self.x0, self.px, 0.0, self.y0, 0.0, -self.py)

    def index(self, xmin, ymax, name):
        """Flat cell index; -1 outside the grid. Fails on a misaligned grid."""
        c = (np.asarray(xmin, np.float64) - self.x0) / self.px
        r = (self.y0 - np.asarray(ymax, np.float64)) / self.py
        ci, ri = np.rint(c).astype(np.int64), np.rint(r).astype(np.int64)
        if len(c) and max(np.abs(c - ci).max(), np.abs(r - ri).max()) > 0.1:
            raise RuntimeError(f"{name}: pixels are not aligned to the donor raster grid.")
        ok = (ri >= 0) & (ri < self.shape[0]) & (ci >= 0) & (ci < self.shape[1])
        return np.where(ok, ri * self.shape[1] + ci, -1)

    def metres(self, geographic):
        """(cell width per row, cell height) in metres."""
        rows = np.arange(self.shape[0])
        if not geographic:
            return np.full(len(rows), self.px), self.py
        lat = np.deg2rad(self.y0 - (rows + 0.5) * self.py)
        return self.px * 111320.0 * np.cos(lat), self.py * 111320.0


def _delineate(weight, matched, allowed, sigma, core_pct, density=None):
    """Returns (area mask, core mask, zone labels, number of zones, density)."""
    if density is None:
        density = gaussian_filter(weight, sigma, mode="constant", truncate=KERNEL_TRUNCATE_SD)
    d, w = density[matched], weight[matched].astype(np.float64)
    order = np.argsort(-d, kind="stable")
    cum = np.cumsum(w[order]) / w.sum()
    level = d[order][min(np.searchsorted(cum, core_pct / 100.0 - 1e-12), len(d) - 1)]
    core = (density >= level) & allowed
    labels, n = label(core | matched, structure=np.ones((3, 3), int))
    keep = np.zeros(n + 1, dtype=bool)
    keep[labels[matched]] = True
    renumber = np.where(keep, np.cumsum(keep), 0).astype(np.int32)
    labels = renumber[labels]
    return labels > 0, core & (labels > 0), labels, int(keep.sum()), density


def build_boundary(matched_df, donor_df, project_df=None, geographic=False,
                   continuous=(), bandwidth_m=None, core_weight_pct=None):
    """
    matched_df : matched pairs locked by Step 04 (ref_cell_* bounds, match_weight).
    donor_df   : eligible donor pool of Step 01, all exclusions already applied.
    project_df : Activity Area pixels (checked to be outside; balance diagnostics).

    Returns a dict: labels (zone id raster), classes (0 outside, 1 matched pixel,
    2 unmatched land inside), geotransform, zones, sensitivity, balance, info.
    """
    h = float(BANDWIDTH_M if bandwidth_m is None else bandwidth_m)
    pct = float(CORE_WEIGHT_PCT if core_weight_pct is None else core_weight_pct)
    if h <= 0 or not 0 < pct <= 100:
        raise ValueError("bandwidth_m must be > 0 and core_weight_pct in (0, 100].")
    missing = [c for c in CELL_COLUMNS if c not in donor_df.columns]
    ref_cells = ["ref_cell_xmin", "ref_cell_ymax"]
    missing += [c for c in ref_cells if c not in matched_df.columns]
    if missing:
        raise RuntimeError(f"Reference Area boundary: missing cell bounds {missing}. Re-run Steps 01-03.")

    grid = _Grid(donor_df)
    ny, nx = grid.shape
    donor_idx = grid.index(donor_df["cell_xmin"], donor_df["cell_ymax"], "donor pool")
    eligible = np.zeros(ny * nx, dtype=bool)
    eligible[donor_idx] = True

    m = matched_df[np.isfinite(matched_df[ref_cells].to_numpy(np.float64)).all(axis=1)]
    if m.empty:
        raise RuntimeError("Reference Area boundary: no matched pixel with valid cell bounds.")
    m_idx = grid.index(m["ref_cell_xmin"], m["ref_cell_ymax"], "matched pixels")
    if (m_idx < 0).any() or not eligible[m_idx].all():
        n_out = int(((m_idx < 0) | ~eligible[np.maximum(m_idx, 0)]).sum())
        raise RuntimeError(f"Reference Area boundary: {n_out:,} matched rows are outside the eligible "
                           "donor pool of Step 01. Steps 01 and 02-03 come from different runs.")
    w_row = (m["match_weight"].to_numpy(np.float64) if "match_weight" in m.columns else np.ones(len(m)))
    weight = np.bincount(m_idx, weights=w_row, minlength=ny * nx)
    matched = np.zeros(ny * nx, dtype=bool)
    matched[m_idx] = True

    # Activity Area: never inside.
    n_pa_overlap = 0
    if project_df is not None and set(CELL_COLUMNS) <= set(project_df.columns):
        # Cell centres, so that a different grid origin in the project raster is harmless.
        pc = np.floor(((project_df["cell_xmin"] + project_df["cell_xmax"]) / 2 - grid.x0) / grid.px)
        pr = np.floor((grid.y0 - (project_df["cell_ymin"] + project_df["cell_ymax"]) / 2) / grid.py)
        ok = ((pc >= 0) & (pc < nx) & (pr >= 0) & (pr < ny)).to_numpy()
        p_idx = (pr[ok] * nx + pc[ok]).to_numpy(np.int64)
        if matched[p_idx].any():
            raise RuntimeError("Reference Area boundary: matched reference pixels fall inside the "
                               "Activity Area. The donor pool must exclude it (STARR A1.2.2).")
        n_pa_overlap = int(np.unique(p_idx[eligible[p_idx]]).size)
        eligible[p_idx] = False

    # Unmatched land must be comparable with the matched pixels.
    is_m = matched[donor_idx]
    comparable = np.ones(len(donor_df), dtype=bool)
    envelope = {}
    for c in [c for c in ENVELOPE_CONTINUOUS if c in donor_df.columns]:
        v = donor_df[c].to_numpy(np.float64)
        lo, hi = float(np.nanmin(v[is_m])), float(np.nanmax(v[is_m]))
        comparable &= (v >= lo) & (v <= hi)
        envelope[c] = [lo, hi]
    for c in [c for c in ENVELOPE_CATEGORICAL if c in donor_df.columns]:
        classes = pd.unique(donor_df.loc[is_m, c].dropna())
        comparable &= donor_df[c].isin(classes).to_numpy()
        envelope[c] = sorted(str(x) for x in classes)
    allowed = np.zeros(ny * nx, dtype=bool)
    allowed[donor_idx[comparable]] = True
    allowed &= eligible

    weight2 = weight.reshape(ny, nx).astype(np.float32)
    matched2, allowed2 = matched.reshape(ny, nx), allowed.reshape(ny, nx)
    width_m, height_m = grid.metres(geographic)
    row_ha = width_m * height_m / 1e4

    def sigma(bw):
        return (bw / height_m, bw / float(width_m.mean()))

    def area_ha(mask2):
        return float((mask2.sum(axis=1) * row_ha).sum())

    area, core, labels, n_zones, density = _delineate(weight2, matched2, allowed2, sigma(h), pct)
    matched_ha, total_ha = area_ha(matched2), area_ha(area)

    # Zones, largest first.
    flat = labels.ravel()
    inside = np.flatnonzero(flat)
    z = flat[inside]
    ha = np.bincount(z, weights=row_ha[inside // nx], minlength=n_zones + 1)[1:]
    order = np.argsort(-ha, kind="stable")
    rank = np.zeros(n_zones + 1, dtype=np.int32)
    rank[order + 1] = np.arange(1, n_zones + 1)
    labels = rank[labels]
    z = rank[z]
    mi = matched[inside]
    n_m = np.bincount(z[mi], minlength=n_zones + 1)[1:]
    has_core = np.bincount(z[core.ravel()[inside]], minlength=n_zones + 1)[1:] > 0
    zones = pd.DataFrame({
        "zone_id": np.arange(1, n_zones + 1),
        "zone_type": np.where(has_core, "core", "isolated"),
        "area_ha": ha[order],
        "n_matched": n_m,
        "matched_ha": np.bincount(z[mi], weights=row_ha[inside[mi] // nx], minlength=n_zones + 1)[1:],
        "weight_pct": 100.0 * np.bincount(z, weights=weight[inside], minlength=n_zones + 1)[1:] / weight.sum(),
    })
    zones["match_pct"] = 100.0 * zones["matched_ha"] / zones["area_ha"]

    classes = np.where(matched2, CLASS_MATCHED, np.where(area, CLASS_UNMATCHED, CLASS_OUTSIDE)).astype(np.uint8)

    # How much the drawn area depends on the two parameters (the baseline does not).
    rows = []
    for bw in sorted(set(SENSITIVITY_BANDWIDTHS_M) | {h}):
        dens = density if bw == h else None
        for q in sorted(set(SENSITIVITY_CORE_PCT) | {pct}):
            a, _, _, nz, dens = _delineate(weight2, matched2, allowed2, sigma(bw), q, dens)
            t = area_ha(a)
            rows.append({"bandwidth_m": bw, "core_weight_pct": q, "area_ha": round(t, 2),
                         "matched_share_pct": round(100 * matched_ha / t, 2), "n_zones": nz,
                         "selected": bool(bw == h and q == pct)})

    # Is the area as a whole comparable with the Activity Area? Diagnostic only.
    bal = []
    if project_df is not None:
        in_area = area.ravel()[donor_idx]
        for c in dict.fromkeys(list(continuous or []) + ENVELOPE_CONTINUOUS):
            if c in donor_df.columns and c in project_df.columns:
                a = project_df[c].to_numpy(np.float64)
                v = donor_df[c].to_numpy(np.float64)
                smd_m, mean_pa, mean_m = prereg.smd(a, v[is_m], None, weight[donor_idx[is_m]])
                smd_a, _, mean_a = prereg.smd(a, v[in_area])
                bal.append({"covariate": c, "mean_activity_area": mean_pa,
                            "mean_matched_pixels_weighted": mean_m, "mean_whole_reference_area": mean_a,
                            "SMD_matched_pixels": smd_m, "SMD_whole_reference_area": smd_a})
    balance = pd.DataFrame(bal)

    n_core = int((zones["zone_type"] == "core").sum())
    info = {
        "description": ("Reference Area delimited from the weighted density of the matched pixels. "
                        "Contains every matched pixel; the land between them is eligible donor land "
                        "comparable with them, reported as unmatched and never used in the baseline."),
        "baseline_use": "none: the baseline uses only the matched pixels (STARR §7.3.3(e), §7.3.4.11)",
        "bandwidth_m": h,
        "core_weight_pct": pct,
        "kernel": f"gaussian, truncated at {KERNEL_TRUNCATE_SD:g} SD, weighted by the matching weights",
        "total_ha": round(total_ha, 4),
        "matched_ha": round(matched_ha, 4),
        "unmatched_ha": round(total_ha - matched_ha, 4),
        "matched_share_pct": round(100 * matched_ha / total_ha, 3),
        "n_matched_pixels": int(matched.sum()),
        "matched_pixels_inside_pct": 100.0 * float(area[matched2].mean()),
        "n_zones_core": n_core,
        "n_zones_isolated": int(n_zones - n_core),
        "area_ha_core_zones": round(float(zones.loc[zones["zone_type"] == "core", "area_ha"].sum()), 4),
        "largest_zone_share_pct": round(100 * float(zones["area_ha"].iloc[0]) / total_ha, 2),
        "comparability_envelope": envelope,
        "eligible_pixels_removed_inside_activity_area": n_pa_overlap,
        "activity_area_checked": bool(project_df is not None),
        "whole_area_SMD_max": (round(float(balance["SMD_whole_reference_area"].max()), 4)
                               if not balance.empty else None),
    }
    return {"labels": labels, "classes": classes, "geotransform": grid.geotransform,
            "zones": zones, "sensitivity": pd.DataFrame(rows), "balance": balance, "info": info}


def print_summary(res):
    i = res["info"]
    print(f"    Area              : {i['total_ha']:,.1f} ha in {i['n_zones_core']:,} core zones "
          f"+ {i['n_zones_isolated']:,} isolated pixel groups")
    print(f"    Matched pixels    : {i['n_matched_pixels']:,} ({i['matched_ha']:,.1f} ha, "
          f"{i['matched_share_pct']:.1f}% of the area), {i['matched_pixels_inside_pct']:.0f}% inside")
    print(f"    Unmatched land    : {i['unmatched_ha']:,.1f} ha (never used in the baseline)")
    print(f"    Bandwidth / core  : {i['bandwidth_m']:g} m / {i['core_weight_pct']:g}% of the matching weight")
    if i["whole_area_SMD_max"] is not None:
        print(f"    SMD max, whole area vs Activity Area: {i['whole_area_SMD_max']:.3f} (diagnostic)")


def write_tables(res, out_dir):
    """CSV diagnostics. Returns the file names."""
    names = {"reference_area_BOUNDARY_zones.csv": res["zones"],
             "reference_area_BOUNDARY_sensitivity.csv": res["sensitivity"]}
    if not res["balance"].empty:
        names["reference_area_BOUNDARY_balance.csv"] = res["balance"]
    for name, df in names.items():
        df.round(5).to_csv(os.path.join(str(out_dir), name), index=False)
    return list(names)


def plot_map(res, donor_df, project_df=None, path=None, max_px=1600):
    """Map of the area, matched pixels, eligible donor land and Activity Area."""
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Patch
    x0, px, _, y0, _, py = res["geotransform"]
    ny, nx = res["classes"].shape
    step = max(1, int(np.ceil(max(ny, nx) / max_px)))
    sy, sx = -(-ny // step), -(-nx // step)
    img = np.zeros((sy, sx), dtype=np.uint8)     # 1 donor, 2 area, 3 matched, 4 PA

    def paint(rows, cols, value):
        ok = (rows >= 0) & (rows < ny) & (cols >= 0) & (cols < nx)
        img[rows[ok] // step, cols[ok] // step] = value

    def cells(df):
        x = (df["cell_xmin"].to_numpy(np.float64) + df["cell_xmax"].to_numpy(np.float64)) / 2
        y = (df["cell_ymin"].to_numpy(np.float64) + df["cell_ymax"].to_numpy(np.float64)) / 2
        return np.floor((y - y0) / py).astype(np.int64), np.floor((x - x0) / px).astype(np.int64)

    paint(*cells(donor_df), 1)
    paint(*np.nonzero(res["classes"] == CLASS_UNMATCHED), 2)
    paint(*np.nonzero(res["classes"] == CLASS_MATCHED), 3)
    has_pa = project_df is not None and set(CELL_COLUMNS) <= set(project_df.columns)
    if has_pa:
        paint(*cells(project_df), 4)

    colours = ["#ffffff", "#ece7da", "#8cc48c", "#1f4e9c", "#d9573f"]
    fig, ax = plt.subplots(figsize=(10, 10 * min(1.6, max(0.6, sy / sx)) + 1))
    ax.imshow(img, cmap=ListedColormap(colours), vmin=0, vmax=4, interpolation="nearest",
              extent=[x0, x0 + nx * px, y0 + ny * py, y0])
    i = res["info"]
    names = ["Eligible donor land outside the area", "Reference Area, unmatched land",
             "Matched pixels (baseline)", "Activity Area"]
    ax.legend(handles=[Patch(color=c, label=n) for c, n in zip(colours[1:], names)][:4 if has_pa else 3],
              loc="upper right", fontsize=8, framealpha=0.95)
    ax.set_title(f"Reference Area from the matched pixels: {i['total_ha']:,.0f} ha\n"
                 f"{i['n_matched_pixels']:,} matched pixels = {i['matched_share_pct']:.1f}% of the area | "
                 f"bandwidth {i['bandwidth_m']:g} m, core {i['core_weight_pct']:g}% of the weight", fontsize=10)
    ax.set_xlabel("x (raster CRS)"); ax.set_ylabel("y (raster CRS)")
    ax.ticklabel_format(style="plain", useOffset=False)
    fig.tight_layout()
    if path:
        fig.savefig(path, dpi=150)
    return fig

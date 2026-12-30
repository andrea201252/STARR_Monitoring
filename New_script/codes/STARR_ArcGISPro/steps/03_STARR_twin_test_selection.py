# -*- coding: utf-8 -*-
"""
GS STARR – Track 1 SEMDB | 03_STARR_twin_test_selection.py
STEP 03 — Pre-registered parallel pre-trend test (STARR v1.0)

Methodology: GS4GG PAA M400-20 STARR v1.0, §7.3.4.9-7.3.4.10 and Annex 1 A1.3.5.

Requirement
-----------
The trend of woody biomass change in the Activity and Reference Areas must be
parallel for at least 5 years before the activity start date. The test must be
pre-specified, address slope equivalence or placebo effects, report the test
statistic, uncertainty and effect size, use a minimum number of observations and
account for serial correlation. A visual comparison alone is insufficient.
Failure requires revising the pre-registered matching design or declaring
Track 1 unsuitable; it does not permit selecting a more favourable result.

What this step does (all choices come from the pre-registered specification)
----------------------------------------------------------------------------
 1. Pre-activity series: <variable_prefix>YYYY columns before the start date.
    Default (spec-2, decided 2026-12-28): NDVI2_YYYY = 2-year NDVI composites over
    the 10 years before the start (YYYY = last year of the pair). The first half of
    that window is not used by the Step 02 matching, so the test is not circular.
    Switch to woody-biomass bands (e.g. AGB_) when available.
 2. Unit-level OLS slope over the window for every Activity Area pixel and every
    matched reference pixel (units with fewer than min_valid_obs_per_unit valid
    years are excluded and counted). Collapsing each series to one slope removes
    within-unit serial correlation from the inference (aggregation approach);
    the lag-1 autocorrelation of the residuals of the mean-difference series is
    reported.
 3. Primary test — slope equivalence (TOST): difference between the Activity
    Area mean slope and the matching-weighted Reference Area mean slope, with
    cluster-robust SEs on spatial blocks, against the pre-registered margin.
 4. Placebo test: pseudo start date in the middle of the window; difference-in-
    differences of the (post − pre) change, two-sided test + TOST.
 5. Effect size: standardised slope difference (Cohen's d with weighted SDs).
 5b. Event study (diagnostic): for every period, the Activity − Reference difference
    relative to the last pre-start period, cluster-robust SE, TOST with the placebo
    margin. All leads near zero = parallel paths, not only parallel average slopes.
 5c. Spatial correlogram of the unit slopes (diagnostic): the distance at which the
    correlation falls below 0.1, compared with the cluster block size.
 5d. The slope test repeated within each woody stratum (diagnostic only).
 6. NO pair trimming. The twin_tested_pixels output is the full matched set,
    flagged with the test result; Step 04 refuses to lock when the test fails.
"""

import warnings
warnings.filterwarnings("ignore")

import json
import os
import sys
import time
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import matplotlib
import matplotlib.pyplot as plt
from scipy import stats


def _is_notebook():
    try:
        from IPython import get_ipython
        shell = get_ipython()
        return shell is not None and shell.__class__.__name__ in ("ZMQInteractiveShell", "Shell")
    except ImportError:
        return False


if not _is_notebook():
    matplotlib.use("Agg")

try:
    _HERE = os.path.dirname(os.path.abspath(__file__))
except NameError:
    _HERE = os.getcwd()
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
import starr_preregistration as prereg  # noqa: E402


# ================================================================
# PARAMETERS (non-methodological; the test itself is in the spec)
# ================================================================

GRID_N_EXAMPLES = 16
GRID_SEED = 42
STEP_DIRNAME = "03_twin_test"


# ================================================================
# IO
# ================================================================

def load_df(path):
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {p}")
    return pd.read_parquet(p) if p.suffix.lower() == ".parquet" else pd.read_csv(p)


def find_file(base_dirs, stem):
    for base in base_dirs:
        for ext in ["parquet", "csv"]:
            p = Path(base) / f"{stem}.{ext}"
            if p.exists():
                print(f"    Found: {p.name}")
                return p
    raise FileNotFoundError(f"'{stem}' not found in {base_dirs}")


def detect_year_cols(columns, prefix="NDVI_"):
    import re
    pat = re.compile(r"^" + re.escape(prefix) + r"(\d{4})$")
    return sorted([c for c in columns if pat.match(str(c))], key=lambda c: int(str(c)[len(prefix):]))


def years_from_cols(cols, prefix="NDVI_"):
    return [int(str(c)[len(prefix):]) for c in cols]


def _load_spec_for_run(base_dirs, spec=None):
    if spec is not None:
        return spec
    for b in base_dirs:
        for cand in [Path(b) / prereg.SPEC_FILENAME, Path(b).parent / "02_matching" / prereg.SPEC_FILENAME]:
            if cand.exists():
                with open(cand, encoding="utf-8") as fh:
                    doc = json.load(fh)
                s = doc.get("specification", doc)
                s["_source"] = str(cand)
                return s
    return prereg.load_spec()


# ================================================================
# STATISTICS
# ================================================================

def ols_slopes(Y, years, min_valid):
    """Vectorised per-row OLS slope and residuals with per-row NaN masks."""
    years = np.asarray(years, dtype=np.float64)
    Y = np.asarray(Y, dtype=np.float64)
    finite = np.isfinite(Y)
    n = finite.sum(axis=1)
    ok = n >= int(min_valid)
    ns = np.where(ok, n, 1).astype(np.float64)
    xm = np.where(finite, years[None, :], 0.0).sum(1) / ns
    ym = np.where(finite, Y, 0.0).sum(1) / ns
    xc = np.where(finite, years[None, :] - xm[:, None], 0.0)
    yc = np.where(finite, Y - ym[:, None], 0.0)
    ssx = (xc * xc).sum(1)
    valid = ok & (ssx > 1e-12)
    slope = np.where(valid, (xc * yc).sum(1) / np.where(ssx > 1e-12, ssx, 1.0), np.nan)
    return slope, n.astype(int), valid


def lag1_autocorrelation(series):
    s = np.asarray(series, dtype=np.float64)
    s = s[np.isfinite(s)]
    if len(s) < 3:
        return None
    s = s - s.mean()
    den = float(np.sum(s * s))
    return float(np.sum(s[1:] * s[:-1]) / den) if den > 0 else None


def mean_series(Y, w=None):
    Y = np.asarray(Y, dtype=np.float64)
    w = np.ones(len(Y)) if w is None else np.asarray(w, dtype=np.float64)
    out = []
    for j in range(Y.shape[1]):
        col = Y[:, j]
        m = np.isfinite(col)
        out.append(float(np.sum(w[m] * col[m]) / np.sum(w[m])) if m.any() else np.nan)
    return np.array(out)


def _local_xy_m(lon, lat, lat0):
    R = 6371008.8
    x = np.radians(np.asarray(lon, dtype=np.float64)) * R * np.cos(np.radians(lat0))
    y = np.radians(np.asarray(lat, dtype=np.float64)) * R
    return x, y


def slope_correlogram(lon, lat, values, max_km=10.0, n_pairs=200_000, seed=42, n_bins=20):
    """Empirical correlation of unit values (slopes) by distance class, from random pairs.
    Returns bins and the first distance where the correlation drops below 0.1."""
    v = np.asarray(values, dtype=np.float64)
    ok = np.isfinite(v) & np.isfinite(lon) & np.isfinite(lat)
    lon, lat, v = np.asarray(lon)[ok], np.asarray(lat)[ok], v[ok]
    n = len(v)
    if n < 50:
        return {"status": "too_few_units", "n_units": int(n)}
    x, y = _local_xy_m(lon, lat, float(np.mean(lat)))
    rng = np.random.default_rng(seed)
    z = (v - v.mean()) / (v.std() if v.std() > 0 else 1.0)
    edges = np.linspace(0, max_km * 1000.0, n_bins + 1)
    # random pairs plus close pairs (neighbours in a sorted order) so short lags are populated
    i = rng.integers(0, n, n_pairs)
    j = rng.integers(0, n, n_pairs)
    order = np.lexsort((y, x))
    k = rng.integers(0, max(1, n - 50), n_pairs // 2)
    i = np.concatenate([i, order[k]])
    j = np.concatenate([j, order[np.minimum(k + rng.integers(1, 50, len(k)), n - 1)]])
    keep = i != j
    i, j = i[keep], j[keep]
    d = np.hypot(x[i] - x[j], y[i] - y[j])
    b = np.digitize(d, edges) - 1
    rows, rng_m = [], None
    for q in range(n_bins):
        m = b == q
        if m.sum() < 30:
            rows.append({"lag_from_m": float(edges[q]), "lag_to_m": float(edges[q + 1]),
                         "n_pairs": int(m.sum()), "correlation": None})
            continue
        r = float(np.mean(z[i[m]] * z[j[m]]))
        rows.append({"lag_from_m": float(edges[q]), "lag_to_m": float(edges[q + 1]),
                     "n_pairs": int(m.sum()), "correlation": r})
        if rng_m is None and r < 0.1:
            rng_m = float(edges[q])
    return {"status": "computed", "n_units": int(n), "bins": rows,
            "decorrelation_distance_m": rng_m,
            "note": "first lag class whose correlation is below 0.1 (None = not reached within max_km)"}


def event_study(YA, YR, wR, vA, vR, bA, bR, years, margin, alpha):
    """Activity − Reference difference of (y_t − y_ref) for each period t, ref = last period."""
    out = []
    ref = len(years) - 1
    for t in range(len(years) - 1):
        cA = np.where(vA, YA[:, t] - YA[:, ref], np.nan)
        cR = np.where(vR, YR[:, t] - YR[:, ref], np.nan)
        d = prereg.two_group_difference(cA, cR, wR, bA, bR)
        tt = prereg.tost(d["diff"] if d["diff"] is not None else np.nan,
                         d["se"] if d["se"] is not None else np.nan, margin, d["df"], alpha)
        out.append({"year": int(years[t]), "reference_year": int(years[ref]), **d, "tost": tt,
                    "equivalent": bool(tt["equivalent"])})
    return {"reference_year": int(years[ref]), "margin": float(margin), "periods": out,
            "all_equivalent": bool(out) and all(o["equivalent"] for o in out)}


def run_pretrend_tests(act_df, ref_units, cols, years, spec):
    """act_df: Activity Area pixels (lon, lat, cols).
    ref_units: unique reference pixels (ref_lon, ref_lat, cols, weight)."""
    cfg = spec["pre_trend"]
    alpha = float(cfg["alpha"])
    blk = float(cfg["cluster_block_m"])
    min_obs = int(cfg["min_valid_obs_per_unit"])

    YA = act_df[cols].to_numpy(dtype=np.float64)
    YR = ref_units[cols].to_numpy(dtype=np.float64)
    wR = ref_units["weight"].to_numpy(dtype=np.float64)
    sA, nA, vA = ols_slopes(YA, years, min_obs)
    sR, nR, vR = ols_slopes(YR, years, min_obs)
    bA = prereg.lonlat_block_ids(act_df["lon"], act_df["lat"], blk)
    bR = prereg.lonlat_block_ids(ref_units["ref_lon"], ref_units["ref_lat"], blk)

    res = {"years": [int(y) for y in years], "n_years": int(len(years)),
           "min_valid_obs_per_unit": min_obs,
           "activity_units_total": int(len(YA)), "activity_units_valid": int(vA.sum()),
           "reference_units_total": int(len(YR)), "reference_units_valid": int(vR.sum()),
           "serial_correlation_treatment": cfg["serial_correlation"]}

    # Slope equivalence (primary by default)
    d = prereg.two_group_difference(np.where(vA, sA, np.nan), np.where(vR, sR, np.nan), wR, bA, bR)
    slope_tost = prereg.tost(d["diff"] if d["diff"] is not None else np.nan,
                             d["se"] if d["se"] is not None else np.nan,
                             float(cfg["slope_margin_per_year"]), d["df"], alpha)
    two_sided_p = None
    if d["diff"] is not None and d["se"] and d["df"] > 0:
        two_sided_p = float(2 * stats.t.sf(abs(d["diff"] / d["se"]), d["df"]))
    _, va, _ = prereg.weighted_mean_var(sA[vA])
    _, vr, _ = prereg.weighted_mean_var(sR[vR], wR[vR])
    pooled = float(np.sqrt((va + vr) / 2.0)) if np.isfinite(va) and np.isfinite(vr) else np.nan
    cohen_d = (d["diff"] / pooled) if (d["diff"] is not None and pooled and pooled > 0) else None
    res["slope_equivalence"] = {**d, "tost": slope_tost, "two_sided_p_difference": two_sided_p,
                                "effect_size_cohens_d": cohen_d,
                                "margin_per_year": float(cfg["slope_margin_per_year"]),
                                "passed": bool(slope_tost["equivalent"])}

    # Placebo DiD at mid-window
    k = len(years) // 2
    pre_c, post_c = list(range(0, k)), list(range(k, len(years)))
    placebo = {"pseudo_start_year": int(years[k]) if len(years) > 1 else None}
    if len(pre_c) >= 1 and len(post_c) >= 1:
        def _chg(Y):
            pre = np.nanmean(Y[:, pre_c], axis=1)
            post = np.nanmean(Y[:, post_c], axis=1)
            return post - pre
        cA = np.where(vA, _chg(YA), np.nan)
        cR = np.where(vR, _chg(YR), np.nan)
        pdiff = prereg.two_group_difference(cA, cR, wR, bA, bR)
        ptost = prereg.tost(pdiff["diff"] if pdiff["diff"] is not None else np.nan,
                            pdiff["se"] if pdiff["se"] is not None else np.nan,
                            float(cfg["placebo_margin"]), pdiff["df"], alpha)
        p2 = None
        if pdiff["diff"] is not None and pdiff["se"] and pdiff["df"] > 0:
            p2 = float(2 * stats.t.sf(abs(pdiff["diff"] / pdiff["se"]), pdiff["df"]))
        placebo.update({**pdiff, "tost": ptost, "two_sided_p_placebo_effect": p2,
                        "margin": float(cfg["placebo_margin"]),
                        "passed": bool(ptost["equivalent"])})
    else:
        placebo.update({"passed": False, "status": "window_too_short"})
    res["placebo"] = placebo

    # Event study (diagnostic, all leads vs the last pre-start period)
    if cfg.get("event_study", True) and len(years) >= 2:
        res["event_study"] = event_study(YA, YR, wR, vA, vR, bA, bR, years,
                                         float(cfg["placebo_margin"]), alpha)

    # Spatial correlogram of the unit slopes vs the cluster block
    lon_all = np.concatenate([act_df["lon"].to_numpy(dtype=float), ref_units["ref_lon"].to_numpy(dtype=float)])
    lat_all = np.concatenate([act_df["lat"].to_numpy(dtype=float), ref_units["ref_lat"].to_numpy(dtype=float)])
    slopes_all = np.concatenate([np.where(vA, sA, np.nan), np.where(vR, sR, np.nan)])
    cg = slope_correlogram(lon_all, lat_all, slopes_all, float(cfg.get("correlogram_max_km", 10.0)),
                           int(cfg.get("correlogram_pairs", 200_000)), int(spec.get("random_seed", 42)))
    if cg.get("status") == "computed":
        dd = cg.get("decorrelation_distance_m")
        cg["cluster_block_m"] = blk
        cg["block_at_least_decorrelation_distance"] = (dd is not None and blk >= dd)
        cg["advice"] = ("Block size covers the spatial correlation of the slopes."
                        if cg["block_at_least_decorrelation_distance"] else
                        "Slopes are still correlated beyond the block size: SEs are too small. "
                        "Pre-register a larger block (at least the decorrelation distance) before "
                        "examining outcomes.")
    res["slope_correlogram"] = cg

    # Slope test within each stratum (diagnostic only)
    sc = cfg.get("stratify_report_by")
    if sc and sc in act_df.columns and sc in ref_units.columns:
        rows = []
        for k in sorted(set(act_df[sc].dropna().unique()) & set(ref_units[sc].dropna().unique())):
            mA = (act_df[sc] == k).to_numpy()
            mR = (ref_units[sc] == k).to_numpy()
            dk = prereg.two_group_difference(np.where(vA & mA, sA, np.nan), np.where(vR & mR, sR, np.nan),
                                             wR, bA, bR)
            tk = prereg.tost(dk["diff"] if dk["diff"] is not None else np.nan,
                             dk["se"] if dk["se"] is not None else np.nan,
                             float(cfg["slope_margin_per_year"]), dk["df"], alpha)
            rows.append({"stratum": float(k), "activity_units": int((vA & mA).sum()),
                         "reference_units": int((vR & mR).sum()), **dk, "tost": tk,
                         "equivalent": bool(tk["equivalent"])})
        res["by_stratum"] = {"column": sc, "strata": rows,
                             "note": "diagnostic only; the pre-registered decision uses the primary test"}

    # Serial correlation diagnostic on the mean-difference series
    mA = mean_series(YA[vA])
    mR = mean_series(YR[vR], wR[vR])
    gap = mA - mR
    if np.isfinite(gap).sum() >= 3:
        x = np.asarray(years, dtype=float)
        mm = np.isfinite(gap)
        b = np.polyfit(x[mm], gap[mm], 1)
        resid = gap[mm] - np.polyval(b, x[mm])
        res["mean_gap_series"] = {"years": [int(y) for y in years], "gap": [float(g) for g in gap],
                                  "gap_trend_per_year": float(b[0]),
                                  "residual_lag1_autocorrelation": lag1_autocorrelation(resid)}

    # Minimum-observation rules
    min_units = int(cfg["min_units_per_group"])
    covered = (max(years) - min(years) + int(cfg.get("period_years", 1))) if len(years) else 0
    res["years_covered"] = int(covered)
    obs_ok = (covered >= int(cfg["min_years"]) and int(vA.sum()) >= min_units
              and int(vR.sum()) >= min_units
              and d["clusters_activity"] >= 2 and d["clusters_reference"] >= 2)
    res["minimum_observations_met"] = bool(obs_ok)

    primary = cfg["primary_test"]
    if primary == "slope_equivalence_TOST":
        passed = res["slope_equivalence"]["passed"]
    elif primary == "placebo_TOST":
        passed = res["placebo"]["passed"]
    else:
        passed = res["slope_equivalence"]["passed"] and res["placebo"]["passed"]
    res["primary_test"] = primary
    res["passed"] = bool(passed and obs_ok)
    return res, sA, sR, vA, vR


# ================================================================
# PLOTS
# ================================================================

def plot_parallel_trends(act_df, ref_units, cols, years, out_dir=None):
    YA = act_df[cols].to_numpy(dtype=np.float64)
    YR = ref_units[cols].to_numpy(dtype=np.float64)
    wR = ref_units["weight"].to_numpy(dtype=np.float64)
    mA, mR = mean_series(YA), mean_series(YR, wR)
    rows = [{"group": "Activity Area", "year": y, "mean": a} for y, a in zip(years, mA)] + \
           [{"group": "Reference Area (weighted)", "year": y, "mean": r} for y, r in zip(years, mR)]
    table = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(years, mA, "o-", label="Activity Area")
    ax.plot(years, mR, "s--", label="Reference Area (matching-weighted)")
    ax.set_xlabel("Year"); ax.set_ylabel("Mean pre-activity value")
    ax.set_title("Pre-activity trends (support for the statistical test, not a substitute)")
    ax.grid(alpha=0.3); ax.legend(fontsize=8); plt.tight_layout()
    if out_dir:
        fig.savefig(Path(out_dir) / "parallel_trends_mean_ndvi.png", dpi=150, bbox_inches="tight")
        table.to_csv(Path(out_dir) / "parallel_trends_mean_ndvi_table.csv", index=False)
    return fig, table


def plot_slope_distributions(sA, sR, wR, vA, vR, margin, out_dir=None):
    fig, ax = plt.subplots(figsize=(8, 5))
    a, r, w = sA[vA], sR[vR], wR[vR]
    allv = np.concatenate([a, r]) if len(a) and len(r) else np.array([0.0, 1.0])
    lo, hi = np.nanpercentile(allv, 1), np.nanpercentile(allv, 99)
    bins = np.linspace(lo, hi if hi > lo else lo + 1e-6, 60)
    ax.hist(a, bins=bins, density=True, alpha=0.5, label=f"Activity Area (n={len(a):,})")
    ax.hist(r, bins=bins, weights=w, density=True, alpha=0.5, label=f"Reference Area weighted (n={len(r):,})")
    ax.axvline(np.nanmean(a), ls="--", color="C0")
    ax.axvline(np.sum(w * r) / np.sum(w) if len(r) else np.nan, ls="--", color="C1")
    ax.set_xlabel("Unit-level pre-activity slope (per year)")
    ax.set_ylabel("Density")
    ax.set_title(f"Pre-activity slopes (equivalence margin ±{margin}/yr on the difference of means)")
    ax.grid(alpha=0.3); ax.legend(fontsize=8); plt.tight_layout()
    if out_dir:
        fig.savefig(Path(out_dir) / "paired_slope_scatter.png", dpi=150, bbox_inches="tight")
    return fig


def plot_example_grid(pairs_df, cols, years, out_dir=None, n=None):
    n = min(n or GRID_N_EXAMPLES, len(pairs_df))
    if n == 0:
        return None
    rng = np.random.default_rng(GRID_SEED)
    sample = pairs_df.iloc[rng.choice(len(pairs_df), size=n, replace=False)].reset_index(drop=True)
    side = int(np.ceil(np.sqrt(n)))
    fig, axes = plt.subplots(side, side, figsize=(side * 3.2, side * 2.6))
    axes = np.array(axes).reshape(-1)
    for i, row in sample.iterrows():
        ax = axes[i]
        ax.plot(years, [row.get(f"proj_{c}", np.nan) for c in cols], "o-", lw=1, markersize=4, label="Activity")
        ax.plot(years, [row.get(f"ref_{c}", np.nan) for c in cols], "s--", lw=1, markersize=4, label="Reference")
        ax.tick_params(labelsize=6); ax.grid(alpha=0.2)
        if i == 0:
            ax.legend(fontsize=6)
    for j in range(len(sample), len(axes)):
        axes[j].axis("off")
    fig.suptitle("Random matched pairs: pre-activity series", fontsize=10)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    if out_dir:
        fig.savefig(Path(out_dir) / "twin_test_examples_grid.png", dpi=150, bbox_inches="tight")
    return fig


# ================================================================
# MAIN
# ================================================================

def run_twin_test(base_dirs=None, output_dir=None, matched_df=None,
                  proj_df=None, meta=None, verbose=True, spec=None):
    if base_dirs is None:
        raise RuntimeError("base_dirs not provided.")
    base_dirs = [Path(b) for b in base_dirs]
    out_dir = Path(output_dir) if output_dir else base_dirs[0].parent / STEP_DIRNAME
    out_dir.mkdir(parents=True, exist_ok=True)

    match_summary = {}
    for cand in [base_dirs[0] / "matching_summary.json"]:
        if cand.exists():
            match_summary = json.load(open(cand, encoding="utf-8"))
    if meta is None:
        for cand in [base_dirs[0] / "matching_summary.json",
                     base_dirs[0].parent / "01_extract" / "extraction_report.json"]:
            if cand.exists():
                meta = json.load(open(cand, encoding="utf-8"))
                break
    meta = meta or {}
    spec = _load_spec_for_run(base_dirs, spec)
    cfg = spec["pre_trend"]
    prefix = cfg["variable_prefix"]

    if matched_df is None:
        matched_df = load_df(find_file(base_dirs, "reference_area_pixels"))
    if proj_df is None:
        for cand in ["project_pixels_raw.parquet", "project_pixels_raw.csv"]:
            p = base_dirs[0].parent / "01_extract" / cand
            if p.exists():
                proj_df = load_df(p)
                break
    if proj_df is None:
        raise RuntimeError("Activity Area pixels (project_pixels_raw) not found.")

    t0 = meta.get("t0_year") or match_summary.get("t0_year")
    cols = detect_year_cols(proj_df.columns, prefix)
    if t0:
        cols = [c for c in cols if int(c[len(prefix):]) < int(t0)]
    cols = [c for c in cols if c in matched_df.columns]
    years = years_from_cols(cols, prefix)

    if verbose:
        print(f"\n{'=' * 60}")
        print(f"STEP 03 — Pre-trend test | variable={prefix}* | periods ending {years} | "
              f"{cfg.get('period_years', 1)} yr each | primary={cfg['primary_test']}")
        print(f"Output: {out_dir}\n{'=' * 60}")

    period = int(cfg.get("period_years", 1))
    covered = (max(years) - min(years) + period) if years else 0
    if not years:
        raise RuntimeError(
            f"STEP 03 blocked: no '{prefix}YYYY' column before the start date. Re-export the "
            "covariates with Covariate_Extraction.js v11 (annual NDVI_ bands, 5 pre-start years), or "
            "pre-register a different series (spec pre_trend.variable_prefix / period_years / "
            "min_years) BEFORE examining outcomes.")
    if covered < int(cfg["min_years"]) or covered < 5:
        raise RuntimeError(
            f"STEP 03 blocked: the '{prefix}*' series covers {covered} pre-activity years; the "
            f"pre-registered window is {cfg['min_years']} years (STARR §7.3.4.9: at least 5).")

    print("[1] Activity Area and weighted reference units")
    act = proj_df.dropna(subset=["lon", "lat"]).reset_index(drop=True)
    w_col = "match_weight" if "match_weight" in matched_df.columns else None
    mdf = matched_df.copy()
    if w_col is None:
        mdf["match_weight"] = 1.0
        print("    WARN: no match_weight column (legacy Step 02 output) → weight 1 per pair")
    key = "donor_idx" if "donor_idx" in mdf.columns else None
    if key is None:
        mdf["_ref_key"] = mdf["ref_lon"].round(7).astype(str) + "_" + mdf["ref_lat"].round(7).astype(str)
        key = "_ref_key"
    sc = cfg.get("stratify_report_by")
    agg = {c: "first" for c in cols + ["ref_lon", "ref_lat"] + ([sc] if sc and sc in mdf.columns else [])}
    agg["match_weight"] = "sum"
    ref_units = mdf.groupby(key, sort=False).agg(agg).rename(columns={"match_weight": "weight"}).reset_index()
    print(f"    Activity units: {len(act):,} | reference units: {len(ref_units):,}")

    print("[2] Unit slopes, slope-equivalence TOST, placebo")
    t_start = time.time()
    tests, sA, sR, vA, vR = run_pretrend_tests(act, ref_units, cols, years, spec)
    se = tests["slope_equivalence"]
    pl = tests["placebo"]
    print(f"    Slope diff = {se.get('diff')} /yr | margin ±{se['margin_per_year']} | "
          f"p_TOST={se['tost'].get('p_tost')} | d={se.get('effect_size_cohens_d')} → "
          f"{'PASS' if se['passed'] else 'FAIL'}")
    print(f"    Placebo DiD = {pl.get('diff')} | p_TOST={(pl.get('tost') or {}).get('p_tost')} → "
          f"{'PASS' if pl.get('passed') else 'FAIL'}  ({time.time() - t_start:.1f}s)")
    if tests.get("event_study"):
        es = tests["event_study"]
        print(f"    Event study (vs {es['reference_year']}): "
              + ", ".join(f"{o['year']}: {o['diff']:+.4f}" if o['diff'] is not None else f"{o['year']}: n/a"
                          for o in es["periods"])
              + f" → {'all within' if es['all_equivalent'] else 'NOT all within'} ±{es['margin']}")
    cg = tests.get("slope_correlogram", {})
    if cg.get("status") == "computed":
        print(f"    Slope correlogram: decorrelation ≈ {cg.get('decorrelation_distance_m')} m | "
              f"block {cg.get('cluster_block_m')} m → {cg.get('advice')}")
    passed = bool(tests["passed"]) and bool(match_summary.get("matching_valid", True))

    print("[3] Outputs (no pair trimming)")
    result = mdf.copy()
    pcols = [c for c in cols if c in act.columns]
    pndvi = act[["lon", "lat"] + pcols].copy()
    pndvi.columns = ["proj_lon", "proj_lat"] + [f"proj_{c}" for c in pcols]
    for c in cols:
        if c in result.columns and f"ref_{c}" not in result.columns:
            result[f"ref_{c}"] = result[c]
    # proj_idx indexes Step 02's filtered table, so join on coordinates.
    result = result.drop(columns=[f"proj_{c}" for c in pcols if f"proj_{c}" in result.columns])
    result["_k1"] = result["proj_lon"].round(7); result["_k2"] = result["proj_lat"].round(7)
    pndvi["_k1"] = pndvi["proj_lon"].round(7); pndvi["_k2"] = pndvi["proj_lat"].round(7)
    pndvi = pndvi.drop_duplicates(subset=["_k1", "_k2"])
    result = result.merge(pndvi.drop(columns=["proj_lon", "proj_lat"]), on=["_k1", "_k2"], how="left")
    result = result.drop(columns=["_k1", "_k2"])
    result["twin_pass"] = passed

    fig_trend, trend_table = plot_parallel_trends(act, ref_units, cols, years, out_dir)
    fig_slope = plot_slope_distributions(sA, sR, ref_units["weight"].to_numpy(), vA, vR,
                                         cfg["slope_margin_per_year"], out_dir)
    fig_grid = plot_example_grid(result, cols, years, out_dir)

    result.to_parquet(out_dir / "twin_test_all_pairs.parquet", index=False)
    result.to_csv(out_dir / "twin_test_all_pairs.csv", index=False)
    result.to_parquet(out_dir / "twin_tested_pixels.parquet", index=False)
    result.to_csv(out_dir / "twin_tested_pixels.csv", index=False)

    variable_note = ("NDVI is used as a proxy of the woody-biomass trend; document why it tracks "
                     "woody biomass in this landscape (A1.4.2) or use annual biomass bands."
                     if prefix.upper().startswith(("NDVI", "EVI")) else
                     f"Annual woody-biomass series '{prefix}*'.")
    report = {
        "run_id": meta.get("run_id", ""),
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "methodology": prereg.METHODOLOGY_REF,
        "method": "Pre-registered slope-equivalence TOST + placebo DiD on unit-level pre-activity series, cluster-robust SEs",
        "specification_source": spec.get("_source"),
        "specification_sha256": prereg.spec_hash(spec),
        "pre_trend_spec": cfg,
        "variable_prefix": prefix,
        "variable_note": variable_note,
        "ndvi_year_cols": cols,
        "year_list": years,
        "input_pairs": int(len(result)),
        "selected_pairs": int(len(result)),
        "selected_fraction": 1.0,
        "selection_mode": "none_full_matched_set (pair trimming not permitted)",
        "tests": tests,
        "matching_valid_from_step02": match_summary.get("matching_valid"),
        "aggregate_twin_passed": bool(tests["passed"]),
        "twin_test_compliant": passed,
        "proceed_recommended": passed,
        "consequence_of_failure": spec.get("failed_match_consequence"),
        "next_step": "04_STARR_reference_area_lock.py",
    }
    with open(out_dir / "twin_test_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)

    if verbose:
        print(f"\n{'=' * 60}")
        print(f"Pre-trend test passed   : {tests['passed']}")
        print(f"Step 02 matching valid  : {match_summary.get('matching_valid')}")
        issues = match_summary.get("compliance_issues") or []
        print(f"Track 1 tests passed    : {passed}" + (f" | still to be documented: {', '.join(issues)}" if issues else ""))
        if not passed:
            print("  → Step 04 will refuse to lock. Revise the pre-registered design "
                  "or declare Track 1 unsuitable (A1.3.5).")
        print(f"Output                  : {out_dir}\n{'=' * 60}")

    return result, result, report, {"parallel_trends": fig_trend, "slope_scatter": fig_slope,
                                    "examples": fig_grid}, out_dir


def main():
    run_twin_test()


if __name__ == "__main__":
    main()

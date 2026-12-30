# -*- coding: utf-8 -*-
"""
GS STARR – Track 1 SEMDB | starr_preregistration.py
Pre-registered matching specification + shared statistics helpers.

Methodology: GS4GG PAA M400-20 STARR v1.0 (published 23/12/2026).

Why this module exists
----------------------
§7.3.3(d) and Annex 1 A1.2.1 require the activity developer to record, BEFORE
examining post-intervention outcomes, the donor-pool boundary, eligibility masks,
matching algorithm, covariates, transformations, missing-data treatment,
calipers, replacement rules, balance tests and the response to failed matching.
"Specification search after observing results is not permitted."

This module holds ONE specification dictionary that Steps 02, 03, 04 and 05 all
read, so that every pre-registered choice lives in a single place:

  * DEFAULT_SPEC          – the default specification shipped with the code.
                            Values marked "PROPOSAL" are choices that the
                            methodology leaves to the activity developer and that
                            must be confirmed (and, if changed, changed BEFORE
                            outcomes are examined).
  * load_spec(path)       – DEFAULT_SPEC merged with an optional JSON file.
  * freeze_spec(spec,dir) – writes matching_specification.json + its SHA-256.
  * verify_registered()   – refuses to run if the active spec differs from the
                            registered one (env STARR_REGISTERED_SPEC or argument).

The statistics helpers (logistic regression by IRLS, weighted moments,
cluster-robust standard errors on spatial blocks, two one-sided tests) are pure
numpy/scipy so they also run in the ArcGIS Pro Python (no scikit-learn).
"""

import copy
import hashlib
import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy import stats

METHODOLOGY_REF = "GS4GG PAA M400-20 STARR v1.0 (23/12/2026), Track 1 SEMDB (Section 7.3.4, Annex 1)"
SPEC_FILENAME = "matching_specification.json"
SPEC_VERSION = "starr-v1.0-track1-spec-6"
VEG_HISTORY = "NDVI_mean_5yr"          # Table 11: mean NDVI of the 5 years before the start date

# ════════════════════════════════════════════════════════════════════════
# DEFAULT PRE-REGISTERED SPECIFICATION
# ════════════════════════════════════════════════════════════════════════
DEFAULT_SPEC = {
    "spec_version": SPEC_VERSION,
    "methodology": METHODOLOGY_REF,
    "analysis_unit": {
        # A1.1.2: unit and resolution defined before analysis; stable pixel ids.
        "unit": "pixel",
        "resolution_m": 30.0,
        "stable_id_columns": ["pixel_id", "grid_row", "grid_col"],
        # 1 = every pixel of the Activity Area is a unit; n = one pixel every n rows and n columns.
        # Neighbouring pixels repeat the same information: a wider grid costs little precision.
        "activity_grid_step": 1,
    },
    "donor_pool": {
        # §7.3.4.4 / A1.2.2. Enforced upstream (GEE export + Step 01 filters);
        # recorded here so that the boundary and masks are part of the record.
        "host_region": "same Level-3 ecoregion (RESOLVE 2017) within the host Party",
        "broad_land_use_class": "non-forest at the start date (FNF filter)",
        "excluded": [
            "Activity Area",
            "Leakage Monitoring Zone (risk-based, Section 10.4.7-10.4.9)",
            "protected areas",
            "mining",
            "third-party carbon activities",
            "non-carbon planting programmes",
        ],
        "additional_distance_screen_km": None,   # A1.2.2: only if justified
        "donor_cap_n": 300_000,                  # seeded, stratified by texture
        "donor_cap_seed": 42,
        "common_support_prefilter": False,       # no value-based pre-trimming
    },
    "matching": {
        # §7.3.4.5 / A1.3.2: propensity-score matching is prescribed.
        # spec-6 (2026-12-30): among the donors of the exact stratum that respect the propensity-score
        # caliper and the Table 11 tolerances, the nearest in Mahalanobis distance on the PS covariates.
        # The nearest on the score alone ("propensity_score_nearest_neighbour", still accepted) left
        # SMD > 0.10: with one score for the whole region, pixels with the same score in a stratum can
        # have different elevation and rainfall. Decided on covariate balance only, no outcome used.
        "algorithm": "mahalanobis_within_propensity_caliper",
        "reference": "Rosenbaum & Rubin (1985) The American Statistician 39(1):33-38; caliper: "
                     "Austin (2011) Multivariate Behavioral Research 46(3):399-424",
        "ps_model": "logistic_regression_irls",
        # Table 11, continuous covariates (spec-5, Andrea, 2026-12-30). NDVI_t0, the last
        # pre-start year alone, is out: Table 11 asks for the 5-year mean. Soil texture and
        # ecoregion are matched exactly (categorical_exact). "all_continuous_from_step01" is
        # still accepted; additional covariates need a justification in the PDD (7.3.4.5).
        "ps_covariates": ["elevation", "slope_deg", "precip_mm_yr", "NDVI_mean_5yr"],
        # NDVI_slope_5yr is excluded: matching on the pre-activity slope would make the
        # Step 03 pre-trend test pass by construction (spec-2, 2026-12-28).
        "ps_covariates_excluded": ["pixel_area_ha", "ndvi_valid_years", "NDVI_t0", "NDVI_slope_5yr",
                                   "landcover_fine", "chm_mean_m"],
        "transformations": "z-score standardisation of each PS covariate",
        "ps_ridge_lambda": 1e-6,
        "score_scale": "logit_propensity_score",
        # Footnote 3: caliper declared before matching, on the PS scale.
        # PROPOSAL: Austin (2011) rule, 0.2 x SD of the logit of the PS.
        "caliper_rule": "sd_multiple_of_logit_ps",
        "caliper_sd_multiple": 0.2,
        "caliper_value": None,                   # fixed numeric value overrides the rule
        # PROPOSAL: variable ratio up to 1, with replacement.
        "ratio_k": 1,
        "replacement": True,
        "candidate_window": 150,                 # nearest candidates screened per unit
        "order_seed": 42,                        # used only without replacement
        "missing_data": "complete_case_on_ps_covariates_and_mandatory_covariates",
        "categorical_exact": ["texture_class", "tenure", "ecoregion", "woody_class"],
        # Tenure is not extracted (Andrea, 2026-12-29): matched exactly only when a tenure band exists.
        # Without it the run goes on and records "tenure_not_matched (Table 11)". True = stop instead.
        "tenure_required": False,
        "tenure_declared_uniform": False,        # True only if PDD shows donor pool restricted to the same tenure upstream
        "pair_tolerances": {"elevation": 200.0, "slope_deg": 10.0},   # Table 11
        "texture_fallback_allowed": False,       # Table 11: texture shall match
    },
    "balance": {
        # §7.3.4.7 / A1.3.3: SMD < 0.10 for each continuous covariate.
        "smd_threshold": 0.10,
        "smd_covariates": "all_ps_covariates_plus_mandatory",
        "mandatory_continuous": ["elevation", "slope_deg", "precip_mm_yr"],
        "smd_comparison": "activity_area_vs_weighted_reference_area",
        "smd_denominator": "sqrt((var_activity + weighted_var_reference) / 2)",
    },
    "pre_activity_vegetation": {
        # Table 11 Veg. History + A1.3.3: equivalence test of the 5-yr mean NDVI.
        "index_prefix": "NDVI_",
        "years_before_start": 5,
        "min_valid_years_per_unit": 4,
        "test": "TOST_two_sample_cluster_robust",
        # PROPOSAL: +/-0.02 NDVI units, about the Landsat inter-sensor
        # calibration uncertainty.
        "margin": 0.02,
        "margin_type": "absolute",               # "absolute" or "sd" (fraction of pooled SD)
        "alpha": 0.05,
        "cluster_block_m": 1000.0,
        # §7.3.4.6 / A1.3.4: NDVI alone is insufficient.
        "woody_structure_evidence": "external documentation required (woody-cover / canopy-height map, high-res imagery, field data)",
    },
    "pre_trend": {
        # §7.3.4.9-10 / A1.3.5. Andrea (2026-12-29): the STARR minimum of 5 pre-start years,
        # annual NDVI (GEE bands NDVI_<year>); 10 years of Landsat cost too much and are not
        # required. The yearly NDVI levels and the slope stay OUT of the propensity score
        # (only their 5-year mean is in it), so the test is not circular by construction.
        "variable_prefix": "NDVI_",              # "NDVI2_" = 2-year composites; "AGB_" if annual woody-biomass bands exist
        "period_years": 1,                       # years per observation of the series
        "min_years": 5,                          # years covered by the window (STARR minimum: 5)
        "min_valid_obs_per_unit": 4,             # valid observations (periods) per unit
        "event_study": True,                     # one difference per period vs the last pre-start period
        "stratify_report_by": "woody_class",     # diagnostic only: test repeated within each stratum
        "correlogram_max_km": 10.0,              # diagnostic: spatial correlation of unit slopes
        "correlogram_pairs": 200_000,
        "min_units_per_group": 30,
        "primary_test": "slope_equivalence_TOST",   # "slope_equivalence_TOST" | "placebo_TOST" | "both"
        # PROPOSAL: +/-0.005 NDVI units per year.
        "slope_margin_per_year": 0.005,
        "placebo_margin": 0.02,                  # PROPOSAL, same units as the variable
        "alpha": 0.05,
        "serial_correlation": "unit-level OLS slopes (aggregation over time) + cluster-robust SE on spatial blocks; residual lag-1 autocorrelation reported",
        "cluster_block_m": 1000.0,
        "pair_trimming": "not permitted",
    },
    "failed_match_consequence": (
        "Matching is invalid if any SMD >= 0.10, any categorical covariate is not exactly "
        "matched, the pre-activity vegetation equivalence test fails, or the pre-trend test "
        "fails. Step 04 then refuses to lock the Reference Area. The activity developer "
        "revises the pre-registered design (before outcomes are examined) or declares "
        "Track 1 unsuitable (A1.3.5). No re-selection of pairs after the test."
    ),
    "baseline": {
        # Annex 10 STARR 37, Eq. 5
        "unc_bsl_factor": 0.654,
        "unc_bsl_t_confidence_two_sided": 0.95,
        "unc_bsl_fallback": 0.10,
        "negative_rate_rule": "set to zero (Sections 7.5.2, 7.7.4; STARR 36)",
        "se_cluster_block_m": 500.0,
        "baseline_validity_years": 10,
        "phase2_start_year": 4,                  # Table 12; exception up to Year 9
        "phase1_exception_max_year": 9,
    },
    "random_seed": 42,
}


# ════════════════════════════════════════════════════════════════════════
# TABLE 11 COVARIATES
# ════════════════════════════════════════════════════════════════════════

# Accepted names of the soil texture band (class codes). TEXTURE_USDA is the one written by GEE.
TEXTURE_BANDS = ("TEXTURE_USDA", "texture_usda", "soil_texture", "SOIL_TEXTURE", "Soil_Texture",
                 "soil_texture_class", "texture", "TEXTURE")


def texture_band(*tables):
    """Name of the soil texture band present in every list of columns, or None."""
    return next((b for b in TEXTURE_BANDS if all(b in set(c) for c in tables)), None)


def check_bands(rasters, t0_year, spec=None):
    """Stops with a clear message when a covariate of Table 11 has no band.
    rasters: {label: band names}. Quick: reads only the names, before the pixels."""
    cfg = (spec or DEFAULT_SPEC)["pre_activity_vegetation"]
    years = range(int(t0_year) - int(cfg["years_before_start"]), int(t0_year)) if t0_year else []
    need = ["elevation", "slope_deg", "precip_mm_yr"] + [f"{cfg['index_prefix']}{y}" for y in years]
    texture = texture_band(*rasters.values())
    lines = []
    for label, names in rasters.items():
        missing = ([] if texture or texture_band(names) else ["soil texture (TEXTURE_USDA)"])
        missing += [b for b in need if b not in names]
        if missing:
            lines += [f"{label}: missing {', '.join(missing)}.", f"  Bands found: {', '.join(names)}"]
    if not lines and not texture:
        lines = ["The soil texture band has a different name in the two rasters:"]
        lines += [f"  {label}: {texture_band(names)}" for label, names in rasters.items()]
    if not lines:
        return
    if any(all(str(n).lower().replace("_", "").startswith("band") for n in names) for names in rasters.values()):
        lines.append("The band names were lost: it happens when the raster is mosaicked, clipped or copied in ArcGIS. "
                     "Use the files exported by GEE as they are; if they are split in tiles, keep them in one "
                     "folder and choose any of them.")
    else:
        lines.append("Table 11 of STARR requires these covariates: export the rasters again with "
                     "Covariate_Extraction.js, and check the T0 year.")
    raise RuntimeError("Covariate rasters not complete.\n" + "\n".join(lines))


def add_vegetation_history(df, t0_year, spec=None):
    """Adds NDVI_mean_5yr = mean of the annual NDVI bands of the 5 years before the start date
    (NaN with fewer than min_valid_years_per_unit valid years). Returns the years used, or []
    when a year has no band: the column is then not created."""
    cfg = (spec or DEFAULT_SPEC)["pre_activity_vegetation"]
    if t0_year is None:
        return []
    years = list(range(int(t0_year) - int(cfg["years_before_start"]), int(t0_year)))
    cols = [f"{cfg['index_prefix']}{y}" for y in years]
    if any(c not in df.columns for c in cols):
        return []
    total, count = np.zeros(len(df)), np.zeros(len(df), dtype=np.int16)
    for c in cols:                                   # one band at a time: low RAM on large donor pools
        v = df[c].to_numpy(dtype=np.float64)
        ok = np.isfinite(v)
        total[ok] += v[ok]
        count += ok
    enough = count >= int(cfg["min_valid_years_per_unit"])
    df[VEG_HISTORY] = np.where(enough, total / np.maximum(count, 1), np.nan)
    return years


def table11_continuous(columns):
    """Continuous covariates of Table 11 present in the table."""
    return [c for c in ("elevation", "slope_deg", "precip_mm_yr", VEG_HISTORY) if c in set(columns)]


def land_cover_of_strata(codes, woody_class):
    """(map behind the woody strata, warning or None), from the bands landcover_fine and woody_class."""
    v = np.asarray(codes, dtype=np.float64)
    v = set(np.unique(np.rint(v[np.isfinite(v)])).astype(int).tolist())
    if not v:
        return None, None
    listed = ", ".join(map(str, sorted(v)))
    if max(v) < 10:
        return f"map of the project (codes {listed})", None
    name = "ESA WorldCover" if v <= {10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100} else "GLC_FCS30D"
    w = np.asarray(woody_class, dtype=np.float64)
    trees = 100.0 * float(np.isin(np.floor(w / 10.0), (2, 3)).mean())
    return f"{name} (codes {listed})", (
        f"The woody strata come from the global map {name}, not from the T0 land-cover map of the project: "
        f"{trees:.0f} % of the Activity Area is in a tree-cover stratum. Set LULC_T0_ASSET and LULC_T0_TYPE = 'lulc' "
        "in the GEE Settings and export the covariates again, so that strata and forest mask use the same map.")


def describe_table11(columns, years=()):
    """Lines that say how each covariate of Table 11 is used and which band gives it."""
    have = set(columns)
    texture = texture_band(have)
    tenure = next((c for c in ("tenure", "tenure_status", "Tenure", "TENURE") if c in have), None)
    span = f"{min(years)}-{max(years)}" if years else "5 years before the start"
    rows = [
        ("Soil texture class", "same class (exact)", texture),
        ("Level-3 ecoregion", "same ecoregion (exact)", "ecoregion"),
        ("Elevation", "each pair within 200 m; SMD < 0.10", "elevation"),
        ("Slope", "each pair within 10 degrees; SMD < 0.10", "slope_deg"),
        ("Precipitation (annual mean)", "SMD < 0.10", "precip_mm_yr"),
        (f"Vegetation history ({span})", "mean NDVI: equivalence test; SMD < 0.10", VEG_HISTORY),
        ("Woody type and structure", "same class (exact), Section 7.3.4.6", "woody_class"),
        ("Tenure", "same status (exact)" if tenure else "not in the raster: evidence in the PDD", tenure),
    ]
    return [f"{name:<33s}{use:<43s}{band if band in have else '-' if name == 'Tenure' else 'MISSING'}"
            for name, use, band in rows]


# ════════════════════════════════════════════════════════════════════════
# SPEC I/O
# ════════════════════════════════════════════════════════════════════════

def _deep_merge(base, override):
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _canonical(spec):
    """Canonical JSON used for hashing (sorted keys, no volatile fields)."""
    clean = {k: v for k, v in spec.items() if not str(k).startswith("_")}
    return json.dumps(clean, sort_keys=True, separators=(",", ":"), default=str)


def spec_hash(spec):
    return hashlib.sha256(_canonical(spec).encode("utf-8")).hexdigest()


def load_spec(path=None):
    """DEFAULT_SPEC merged with a JSON file (argument, or env STARR_SPEC_PATH)."""
    path = path or os.environ.get("STARR_SPEC_PATH") or None
    spec = copy.deepcopy(DEFAULT_SPEC)
    if path:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"Matching specification not found: {p}")
        with open(p, encoding="utf-8") as fh:
            user = json.load(fh)
        user = {k: v for k, v in user.items() if not str(k).startswith("_")}
        spec = _deep_merge(spec, user)
        spec["_source"] = str(p)
    else:
        spec["_source"] = "DEFAULT_SPEC (starr_preregistration.py)"
    return spec


def verify_registered(spec, registered_path=None):
    """If a registered spec exists (argument or env STARR_REGISTERED_SPEC), the active
    spec must be identical to it. Returns a dict describing the check."""
    registered_path = registered_path or os.environ.get("STARR_REGISTERED_SPEC") or None
    active = spec_hash(spec)
    if not registered_path:
        return {"registered_spec_path": None, "active_spec_sha256": active,
                "registered_spec_sha256": None, "status": "no_registered_spec_provided"}
    p = Path(registered_path)
    if not p.exists():
        raise FileNotFoundError(f"Registered specification not found: {p}")
    with open(p, encoding="utf-8") as fh:
        reg = json.load(fh)
    reg_spec = reg.get("specification", reg)
    reg_hash = spec_hash(reg_spec)
    if reg_hash != active:
        raise RuntimeError(
            "Pre-registered matching specification MISMATCH (STARR §7.3.3(d), A1.2.1).\n"
            f"  registered : {p} (sha256 {reg_hash[:16]}…)\n"
            f"  active     : sha256 {active[:16]}…\n"
            "The specification cannot be changed after it was registered. Restore the "
            "registered values, or register a new specification BEFORE examining outcomes "
            "and document why in the PDD.")
    return {"registered_spec_path": str(p), "active_spec_sha256": active,
            "registered_spec_sha256": reg_hash, "status": "matches_registered"}


def freeze_spec(spec, out_dir, run_id="", registered_check=None):
    """Write the active specification with its SHA-256 and a UTC timestamp."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    h = spec_hash(spec)
    doc = {
        "run_id": run_id,
        "frozen_utc": datetime.now(timezone.utc).isoformat(),
        "methodology": METHODOLOGY_REF,
        "specification_sha256": h,
        "specification_source": spec.get("_source"),
        "registered_check": registered_check or {},
        "note": ("Record of the pre-registered donor-pool and matching specification "
                 "(STARR §7.3.3(d), A1.2.1). Register this file (with its hash) before "
                 "post-intervention outcomes are examined; later runs must reproduce the "
                 "same hash (set STARR_REGISTERED_SPEC to this file)."),
        "specification": {k: v for k, v in spec.items() if not str(k).startswith("_")},
    }
    p = out_dir / SPEC_FILENAME
    with open(p, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=2, default=str)
    return p, h


def read_frozen_spec(run_root):
    """Find the frozen spec of a run (02_matching/matching_specification.json)."""
    for cand in [Path(run_root) / "02_matching" / SPEC_FILENAME,
                 Path(run_root) / SPEC_FILENAME]:
        if cand.exists():
            with open(cand, encoding="utf-8") as fh:
                doc = json.load(fh)
            return doc, cand
    return None, None


# ════════════════════════════════════════════════════════════════════════
# STATISTICS HELPERS (numpy / scipy only)
# ════════════════════════════════════════════════════════════════════════

def fit_logistic_irls(X, y, ridge=1e-6, max_iter=50, tol=1e-8):
    """Logistic regression by IRLS (Newton-Raphson) with a small ridge penalty
    on the slopes (not on the intercept). X must NOT contain the intercept.

    Returns (beta, info) with beta[0] = intercept."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n, p = X.shape
    Xd = np.column_stack([np.ones(n), X])
    beta = np.zeros(p + 1)
    pbar = float(np.clip(y.mean(), 1e-6, 1 - 1e-6))
    beta[0] = math.log(pbar / (1 - pbar))
    pen = np.full(p + 1, float(ridge)); pen[0] = 0.0
    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        eta = np.clip(Xd @ beta, -35, 35)
        mu = 1.0 / (1.0 + np.exp(-eta))
        w = np.maximum(mu * (1 - mu), 1e-12)
        grad = Xd.T @ (y - mu) - pen * beta
        H = (Xd * w[:, None]).T @ Xd + np.diag(pen)
        try:
            step = np.linalg.solve(H, grad)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(H, grad, rcond=None)[0]
        beta = beta + step
        if float(np.max(np.abs(step))) < tol:
            converged = True
            break
    eta = np.clip(Xd @ beta, -35, 35)
    mu = 1.0 / (1.0 + np.exp(-eta))
    ll = float(np.sum(y * np.log(np.maximum(mu, 1e-300)) + (1 - y) * np.log(np.maximum(1 - mu, 1e-300))))
    return beta, {"converged": bool(converged), "iterations": int(it), "log_likelihood": ll}


def logistic_linear_predictor(X, beta):
    X = np.asarray(X, dtype=np.float64)
    return beta[0] + X @ beta[1:]


def weighted_mean_var(x, w=None):
    x = np.asarray(x, dtype=np.float64)
    w = np.ones_like(x) if w is None else np.asarray(w, dtype=np.float64)
    m = np.isfinite(x) & np.isfinite(w) & (w > 0)
    x, w = x[m], w[m]
    if x.size == 0:
        return np.nan, np.nan, 0
    mu = float(np.sum(w * x) / np.sum(w))
    var = float(np.sum(w * (x - mu) ** 2) / np.sum(w))
    return mu, var, int(x.size)


def smd(x_t, x_c, w_t=None, w_c=None):
    """Absolute standardised mean difference with pooled (weighted) SD."""
    mt, vt, nt = weighted_mean_var(x_t, w_t)
    mc, vc, nc = weighted_mean_var(x_c, w_c)
    if nt == 0 or nc == 0:
        return np.nan, mt, mc
    pooled = math.sqrt((vt + vc) / 2.0)
    if pooled <= 0:
        return (0.0 if abs(mt - mc) < 1e-12 else np.inf), mt, mc
    return abs(mt - mc) / pooled, mt, mc


def lonlat_block_ids(lon, lat, block_m):
    """Spatial block ids from lon/lat with a local equirectangular projection
    (accurate enough to group pixels into blocks of a few hundred metres)."""
    lon = np.asarray(lon, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    lat0 = np.nanmean(lat) if np.isfinite(lat).any() else 0.0
    R = 6371008.8
    x = np.radians(lon) * R * math.cos(math.radians(lat0))
    y = np.radians(lat) * R
    bx = np.floor(x / float(block_m)).astype(np.int64)
    by = np.floor(y / float(block_m)).astype(np.int64)
    return bx * 10_000_000 + by


def cluster_se_of_weighted_mean(x, w, clusters):
    """Cluster-robust (CR1) standard error of a weighted mean.
    Returns (mean, se, n_clusters)."""
    x = np.asarray(x, dtype=np.float64)
    w = np.ones_like(x) if w is None else np.asarray(w, dtype=np.float64)
    c = np.asarray(clusters)
    m = np.isfinite(x) & np.isfinite(w) & (w > 0)
    x, w, c = x[m], w[m], c[m]
    if x.size == 0:
        return np.nan, np.nan, 0
    W = float(np.sum(w))
    mu = float(np.sum(w * x) / W)
    u = w * (x - mu)
    _, inv = np.unique(c, return_inverse=True)
    G = int(inv.max() + 1)
    if G < 2:
        return mu, np.nan, G
    S = np.bincount(inv, weights=u, minlength=G)
    se = math.sqrt(G / (G - 1.0) * float(np.sum(S ** 2))) / W
    return mu, se, G


def unit_se_of_weighted_mean(x, w):
    """SE of a weighted mean treating units as independent (HC1-type)."""
    x = np.asarray(x, dtype=np.float64)
    w = np.ones_like(x) if w is None else np.asarray(w, dtype=np.float64)
    m = np.isfinite(x) & np.isfinite(w) & (w > 0)
    x, w = x[m], w[m]
    n = int(x.size)
    if n < 2:
        return (float(x[0]) if n else np.nan), np.nan, n
    W = float(np.sum(w))
    mu = float(np.sum(w * x) / W)
    se = math.sqrt(n / (n - 1.0) * float(np.sum((w * (x - mu)) ** 2))) / W
    return mu, se, n


def tost(diff, se, margin, df, alpha=0.05):
    """Two one-sided tests for |true difference| < margin.
    Equivalence is shown when p_tost < alpha (i.e. the (1-2·alpha) CI lies inside
    (-margin, +margin))."""
    if not (np.isfinite(diff) and np.isfinite(se) and se > 0 and df and df > 0):
        return {"diff": _f(diff), "se": _f(se), "margin": float(margin), "df": _f(df),
                "p_lower": None, "p_upper": None, "p_tost": None,
                "ci_low": None, "ci_high": None, "equivalent": False,
                "status": "not_computable"}
    t_lo = (diff + margin) / se          # H0: diff <= -margin
    t_hi = (diff - margin) / se          # H0: diff >= +margin
    p_lo = float(stats.t.sf(t_lo, df))
    p_hi = float(stats.t.cdf(t_hi, df))
    tcrit = float(stats.t.ppf(1 - alpha, df))
    return {"diff": float(diff), "se": float(se), "margin": float(margin), "df": float(df),
            "t_lower": float(t_lo), "t_upper": float(t_hi),
            "p_lower": p_lo, "p_upper": p_hi, "p_tost": max(p_lo, p_hi),
            "ci_level": 1 - 2 * alpha,
            "ci_low": float(diff - tcrit * se), "ci_high": float(diff + tcrit * se),
            "equivalent": bool(max(p_lo, p_hi) < alpha), "status": "computed"}


def two_group_difference(x_t, x_c, w_c, blocks_t, blocks_c, w_t=None):
    """Difference of (weighted) means between two spatially separate groups with
    cluster-robust SEs; df = min(G_t, G_c) - 1 (conservative)."""
    mt, se_t, g_t = cluster_se_of_weighted_mean(x_t, w_t, blocks_t)
    mc, se_c, g_c = cluster_se_of_weighted_mean(x_c, w_c, blocks_c)
    diff = mt - mc
    se = math.sqrt(se_t ** 2 + se_c ** 2) if np.isfinite(se_t) and np.isfinite(se_c) else np.nan
    df = min(g_t, g_c) - 1
    return {"mean_activity": _f(mt), "mean_reference": _f(mc), "diff": _f(diff),
            "se_activity": _f(se_t), "se_reference": _f(se_c), "se": _f(se),
            "clusters_activity": int(g_t), "clusters_reference": int(g_c), "df": int(df)}


def t_two_sided(conf, df):
    return float(stats.t.ppf(0.5 + conf / 2.0, df))


def _f(v):
    try:
        v = float(v)
        return v if np.isfinite(v) else None
    except Exception:
        return None

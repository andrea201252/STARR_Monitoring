# -*- coding: utf-8 -*-
"""
============================================================
GS STARR – Track 1 SEMDB  |  02_STARR_matching_data_weights.py
STEP 02 — Pre-registered Propensity-Score Matching (STARR v1.0)
============================================================

Methodology: GS4GG PAA M400-20 STARR v1.0 (23/12/2026), Section 7.3.4 and Annex 1.

What this step does
-------------------
 1. Loads the PRE-REGISTERED matching specification (starr_preregistration.py,
    optionally overridden by a JSON file) and freezes it with its SHA-256 in
    02_matching/matching_specification.json (§7.3.3(d), A1.2.1). If a registered
    specification is provided (env STARR_REGISTERED_SPEC) the run stops when the
    active specification differs from it: no specification search.
 2. Estimates the propensity score (logistic regression, IRLS) of being an
    Activity Area pixel on the z-scored continuous covariates of Table 11
    (§7.3.4.5, A1.3.2): elevation, slope, mean annual precipitation and
    NDVI_mean_5yr, the mean NDVI of the 5 years before the start date.
 3. Matches each Activity Area pixel to its nearest donor(s) in Mahalanobis
    distance on the PS covariates, among those within the pre-declared caliper
    on the logit PS (footnote 3; Rosenbaum & Rubin 1985), inside exact strata of the
    categorical covariates (soil texture class, tenure, ecoregion and, when
    available, woody-vegetation class) and within the Table 11 pair tolerances
    (elevation ±200 m, slope ±10°).
 4. Computes matching weights (1/k_i for each pair; summed per control pixel),
    used by Step 03 and Step 05 (A1.5.1: weighted mean with the matching weights).
 5. Balance diagnostics (§7.3.4.7, A1.3.3): SMD of every continuous covariate,
    Activity Area vs weighted Reference Area, before and after matching. A match
    with any SMD >= 0.10 is INVALID.
 6. Pre-activity vegetation (Table 11): two one-sided tests (TOST) that the
    5-year mean NDVI before the start date is equivalent between the Activity
    Area and the Reference Area, with the pre-registered margin.
 7. Writes matching_summary.json with matching_valid = True/False. When False,
    Step 04 refuses to lock the Reference Area (pre-registered consequence).

The draft-era hard calipers on SOC (±10%), NDVI_t0 (±10%) and road distance
(±1 km) and the Mahalanobis KNN were removed: STARR v1.0 prescribes PSM and
Table 11 no longer lists those tolerances.

MANUAL PARAMETERS (environment variables survive the runner's module reloads):
  STARR_K_NEIGHBOURS          matching ratio k (overrides spec.matching.ratio_k)
  STARR_KNN_QUERY_CANDIDATES  PS candidates screened per unit (spec.matching.candidate_window)
  STARR_N_DONOR_SAMPLE        donor cap (spec.donor_pool.donor_cap_n); none/all/0 = all
  STARR_SPEC_PATH             JSON file overriding DEFAULT_SPEC
  STARR_REGISTERED_SPEC       registered matching_specification.json to enforce
  STARR_DIAGNOSTIC_RUN        1 = exploratory run (outputs flagged non-compliant)
Changing any of these changes the specification hash: decide them BEFORE
examining outcomes.
"""

import warnings
warnings.filterwarnings("ignore")

import gc
import os
import sys
import json
import re
import time
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt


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


# ── MANUAL PARAMETERS ────────────────────────────────────────────────

def _env_int(name, default):
    v = os.environ.get(name)
    try:
        return int(float(v)) if v not in (None, "") else (None if default is None else int(default))
    except Exception:
        return None if default is None else int(default)


def _env_int_or_none(name, default):
    """None when the env var is 'none'/'all'/'0' (→ use all donors)."""
    v = os.environ.get(name)
    if v is None or v == "":
        return default
    if str(v).strip().lower() in ("none", "all", "0"):
        return None
    try:
        return int(float(v))
    except Exception:
        return default


def _env_flag(name, default=False):
    v = os.environ.get(name)
    if v is None or v == "":
        return bool(default)
    return str(v).strip().lower() in ("1", "true", "yes")


_UNSET = object()

# None → value taken from the pre-registered specification.
K_NEIGHBOURS          = _env_int("STARR_K_NEIGHBOURS", None)
KNN_QUERY_CANDIDATES  = _env_int("STARR_KNN_QUERY_CANDIDATES", None)
N_DONOR_SAMPLE        = _env_int_or_none("STARR_N_DONOR_SAMPLE", _UNSET)
DIAGNOSTIC_RUN        = _env_flag("STARR_DIAGNOSTIC_RUN", False)
SPEC_PATH             = os.environ.get("STARR_SPEC_PATH") or None
REGISTERED_SPEC_PATH  = os.environ.get("STARR_REGISTERED_SPEC") or None

STEP_DIRNAME = "02_matching"
MATCH_BATCH_SIZE = 4096

# Physically invalid / nodata values (not a matching choice: data cleaning).
DROP_INVALID_COVARIATES = _env_flag("STARR_DROP_INVALID_COVARIATES", True)
NDVI_BAND = re.compile(r"^NDVI\d?_(\d{4}|t0)$")
MIN_VALID_SOC = float(os.environ.get("STARR_MIN_VALID_SOC", "0.0") or 0.0)

# Table 11 mandatory columns.
MANDATORY_COLUMNS = ["elevation", "slope_deg", "precip_mm_yr"]      # plus the soil texture class

NO_TEXTURE = ("STEP 02 blocked: no soil texture band with the same name in the two rasters (STARR Table 11). Export "
              f"it from GEE as TEXTURE_USDA (accepted names: {', '.join(prereg.TEXTURE_BANDS)}).")

TENURE_COLUMN_CANDIDATES = ["tenure", "tenure_status", "Tenure", "TENURE",
                            "legal_status", "LegalStatus", "LEGAL_STATUS"]
ECOREGION_COLUMN_CANDIDATES = ["ecoregion", "ECO_ID", "eco_id", "ECO_NAME", "eco_name"]
WOODY_COLUMN_CANDIDATES = ["woody_class", "woody_cover_class", "lc_woody_class", "woody_type"]

# HWSD2 TEXTURE_USDA legend (band of Covariate_Extraction.js).
USDA_TEXTURE = {
    1: "clay_heavy", 2: "silty_clay", 3: "clay_light", 4: "silty_clay_loam",
    5: "clay_loam", 6: "silt", 7: "silt_loam", 8: "sandy_clay", 9: "loam",
    10: "sandy_clay_loam", 11: "sandy_loam", 12: "loamy_sand", 13: "sand",
}


# ── IO ────────────────────────────────────────────────────────────────

def format_int_or_all(v):
    return "all" if v is None else f"{int(v):,}"


def load_df(path):
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {p}")
    if p.suffix.lower() == ".parquet":
        return pd.read_parquet(p)
    return pd.read_csv(p)


def find_file(base_dirs, stem, fmt="parquet"):
    for base in base_dirs:
        for ext in [fmt, "parquet", "csv"]:
            p = Path(base) / f"{stem}.{ext}"
            if p.exists():
                print(f"    Found: {p.name}")
                return p
    raise FileNotFoundError(f"'{stem}' not found in {[str(b) for b in base_dirs]}")


def texture_labels(values, band):
    """Class of each code: the HWSD2 name for TEXTURE_USDA, 'class_<code>' for a band with another
    legend. None for codes that are not a texture class."""
    codes = np.rint(np.asarray(values, dtype=np.float64))
    if band == "TEXTURE_USDA":
        legend = USDA_TEXTURE
    else:
        legend = {int(c): f"class_{int(c)}" for c in np.unique(codes[np.isfinite(codes)]) if c > 0}
    return pd.Series(codes).map(legend)


def assign_texture(df, band="TEXTURE_USDA"):
    """texture_class from the soil texture band; pixels without a valid class are removed."""
    df = df.copy()
    before = len(df)
    df["texture_class"] = texture_labels(df[band], band).to_numpy()
    df = df[df["texture_class"].notna()].reset_index(drop=True)
    print(f"    Texture filter: {before:,} → {len(df):,} px with a texture class")
    if len(df) == 0:
        raise RuntimeError(f"No pixel with a valid soil texture class in the band {band}.")
    return df


def check_cols(df, cols, name):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{name}: missing columns: {missing}")


def drop_invalid_covariate_rows(df, name, verbose=True):
    """Removes rows with physically impossible / nodata covariates
    (SOC <= MIN_VALID_SOC = HWSD/SoilGrids nodata; NDVI outside [-1, 1])."""
    if not DROP_INVALID_COVARIATES:
        return df
    n0 = len(df)
    keep = pd.Series(True, index=df.index)
    if "SOC_g_kg" in df.columns:
        keep &= (df["SOC_g_kg"] > MIN_VALID_SOC)
    for c in [c for c in df.columns if NDVI_BAND.match(str(c))]:
        keep &= df[c].between(-1.0, 1.0) | df[c].isna()
    out = df[keep].reset_index(drop=True)
    if verbose and n0 - len(out) > 0:
        print(f"    Outlier/nodata {name}: {n0 - len(out):,} rows removed → {len(out):,}")
    return out


def detect_ndvi_year_cols(columns, prefix="NDVI_"):
    import re
    pat = re.compile(r"^" + re.escape(prefix) + r"(\d{4})$")
    return sorted([c for c in columns if pat.match(str(c))])


def detect_col(proj_df, donor_df, candidates):
    for c in candidates:
        if c in proj_df.columns and c in donor_df.columns:
            return c
    return None


def _cap_positions(strata, sample_n, seed):
    """Positions of a seeded sample of sample_n rows, stratified by `strata`, grouped by stratum."""
    codes, _ = pd.factorize(pd.Series(strata), sort=True)
    rng = np.random.default_rng(seed)
    frac = sample_n / len(codes)
    parts = []
    for k in range(codes.max() + 1):
        rows = np.flatnonzero(codes == k)
        n_grp = min(len(rows), max(1, int(round(len(rows) * frac))))
        parts.append(np.sort(rng.choice(rows, size=n_grp, replace=False)))
    out = np.concatenate(parts)
    if len(out) > sample_n:
        out = pd.Series(out).sample(sample_n, random_state=seed).to_numpy()
    return out


def stratified_donor_cap(donor_df, sample_n, strat_col="texture_class", seed=42):
    """Seeded donor cap stratified by texture (pre-registered, reproducible)."""
    n_total = len(donor_df)
    if sample_n is None or n_total <= int(sample_n):
        return donor_df.reset_index(drop=True)
    if strat_col not in donor_df.columns:
        return donor_df.sample(int(sample_n), random_state=seed).reset_index(drop=True)
    out = donor_df.iloc[_cap_positions(donor_df[strat_col], int(sample_n), seed)].reset_index(drop=True)
    print(f"    Stratified donor cap by {strat_col}: {n_total:,} → {len(out):,} (seed {seed})")
    return out


def select_donor_rows(donor_df, project_columns, meta, spec_path=None):
    """Rows of the donor table that run_matching_step would keep: same filters, same seeded cap, same
    order, without copying the table. For donor pools of tens of millions of pixels: only these rows
    then need coordinates and pixel ids."""
    spec = resolve_spec(spec_path)
    m = spec["matching"]
    band = prereg.texture_band(donor_df.columns, project_columns)
    if band is None:
        raise RuntimeError(NO_TEXTURE)
    texture = texture_labels(donor_df[band], band)
    keep = texture.notna().to_numpy(copy=True)
    for c in dict.fromkeys(ps_covariates(spec, meta) + list(m.get("pair_tolerances") or {})):
        if c in donor_df.columns:                          # a missing column stops run_matching_step
            keep &= ~np.isnan(donor_df[c].to_numpy())
    if DROP_INVALID_COVARIATES:
        if "SOC_g_kg" in donor_df.columns:
            keep &= donor_df["SOC_g_kg"].to_numpy() > MIN_VALID_SOC
        for c in [c for c in donor_df.columns if NDVI_BAND.match(str(c))]:
            x = donor_df[c].to_numpy()
            keep &= ((x >= -1.0) & (x <= 1.0)) | np.isnan(x)
    rows = np.flatnonzero(keep)
    cap = spec["donor_pool"]["donor_cap_n"]
    if cap is None or len(rows) <= int(cap):
        return rows
    out = rows[_cap_positions(texture.iloc[rows], int(cap), int(spec["donor_pool"]["donor_cap_seed"]))]
    print(f"    Stratified donor cap by texture_class: {len(rows):,} → {len(out):,} "
          f"(seed {spec['donor_pool']['donor_cap_seed']})")
    return out


# ── SPECIFICATION ────────────────────────────────────────────────────

def resolve_spec(spec_path=None):
    """Pre-registered spec + documented runtime overrides (env/notebook)."""
    spec = prereg.load_spec(spec_path or SPEC_PATH)
    m = spec["matching"]
    if K_NEIGHBOURS is not None:
        m["ratio_k"] = int(K_NEIGHBOURS)
    if KNN_QUERY_CANDIDATES is not None:
        m["candidate_window"] = int(KNN_QUERY_CANDIDATES)
    if N_DONOR_SAMPLE is not _UNSET:
        spec["donor_pool"]["donor_cap_n"] = (None if N_DONOR_SAMPLE is None else int(N_DONOR_SAMPLE))
    if int(m["ratio_k"]) < 1:
        raise ValueError("matching.ratio_k must be >= 1")
    if m.get("texture_fallback_allowed"):
        raise ValueError("Table 11: soil texture class shall match. texture_fallback_allowed must be False.")
    return spec


# ── PROPENSITY SCORE ─────────────────────────────────────────────────

def ps_covariates(spec, meta):
    """Covariates of the propensity score."""
    m = spec["matching"]
    excl = set(m.get("ps_covariates_excluded") or [])
    if m["ps_covariates"] == "all_continuous_from_step01":
        covs = [c for c in (meta.get("continuous_covariates") or [])
                if c not in excl and not str(c).startswith("precip_bin")]
    else:
        covs = list(m["ps_covariates"])
    covs += [c for c in spec["balance"]["mandatory_continuous"] if c not in covs]
    return covs


def fit_propensity(proj_df, donor_df, covs, spec):
    """Logistic PS model on z-scored covariates. Returns logits and model info."""
    Xp = proj_df[covs].to_numpy(dtype=np.float64)
    Xd = donor_df[covs].to_numpy(dtype=np.float64)
    X = np.vstack([Xp, Xd])
    mu = X.mean(axis=0)
    sd = X.std(axis=0)
    sd[sd <= 0] = 1.0
    Z = (X - mu) / sd
    y = np.concatenate([np.ones(len(Xp)), np.zeros(len(Xd))])
    beta, info = prereg.fit_logistic_irls(Z, y, ridge=float(spec["matching"]["ps_ridge_lambda"]))
    logit = prereg.logistic_linear_predictor(Z, beta)
    lp, ld = logit[:len(Xp)], logit[len(Xp):]
    coef = pd.DataFrame({
        "term": ["intercept"] + list(covs),
        "coef_standardised": beta,
        "covariate_mean": [np.nan] + list(mu),
        "covariate_sd": [np.nan] + list(sd),
    })
    info.update({"n_activity": int(len(Xp)), "n_donor": int(len(Xd)),
                 "covariates": list(covs)})
    return lp, ld, coef, info


def resolve_caliper(lp, ld, spec):
    m = spec["matching"]
    if m.get("caliper_value") is not None:
        return float(m["caliper_value"]), "fixed_value_from_spec"
    pooled_sd = float(np.std(np.concatenate([lp, ld])))
    return float(m["caliper_sd_multiple"]) * pooled_sd, (
        f"{m['caliper_sd_multiple']} x SD(logit PS) = {m['caliper_sd_multiple']} x {pooled_sd:.6f}")


# ── MATCHING ─────────────────────────────────────────────────────────

def _strata_key(df, cols):
    if not cols:
        return pd.Series(["all"] * len(df), index=df.index)
    # One label per combination, not per row: millions of rows in a second.
    codes, combos = pd.factorize(pd.MultiIndex.from_frame(df[cols])) if len(cols) > 1 else pd.factorize(df[cols[0]])
    labels = np.array(["|".join(map(str, c)) if isinstance(c, tuple) else str(c) for c in combos], dtype=object)
    return pd.Series(labels[codes], index=df.index)


def _whitened(proj_df, donor_df, covs):
    """Covariates scaled so that the Euclidean distance is the Mahalanobis distance (pooled
    within-group covariance)."""
    a, b = proj_df[covs].to_numpy(dtype=np.float64), donor_df[covs].to_numpy(dtype=np.float64)
    ma, mb = a.mean(axis=0), b.mean(axis=0)
    s = ((a - ma).T @ (a - ma) + (b - mb).T @ (b - mb)) / max(1, len(a) + len(b) - 2)
    s += np.eye(len(covs)) * np.maximum(np.diag(s), 1e-12) * 1e-9
    w = np.linalg.inv(np.linalg.cholesky(s)).T
    return (a - mb) @ w, (b - mb) @ w


def match_on_ps(proj_df, donor_df, lp, ld, caliper, strata_cols, spec, covs=None):
    """Propensity-score matching within exact strata, PS caliper and Table 11 pair tolerances.
    The match is the nearest allowed donor in Mahalanobis distance on covs, or on the logit PS with the
    algorithm 'propensity_score_nearest_neighbour'. Returns (pairs_df, unmatched_df, strata_df)."""
    m = spec["matching"]
    k = int(m["ratio_k"])
    M = max(k, int(m["candidate_window"]))
    replacement = bool(m["replacement"])
    tol = m.get("pair_tolerances") or {}
    tol_cols = [c for c in tol if c in proj_df.columns and c in donor_df.columns]

    proj_key = _strata_key(proj_df, strata_cols).to_numpy()
    donor_key = _strata_key(donor_df, strata_cols).to_numpy()
    p_tol = {c: proj_df[c].to_numpy(dtype=np.float64) for c in tol_cols}
    d_tol = {c: donor_df[c].to_numpy(dtype=np.float64) for c in tol_cols}

    algorithm = m.get("algorithm", "propensity_score_nearest_neighbour")
    if algorithm not in ("mahalanobis_within_propensity_caliper", "propensity_score_nearest_neighbour"):
        raise ValueError(f"matching.algorithm not known: {algorithm}")
    by_covariates = algorithm == "mahalanobis_within_propensity_caliper"
    if by_covariates:
        from scipy.spatial import cKDTree
        zp, zd = _whitened(proj_df, donor_df, covs)

    pair_p, pair_d, pair_dist, pair_order = [], [], [], []
    unmatched, strata_rows = [], []
    rng = np.random.default_rng(int(m.get("order_seed", 42)))
    used = np.zeros(len(donor_df), dtype=bool)

    for key in sorted(set(proj_key)):
        p_idx = np.where(proj_key == key)[0]
        d_idx = np.where(donor_key == key)[0]
        if len(d_idx) == 0:
            unmatched += [{"proj_idx": int(i), "stratum": key, "reason": "no_donor_in_exact_stratum"} for i in p_idx]
            strata_rows.append({"stratum": key, "activity_n": int(len(p_idx)), "donor_n": 0,
                                "matched_activity_n": 0, "unmatched_activity_n": int(len(p_idx))})
            continue
        nd = len(d_idx)
        n_ok = 0
        if by_covariates:
            tree = cKDTree(zd[d_idx])
        else:
            d_sorted = d_idx[np.argsort(ld[d_idx], kind="mergesort")]
            s_logit = ld[d_sorted]

        def _allowed(gidx, pi_rows):
            ok = np.abs(ld[gidx] - lp[pi_rows][:, None]) <= caliper
            for c in tol_cols:
                ok &= np.abs(d_tol[c][gidx] - p_tol[c][pi_rows][:, None]) <= float(tol[c])
            return ok

        def _candidates(pi_rows, window=M):
            if by_covariates:
                n_near = min(window, nd)
                dist, near = tree.query(zp[pi_rows], k=n_near, workers=-1)
                gidx = d_idx[near.reshape(len(pi_rows), n_near)]
                dist = np.where(_allowed(gidx, pi_rows), dist.reshape(len(pi_rows), n_near), np.inf)
                short = np.isfinite(dist).sum(axis=1) < min(k, nd)
                if replacement and short.any() and n_near < min(20 * M, nd):   # few allowed: look further
                    for part in np.array_split(np.flatnonzero(short), max(1, int(short.sum()) // 500)):
                        g2, d2 = _candidates(pi_rows[part], 20 * M)
                        best = np.argsort(d2, axis=1, kind="mergesort")[:, :n_near]
                        gidx[part], dist[part] = np.take_along_axis(g2, best, 1), np.take_along_axis(d2, best, 1)
                return gidx, dist
            t = lp[pi_rows]
            pos = np.searchsorted(s_logit, t)
            offs = np.arange(-M, M)
            raw = pos[:, None] + offs[None, :]
            inrange = (raw >= 0) & (raw < nd)
            cand = np.clip(raw, 0, nd - 1)
            gidx = d_sorted[cand]
            dist = np.abs(s_logit[cand] - t[:, None])
            dist = np.where(inrange & _allowed(gidx, pi_rows), dist, np.inf)
            return gidx, dist

        if replacement:
            for s in range(0, len(p_idx), MATCH_BATCH_SIZE):
                rows = p_idx[s:s + MATCH_BATCH_SIZE]
                gidx, dist = _candidates(rows)
                kk = min(k, dist.shape[1])
                part = np.argpartition(dist, kk - 1, axis=1)[:, :kk]
                pd_ = np.take_along_axis(dist, part, axis=1)
                srt = np.argsort(pd_, axis=1, kind="mergesort")
                part = np.take_along_axis(part, srt, axis=1)
                pd_ = np.take_along_axis(pd_, srt, axis=1)
                for r, pi in enumerate(rows):
                    got = 0
                    for j in range(kk):
                        if np.isfinite(pd_[r, j]):
                            pair_p.append(int(pi)); pair_d.append(int(gidx[r, part[r, j]]))
                            pair_dist.append(float(pd_[r, j])); pair_order.append(j + 1)
                            got += 1
                    if got:
                        n_ok += 1
                    else:
                        unmatched.append({"proj_idx": int(pi), "stratum": key,
                                          "reason": "no_donor_within_caliper_and_table11_tolerances"})
        else:
            for pi in rng.permutation(p_idx):
                gidx, dist = _candidates(np.array([pi]))
                gidx, dist = gidx[0], dist[0]
                dist = np.where(used[gidx], np.inf, dist)
                if by_covariates and np.isfinite(dist).sum() < k and nd > M:   # the nearest are taken
                    gidx, dist = (v[0] for v in _candidates(np.array([pi]), 20 * M))
                    dist = np.where(used[gidx], np.inf, dist)
                sel = np.argsort(dist, kind="mergesort")[:k]
                got = 0
                for j, s_ in enumerate(sel):
                    if np.isfinite(dist[s_]) and not used[gidx[s_]]:
                        used[gidx[s_]] = True
                        pair_p.append(int(pi)); pair_d.append(int(gidx[s_]))
                        pair_dist.append(float(dist[s_])); pair_order.append(j + 1)
                        got += 1
                if got:
                    n_ok += 1
                else:
                    unmatched.append({"proj_idx": int(pi), "stratum": key,
                                      "reason": "no_available_donor_within_caliper_and_table11_tolerances"})
        strata_rows.append({"stratum": key, "activity_n": int(len(p_idx)), "donor_n": int(nd),
                            "matched_activity_n": int(n_ok),
                            "unmatched_activity_n": int(len(p_idx) - n_ok)})
        print(f"    Stratum {key:30s}: activity={len(p_idx):,} donor={nd:,} matched={n_ok:,}")

    pairs = pd.DataFrame({"proj_idx": pair_p, "donor_idx": pair_d,
                          "match_distance": pair_dist, "match_knn_order": pair_order})
    pairs["ps_logit_distance"] = (np.abs(lp[pairs["proj_idx"].to_numpy(np.int64)] - ld[pairs["donor_idx"].to_numpy(np.int64)])
                                  if len(pairs) else 0.0)
    if not pairs.empty:
        k_i = pairs.groupby("proj_idx")["donor_idx"].transform("size")
        pairs["match_weight"] = 1.0 / k_i.astype(float)
    return pairs, pd.DataFrame(unmatched), pd.DataFrame(strata_rows)


def build_matched_records(pairs, proj_df, donor_df, lp, ld, covs, run_id, strata_cols):
    """One row per matched pair, donor columns as-is + proj_/ref_/diff_ columns."""
    d = donor_df.iloc[pairs["donor_idx"].to_numpy()].reset_index(drop=True).copy()
    p = proj_df.iloc[pairs["proj_idx"].to_numpy()].reset_index(drop=True)
    out = d.drop(columns=["lon", "lat"], errors="ignore")
    out["run_id"] = run_id
    out["ref_lon"] = d["lon"].astype(float).to_numpy()
    out["ref_lat"] = d["lat"].astype(float).to_numpy()
    out["proj_lon"] = p["lon"].astype(float).to_numpy()
    out["proj_lat"] = p["lat"].astype(float).to_numpy()
    out["proj_idx"] = pairs["proj_idx"].to_numpy()
    out["donor_idx"] = pairs["donor_idx"].to_numpy()
    out["match_weight"] = pairs["match_weight"].to_numpy()
    out["match_knn_order"] = pairs["match_knn_order"].to_numpy()
    out["ps_logit_activity"] = lp[pairs["proj_idx"].to_numpy()]
    out["ps_logit_reference"] = ld[pairs["donor_idx"].to_numpy()]
    out["ps_logit_distance"] = pairs["ps_logit_distance"].to_numpy()
    out["match_distance"] = pairs["match_distance"].to_numpy()     # Mahalanobis, or logit PS with the other algorithm
    out["proj_texture"] = p["texture_class"].astype(str).to_numpy()
    out["ref_texture"] = d["texture_class"].astype(str).to_numpy()
    out["texture_exact"] = out["proj_texture"] == out["ref_texture"]
    for c in strata_cols:
        if c != "texture_class":
            out[f"{c}_exact"] = (p[c].astype(str).to_numpy() == d[c].astype(str).to_numpy())
    out["all_calipers_passed"] = True
    for src, dst in [("cell_xmin", "ref_cell_xmin"), ("cell_ymin", "ref_cell_ymin"),
                     ("cell_xmax", "ref_cell_xmax"), ("cell_ymax", "ref_cell_ymax"),
                     ("pixel_id", "ref_pixel_id"), ("grid_row", "ref_grid_row"),
                     ("grid_col", "ref_grid_col")]:
        if src in d.columns:
            out[dst] = d[src].to_numpy()
    if "pixel_id" in p.columns:
        out["proj_pixel_id"] = p["pixel_id"].to_numpy()
    pair_cols = list(dict.fromkeys(["elevation", "slope_deg", "precip_mm_yr"] + list(covs)))
    for c in pair_cols:
        if c in p.columns and c in d.columns:
            out[f"proj_{c}"] = p[c].astype(float).to_numpy()
            out[f"ref_{c}"] = d[c].astype(float).to_numpy()
            out[f"diff_{c}"] = out[f"ref_{c}"] - out[f"proj_{c}"]
    return out


def control_weights(pairs):
    """Matching weight of each unique donor = Σ over its pairs of 1/k_i."""
    if pairs.empty:
        return pd.Series(dtype=float)
    return pairs.groupby("donor_idx")["match_weight"].sum()


# ── VALIDATION ───────────────────────────────────────────────────────

def compute_balance(proj_df, donor_df, pairs, covs, threshold):
    """SMD per covariate: before matching (all donors), after matching
    (Activity Area vs weighted Reference Area — the validity test) and
    retained activity units vs weighted Reference Area (diagnostic)."""
    w = control_weights(pairs)
    d_idx = w.index.to_numpy()
    wv = w.to_numpy()
    retained = np.unique(pairs["proj_idx"].to_numpy())
    rows = []
    for c in covs:
        xa = proj_df[c].to_numpy(dtype=np.float64)
        xd = donor_df[c].to_numpy(dtype=np.float64)
        s_before, ma, md = prereg.smd(xa, xd)
        s_after, _, mr = prereg.smd(xa, xd[d_idx], None, wv)
        s_ret, mret, _ = prereg.smd(xa[retained], xd[d_idx], None, wv)
        rows.append({"covariate": c,
                     "SMD": round(float(s_after), 6) if np.isfinite(s_after) else np.nan,
                     "SMD_before_matching": round(float(s_before), 6) if np.isfinite(s_before) else np.nan,
                     "SMD_retained_activity_vs_reference": round(float(s_ret), 6) if np.isfinite(s_ret) else np.nan,
                     "activity_mean": ma, "reference_weighted_mean": mr,
                     "donor_pool_mean": md, "retained_activity_mean": mret,
                     "passed": bool(np.isfinite(s_after) and s_after < threshold)})
    return pd.DataFrame(rows).set_index("covariate")


def pre_activity_vegetation_test(proj_df, donor_df, pairs, t0_year, spec):
    """Table 11 / A1.3.3: TOST on the mean NDVI of the 5 years before the start date,
    Activity Area vs weighted Reference Area, cluster-robust SEs on spatial blocks."""
    cfg = spec["pre_activity_vegetation"]
    prefix = cfg["index_prefix"]
    nyrs = int(cfg["years_before_start"])
    years_avail = sorted(int(str(c)[len(prefix):]) for c in detect_ndvi_year_cols(proj_df.columns, prefix))
    if t0_year is None:
        t0_year = (max(years_avail) + 1) if years_avail else None
    want = list(range(int(t0_year) - nyrs, int(t0_year))) if t0_year else []
    cols = [f"{prefix}{y}" for y in want if f"{prefix}{y}" in proj_df.columns and f"{prefix}{y}" in donor_df.columns]
    res = {"test": cfg["test"], "index_prefix": prefix, "start_year": t0_year,
           "years_required": want, "years_used": [int(c[len(prefix):]) for c in cols],
           "margin_type": cfg["margin_type"], "alpha": float(cfg["alpha"]),
           "woody_structure_evidence": cfg["woody_structure_evidence"]}
    if len(cols) < nyrs:
        res.update({"equivalent": False, "status": f"insufficient_years ({len(cols)}/{nyrs})"})
        return res
    minv = int(cfg["min_valid_years_per_unit"])
    A = proj_df[cols].to_numpy(dtype=np.float64)
    D = donor_df[cols].to_numpy(dtype=np.float64)
    a_mean = np.where(np.isfinite(A).sum(1) >= minv, np.nanmean(A, axis=1), np.nan)
    d_mean_all = np.where(np.isfinite(D).sum(1) >= minv, np.nanmean(D, axis=1), np.nan)
    w = control_weights(pairs)
    d_idx = w.index.to_numpy()
    blk = float(cfg["cluster_block_m"])
    b_a = prereg.lonlat_block_ids(proj_df["lon"], proj_df["lat"], blk)
    b_d = prereg.lonlat_block_ids(donor_df["lon"].to_numpy()[d_idx], donor_df["lat"].to_numpy()[d_idx], blk)
    diff = prereg.two_group_difference(a_mean, d_mean_all[d_idx], w.to_numpy(), b_a, b_d)
    if cfg["margin_type"] == "sd":
        _, va, _ = prereg.weighted_mean_var(a_mean)
        _, vr, _ = prereg.weighted_mean_var(d_mean_all[d_idx], w.to_numpy())
        margin = float(cfg["margin"]) * float(np.sqrt((va + vr) / 2.0))
    else:
        margin = float(cfg["margin"])
    t = prereg.tost(diff["diff"] if diff["diff"] is not None else np.nan,
                    diff["se"] if diff["se"] is not None else np.nan,
                    margin, diff["df"], float(cfg["alpha"]))
    res.update(diff)
    res.update({"margin_applied": margin, "tost": t, "equivalent": bool(t["equivalent"]),
                "status": t["status"],
                "n_activity_units_valid": int(np.isfinite(a_mean).sum()),
                "n_reference_units_valid": int(np.isfinite(d_mean_all[d_idx]).sum())})
    return res


def compute_caliper_audit(matched_df, caliper, tol):
    rows = [{"criterion": "ps_logit_distance <= caliper", "n": int(len(matched_df)),
             "passed_n": int((matched_df["ps_logit_distance"] <= caliper + 1e-12).sum())}]
    for c, v in (tol or {}).items():
        if f"diff_{c}" in matched_df.columns:
            ok = matched_df[f"diff_{c}"].abs() <= float(v) + 1e-9
            rows.append({"criterion": f"|{c} difference| <= {v}", "n": int(len(ok)), "passed_n": int(ok.sum())})
    for c in [c for c in matched_df.columns if c.endswith("_exact")]:
        v = matched_df[c].astype(bool)
        rows.append({"criterion": f"{c} (exact)", "n": int(len(v)), "passed_n": int(v.sum())})
    out = pd.DataFrame(rows)
    out["passed_pct"] = (out["passed_n"] / out["n"].clip(lower=1) * 100).round(2)
    return out


# ── PLOTS ────────────────────────────────────────────────────────────

def plot_smd(smd_df, out_dir=None, filename="SMD_lollipop.png", title="Covariate balance", threshold=0.1):
    from matplotlib.lines import Line2D
    fig, ax = plt.subplots(figsize=(9, max(4, len(smd_df) * 0.45)))
    y = np.arange(len(smd_df))
    c_pass, c_fail = "#2ca02c", "#d62728"
    colors = [c_pass if p else c_fail for p in smd_df["passed"]]
    if "SMD_before_matching" in smd_df.columns:
        ax.scatter(smd_df["SMD_before_matching"].fillna(0).values, y, s=40, facecolors="none",
                   edgecolors="gray", zorder=4)
    ax.hlines(y, 0, smd_df["SMD"].fillna(0).values, lw=2, color=colors)
    ax.scatter(smd_df["SMD"].fillna(0).values, y, s=70, color=colors, zorder=5)
    ax.set_yticks(y); ax.set_yticklabels(smd_df.index)
    ax.axvline(threshold, color="black", ls="--", lw=1.5)
    handles = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=c_pass, markersize=9, label=f"After matching, PASS (SMD < {threshold})"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=c_fail, markersize=9, label=f"After matching, FAIL (SMD ≥ {threshold})"),
        Line2D([0], [0], marker="o", color="gray", markerfacecolor="none", ls="", markersize=8, label="Before matching"),
        Line2D([0], [0], color="black", ls="--", lw=1.5, label=f"Threshold = {threshold}"),
    ]
    ax.legend(handles=handles, fontsize=8, loc="best", framealpha=0.9)
    ax.set(xlabel="Standardised mean difference (Activity Area vs weighted Reference Area)",
           ylabel="Covariate", title=title)
    ax.grid(axis="x", alpha=0.3)
    plt.tight_layout()
    if out_dir:
        fig.savefig(Path(out_dir) / filename, dpi=150, bbox_inches="tight")
    return fig


def plot_ps_distribution(lp, ld, pairs, out_dir=None):
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharex=True)
    w = control_weights(pairs)
    lo = float(np.nanpercentile(np.concatenate([lp, ld]), 0.5))
    hi = float(np.nanpercentile(np.concatenate([lp, ld]), 99.5))
    bins = np.linspace(lo, hi, 60)
    axes[0].hist(ld, bins=bins, alpha=0.5, density=True, label="Donor pool")
    axes[0].hist(lp, bins=bins, alpha=0.5, density=True, label="Activity Area")
    axes[0].set_title("Before matching")
    if len(w):
        axes[1].hist(ld[w.index.to_numpy()], bins=bins, weights=w.to_numpy(), alpha=0.5,
                     density=True, label="Reference Area (weighted)")
    axes[1].hist(lp, bins=bins, alpha=0.5, density=True, label="Activity Area")
    axes[1].set_title("After matching")
    for ax in axes:
        ax.set_xlabel("logit(propensity score)"); ax.set_ylabel("Density")
        ax.grid(alpha=0.3); ax.legend(fontsize=8)
    plt.tight_layout()
    if out_dir:
        fig.savefig(Path(out_dir) / "propensity_score_distribution.png", dpi=150, bbox_inches="tight")
    return fig


def plot_match_distances(matched_df, caliper, out_dir=None):
    fig, ax = plt.subplots(figsize=(7, 4))
    d = matched_df["ps_logit_distance"].astype(float).values
    ax.hist(d, bins=60, edgecolor="white", color="#4C72B0", label="Matched pairs")
    ax.axvline(caliper, color="red", ls="--", lw=1.5, label=f"Caliper = {caliper:.4f}")
    ax.set(xlabel="|Δ logit PS|", ylabel="Pairs", title="Propensity-score distance of matched pairs")
    ax.legend(fontsize=8); ax.grid(alpha=0.3)
    plt.tight_layout()
    if out_dir:
        fig.savefig(Path(out_dir) / "match_distance_distribution.png", dpi=150, bbox_inches="tight")
    return fig


def plot_covariate_pairs(matched_df, smd_df, covs, tol=None, out_dir=None):
    tol = tol or {}
    covs = [c for c in covs if f"ref_{c}" in matched_df.columns and f"proj_{c}" in matched_df.columns]
    if not covs:
        return None
    ncol = 3
    nrow = int(np.ceil(len(covs) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 4.3, nrow * 3.6), squeeze=False)
    axes = axes.ravel()
    for i, cov in enumerate(covs):
        ax = axes[i]
        x = matched_df[f"proj_{cov}"].astype(float).to_numpy()
        y = matched_df[f"ref_{cov}"].astype(float).to_numpy()
        m = np.isfinite(x) & np.isfinite(y)
        x, y = x[m], y[m]
        if len(x) == 0:
            ax.set_visible(False); continue
        ax.hexbin(x, y, gridsize=30, cmap="viridis", mincnt=1, linewidths=0.2)
        lo, hi = float(min(x.min(), y.min())), float(max(x.max(), y.max()))
        ax.plot([lo, hi], [lo, hi], "k-", lw=1.0)
        t = tol.get(cov)
        if t is not None and 0 < t < (hi - lo):
            ax.plot([lo, hi], [lo + t, hi + t], "r--", lw=0.8, alpha=0.7)
            ax.plot([lo, hi], [lo - t, hi - t], "r--", lw=0.8, alpha=0.7)
        if cov in smd_df.index:
            ax.set_title(f"{cov} | SMD={smd_df.loc[cov, 'SMD']:.4f} "
                         f"{'PASS' if bool(smd_df.loc[cov, 'passed']) else 'FAIL'}", fontsize=9)
        ax.set_xlabel("Activity pixel"); ax.set_ylabel("Matched reference pixel")
        ax.grid(alpha=0.25)
    for j in range(len(covs), len(axes)):
        axes[j].set_visible(False)
    fig.suptitle("Matched pairs (red dashed = Table 11 pair tolerance)", fontsize=11)
    plt.tight_layout(rect=[0, 0, 1, 0.97])
    if out_dir:
        fig.savefig(Path(out_dir) / "covariate_match_pairs.png", dpi=150, bbox_inches="tight")
    return fig


# ── MAIN ─────────────────────────────────────────────────────────────

def run_matching_step(base_dirs=None, output_dir=None,
                      proj_df=None, donor_df=None, meta=None, verbose=True,
                      spec_path=None):
    """
    Returns (matched_df, ps_model_dict, ps_coef_df, smd_df, figs, out_dir).
    """
    if base_dirs is None:
        raise RuntimeError("base_dirs not provided. Pass base_dirs=[out01].")
    base_dirs = [Path(b) for b in base_dirs]
    out_dir = Path(output_dir) if output_dir else base_dirs[0].parent / STEP_DIRNAME
    out_dir.mkdir(parents=True, exist_ok=True)

    if proj_df is None:
        proj_df = load_df(find_file(base_dirs, "project_pixels_raw"))
    if donor_df is None:
        donor_df = load_df(find_file(base_dirs, "donor_pixels_raw"))
    if meta is None:
        rp = base_dirs[0] / "extraction_report.json"
        meta = json.load(open(rp)) if rp.exists() else {}
    run_id = meta.get("run_id", "")

    spec = resolve_spec(spec_path)
    extent = meta.get("donor_extent_km")                 # A1.2.2: a distance limit is part of the specification
    if extent not in (None, "", "full", "FULL"):
        spec["donor_pool"]["additional_distance_screen_km"] = float(extent)
    if meta.get("activity_grid_step"):                   # A1.1.2: the analysis unit is part of the specification
        spec["analysis_unit"]["activity_grid_step"] = int(meta["activity_grid_step"])
    reg_check = prereg.verify_registered(spec, REGISTERED_SPEC_PATH)
    m = spec["matching"]
    bal = spec["balance"]

    if verbose:
        print(f"\n{'=' * 60}")
        print(f"STEP 02 — Propensity-score matching (STARR v1.0) | k={m['ratio_k']} | "
              f"replacement={m['replacement']} | donor cap={format_int_or_all(spec['donor_pool']['donor_cap_n'])}")
        print(f"Specification: {spec['_source']} | sha256 {prereg.spec_hash(spec)[:16]}… | {reg_check['status']}")
        print(f"Output: {out_dir}")
        print(f"{'=' * 60}")

    # ── covariates ──
    # Vegetation history of Table 11, for Step 01 tables written before spec-5.
    for df in (proj_df, donor_df):
        if prereg.VEG_HISTORY not in df.columns:
            prereg.add_vegetation_history(df, meta.get("t0_year"), spec)
    covs = ps_covariates(spec, meta)
    if not covs:
        raise RuntimeError("No PS covariates. Run Step 01.")

    # ── mandatory columns (Table 11) ──
    for name, df in [("project_df", proj_df), ("donor_df", donor_df)]:
        miss = [c for c in dict.fromkeys(MANDATORY_COLUMNS + covs + ["lon", "lat"]) if c not in df.columns]
        if miss:
            raise RuntimeError(
                f"STEP 02 blocked: {name} misses mandatory columns {miss} "
                "(STARR Table 11: texture, elevation, slope, mean annual precipitation, and "
                "NDVI_mean_5yr, computed from the NDVI_<year> bands of the 5 years before the start). "
                "Export them from GEE (Covariate_Extraction.js) and re-run Step 01.")

    band = prereg.texture_band(proj_df.columns, donor_df.columns)
    if band is None:
        raise RuntimeError(NO_TEXTURE)
    texture_source = ("HWSD2 TEXTURE_USDA (USDA texture class of the dominant soil)" if band == "TEXTURE_USDA"
                      else f"band {band}, classes matched by code (describe source and legend in the PDD)")
    print("\n[1] Texture class and categorical covariates")
    print(f"    Texture source: {texture_source}")
    proj_df = assign_texture(proj_df, band)
    donor_df = assign_texture(donor_df, band)

    compliance_issues = []
    tenure_col = detect_col(proj_df, donor_df, TENURE_COLUMN_CANDIDATES)
    if tenure_col is None:
        if m.get("tenure_declared_uniform"):
            tenure_note = ("No tenure column: the specification declares that the donor pool was "
                           "restricted upstream to the Activity Area's tenure status (document in PDD).")
        elif DIAGNOSTIC_RUN:
            tenure_note = "No tenure column — DIAGNOSTIC RUN, Table 11 tenure criterion NOT applied."
            compliance_issues.append("tenure_not_matched (Table 11)")
        elif m.get("tenure_required", True):
            raise RuntimeError(
                "STEP 02 blocked: STARR Table 11 requires matched units to share the same Tenure "
                "Status, but no tenure column was found in both project and donor data "
                f"(looked for {TENURE_COLUMN_CANDIDATES}).\n"
                "Options: (a) add a tenure band/attribute to the covariate export; "
                "(b) restrict the donor pool upstream to the same tenure and set "
                "matching.tenure_declared_uniform=true in the specification JSON (document in PDD); "
                "(c) diagnostic only: STARR_DIAGNOSTIC_RUN=1 (outputs flagged non-compliant).")
        else:
            tenure_note = ("not matched: no tenure band. Table 11 asks for the same tenure status, "
                           "show it in the PDD with other evidence")
            compliance_issues.append("tenure_not_matched (Table 11)")
    else:
        tenure_note = f"exact match on '{tenure_col}'"
        if tenure_col != "tenure":
            proj_df["tenure"] = proj_df[tenure_col]
            donor_df["tenure"] = donor_df[tenure_col]
    eco_col = detect_col(proj_df, donor_df, ECOREGION_COLUMN_CANDIDATES)
    woody_col = detect_col(proj_df, donor_df, WOODY_COLUMN_CANDIDATES)
    for col, std in [(eco_col, "ecoregion"), (woody_col, "woody_class")]:
        if col and col != std:
            proj_df[std] = proj_df[col]
            donor_df[std] = donor_df[col]
    available = {"texture_class": True, "tenure": tenure_col is not None,
                 "ecoregion": eco_col is not None, "woody_class": woody_col is not None}
    strata_cols = [c for c in m["categorical_exact"] if available.get(c, c in proj_df.columns and c in donor_df.columns)]
    print(f"    Exact strata  : {strata_cols}")
    print(f"    Tenure        : {tenure_note}")
    print(f"    Ecoregion     : {'exact on ' + eco_col if eco_col else 'enforced upstream (donor pool clipped to the L3 ecoregion in GEE)'}")
    print(f"    Woody class   : {'exact on ' + woody_col if woody_col else 'not available — external woody-structure evidence required (§7.3.4.6)'}")

    # ── missing data: complete case (pre-registered) ──
    need = list(dict.fromkeys(covs + list(m.get("pair_tolerances", {}).keys())))
    proj_df = proj_df.dropna(subset=need).reset_index(drop=True)
    donor_df = donor_df.dropna(subset=need).reset_index(drop=True)
    proj_df = drop_invalid_covariate_rows(proj_df, "PROJECT")
    donor_df = drop_invalid_covariate_rows(donor_df, "DONOR")
    if len(proj_df) == 0 or len(donor_df) == 0:
        raise RuntimeError("Empty dataset after complete-case / nodata removal.")
    cap = spec["donor_pool"]["donor_cap_n"]
    if cap is not None and len(donor_df) > int(cap):
        donor_df = stratified_donor_cap(donor_df, cap, "texture_class", int(spec["donor_pool"]["donor_cap_seed"]))
    print(f"    Activity units: {len(proj_df):,} | Donor units: {len(donor_df):,}")

    print("\n[2] Propensity score (logistic regression, IRLS)")
    print(f"    PS covariates : {covs}")
    lp, ld, coef_df, ps_info = fit_propensity(proj_df, donor_df, covs, spec)
    caliper, caliper_rule = resolve_caliper(lp, ld, spec)
    print(f"    converged={ps_info['converged']} iter={ps_info['iterations']} | caliper={caliper:.6f} ({caliper_rule})")

    print(f"\n[3] Matching: {m['algorithm']}")
    pairs, unmatched_df, strata_df = match_on_ps(proj_df, donor_df, lp, ld, caliper, strata_cols, spec, covs)
    if pairs.empty:
        raise RuntimeError("No activity unit matched within the caliper and Table 11 tolerances. "
                           "This is a failed match under the pre-registered specification.")
    matched_df = build_matched_records(pairs, proj_df, donor_df, lp, ld, covs, run_id, strata_cols)

    n_pairs = len(matched_df)
    n_retained = int(matched_df["proj_idx"].nunique())
    n_unique = int(matched_df["donor_idx"].nunique())
    retained_pct = n_retained / max(1, len(proj_df)) * 100
    print(f"    Pairs: {n_pairs:,} | activity retained: {n_retained:,}/{len(proj_df):,} "
          f"({retained_pct:.1f}%) | unique reference px: {n_unique:,}")

    print(f"\n[4] Balance (SMD < {bal['smd_threshold']}) — Activity Area vs weighted Reference Area")
    smd_df = compute_balance(proj_df, donor_df, pairs, covs, float(bal["smd_threshold"]))
    for cov, row in smd_df.iterrows():
        print(f"    {'PASS' if row['passed'] else 'FAIL':4s} {cov:20s}: SMD={row['SMD']:.4f} "
              f"(before {row['SMD_before_matching']:.4f})")
    mand_missing = [c for c in bal["mandatory_continuous"] if c not in smd_df.index]
    smd_ok = bool(smd_df["passed"].all()) and not mand_missing

    print("\n[5] Pre-activity vegetation equivalence (TOST)")
    veg = pre_activity_vegetation_test(proj_df, donor_df, pairs, meta.get("t0_year"), spec)
    if veg.get("tost"):
        t = veg["tost"]
        print(f"    Δ mean NDVI = {veg.get('diff')} | margin ±{veg.get('margin_applied')} | "
              f"90% CI [{t.get('ci_low')}, {t.get('ci_high')}] | p_TOST={t.get('p_tost')} → "
              f"{'EQUIVALENT' if veg['equivalent'] else 'NOT EQUIVALENT'}")
    else:
        print(f"    {veg.get('status')}")

    exact_ok = all(bool(matched_df[c].all()) for c in matched_df.columns if c.endswith("_exact"))
    tol = m.get("pair_tolerances") or {}
    caliper_audit = compute_caliper_audit(matched_df, caliper, tol)
    tol_ok = bool((caliper_audit["passed_n"] == caliper_audit["n"]).all())
    matching_valid = bool(smd_ok and exact_ok and tol_ok and veg.get("equivalent", False))
    if not matching_valid:
        print("    " + "!" * 56)
        print("    MATCHING INVALID under the pre-registered specification.")
        print("    Step 04 will refuse to lock the Reference Area.")
        print("    " + "!" * 56)

    print("\n[6] Plots + saving")
    figs = {
        "smd": plot_smd(smd_df, out_dir, "SMD_lollipop.png",
                        "Covariate balance (STARR §7.3.4.7)", float(bal["smd_threshold"])),
        "propensity": plot_ps_distribution(lp, ld, pairs, out_dir),
        "distances": plot_match_distances(matched_df, caliper, out_dir),
    }
    figs["pairs"] = plot_covariate_pairs(matched_df, smd_df, covs, tol, out_dir)

    spec_file, spec_sha = prereg.freeze_spec(spec, out_dir, run_id, reg_check)
    matched_df.to_parquet(out_dir / "reference_area_pixels.parquet", index=False)
    matched_df.to_csv(out_dir / "reference_area_pixels.csv", index=False)
    unmatched_df.to_csv(out_dir / "unmatched_project_pixels.csv", index=False)
    smd_df.to_csv(out_dir / "SMD_table.csv")
    strata_df.to_csv(out_dir / "strata_summary.csv", index=False)
    strata_df.to_csv(out_dir / "texture_summary.csv", index=False)   # legacy name
    caliper_audit.to_csv(out_dir / "caliper_audit.csv", index=False)
    coef_df.to_csv(out_dir / "propensity_model_coefficients.csv", index=False)
    with open(out_dir / "pre_activity_vegetation_equivalence.json", "w") as f:
        json.dump(veg, f, indent=2, default=str)

    reasons = unmatched_df["reason"].value_counts().to_dict() if not unmatched_df.empty else {}
    summary = {
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "methodology": prereg.METHODOLOGY_REF,
        "matching_method": f"Propensity-score matching (logistic regression, IRLS), {m['algorithm']}: {m['reference']}",
        "specification_file": str(spec_file),
        "specification_sha256": spec_sha,
        "specification_registered_check": reg_check,
        "diagnostic_run": bool(DIAGNOSTIC_RUN),
        "compliance_issues": compliance_issues,
        "ps_model": ps_info,
        "caliper_logit_ps": caliper,
        "caliper_rule": caliper_rule,
        "ratio_k": int(m["ratio_k"]),
        "replacement": bool(m["replacement"]),
        "exact_strata": strata_cols,
        "texture_source": texture_source,
        "tenure_treatment": tenure_note,
        "pair_tolerances": tol,
        "activity_units_n": int(len(proj_df)),
        "donor_units_n": int(len(donor_df)),
        "matched_n": int(n_pairs),
        "activity_units_retained_n": n_retained,
        "activity_units_retained_pct": round(retained_pct, 3),
        "unmatched_project_n": int(len(unmatched_df)),
        "unmatched_reasons": reasons,
        "unique_donor_n": n_unique,
        "SMD_max": float(smd_df["SMD"].max()),
        "SMD_all_passed": smd_ok,
        "mandatory_continuous_missing": mand_missing,
        "categorical_exact_all_passed": exact_ok,
        "table11_tolerances_all_passed": tol_ok,
        "pre_activity_vegetation_equivalent": bool(veg.get("equivalent", False)),
        "pre_activity_vegetation_test": veg,
        "woody_structure_evidence_required": True,
        "matching_valid": matching_valid,
        "failed_match_consequence": spec["failed_match_consequence"],
        "cont_covs": covs,
        "ps_covariates": covs,
        "ndvi_year_cols": meta.get("ndvi_year_cols") or detect_ndvi_year_cols(proj_df.columns),
        "t0_year": meta.get("t0_year"),
        "next_step": "03_STARR_twin_test_selection.py",
    }
    with open(out_dir / "matching_summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    if verbose:
        print(f"\n{'=' * 60}")
        print(f"  Pairs            : {n_pairs:,}")
        print(f"  SMD max          : {smd_df['SMD'].max():.4f}")
        print(f"  NDVI equivalence : {veg.get('equivalent')}")
        print(f"  Matching valid   : {matching_valid}")
        print(f"  Spec sha256      : {spec_sha}")
        print(f"  Output           : {out_dir}")
        print(f"{'=' * 60}")

    ps_model = {"coefficients": dict(zip(coef_df["term"], coef_df["coef_standardised"])),
                "caliper_logit_ps": caliper}
    return matched_df, ps_model, coef_df, smd_df, figs, out_dir


def main():
    run_matching_step()


if __name__ == "__main__":
    main()

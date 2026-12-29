# -*- coding: utf-8 -*-
"""
GS STARR – Track 1 SEMDB | starr_biomass_model.py
Carbon model for the monitoring of the locked Reference Area:
GEDI L4A footprints + GEE Satellite Embedding → AGB at the monitoring dates.

Methodology: GS4GG PAA M400-20 STARR v1.0 (23/12/2026), Annex 1 A1.5,
Annex 10 STARR 2 / 36 / 37, Annex 9 table "Carbon model and baseline rate".

Scope
-----
MONITORING ONLY. Matching, pre-trend tests and the lock (Steps 01-04) are not
touched. The model gives the stock at the previous and current monitoring dates
on the pixels locked by Step 04; Step 05 computes ΔC_ref, UNC_BSL and BR.

Tabular design (cost)
---------------------
Embeddings are never exported as images. Two tables are read from GEE:
  1. GEDI footprints (a random sample per year) + the embedding of the same year;
  2. locked reference pixels and their matched activity pixels + the embedding
     of each monitoring date.
The predicted table is written back to a GeoTIFF on the 30 m pipeline grid, with
nodata outside the locked pixels.

Rules of A1.5 and where they are applied
----------------------------------------
  A1.5.2 frozen model, demonstrated domain   freeze_model(), domain_check()
  A1.5.3 error by vegetation type            error_table()
  A1.5.5 independent validation              split_blocks(): validation blocks are
                                             never used to choose or fit the model
  A1.5.7 bias tested at 95 %, then corrected yearly_bias()
  A1.5.1 / STARR 36 prediction error in SE   model_prediction_se()

GEDI L4A is itself a model. Held-out GEDI footprints show that the map reproduces
GEDI, not that GEDI is right in this landscape: that needs field plots
(field_calibration()). A constant bias cancels in ΔC; a bias that differs between the
two dates, or a slope different from 1, does not.
"""

import copy
import hashlib
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from starr_preregistration import cluster_se_of_weighted_mean

BANDS = [f"A{i:02d}" for i in range(64)]

# ════════════════════════════════════════════════════════════════════════
# SPECIFICATION — fix it before looking at ΔC_ref. PROPOSAL = project choice.
# ════════════════════════════════════════════════════════════════════════
DEFAULT_BIOMASS_SPEC = {
    "spec_version": "starr-biomass-monitoring-1",
    "embedding_collection": "GOOGLE/SATELLITE_EMBEDDING/V1/ANNUAL",
    "gedi_tables": "LARSE/GEDI/GEDI04_A_002",            # VECTOR footprints L4A V2.1, 2019-04 → 2024-11
    "gedi_index": "LARSE/GEDI/GEDI04_A_002_INDEX",      # only lists which of those tables cover the area
    "landcover_image": "ESA/WorldCover/v200/2021",       # only to report errors by class
    "gedi_filters": {
        "l4_quality_flag": 1,
        "degrade_flag": 0,
        # No filter on agbd_se/agbd: the relative SE is highest where biomass is low, so that
        # filter removes the low-biomass shots and biases a non-forest landscape upwards.
    },
    "max_shots_per_year": 15000,          # PROPOSAL: random sample, controls GEE cost
    "support_m": 30,                      # embeddings averaged over 3x3 10 m pixels
    "block_m": 5000,                      # PROPOSAL: spatial block for split, CV, bootstrap
    "validation_fraction": 0.30,          # PROPOSAL: share of blocks held out
    "cv_folds": 5,
    "candidates": ["ridge", "random_forest", "hist_gradient_boosting"],
    "selection_rule": "lowest spatial-CV RMSE on the calibration blocks",
    "n_boot_bias": 1000,
    "n_boot_model": 30,                   # refits of the chosen model
    "n_strata_bias": 5,                   # predicted-AGB classes for the bias standardisation
    "min_validation_shots_per_year": 200,  # PROPOSAL
    "min_field_plots": 15,                # PROPOSAL: per role (calibration / validation)
    "max_excess_outside_domain": 0.05,    # PROPOSAL: above the share of the validation footprints
    "seed": 42,
}


def load_spec(overrides=None):
    spec = copy.deepcopy(DEFAULT_BIOMASS_SPEC)
    for k, v in (overrides or {}).items():
        if k not in spec:
            raise KeyError(f"Unknown biomass specification key: {k}")
        spec[k] = v
    return spec


def spec_sha256(spec):
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()


# ════════════════════════════════════════════════════════════════════════
# GOOGLE EARTH ENGINE
# ════════════════════════════════════════════════════════════════════════

def embedding_image(year, region, spec, crs):
    """Annual embedding averaged on the 30 m support (3x3 window of 10 m pixels)."""
    import ee
    img = (ee.ImageCollection(spec["embedding_collection"])
           .filterDate(f"{year}-01-01", f"{year + 1}-01-01")
           .filterBounds(region).mosaic().select(BANDS)
           .setDefaultProjection(ee.Projection(crs).atScale(10)))
    radius = int(round((spec["support_m"] / 10 - 1) / 2))
    if radius > 0:
        img = img.reduceNeighborhood(ee.Reducer.mean(), ee.Kernel.square(radius, "pixels")).rename(BANDS)
    return img


GEDI_KEEP = ["shot_number", "lon_lowestmode", "lat_lowestmode", "agbd", "agbd_se", "sensitivity",
             "solar_elevation", "beam", "predict_stratum", "landsat_treecover", "leaf_off_flag"]


def gedi_footprints(year, region, spec):
    """Quality-filtered L4A footprints of one calendar year (vector tables)."""
    import ee
    ids = (ee.FeatureCollection(spec["gedi_index"]).filterBounds(region)
           .filter(ee.Filter.gte("time_start", f"{year}-01-01"))
           .filter(ee.Filter.lt("time_start", f"{year + 1}-01-01"))
           .aggregate_array("table_id").getInfo())
    if not ids:
        return None, 0
    other = [i for i in ids if not i.startswith(spec["gedi_tables"] + "/")]
    if other:
        raise ValueError(f"Tables outside {spec['gedi_tables']}: {other[:3]}")
    fc = ee.FeatureCollection([ee.FeatureCollection(i) for i in ids]).flatten().filterBounds(region)
    for field, value in spec["gedi_filters"].items():
        fc = fc.filter(ee.Filter.eq(field, value))
    return fc.filter(ee.Filter.gte("agbd", 0)), len(ids)


def count_gedi(years, region, spec):
    """Shots available per year. Vector query only: no embedding is computed."""
    rows = []
    for y in years:
        fc, n_tables = gedi_footprints(y, region, spec)
        n = int(fc.size().getInfo()) if fc is not None else 0
        rows.append({"year": int(y), "gedi_tables": n_tables, "shots_quality": n,
                     "shots_sampled": min(n, spec["max_shots_per_year"])})
    return pd.DataFrame(rows)


def export_gedi_training(counts, region, spec, crs, folder, prefix):
    """One Drive CSV per year: GEDI attributes + embedding of the SAME year."""
    import ee
    tasks = []
    for r in counts.itertuples():
        if r.shots_quality == 0:
            continue
        fc, _ = gedi_footprints(r.year, region, spec)
        fc = fc.select(GEDI_KEEP)
        if r.shots_quality > spec["max_shots_per_year"]:
            fc = (fc.randomColumn("rnd", spec["seed"])
                  .filter(ee.Filter.lt("rnd", spec["max_shots_per_year"] / r.shots_quality)))
        img = embedding_image(r.year, region, spec, crs).addBands(
            ee.Image(spec["landcover_image"]).select([0], ["landcover"]))
        table = img.sampleRegions(collection=fc, properties=GEDI_KEEP, scale=10,
                                  projection=ee.Projection(crs).atScale(10), tileScale=4,
                                  geometries=False).map(
            lambda f, y=r.year: f.set("year", y))
        task = ee.batch.Export.table.toDrive(
            collection=table, description=f"{prefix}_{r.year}", folder=folder,
            fileNamePrefix=f"{prefix}_{r.year}", fileFormat="CSV",
            selectors=GEDI_KEEP + ["year", "landcover"] + BANDS)
        task.start()
        tasks.append(task)
    return tasks


def sample_embeddings(points, year, spec, crs, cache_dir, tag, chunk=1000, workers=8, retries=4):
    """
    Embedding of `year` at the points (columns pid, lon, lat), read as a table in
    chunks. Finished chunks stay in cache_dir, so an interrupted run resumes. The cache
    key covers coordinates, year and support: different pixels never reuse it.
    """
    import ee
    key = hashlib.sha256(
        pd.util.hash_pandas_object(points[["pid", "lon", "lat"]], index=False).to_numpy().tobytes()
        + json.dumps([year, crs, chunk, spec["support_m"], spec["embedding_collection"]]).encode()
    ).hexdigest()[:12]
    cache = Path(cache_dir) / f"{tag}_{year}_{key}"
    cache.mkdir(parents=True, exist_ok=True)

    def fetch(k):
        out = cache / f"chunk_{k:05d}.parquet"
        if out.exists():
            return pd.read_parquet(out)
        p = points.iloc[k * chunk:(k + 1) * chunk]
        fc = ee.FeatureCollection([
            ee.Feature(ee.Geometry.Point([float(a), float(b)]), {"pid": int(i)})
            for i, a, b in zip(p["pid"], p["lon"], p["lat"])])
        table = embedding_image(year, fc.geometry().bounds(), spec, crs).sampleRegions(
            collection=fc, properties=["pid"], scale=10,
            projection=ee.Projection(crs).atScale(10), geometries=False)
        for attempt in range(retries):
            try:
                df = ee.data.computeFeatures({"expression": table, "fileFormat": "PANDAS_DATAFRAME"})
                break
            except ee.EEException:
                if attempt == retries - 1:
                    raise
                time.sleep(5 * 2 ** attempt)
        df = df[["pid"] + BANDS] if len(df) else pd.DataFrame(columns=["pid"] + BANDS)
        tmp = out.with_suffix(".tmp")
        df.to_parquet(tmp, index=False)
        tmp.replace(out)
        return df

    n = math.ceil(len(points) / chunk)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        parts = list(pool.map(fetch, range(n)))
    got = pd.concat([p for p in parts if len(p)], ignore_index=True)
    got["pid"] = got["pid"].astype(np.int64)
    out = points.merge(got, on="pid", how="left")
    missing = int(out[BANDS].isna().any(axis=1).sum())
    print(f"    {tag} {year}: {len(out):,} pixels, {missing:,} without embedding")
    return out


# ════════════════════════════════════════════════════════════════════════
# TABLES
# ════════════════════════════════════════════════════════════════════════

def locked_pixels(twin_df, kind):
    """
    Unique locked pixels with their matching weight.
    kind = 'ref'  → reference pixels, weight Σ match_weight (as in Step 05)
    kind = 'proj' → matched activity pixels, weight 1
    """
    lon, lat = f"{kind}_lon", f"{kind}_lat"
    df = twin_df[[lon, lat]].astype(float).copy()
    df["weight"] = (pd.to_numeric(twin_df["match_weight"], errors="coerce").fillna(0.0).to_numpy()
                    if kind == "ref" and "match_weight" in twin_df.columns else 1.0)
    df["_a"], df["_b"] = df[lon].round(7), df[lat].round(7)
    out = (df.groupby(["_a", "_b"], sort=False)
           .agg(lon=(lon, "first"), lat=(lat, "first"), weight=("weight", "sum")).reset_index(drop=True))
    if kind == "proj":
        out["weight"] = 1.0
    # Neighbouring pixels in the same GEE request read the same embedding tiles.
    out = out[out["weight"] > 0]
    out = out.iloc[np.lexsort((out["lon"], (out["lon"] / 0.1).round(), (out["lat"] / 0.1).round()))]
    out = out.reset_index(drop=True)
    out.insert(0, "pid", np.arange(len(out), dtype=np.int64))
    return out


def add_blocks(df, crs, block_m, lon="lon", lat="lat"):
    """Block id on the projected grid: the same block for GEDI, plots and pixels."""
    from pyproj import Transformer
    x, y = Transformer.from_crs("EPSG:4326", crs, always_xy=True).transform(
        df[lon].to_numpy(float), df[lat].to_numpy(float))
    out = df.copy()
    out["x"], out["y"] = x, y
    out["block"] = [f"{int(a)}_{int(b)}" for a, b in zip(np.floor(np.asarray(x) / block_m),
                                                         np.floor(np.asarray(y) / block_m))]
    return out


def read_gedi_tables(folder, prefix, crs, spec):
    files = sorted(Path(folder).glob(f"{prefix}_[0-9][0-9][0-9][0-9]*.csv"))
    if not files:
        raise FileNotFoundError(f"No {prefix}_YYYY.csv in {folder}: run the GEDI export first.")
    df = pd.concat([pd.read_csv(f, dtype={"shot_number": str}) for f in files], ignore_index=True)
    n0 = len(df)
    df = df.drop_duplicates("shot_number").dropna(subset=["agbd"] + BANDS)
    df = df.rename(columns={"lon_lowestmode": "lon", "lat_lowestmode": "lat"}).reset_index(drop=True)
    print(f"GEDI table: {len(df):,} footprints of {n0:,} rows, years {sorted(df['year'].unique())}")
    return add_blocks(df, crs, spec["block_m"])


def split_blocks(df, spec):
    """Whole blocks go to calibration or to independent validation (A1.5.5)."""
    blocks = np.sort(df["block"].unique())
    rng = np.random.default_rng(spec["seed"])
    n_val = int(round(len(blocks) * spec["validation_fraction"]))
    if n_val < 2 or len(blocks) - n_val < spec["cv_folds"]:
        raise ValueError(f"Too few spatial blocks ({len(blocks)}) for the split and the CV.")
    val = set(rng.choice(blocks, n_val, replace=False))
    out = df.copy()
    out["role"] = np.where(out["block"].isin(val), "validation", "calibration")
    return out


# ════════════════════════════════════════════════════════════════════════
# MODEL
# ════════════════════════════════════════════════════════════════════════

def make_model(name, seed):
    if name == "ridge":
        from sklearn.linear_model import RidgeCV
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-2, 4, 13)))
    if name == "random_forest":
        from sklearn.ensemble import RandomForestRegressor
        return RandomForestRegressor(n_estimators=300, min_samples_leaf=5, max_features=0.33,
                                     n_jobs=-1, random_state=seed)
    if name == "hist_gradient_boosting":
        from sklearn.ensemble import HistGradientBoostingRegressor
        return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, min_samples_leaf=40,
                                             l2_regularization=1.0, random_state=seed)
    raise ValueError(f"Unknown model: {name}")


def predict(model, df):
    """Predicted AGB (Mg/ha); NaN where the embedding is missing."""
    X = df[BANDS].to_numpy(np.float64)
    ok = np.isfinite(X).all(axis=1)
    out = np.full(len(df), np.nan)
    if ok.any():
        out[ok] = model.predict(X[ok])
    return out


def metrics(obs, pred, blocks):
    """n, bias (pred − obs) with block-clustered SE and 95 % CI, MAE, RMSE, rRMSE, R²."""
    obs, pred = np.asarray(obs, float), np.asarray(pred, float)
    e = pred - obs
    bias, se, g = cluster_se_of_weighted_mean(e, None, np.asarray(blocks))
    t = float(stats.t.ppf(0.975, g - 1)) if g > 1 else np.nan
    sst = float(np.sum((obs - obs.mean()) ** 2))
    rmse = float(np.sqrt(np.mean(e ** 2)))
    return {"n": int(len(e)), "n_blocks": int(g), "mean_obs": float(obs.mean()), "bias": bias,
            "bias_se": se, "bias_ci95_low": bias - t * se, "bias_ci95_high": bias + t * se,
            "bias_significant_95": bool(abs(bias) > t * se) if np.isfinite(se) else None,
            "MAE": float(np.mean(np.abs(e))), "RMSE": rmse,
            "rRMSE_pct": 100 * rmse / obs.mean() if obs.mean() > 0 else np.nan,
            "R2": 1 - float(np.sum(e ** 2)) / sst if sst > 0 else np.nan}


def select_model(cal, spec):
    """Spatial-block CV on the calibration blocks. Returns (name, table, out-of-fold predictions)."""
    from sklearn.model_selection import GroupKFold
    rows, oof = [], {}
    y = cal["agbd"].to_numpy(float)
    for name in spec["candidates"]:
        p = np.full(len(cal), np.nan)
        for tr, te in GroupKFold(spec["cv_folds"]).split(cal, groups=cal["block"]):
            p[te] = predict(make_model(name, spec["seed"]).fit(cal.iloc[tr][BANDS].to_numpy(float), y[tr]),
                            cal.iloc[te])
        oof[name] = p
        rows.append({"model": name, **metrics(y, p, cal["block"])})
    table = pd.DataFrame(rows).sort_values("RMSE").reset_index(drop=True)
    best = table.loc[0, "model"]
    return best, table, oof[best]


def leave_one_year_out(cal, name, spec):
    """Error on a year never seen: the test of the transfer in time."""
    rows = []
    for y in sorted(cal["year"].unique()):
        tr, te = cal[cal["year"] != y], cal[cal["year"] == y]
        if len(te) < 30 or len(tr) < 100:
            continue
        # The held-out year is also predicted on blocks not used in training.
        rng = np.random.default_rng(spec["seed"])
        blocks = np.sort(cal["block"].unique())
        fold = dict(zip(blocks, rng.integers(0, 2, len(blocks))))
        p = np.full(len(te), np.nan)
        for k in (0, 1):
            a, b = tr[tr["block"].map(fold) != k], (te["block"].map(fold) == k).to_numpy()
            if b.any() and len(a):
                m = make_model(name, spec["seed"]).fit(a[BANDS].to_numpy(float), a["agbd"].to_numpy(float))
                p[b] = predict(m, te[b])
        rows.append({"held_out_year": int(y), **metrics(te["agbd"], p, te["block"])})
    return pd.DataFrame(rows)


def error_table(val, pred, by, labels=None):
    """Validation error by class (A1.5.3: vegetation type or structural class)."""
    rows = []
    g = pd.Series(np.asarray(by), index=val.index)
    for k in sorted(g.dropna().unique(), key=str):
        m = (g == k).to_numpy()
        if m.sum() >= 10:
            rows.append({"class": (labels or {}).get(k, k),
                         **metrics(val.loc[m, "agbd"], np.asarray(pred)[m], val.loc[m, "block"])})
    return pd.DataFrame(rows)


def prediction_interval_coverage(cal_obs, cal_oof, val_obs, val_pred, level=0.95):
    """Half-width from the CV residuals; share of validation footprints it contains."""
    r = np.sort(np.abs(np.asarray(cal_obs, float) - np.asarray(cal_oof, float)))
    q = float(r[min(len(r) - 1, math.ceil((len(r) + 1) * level) - 1)])
    inside = np.abs(np.asarray(val_obs, float) - np.asarray(val_pred, float)) <= q
    return {"nominal": level, "half_width_Mg_ha": q, "coverage_validation": float(inside.mean())}


def freeze_model(model, name, spec, out_dir):
    """Model and specification on disk with their SHA-256 (A1.5.2)."""
    import joblib
    import sklearn
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    f = out_dir / "carbon_model.joblib"
    joblib.dump(model, f)
    rec = {"model": name, "model_sha256": hashlib.sha256(f.read_bytes()).hexdigest(),
           "specification": spec, "specification_sha256": spec_sha256(spec),
           "sklearn_version": sklearn.__version__,
           "frozen_utc": datetime.now(timezone.utc).isoformat()}
    (out_dir / "carbon_model_specification.json").write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return rec


def domain_check(cal, val, pixels, spec):
    """
    Area of applicability in embedding space. The threshold is the upper whisker
    (Q3 + 1.5 IQR) of the validation → calibration nearest-neighbour distances.
    """
    from sklearn.neighbors import NearestNeighbors
    nn = NearestNeighbors(n_neighbors=1).fit(cal[BANDS].to_numpy(float))
    dv = nn.kneighbors(val[BANDS].to_numpy(float))[0][:, 0]
    q1, q3 = np.percentile(dv, [25, 75])
    thr = float(q3 + 1.5 * (q3 - q1))
    X = pixels[BANDS].to_numpy(float)
    ok = np.isfinite(X).all(axis=1)
    d = np.full(len(pixels), np.nan)
    if ok.any():
        d[ok] = nn.kneighbors(X[ok])[0][:, 0]
    w = pixels["weight"].to_numpy(float)
    outside = ~(d <= thr)
    return outside, {"threshold": thr, "weighted_fraction_outside": float(w[outside].sum() / w.sum()),
                     "validation_fraction_outside": float((dv > thr).mean())}


# ════════════════════════════════════════════════════════════════════════
# BIAS AND PREDICTION ERROR
# ════════════════════════════════════════════════════════════════════════

def yearly_bias(val, val_pred, ref_pred, ref_weight, years, spec):
    """
    Bias of the two monitoring dates from the validation blocks (A1.5.7, STARR 2).

    The footprints cover the whole host region, the baseline only the locked pixels.
    Residuals are averaged by class of predicted AGB and weighted by the share of each
    class among the locked reference pixels at that date. SE and the covariance between
    dates come from a bootstrap of the validation blocks.

    A date with too few validation shots cannot be tested: its bias is taken as the
    mean of the other years and its SE includes the spread between years.
    """
    v = pd.DataFrame({"year": val["year"].to_numpy(), "block": val["block"].to_numpy(),
                      "p": np.asarray(val_pred, float)})
    v["e"] = v["p"] - val["agbd"].to_numpy(float)
    y0, y1 = years
    pooled_ref = np.concatenate([ref_pred[y0], ref_pred[y1]])
    pooled_ref = pooled_ref[np.isfinite(pooled_ref)]
    edges = np.unique(np.quantile(pooled_ref, np.linspace(0, 1, spec["n_strata_bias"] + 1))[1:-1])
    K = len(edges) + 1
    v["s"] = np.digitize(v["p"], edges)

    def shares(year):
        p, w = ref_pred[year], ref_weight * np.isfinite(ref_pred[year])
        s = np.digitize(np.nan_to_num(p), edges)
        return np.bincount(s, weights=w, minlength=K) / w.sum()

    blocks, inv = np.unique(v["block"], return_inverse=True)
    G = len(blocks)
    all_years = sorted(v["year"].unique())
    # Sums of residuals and counts per (block, class), one matrix per year.
    E, N = {}, {}
    for y in all_years:
        m = (v["year"] == y).to_numpy()
        idx = inv[m] * K + v["s"].to_numpy()[m]
        E[y] = np.bincount(idx, weights=v["e"].to_numpy()[m], minlength=G * K).reshape(G, K)
        N[y] = np.bincount(idx, minlength=G * K).reshape(G, K).astype(float)

    def standardised(mult, year, share_year):
        e, n = mult @ E[year], mult @ N[year]
        ok = n > 0
        sh = shares_by_year[share_year] * ok
        return float(np.sum(sh[ok] * e[ok] / n[ok]) / sh.sum()) if sh.sum() > 0 else np.nan

    shares_by_year = {y: shares(y) for y in years}
    usable = [y for y in all_years if N[y].sum() >= spec["min_validation_shots_per_year"]]
    if not usable:
        raise ValueError("No year has enough validation footprints to estimate the bias.")

    def estimate(mult):
        return [standardised(mult, y, y) if y in usable
                else float(np.nanmean([standardised(mult, u, y) for u in usable])) for y in years]

    point = estimate(np.ones(G))
    rng = np.random.default_rng(spec["seed"])
    boot = np.array([estimate(np.bincount(rng.integers(0, G, G), minlength=G).astype(float))
                     for _ in range(spec["n_boot_bias"])])
    se = np.nanstd(boot, axis=0, ddof=1)
    se_diff = float(np.nanstd(boot[:, 1] - boot[:, 0], ddof=1))

    extra = [0.0, 0.0]
    untested = [y for y in years if y not in usable]
    if untested:
        if len(usable) < 2:
            raise ValueError(f"Bias of {untested} not testable and only one usable year: no error of the "
                             "transfer in time can be estimated.")
        for i, y in enumerate(years):
            if y in untested:
                b = [standardised(np.ones(G), u, y) for u in usable]
                extra[i] = float(np.std(b, ddof=1) * math.sqrt(1 + 1 / len(b)))
    se = [math.sqrt(s ** 2 + x ** 2) for s, x in zip(se, extra)]
    se_diff = math.sqrt(se_diff ** 2 + extra[0] ** 2 + extra[1] ** 2)

    t = float(stats.t.ppf(0.975, G - 1))
    signif = [bool(abs(b) > t * s) for b, s in zip(point, se)]
    diff = point[1] - point[0]
    apply = any(signif) or abs(diff) > t * se_diff
    return {
        "years": [int(y) for y in years], "bias_Mg_ha": point, "bias_se_Mg_ha": se,
        "bias_ci95_Mg_ha": [[b - t * s, b + t * s] for b, s in zip(point, se)],
        "significant_95": signif,
        "bias_change_Mg_ha": diff, "bias_change_se_Mg_ha": se_diff,
        "bias_change_significant_95": bool(abs(diff) > t * se_diff),
        "correction_applied": bool(apply),
        "correction_Mg_ha": [float(b) for b in point] if apply else [0.0, 0.0],
        "years_not_testable": [int(y) for y in untested], "n_validation_blocks": int(G),
        "rule": "A1.5.7: when a bias differs from zero at 95 %, both dates are corrected by their own bias",
    }


def variance_components(resid, blocks):
    """Between-block and within-block variance of the residuals (one-way ANOVA)."""
    r = np.asarray(resid, float)
    _, inv = np.unique(np.asarray(blocks), return_inverse=True)
    n = np.bincount(inv).astype(float)
    G, N = len(n), n.sum()
    m = np.bincount(inv, weights=r) / n
    msw = float(np.sum((r - m[inv]) ** 2) / (N - G)) if N > G else 0.0
    msb = float(np.sum(n * (m - r.mean()) ** 2) / (G - 1))
    n0 = (N - np.sum(n ** 2) / N) / (G - 1)
    return max(0.0, (msb - msw) / n0), msw


def model_prediction_se(cal, name, spec, val_resid, val_blocks, ref_embed, ref_weight, ref_blocks,
                        years, bias, slope=1.0, slope_se=0.0, n_boot=None):
    """
    SE of the mean ΔAGB of the locked reference pixels due to the model (Mg/ha over the period).
      bias change  uncertainty of the difference in bias between the two dates
      training     spread of the mean ΔAGB when the model is refitted on resampled blocks
      residual     error left on the pixels, correlated inside a block, independent between
                   dates (conservative: a persistent error would cancel in ΔC)
      slope        uncertainty of the field calibration slope
    """
    y0, y1 = years
    ok = np.isfinite(ref_embed[y0][BANDS].to_numpy(float)).all(1) & \
        np.isfinite(ref_embed[y1][BANDS].to_numpy(float)).all(1)
    w = np.asarray(ref_weight, float) * ok
    W = w.sum()

    rng = np.random.default_rng(spec["seed"] + 1)
    groups = {b: g for b, g in cal.groupby("block").indices.items()}
    keys = np.array(sorted(groups))
    X, y = cal[BANDS].to_numpy(float), cal["agbd"].to_numpy(float)
    deltas = []
    for b in range(spec["n_boot_model"] if n_boot is None else n_boot):
        idx = np.concatenate([groups[k] for k in rng.choice(keys, len(keys))])
        m = make_model(name, spec["seed"] + b + 1).fit(X[idx], y[idx])
        d = predict(m, ref_embed[y1]) - predict(m, ref_embed[y0])
        deltas.append(float(np.sum(w[ok] * d[ok]) / W))
    se_train = float(np.std(deltas, ddof=1))

    s2b, s2w = variance_components(val_resid, val_blocks)
    _, inv = np.unique(np.asarray(ref_blocks), return_inverse=True)
    wb = np.bincount(inv, weights=w)
    var_mean = s2b * float(np.sum(wb ** 2)) / W ** 2 + s2w * float(np.sum(w ** 2)) / W ** 2
    se_resid = math.sqrt(2.0 * var_mean)

    se_bias = float(bias["bias_change_se_Mg_ha"])
    mean_delta = float(np.mean(deltas))
    parts = {"bias_change": abs(slope) * se_bias, "training": abs(slope) * se_train,
             "residual": abs(slope) * se_resid, "calibration_slope": abs(mean_delta) * slope_se}
    return {"components_Mg_ha": parts,
            "se_mean_deltaAGB_Mg_ha": math.sqrt(sum(v ** 2 for v in parts.values())),
            "residual_sd_between_blocks": math.sqrt(s2b), "residual_sd_within_block": math.sqrt(s2w),
            "effective_reference_blocks": float(W ** 2 / np.sum(wb ** 2))}


def field_calibration(plots, spec):
    """
    Calibration on field plots. Required columns: role ('calibration' | 'validation'),
    agb_Mg_ha (plot AGB from the allometric equation), pred_Mg_ha (map at the plot
    year, after the yearly bias correction), block.

    AGB = a + b · map, fitted on the calibration plots (heteroscedasticity-robust SE).
    `a` cancels in ΔC; `b` rescales it. The bias is then tested on the validation plots.
    """
    c, v = plots[plots["role"] == "calibration"], plots[plots["role"] == "validation"]
    if min(len(c), len(v)) < spec["min_field_plots"]:
        raise ValueError(f"At least {spec['min_field_plots']} calibration and validation plots are required "
                         f"(got {len(c)} and {len(v)}).")
    if set(c["block"]) & set(v["block"]):
        raise ValueError("Calibration and validation plots share spatial blocks: they are not independent.")
    x, y = c["pred_Mg_ha"].to_numpy(float), c["agb_Mg_ha"].to_numpy(float)
    X = np.column_stack([np.ones(len(x)), x])
    XtX = np.linalg.inv(X.T @ X)
    beta = XtX @ X.T @ y
    e = y - X @ beta
    cov = XtX @ (X.T * e ** 2) @ X @ XtX * len(x) / (len(x) - 2)
    return {"intercept": float(beta[0]), "slope": float(beta[1]), "slope_se": float(math.sqrt(cov[1, 1])),
            "n_calibration": len(c),
            "validation": metrics(v["agb_Mg_ha"], beta[0] + beta[1] * v["pred_Mg_ha"], v["block"])}


# ════════════════════════════════════════════════════════════════════════
# RASTER AND HAND-OFF TO STEP 05
# ════════════════════════════════════════════════════════════════════════

def write_raster(points, values, path, crs, res=30.0, nodata=-9999.0, description="AGB_Mg_ha"):
    """
    Table → GeoTIFF on the 30 m grid of the pipeline. The grid origin comes from the
    pixel centres; the function stops when the centres are not on one 30 m lattice.
    """
    import rasterio
    from rasterio.transform import from_origin
    x, y = points["x"].to_numpy(float), points["y"].to_numpy(float)
    x0, y1 = x.min() - res / 2, y.max() + res / 2
    c, r = (x - x0) / res - 0.5, (y1 - y) / res - 0.5
    col, row = np.rint(c).astype(int), np.rint(r).astype(int)
    off = max(np.abs(c - col).max(), np.abs(r - row).max()) * res
    if off > 1.0:
        raise ValueError(f"Pixel centres are off the {res:g} m grid by up to {off:.1f} m: wrong CRS?")
    if len(np.unique(row.astype(np.int64) * (col.max() + 1) + col)) != len(points):
        raise ValueError("Two pixels fall in the same raster cell.")
    a = np.full((row.max() + 1, col.max() + 1), nodata, np.float32)
    v = np.asarray(values, float)
    a[row, col] = np.where(np.isfinite(v), v, nodata)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(path, "w", driver="GTiff", height=a.shape[0], width=a.shape[1], count=1,
                       dtype="float32", crs=crs, transform=from_origin(x0, y1, res, res), nodata=nodata,
                       compress="deflate", tiled=True) as dst:
        dst.write(a, 1)
        dst.set_band_description(1, description)
    return path


def step05_carbon_model(name, val_metrics, bias, se, delta_years, carbon_fraction, root_shoot,
                        field=None, frozen=None):
    """carbon_model argument of Step 05, in tC/ha and tC/ha/yr."""
    k = carbon_fraction * (1.0 + root_shoot)
    return {
        "name": f"GEDI L4A V2.1 + Satellite Embedding V1, {name}",
        "independent_validation_reference": (
            f"{field['validation']['n']} field plots" if field else
            f"{val_metrics['n']} GEDI L4A footprints in {val_metrics['n_blocks']} held-out blocks "
            "(no field plots)"),
        # Already applied date by date in the rasters: Step 05 must not subtract it again.
        "bias_tC_ha": None, "bias_se_tC_ha": None,
        "rmse_tC_ha": (field["validation"]["RMSE"] if field else val_metrics["RMSE"]) * k,
        "prediction_se_rate_tC_ha_yr": se["se_mean_deltaAGB_Mg_ha"] * k / delta_years,
        "bias_correction_in_rasters": bias,
        "field_calibration": field,
        "prediction_se_components": se,
        "agb_to_carbon": k,
        "model_sha256": (frozen or {}).get("model_sha256"),
        "specification_sha256": (frozen or {}).get("specification_sha256"),
    }

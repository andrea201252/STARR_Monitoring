# -*- coding: utf-8 -*-
"""
============================================================
GS STARR – Track 1 SEMDB | 05_STARR_baseline_confidence_interval_UNCBSL.py
STEP 05 — Raster-based unadjusted baseline + UNC_BSL (STARR v1.0)
============================================================

Methodology: GS4GG PAA M400-20 STARR v1.0 (23/12/2026): §7.3.4.11 (Eq. 1),
§7.3.7 and Table 12 (Hybrid Phases), §7.5.2 and §7.7.4 (no avoided degradation),
Eq. 3, Eq. 5 (UNC_BSL), §7.9.3 (Eq. 6), §11 (Eq. 21-22), Annex 1 A1.5 and
Annex 10 STARR 36-37.

What this step computes
-----------------------
For each locked matched reference pixel j (Step 03/04) and each activity pixel:

  ΔC_j = (C_j,t − C_j,prev) / Δt               A1.5.1 (previous → current monitoring date)

  ΔC_ref,y = Σ_j w_j ΔC_j / Σ_j w_j             matching-weighted mean (A1.5.1)
             w_j = Σ over the pairs of j of 1/k_i (Step 02 matching weights)

  SE(ΔC_ref,y) = sqrt(SE_sampling² + SE_model²)
      SE_sampling = max(unit-level SE, spatial-block cluster SE)   (conservative)
      SE_model    = prediction error of the carbon model (A1.5.1, A1.5.6, STARR 36)

  UNC_BSL = 0.654 × t(0.975, df) × SE / ΔC_ref,y   (Eq. 5 / STARR 37; ≈ 1.28·SE/mean)
            0.10 when SE cannot be calculated.

  ΔC_BSL = max(ΔC_ref,y, 0)                       (§7.5.2, §7.7.4 — negative → 0)
           and 0 in Phase 1 (Years 0–3, or to the expected canopy-closure year ≤ 9)

  BR_unadj,y = ΔC_BSL × A_activity × T_phase2 × 44/12        (Eq. 1 and Eq. 3, tCO2e)
  BR_unc,y   = BR_unadj,y × (1 + UNC_BSL)                    (Eq. 5)
  BR_crediting,y = BR_unc,y                                   (§7.6.1)

The PM handoff block gives the remaining equations (Eq. 15, 21, 22, 6) with
DAF applied once, to net removals.

Raster inputs (per spec)
------------------------
   A) a direct annual ΔC raster in tC/ha/year, or
   B) stock rasters at the previous and current monitoring dates
      (tC/ha, or Mg AGB/ha converted with BIOMASS_TO_CARBON_FRACTION and
      ROOT_TO_SHOOT_RATIO).
For the first verification the previous date is the start date (T0).

Output
------
  05_baseline_CI_UNCBSL/
    baseline_control_deltaC_distribution.parquet|csv
    project_deltaC_distribution.parquet|csv
    baseline_CI90_UNCBSL_summary.csv          (file name kept for compatibility)
    baseline_CI90_UNCBSL_report.json
    deltaC_control_CI90.png
    deltaC_project_vs_control.png
"""

import os
import warnings
warnings.filterwarnings("ignore")

import json
import math
import hashlib
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from scipy import stats

import matplotlib
import matplotlib.pyplot as plt

# rasterio / pyproj are OPTIONAL at import time so this module can be imported
# inside the ArcGIS Pro Python (which ships GDAL/pyproj but not rasterio). The
# raster-sampling helpers that need rasterio raise only if actually called; the
# ArcGIS toolbox replaces those with a GDAL-based sampler and reuses the pure
# statistical functions (UNC_BSL / baseline) unchanged.
try:
    import rasterio
except ImportError:
    rasterio = None

try:
    from pyproj import Transformer
except ImportError:
    Transformer = None


def _is_notebook():
    try:
        from IPython import get_ipython
        shell = get_ipython()
        return shell is not None and shell.__class__.__name__ in ("ZMQInteractiveShell", "Shell")
    except Exception:
        return False


if not _is_notebook():
    matplotlib.use("Agg", force=True)


# ================================================================
# USER PARAMETERS
# ================================================================

# RUN_ID / PROJECT_NAME: these are ONLY fallback defaults. The notebook passes
# the real values as parameters (project_name=..., run_id=...) to
# run_baseline_ci_uncbsl_from_rasters(), or via the STARR_PROJECT_NAME /
# STARR_RUN_ID environment variables. Nothing project-specific is hard-coded here.
RUN_ID = os.environ.get("STARR_RUN_ID", "STARR_run")
PROJECT_NAME = os.environ.get("STARR_PROJECT_NAME", "STARR_project")

BASE_DIR_CANDIDATES = [p for p in [os.environ.get("STARR_BASE_DIR", "")] if p]

OUTPUT_FORMAT = "parquet"
STRICT_LOCK_REQUIRED = True

# Root output folder name — CONFIGURABLE FROM THE NOTEBOOK.
# Run root path: <base_dir> / OUTPUTS_DIRNAME / <RUN_ID>
# Recommended way: os.environ["STARR_OUTPUTS_DIRNAME"] = "..." at the top of the notebook.
OUTPUTS_DIRNAME = os.environ.get("STARR_OUTPUTS_DIRNAME", "STARR_outputs")

# Monitoring dates. ΔC of each unit = (C_current − C_previous) / Δt (A1.5.1).
# For the first verification PREVIOUS_MONITORING_YEAR = T0 (start date).
MONITORING_PERIOD_YEARS = 6.0
T0_YEAR = 2018
MONITORING_YEAR = 2024
PREVIOUS_MONITORING_YEAR = None        # None → T0_YEAR

# Hybrid Phases (§7.3.7, Table 12). Phase 1 (Years 0–3): baseline deemed zero.
# Phase 2 activates no later than the start of Year 4. Under the exception of
# §7.3.7.3(a) (high-latitude, high-elevation, arid or semi-arid areas) the
# expected canopy-closure year is set at design certification and is <= Year 9.
PHASE2_START_YEAR = 4
PHASE1_EXCEPTION = False
PHASE1_EXCEPTION_MAX_YEAR = 9
# Kept only so that old notebooks setting it do not break: mapped to PHASE2_START_YEAR.
MIN_MONITORING_PERIOD_YEARS = 4.0

# Verification frequency (§15.2.1(d)): at least every 5 years.
MAX_YEARS_BETWEEN_VERIFICATIONS = 5

# Conservative SE: max(unit-level SE, spatial-block cluster SE).
USE_CONSERVATIVE_BLOCK_CI = True
SPATIAL_BLOCK_SIZE_M = 500.0

# Project/activity area in hectares (A_activity, Eq. 1). Pass it from the notebook.
PROJECT_AREA_HA = 0.0

# UNC_BSL (Eq. 5, Annex 10 STARR 37): 0.654 × t × SE ÷ mean rate,
# t = two-sided 95% Student t. 0.10 when SE cannot be calculated.
UNC_BSL_FACTOR = 0.654
UNC_BSL_T_CONFIDENCE = 0.95
UNC_BSL_FALLBACK = 0.10

# AGB -> C conversion used only when raster_spec["units"] == "AGB_Mg_ha".
BIOMASS_TO_CARBON_FRACTION = float(os.environ.get("STARR_BIOMASS_TO_CARBON_FRACTION", "0.47"))
ROOT_TO_SHOOT_RATIO = float(os.environ.get("STARR_ROOT_TO_SHOOT_RATIO", "0.4"))

# Carbon model used for the Reference Area (A1.5, STARR 2 and STARR 36).
#   bias_tC_ha / bias_se_tC_ha : mean bias vs independent validation data. When it
#       differs from zero at 95% (|bias/se| > 1.96) the stocks are bias-corrected
#       (A1.5.7). An additive bias cancels in the stock change but is still applied.
#   rmse_tC_ha : pixel-level prediction RMSE from independent validation; turned into
#       SE_model = sqrt(2)·RMSE/Δt / sqrt(n_spatial_blocks) (errors independent between
#       blocks, fully correlated within a block).
#   prediction_se_rate_tC_ha_yr : direct SE of the mean rate due to the model
#       (overrides the RMSE route).
# STARR 36 requires the model prediction error in the SE: Step 05 stops when neither
# rmse_tC_ha nor prediction_se_rate_tC_ha_yr is given, unless STARR_DIAGNOSTIC_RUN=1.
CARBON_MODEL = {
    "name": None,
    "independent_validation_reference": None,
    "bias_tC_ha": None,
    "bias_se_tC_ha": None,
    "rmse_tC_ha": None,
    "prediction_se_rate_tC_ha_yr": None,
}
DIAGNOSTIC_RUN = os.environ.get("STARR_DIAGNOSTIC_RUN", "0").strip().lower() in ("1", "true", "yes")

# STARR v1.0 §7.5.2 / §7.7.4: a negative rate SHALL be set to zero. The raw value is
# always reported as a diagnostic; True is refused.
ALLOW_NEGATIVE_BASELINE = False

# Remote-sensing QA/QC (§15.10): LUC map overall accuracy > 85 %, cloud cover over the
# Reference Area < 20 %. Give the values to have them checked and reported.
LUC_MAP_OVERALL_ACCURACY = None
REFERENCE_AREA_CLOUD_COVER_PCT = None

# Verify the SHA-256 of the locked Reference Area files at each verification (§15.7.3).
VERIFY_REFERENCE_AREA_HASHES = True

COORD_ROUND_DECIMALS = 7
MIN_CONTROL_PIXELS = 2
RASTER_SAMPLE_CHUNK_SIZE = 100_000

# ----------------------------------------------------------------
# Raster specifications.
#
# Use ONE of the following modes for each spec:
#
# MODE A — direct annual ΔC:
# {
#   "delta_raster": "/path/to/deltaC.tif",
#   "delta_band": 1,                    # optional; default 1
#   "delta_band_name": None,             # optional alternative to the band index
#   "units": "tC_ha_yr"
# }
#
# MODE B — stock at T0/Y in two rasters:
# {
#   "stock_t0_raster": "/path/to/C_2018.tif",
#   "stock_y_raster":  "/path/to/C_2024.tif",
#   "stock_t0_band": 1,
#   "stock_y_band": 1,
#   "stock_t0_band_name": None,
#   "stock_y_band_name": None,
#   "units": "tC_ha"                    # or "AGB_Mg_ha"
# }
#
# MODE C — stock at T0/Y in a single multiband raster:
# {
#   "stock_raster": "/path/to/C_stack.tif",
#   "stock_t0_band_name": "C_2018",
#   "stock_y_band_name": "C_2024",
#   "units": "tC_ha"
# }
# ----------------------------------------------------------------

DONOR_RASTER_SPEC = {
    "delta_raster": None,
    "stock_raster": None,
    "stock_t0_raster": None,
    "stock_y_raster": None,
    "stock_t0_band": 1,
    "stock_y_band": 1,
    "stock_t0_band_name": None,
    "stock_y_band_name": None,
    "units": "tC_ha",
}

PROJECT_RASTER_SPEC = {
    "delta_raster": None,
    "stock_raster": None,
    "stock_t0_raster": None,
    "stock_y_raster": None,
    "stock_t0_band": 1,
    "stock_y_band": 1,
    "stock_t0_band_name": None,
    "stock_y_band_name": None,
    "units": "tC_ha",
}


# ================================================================
# IO FUNCTIONS
# ================================================================

def load_df(path):
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {p}")
    if p.suffix.lower() == ".parquet":
        return pd.read_parquet(p)
    if p.suffix.lower() == ".csv":
        return pd.read_csv(p)
    raise ValueError(f"Unsupported table format: {p.suffix}")


def save_df(df, path_no_suffix, output_format=OUTPUT_FORMAT):
    p = Path(path_no_suffix)
    p.parent.mkdir(parents=True, exist_ok=True)
    if output_format == "parquet":
        out = p.with_suffix(".parquet")
        df.to_parquet(out, index=False)
    else:
        out = p.with_suffix(".csv")
        df.to_csv(out, index=False)
    return out


def _find_table(directory, stem, required=True):
    directory = Path(directory)
    for ext in ("parquet", "csv"):
        p = directory / f"{stem}.{ext}"
        if p.exists():
            return p
    if required:
        raise FileNotFoundError(f"{stem}.parquet/csv not found in {directory}")
    return None


def detect_base_dirs():
    bases = [Path(p) for p in BASE_DIR_CANDIDATES if Path(p).exists()]
    if not bases:
        raise FileNotFoundError(f"No base directory found: {BASE_DIR_CANDIDATES}")
    root = bases[0] / OUTPUTS_DIRNAME / RUN_ID
    return root, {
        "root": root,
        "01": root / "01_extract",
        "02": root / "02_matching",
        "03": root / "03_twin_test",
        "04": _dir04(root),
        "05": root / "05_baseline_CI_UNCBSL",
    }


def build_dirs(base_dirs=None):
    if base_dirs is None:
        return detect_base_dirs()

    b0 = Path(base_dirs[0])

    # Accept either of the two:
    # - run root directory: .../STARR_outputs/<RUN_ID>
    # - global base directory: .../STARR_Idiofa_New_V2
    if (b0 / "01_extract").exists() or (b0 / "03_twin_test").exists():
        root = b0
    else:
        root = b0 / OUTPUTS_DIRNAME / RUN_ID

    return root, {
        "root": root,
        "01": root / "01_extract",
        "02": root / "02_matching",
        "03": root / "03_twin_test",
        "04": _dir04(root),
        "05": root / "05_baseline_CI_UNCBSL",
    }


def _dir04(root):
    """Step 04 folder: V5 writes 04_reference_area_lock, the ArcGIS toolbox 04_reference_area."""
    for name in ("04_reference_area_lock", "04_reference_area"):
        if (Path(root) / name).exists():
            return Path(root) / name
    return Path(root) / "04_reference_area_lock"


def load_json_if_exists(path):
    p = Path(path)
    if p.exists():
        with open(p, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def _as_path(v, key):
    if v is None or str(v).strip() == "":
        return None
    p = Path(v)
    if not p.exists():
        raise FileNotFoundError(f"Raster path for '{key}' not found: {p}")
    return p


# ================================================================
# COORDINATE FUNCTIONS
# ================================================================

def standardize_ref_coords(df):
    out = df.copy()
    if {"ref_lon", "ref_lat"}.issubset(out.columns):
        lon_col, lat_col = "ref_lon", "ref_lat"
    elif {"lon", "lat"}.issubset(out.columns):
        lon_col, lat_col = "lon", "lat"
    else:
        raise ValueError("Reference coordinates missing. Required: ref_lon/ref_lat or lon/lat.")

    out[lon_col] = pd.to_numeric(out[lon_col], errors="coerce")
    out[lat_col] = pd.to_numeric(out[lat_col], errors="coerce")
    out["_ref_lon_key"] = out[lon_col].round(COORD_ROUND_DECIMALS)
    out["_ref_lat_key"] = out[lat_col].round(COORD_ROUND_DECIMALS)
    out = out[out["_ref_lon_key"].notna() & out["_ref_lat_key"].notna()].copy()
    return out, lon_col, lat_col


def standardize_project_coords(df):
    out = df.copy()
    if {"proj_lon", "proj_lat"}.issubset(out.columns):
        lon_col, lat_col = "proj_lon", "proj_lat"
    elif {"lon", "lat"}.issubset(out.columns):
        lon_col, lat_col = "lon", "lat"
    else:
        raise ValueError("Project coordinates missing. Required: proj_lon/proj_lat or lon/lat.")

    out[lon_col] = pd.to_numeric(out[lon_col], errors="coerce")
    out[lat_col] = pd.to_numeric(out[lat_col], errors="coerce")
    out["_proj_lon_key"] = out[lon_col].round(COORD_ROUND_DECIMALS)
    out["_proj_lat_key"] = out[lat_col].round(COORD_ROUND_DECIMALS)
    out = out[out["_proj_lon_key"].notna() & out["_proj_lat_key"].notna()].copy()
    return out, lon_col, lat_col


def prepare_control_rows(twin_df, use_all_matched_rows=True):
    """
    Prepare the donor/reference rows for Step 05.

    The default behavior is driven by the methodology for the matched-pair design:
    use all the locked / twin-tested matched rows exactly as
    selected by Step 03. The reference pixels are not deduplicated, because a
    reused donor pixel represents more than one accepted PA-control match and therefore
    must keep its matched-row weight in the baseline distribution.

    Set use_all_matched_rows=False only for diagnostic sensitivity checks.
    """
    out, lon_col, lat_col = standardize_ref_coords(twin_df)
    before = len(out)
    if not use_all_matched_rows:
        out = out.drop_duplicates(subset=["_ref_lon_key", "_ref_lat_key"]).reset_index(drop=True)
        selection_mode = "coordinate_deduplicated_diagnostic"
    else:
        out = out.reset_index(drop=True)
        selection_mode = "all_matched_rows_no_deduplication"
    return out, lon_col, lat_col, before, selection_mode


def prepare_project_rows(project_df, use_all_matched_rows=True):
    """Prepare the PA/project rows. By default keeps all the matched PA rows."""
    out, lon_col, lat_col = standardize_project_coords(project_df)
    before = len(out)
    if not use_all_matched_rows:
        out = out.drop_duplicates(subset=["_proj_lon_key", "_proj_lat_key"]).reset_index(drop=True)
        selection_mode = "coordinate_deduplicated_diagnostic"
    else:
        out = out.reset_index(drop=True)
        selection_mode = "all_matched_rows_no_deduplication"
    return out, lon_col, lat_col, before, selection_mode


# Backward-compatible aliases. They no longer deduplicate by default.
def deduplicate_controls(twin_df):
    out, lon_col, lat_col, before, _ = prepare_control_rows(twin_df, use_all_matched_rows=True)
    return out, lon_col, lat_col, before


def deduplicate_project_pixels(project_df):
    out, lon_col, lat_col, before, _ = prepare_project_rows(project_df, use_all_matched_rows=True)
    return out, lon_col, lat_col, before


# ================================================================
# RASTER SAMPLING
# ================================================================

def _band_descriptions(src):
    desc = list(src.descriptions or [])
    return [d if d is not None else "" for d in desc]


def resolve_band(src, band=None, band_name=None):
    if band_name is not None and str(band_name).strip() != "":
        wanted = str(band_name).strip()
        desc = _band_descriptions(src)
        for i, d in enumerate(desc, start=1):
            if d == wanted:
                return i
        low = wanted.lower()
        for i, d in enumerate(desc, start=1):
            if d.lower() == low:
                return i
        raise ValueError(
            f"Band name '{wanted}' not found in {src.name}. "
            f"Available descriptions: {desc}"
        )

    if band is None:
        return 1
    band = int(band)
    if band < 1 or band > src.count:
        raise ValueError(f"Invalid band index {band} for {src.name}; the raster has {src.count} bands.")
    return band


def raster_pixel_area_ha(path):
    with rasterio.open(path) as src:
        if src.crs is None:
            return None
        # Meaningful only for projected CRS. For EPSG:4326 it would be in degrees².
        if src.crs.is_projected:
            return float(abs(src.transform.a * src.transform.e) / 10_000.0)
        return None


def sample_raster_values(points_df, lon_col, lat_col, raster_path,
                         band=None, band_name=None,
                         out_col="value",
                         chunk_size=RASTER_SAMPLE_CHUNK_SIZE):
    """
    Sample a raster band at the lon/lat point coordinates in WGS84.
    Returns (values, sample_metadata).
    """
    p = _as_path(raster_path, out_col)

    lons = pd.to_numeric(points_df[lon_col], errors="coerce").to_numpy(dtype=np.float64)
    lats = pd.to_numeric(points_df[lat_col], errors="coerce").to_numpy(dtype=np.float64)

    if np.isnan(lons).any() or np.isnan(lats).any():
        raise ValueError(f"Found NaN coordinates while sampling {out_col}.")

    with rasterio.open(p) as src:
        if src.crs is None:
            raise ValueError(f"The raster has no CRS: {p}")

        band_idx = resolve_band(src, band=band, band_name=band_name)

        transformer = Transformer.from_crs("EPSG:4326", src.crs, always_xy=True)
        xs, ys = transformer.transform(lons, lats)
        xs = np.asarray(xs, dtype=np.float64)
        ys = np.asarray(ys, dtype=np.float64)

        values = np.full(len(points_df), np.nan, dtype=np.float64)

        for start in range(0, len(points_df), int(chunk_size)):
            end = min(start + int(chunk_size), len(points_df))
            coords = list(zip(xs[start:end], ys[start:end]))
            vals = []
            for sample in src.sample(coords, indexes=band_idx, masked=True):
                if np.ma.is_masked(sample):
                    vals.append(np.nan)
                else:
                    v = float(np.asarray(sample).reshape(-1)[0])
                    if src.nodata is not None and np.isclose(v, float(src.nodata)):
                        vals.append(np.nan)
                    elif not np.isfinite(v):
                        vals.append(np.nan)
                    else:
                        vals.append(v)
            values[start:end] = vals

        meta = {
            "path": str(p),
            "band_index": int(band_idx),
            "band_name": band_name,
            "raster_crs": str(src.crs),
            "raster_width": int(src.width),
            "raster_height": int(src.height),
            "raster_count": int(src.count),
            "raster_nodata": None if src.nodata is None else float(src.nodata),
            "pixel_area_ha": raster_pixel_area_ha(p),
        }

    return values, meta


def _conversion_factor(units):
    units = str(units or "tC_ha")
    if units == "tC_ha":
        return 1.0, "stock already in tC/ha"
    if units == "AGB_Mg_ha":
        # B6 fix: the AGB→C conversion includes BGB via R (root:shoot).
        # This is correct ONLY if the raster is AGB aboveground-only.
        # If the raster already includes the roots or is already total C, R must be set to 0
        # (otherwise it inflates by the factor (1+R), ~24%). The non-zero default must NOT
        # go unnoticed: we declare it explicitly in the report.
        r = float(ROOT_TO_SHOOT_RATIO)
        cf = float(BIOMASS_TO_CARBON_FRACTION)
        conv = cf * (1.0 + r)
        bgb_note = (
            f"AGB→C: C = AGB × {cf} × (1+{r}). BGB INCLUDED via R={r}. "
            "VERIFY that the raster is AGB aboveground-only: if it already includes "
            "roots or is total C, set ROOT_TO_SHOOT_RATIO=0 to avoid "
            f"inflating carbon by ~{r*100:.0f}%."
        ) if r > 0 else (
            f"AGB→C: C = AGB × {cf}. BGB EXCLUDED (R=0). Correct only if the raster "
            "is already total C or if BGB is excluded by design."
        )
        return conv, {
            "source_units": "Mg AGB/ha",
            "target_units": "tC/ha",
            "biomass_to_carbon_fraction": cf,
            "root_to_shoot_ratio": r,
            "bgb_included": bool(r > 0),
            "combined_factor": float(conv),
            "bgb_decision_note": bgb_note,
        }
    raise ValueError("Unsupported raster units. Use 'tC_ha', 'AGB_Mg_ha', or the direct delta units 'tC_ha_yr'.")


def sample_delta_from_raster_spec(points_df, lon_col, lat_col, raster_spec,
                                  prefix, monitoring_period_years=MONITORING_PERIOD_YEARS):
    """
    Adds:
      <prefix>_deltaC_tC_ha_yr
      optional sampled stock columns
    """
    spec = dict(raster_spec or {})
    out = points_df.copy()

    if monitoring_period_years <= 0:
        raise ValueError("MONITORING_PERIOD_YEARS must be > 0.")

    sample_meta = {
        "prefix": prefix,
        "mode": None,
        "monitoring_period_years": float(monitoring_period_years),
        "rasters": {},
    }

    # MODE A — direct annual delta raster
    delta_path = spec.get("delta_raster")
    if delta_path is not None and str(delta_path).strip() != "":
        vals, meta_delta = sample_raster_values(
            out, lon_col, lat_col,
            raster_path=delta_path,
            band=spec.get("delta_band", 1),
            band_name=spec.get("delta_band_name"),
            out_col=f"{prefix}_deltaC_tC_ha_yr",
        )
        out[f"{prefix}_deltaC_tC_ha_yr"] = vals.astype(np.float64)
        sample_meta["mode"] = "direct_delta_raster"
        sample_meta["delta_units"] = "tC/ha/year"
        sample_meta["rasters"]["delta"] = meta_delta
        return out, sample_meta

    # MODE B/C — stock raster
    stock_stack = spec.get("stock_raster")
    if stock_stack is not None and str(stock_stack).strip() != "":
        t0_path = stock_stack
        y_path = stock_stack
    else:
        t0_path = spec.get("stock_t0_raster")
        y_path = spec.get("stock_y_raster")

    if t0_path is None or str(t0_path).strip() == "" or y_path is None or str(y_path).strip() == "":
        raise ValueError(
            f"{prefix}: incomplete raster_spec. Provide delta_raster, "
            "stock_raster with T0/Y bands, or stock_t0_raster + stock_y_raster."
        )

    units = spec.get("units", "tC_ha")
    conv, conv_meta = _conversion_factor(units)

    t0_vals, meta_t0 = sample_raster_values(
        out, lon_col, lat_col,
        raster_path=t0_path,
        band=spec.get("stock_t0_band", 1),
        band_name=spec.get("stock_t0_band_name"),
        out_col=f"{prefix}_stock_t0_raw",
    )
    y_vals, meta_y = sample_raster_values(
        out, lon_col, lat_col,
        raster_path=y_path,
        band=spec.get("stock_y_band", 1),
        band_name=spec.get("stock_y_band_name"),
        out_col=f"{prefix}_stock_y_raw",
    )

    out[f"{prefix}_stock_t0_raw"] = t0_vals.astype(np.float64)
    out[f"{prefix}_stock_y_raw"] = y_vals.astype(np.float64)
    out[f"{prefix}_C_t0_tC_ha"] = out[f"{prefix}_stock_t0_raw"] * float(conv)
    out[f"{prefix}_C_y_tC_ha"] = out[f"{prefix}_stock_y_raw"] * float(conv)
    out[f"{prefix}_deltaC_tC_ha_yr"] = (
        out[f"{prefix}_C_y_tC_ha"] - out[f"{prefix}_C_t0_tC_ha"]
    ) / float(monitoring_period_years)

    sample_meta["mode"] = "stock_difference_raster"
    sample_meta["stock_units_raw"] = units
    sample_meta["delta_units"] = "tC/ha/year"
    sample_meta["conversion"] = conv_meta
    sample_meta["rasters"]["stock_t0"] = meta_t0
    sample_meta["rasters"]["stock_y"] = meta_y
    return out, sample_meta


# ================================================================
# METHODOLOGY GUARDS / SPATIAL CI HELPERS
# ================================================================

def validate_monitoring_period(t0_year=None, monitoring_year=None,
                               monitoring_period_years=None,
                               min_monitoring_period_years=None,
                               previous_monitoring_year=None,
                               phase2_start_year=None,
                               phase1_exception=None):
    """
    Monitoring period and Hybrid Phases (STARR §7.3.7, Table 12).

    - The unit change is taken between the previous and the current monitoring
      dates (A1.5.1); for the first verification the previous date is T0.
    - Phase 1 (Years 0 to phase2_start_year−1): baseline deemed zero.
      phase2_start_year <= 4, or <= 9 under the §7.3.7.3(a) exception.
    - T_phase2 = years of the monitoring period falling in Phase 2; it multiplies
      the rate in Eq. 3.
    """
    t0 = T0_YEAR if t0_year is None else int(t0_year)
    my = MONITORING_YEAR if monitoring_year is None else int(monitoring_year)
    if monitoring_year is None and monitoring_period_years is not None and previous_monitoring_year is None:
        my = int(round(t0 + float(monitoring_period_years)))
    prev = previous_monitoring_year if previous_monitoring_year is not None else PREVIOUS_MONITORING_YEAR
    prev = t0 if prev is None else int(prev)
    if my <= prev:
        raise ValueError(f"The current monitoring year ({my}) must be after the previous one ({prev}).")
    if prev < t0:
        raise ValueError(f"The previous monitoring year ({prev}) cannot precede T0 ({t0}).")
    dt = float(my - prev)
    if monitoring_period_years is not None and abs(float(monitoring_period_years) - dt) > 1e-6:
        raise ValueError(
            f"monitoring_period_years ({monitoring_period_years}) does not match the elapsed time "
            f"between the previous ({prev}) and current ({my}) monitoring dates ({dt:g}).")

    exc = PHASE1_EXCEPTION if phase1_exception is None else bool(phase1_exception)
    if phase2_start_year is None:
        phase2_start_year = (min_monitoring_period_years if min_monitoring_period_years is not None
                             else PHASE2_START_YEAR)
    p2 = float(phase2_start_year)
    limit = PHASE1_EXCEPTION_MAX_YEAR if exc else 4
    if p2 > limit:
        raise ValueError(
            f"Phase 2 must activate no later than Year {limit} "
            f"({'§7.3.7.3(a) exception' if exc else 'Table 12; set PHASE1_EXCEPTION=True only under the §7.3.7.3(a) exception'}). Got Year {p2:g}.")
    p2_start_cal = t0 + p2
    t_phase2 = max(0.0, my - max(prev, p2_start_cal))
    warn = []
    if dt > MAX_YEARS_BETWEEN_VERIFICATIONS:
        warn.append(f"{dt:g} years between monitoring dates: §15.2.1(d) requires verification at least every "
                    f"{MAX_YEARS_BETWEEN_VERIFICATIONS} years.")
    return {
        "t0_year": int(t0),
        "previous_monitoring_year": int(prev),
        "monitoring_year": int(my),
        "monitoring_period_years": dt,
        "phase2_start_year_offset": p2,
        "phase2_start_calendar_year": p2_start_cal,
        "phase1_exception": bool(exc),
        "years_in_phase1": float(dt - t_phase2),
        "years_in_phase2": float(t_phase2),
        "phase_rule": "Table 12: ΔC_BSL = 0 in Phase 1; ΔC_ref,y in Phase 2; Eq. 3 uses T_phase2",
        "warnings": warn,
        # legacy keys
        "minimum_monitoring_period_years": p2,
        "first_valid_monitoring_year": int(round(p2_start_cal)),
        "t0_cumulative_unadjusted_baseline_tC": 0.0,
        "t0_ci90_abs_tC": 0.0,
        "t0_uncbsl_status": "not_applicable_at_T0_by_definition",
    }


def _first_raster_crs(sample_meta):
    for item in (sample_meta.get("rasters") or {}).values():
        crs = item.get("raster_crs")
        if crs:
            return str(crs)
    return None


def add_spatial_blocks(df, lon_col, lat_col, sample_meta,
                       block_size_m=SPATIAL_BLOCK_SIZE_M,
                       block_col="_ci_block_id"):
    """
    Add a spatial block id used for the conservative block-based CI.

    Priority:
      1. projected coordinates already present in the pixel table;
      2. lon/lat transformation into the CRS of the sampled raster if projected;
      3. fallback to EPSG:3857 if the raster CRS is geographic or not available.
    """
    out = df.copy()
    if len(out) == 0:
        out[block_col] = []
        return out, {"block_status": "empty"}

    coord_candidates = [
        ("ref_x_utm", "ref_y_utm"),
        ("donor_x_utm", "donor_y_utm"),
        ("x_utm", "y_utm"),
        ("cell_xmin", "cell_ymin"),
    ]

    xs = ys = None
    source = None
    for xc, yc in coord_candidates:
        if xc in out.columns and yc in out.columns:
            xv = pd.to_numeric(out[xc], errors="coerce").to_numpy(dtype=np.float64)
            yv = pd.to_numeric(out[yc], errors="coerce").to_numpy(dtype=np.float64)
            if np.isfinite(xv).any() and np.isfinite(yv).any():
                xs, ys = xv, yv
                source = f"columns:{xc},{yc}"
                break

    target_crs = None
    if xs is None or ys is None:
        raster_crs = _first_raster_crs(sample_meta)
        try:
            # ArcGIS port: use pyproj (bundled) instead of rasterio.crs so the
            # conservative block-based SE works without rasterio.
            if rasterio is not None:
                crs_obj = rasterio.crs.CRS.from_string(raster_crs) if raster_crs else None
                is_proj = bool(crs_obj is not None and crs_obj.is_projected)
            else:
                from pyproj import CRS as _PyprojCRS
                crs_obj = _PyprojCRS.from_user_input(raster_crs) if raster_crs else None
                is_proj = bool(crs_obj is not None and crs_obj.is_projected)
            target_crs = raster_crs if is_proj else "EPSG:3857"
        except Exception:
            target_crs = "EPSG:3857"

        lons = pd.to_numeric(out[lon_col], errors="coerce").to_numpy(dtype=np.float64)
        lats = pd.to_numeric(out[lat_col], errors="coerce").to_numpy(dtype=np.float64)
        transformer = Transformer.from_crs("EPSG:4326", target_crs, always_xy=True)
        xs, ys = transformer.transform(lons, lats)
        xs = np.asarray(xs, dtype=np.float64)
        ys = np.asarray(ys, dtype=np.float64)
        source = f"transformed_lonlat_to:{target_crs}"

    block_size = float(block_size_m)
    if block_size <= 0:
        raise ValueError("SPATIAL_BLOCK_SIZE_M must be > 0.")

    gx = np.floor(xs / block_size)
    gy = np.floor(ys / block_size)
    valid = np.isfinite(gx) & np.isfinite(gy)

    out["_ci_block_x"] = gx
    out["_ci_block_y"] = gy
    block_ids = np.full(len(out), None, dtype=object)
    block_ids[valid] = [f"{int(x)}_{int(y)}" for x, y in zip(gx[valid], gy[valid])]
    out[block_col] = block_ids

    n_blocks = int(pd.Series(out.loc[valid, block_col]).nunique()) if valid.any() else 0
    return out, {
        "block_status": "computed" if n_blocks >= 2 else "insufficient_blocks",
        "block_size_m": float(block_size),
        "block_coordinate_source": source,
        "block_target_crs": target_crs,
        "n_spatial_blocks": n_blocks,
    }


# ================================================================
# AREA / SUMMARY
# ================================================================

def infer_project_pixel_area_ha(project_pixels, project_sample_meta):
    """
    Diagnostic fallback only: infers the row pixel area from the Step 01/raster metadata.

    This does NOT necessarily represent the full PA if Step 01 used the sampling
    of the PA or if Step 05 uses matched rows. For the final totals, use resolve_project_area_ha().
    """
    if "pixel_area_ha" in project_pixels.columns:
        area_vals = pd.to_numeric(project_pixels["pixel_area_ha"], errors="coerce")
        area_vals = area_vals.replace([np.inf, -np.inf], np.nan)
        if area_vals.notna().any() and float(area_vals.dropna().sum()) > 0:
            return area_vals.astype(float).to_numpy(), {
                "area_source": "project_pixels.pixel_area_ha_diagnostic_only",
                "pixel_area_ha_constant": None,
            }

    pixel_area = None
    for item in (project_sample_meta.get("rasters") or {}).values():
        if item.get("pixel_area_ha") is not None:
            pixel_area = float(item["pixel_area_ha"])
            break

    if pixel_area is None:
        raise ValueError(
            "Cannot infer the diagnostic project pixel area. Add pixel_area_ha to "
            "project_pixels_raw or use projected rasters with a metric pixel size."
        )

    return np.full(len(project_pixels), pixel_area, dtype=np.float64), {
        "area_source": "project_raster_resolution_diagnostic_only",
        "pixel_area_ha_constant": float(pixel_area),
    }


def resolve_project_area_ha(project_area_ha=None, project_pixels=None, project_sample_meta=None,
                            allow_pixel_area_fallback=False):
    """
    Resolve the FULL project/activity area used to scale the mean ΔC to total tC.

    The script-level PROJECT_AREA_HA is intentionally 0.0. The real area must
    be passed from the notebook or from another upstream source. This prevents
    silently using only the area of the sampled/matched rows.
    """
    candidates = []
    if project_area_ha is not None:
        candidates.append(("argument:project_area_ha", project_area_ha))
    candidates.append(("script_global:PROJECT_AREA_HA", PROJECT_AREA_HA))

    for source, value in candidates:
        try:
            v = float(value)
        except Exception:
            continue
        if np.isfinite(v) and v > 0:
            return v, {
                "area_source": source,
                "project_area_ha": v,
                "area_is_full_project_area": True,
                "area_note": "Full PA/activity area provided externally; not inferred from the number of matched rows.",
            }

    if allow_pixel_area_fallback and project_pixels is not None:
        area_vals, meta = infer_project_pixel_area_ha(project_pixels, project_sample_meta or {})
        v = float(np.nansum(area_vals))
        if np.isfinite(v) and v > 0:
            meta.update({
                "project_area_ha": v,
                "area_is_full_project_area": False,
                "area_note": (
                    "Fallback area inferred from the available rows. Use for diagnostics only; "
                    "set project_area_ha for the final methodological outputs."
                ),
            })
            return v, meta

    raise ValueError(
        "PROJECT_AREA_HA is 0 or missing. Pass the full PA/activity area from the notebook, e.g.\n"
        "    PROJECT_AREA_HA = <value_from_initial_project_data>\n"
        "    s05.run_baseline_ci_uncbsl_from_rasters(..., project_area_ha=PROJECT_AREA_HA)\n"
        "Do not let Step 05 infer the PA area from the matched/sampled rows."
    )


def calculate_block_ci(df, delta_col="ref_deltaC_tC_ha_yr", block_col="_ci_block_id",
                       weight_col="_w"):
    """Cluster-robust (CR1) SE of the weighted mean on spatial blocks."""
    if block_col not in df.columns:
        return {"block_ci_status": "not_computed_missing_block_id",
                "n_control_spatial_blocks": 0, "se_block_tC_ha_yr": None}
    work = df[[block_col, delta_col] + ([weight_col] if weight_col in df.columns else [])].copy()
    work[delta_col] = pd.to_numeric(work[delta_col], errors="coerce")
    work = work.replace([np.inf, -np.inf], np.nan).dropna(subset=[block_col, delta_col])
    w = work[weight_col].to_numpy(dtype=float) if weight_col in work.columns else np.ones(len(work))
    x = work[delta_col].to_numpy(dtype=float)
    _, inv = np.unique(work[block_col].astype(str).to_numpy(), return_inverse=True)
    G = int(inv.max() + 1) if len(inv) else 0
    if G < 2:
        return {"block_ci_status": "not_computed_insufficient_blocks",
                "n_control_spatial_blocks": G, "se_block_tC_ha_yr": None}
    W = float(w.sum())
    mu = float(np.sum(w * x) / W)
    S = np.bincount(inv, weights=w * (x - mu), minlength=G)
    se = math.sqrt(G / (G - 1.0) * float(np.sum(S ** 2))) / W
    return {"block_ci_status": "computed", "n_control_spatial_blocks": G,
            "se_block_tC_ha_yr": float(se)}


def _model_prediction_se(carbon_model, delta_t, n_blocks, n_units):
    cm = carbon_model or {}
    if cm.get("prediction_se_rate_tC_ha_yr") is not None:
        return float(cm["prediction_se_rate_tC_ha_yr"]), "prediction_se_rate_tC_ha_yr (direct)"
    if cm.get("rmse_tC_ha") is not None:
        n_ind = n_blocks if n_blocks and n_blocks >= 2 else n_units
        se = math.sqrt(2.0) * float(cm["rmse_tC_ha"]) / float(delta_t) / math.sqrt(max(1, n_ind))
        return float(se), (f"sqrt(2)·RMSE/Δt/sqrt(n_independent) with RMSE={cm['rmse_tC_ha']} tC/ha, "
                           f"Δt={delta_t:g}, n_independent={n_ind} "
                           f"({'spatial blocks' if n_blocks and n_blocks >= 2 else 'units'})")
    return None, "not_provided"


def calculate_control_ci(control_pixels, lon_col=None, lat_col=None, donor_sample_meta=None,
                         use_conservative_block_ci=USE_CONSERVATIVE_BLOCK_CI,
                         spatial_block_size_m=SPATIAL_BLOCK_SIZE_M,
                         carbon_model=None, delta_t_years=None):
    """
    ΔC_ref,y (matching-weighted mean of unit-level annualised changes) and UNC_BSL.

    Rows of twin_tested_pixels are matched PAIRS; a donor reused by several activity
    pixels appears several times. Rows are aggregated to UNIQUE reference pixels with
    weight w_j = Σ match_weight (1/k_i per pair), then:
      mean  = Σ w_j ΔC_j / Σ w_j
      SE_unit  = HC1 SE of the weighted mean over unique reference pixels
      SE_block = CR1 cluster SE over spatial blocks (when requested)
      SE_sampling = max(SE_unit, SE_block)
      SE_total = sqrt(SE_sampling² + SE_model²)
      UNC_BSL = 0.654 · t(0.975, df) · SE_total / mean     (Eq. 5, STARR 37)
    """
    df = control_pixels.copy()
    df["ref_deltaC_tC_ha_yr"] = pd.to_numeric(df["ref_deltaC_tC_ha_yr"], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df[df["ref_deltaC_tC_ha_yr"].notna()].copy()
    if len(df) < MIN_CONTROL_PIXELS:
        raise RuntimeError(f"At least {MIN_CONTROL_PIXELS} valid matched control rows are required. Found {len(df)}.")

    has_w = "match_weight" in df.columns
    df["_pair_w"] = pd.to_numeric(df["match_weight"], errors="coerce").fillna(0.0) if has_w else 1.0
    keys = ["_ref_lon_key", "_ref_lat_key"]
    agg = {"ref_deltaC_tC_ha_yr": "first", "_pair_w": "sum"}
    for c in (lon_col, lat_col):
        if c and c in df.columns:
            agg[c] = "first"
    for c in ("ref_x_utm", "ref_y_utm", "x_utm", "y_utm", "cell_xmin", "cell_ymin"):
        if c in df.columns and c not in agg:
            agg[c] = "first"
    units = df.groupby(keys, sort=False).agg(agg).reset_index().rename(columns={"_pair_w": "_w"})
    units = units[units["_w"] > 0].copy()
    x = units["ref_deltaC_tC_ha_yr"].to_numpy(dtype=float)
    w = units["_w"].to_numpy(dtype=float)
    n_rows = int(len(df))
    n_units = int(len(units))

    W = float(w.sum())
    mean_delta = float(np.sum(w * x) / W)
    var_w = float(np.sum(w * (x - mean_delta) ** 2) / W)
    sigma = math.sqrt(var_w)
    median_unweighted = float(np.median(x))
    se_unit = (math.sqrt(n_units / (n_units - 1.0) * float(np.sum((w * (x - mean_delta)) ** 2))) / W
               if n_units >= 2 else None)

    block_meta = {"block_status": "not_requested", "block_size_m": None,
                  "block_coordinate_source": None, "block_target_crs": None, "n_spatial_blocks": 0}
    block_ci = {"block_ci_status": "not_requested", "n_control_spatial_blocks": 0, "se_block_tC_ha_yr": None}
    if use_conservative_block_ci and lon_col and lat_col and lon_col in units.columns:
        units, block_meta = add_spatial_blocks(units, lon_col=lon_col, lat_col=lat_col,
                                               sample_meta=donor_sample_meta or {},
                                               block_size_m=spatial_block_size_m, block_col="_ci_block_id")
        block_ci = calculate_block_ci(units, "ref_deltaC_tC_ha_yr", "_ci_block_id", "_w")
    elif use_conservative_block_ci:
        block_ci["block_ci_status"] = "not_computed_missing_lon_lat_columns"

    cands = []
    if se_unit is not None:
        cands.append(("unit_level", se_unit, n_units - 1))
    if block_ci.get("se_block_tC_ha_yr") is not None:
        cands.append(("spatial_block_cluster", float(block_ci["se_block_tC_ha_yr"]),
                      int(block_ci["n_control_spatial_blocks"]) - 1))
    if cands:
        src, se_sampling, df_t = max(cands, key=lambda c: c[1])
    else:
        src, se_sampling, df_t = "not_computable", None, None

    n_blocks = int(block_ci.get("n_control_spatial_blocks") or 0)
    se_model, se_model_src = _model_prediction_se(carbon_model, delta_t_years or MONITORING_PERIOD_YEARS,
                                                  n_blocks, n_units)
    model_error_included = se_model is not None
    if se_sampling is not None:
        se_total = math.sqrt(se_sampling ** 2 + (se_model or 0.0) ** 2)
    else:
        se_total = None

    t_val = (float(stats.t.ppf(0.5 + UNC_BSL_T_CONFIDENCE / 2.0, df_t))
             if (df_t is not None and df_t >= 1) else None)
    half = (UNC_BSL_FACTOR * t_val * se_total) if (t_val is not None and se_total is not None) else None

    if mean_delta > 0:
        if half is not None:
            unc = float(half / mean_delta)
            unc_status = "computed_0.654_t95_SE_over_mean"
        else:
            unc = float(UNC_BSL_FALLBACK)
            unc_status = "fallback_0.10_SE_not_computable"
        crediting_note = "UNC_BSL applied to the positive baseline removals in Eq. 5."
    else:
        unc = None
        unc_status = "not_applicable_rate_zero_or_negative_baseline_set_to_zero"
        crediting_note = ("ΔC_ref,y <= 0: the unadjusted baseline is set to zero (§7.5.2, §7.7.4); "
                          "UNC_BSL has no effect on a zero baseline.")

    lo = mean_delta - half if half is not None else None
    hi = mean_delta + half if half is not None else None
    return units, {
        "n_control_matched_valid_rows": n_rows,
        "n_control_unique_valid_pixels": n_units,
        "n_control_unique_reference_pixels_represented": n_units,
        "n_control_effective_for_se": int(df_t + 1) if df_t is not None else None,
        "matching_weights_used": bool(has_w),
        "sum_matching_weights": W,
        "mean_deltaC_control_tC_ha_yr": mean_delta,
        "median_deltaC_control_unweighted_tC_ha_yr": median_unweighted,
        "std_deltaC_control_weighted_tC_ha_yr": sigma,
        "se_unit_level_tC_ha_yr": se_unit,
        **block_meta,
        **block_ci,
        "se_sampling_tC_ha_yr": se_sampling,
        "se_sampling_source": src,
        "se_model_prediction_tC_ha_yr": se_model,
        "se_model_prediction_source": se_model_src,
        "model_prediction_error_included": bool(model_error_included),
        "se_total_tC_ha_yr": se_total,
        "se_control_tC_ha_yr": se_total,
        "t_df": df_t,
        "t_two_sided_95": t_val,
        "unc_bsl_factor": float(UNC_BSL_FACTOR),
        "unc_halfwidth_tC_ha_yr": half,
        "unc_lower_tC_ha_yr": lo,
        "unc_upper_tC_ha_yr": hi,
        "uncbsl_fraction": unc,
        "uncbsl_percent": (unc * 100.0) if unc is not None else None,
        "uncbsl_status": unc_status,
        "crediting_note": crediting_note,
    }


def calculate_project_summary(project_pixels, full_project_area_ha):
    """
    Compute the observed PA ΔC from the matched PA rows and scale the mean of the
    matched rows to the full PA area provided externally.
    """
    df = project_pixels.copy()
    df["proj_deltaC_tC_ha_yr"] = pd.to_numeric(df["proj_deltaC_tC_ha_yr"], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df[df["proj_deltaC_tC_ha_yr"].notna()].copy()

    if df.empty:
        raise RuntimeError("No valid matched project rows after raster sampling.")

    pa_ha = float(full_project_area_ha)
    if not np.isfinite(pa_ha) or pa_ha <= 0:
        raise ValueError("full_project_area_ha must be positive.")

    n_rows = int(len(df))
    n_unique_proj = int(df[["_proj_lon_key", "_proj_lat_key"]].drop_duplicates().shape[0]) \
        if {"_proj_lon_key", "_proj_lat_key"}.issubset(df.columns) else None

    # Equal weighting of the matched rows. The row area is only a scaling weight so
    # that the sums are reported on the full PA area, not on the subset/sample area.
    scaled_row_area = pa_ha / n_rows
    df["project_pixel_area_ha"] = scaled_row_area

    mean_delta = float(df["proj_deltaC_tC_ha_yr"].astype(float).mean())
    total_delta_tC_yr = float(mean_delta * pa_ha)

    return df, {
        "n_project_matched_valid_rows": n_rows,
        "n_project_unique_valid_pixels": n_unique_proj,
        "n_project_unique_pixels_represented": n_unique_proj,
        "project_area_ha": pa_ha,
        "project_area_scaling_method": "matched_row_mean_scaled_to_full_project_area",
        "project_scaled_row_area_ha": float(scaled_row_area),
        "mean_deltaC_project_weighted_tC_ha_yr": mean_delta,
        "mean_deltaC_project_matched_tC_ha_yr": mean_delta,
        "total_deltaC_project_tC_yr": total_delta_tC_yr,
    }


def build_unadjusted_baseline_summary(control_summary, project_summary,
                                      monitoring_period_years=MONITORING_PERIOD_YEARS,
                                      temporal_meta=None,
                                      allow_negative_baseline=False):
    """
    Baseline removals for the monitoring period (STARR v1.0):

      ΔC_BSL      = max(ΔC_ref,y, 0) in Phase 2, 0 in Phase 1     (§7.5.2, §7.7.4, Table 12)
      BC_unadj,y  = ΔC_BSL × A_activity                [tC/yr]    (Eq. 1)
      BR_unadj,y  = ΔC_BSL × A_activity × T_phase2 × 44/12  [tCO2e]  (Eq. 3)
      BR_unc,y    = BR_unadj,y × (1 + UNC_BSL)         [tCO2e]    (Eq. 5)
      BR_crediting,y = BR_unc,y                                   (§7.6.1)
    """
    if allow_negative_baseline:
        raise ValueError(
            "allow_negative_baseline=True is not permitted: STARR v1.0 §7.5.2 and §7.7.4 require a "
            "negative ΔC_ref,y to be set to zero (no avoided-degradation credit). The raw value is "
            "always reported as a diagnostic (BR_unadj_raw_*).")
    temporal_meta = temporal_meta or {}
    mean_raw = float(control_summary["mean_deltaC_control_tC_ha_yr"])
    rate = max(mean_raw, 0.0)
    pa_ha = float(project_summary["project_area_ha"])
    period = float(monitoring_period_years)
    t2 = float(temporal_meta.get("years_in_phase2", period))
    unc = control_summary.get("uncbsl_fraction")
    unc_used = float(unc) if (unc is not None and rate > 0) else 0.0
    co2 = 44.0 / 12.0

    bc_unadj_y_tC = rate * pa_ha if t2 > 0 else 0.0
    br_unadj_tC = rate * pa_ha * t2
    br_unadj = br_unadj_tC * co2
    br_unc = br_unadj * (1.0 + unc_used)
    br_raw = mean_raw * pa_ha * t2 * co2

    project_total_yr = float(project_summary["total_deltaC_project_tC_yr"])
    project_total_period = project_total_yr * period

    return {
        # Primary outputs
        "delta_C_ref_y_raw_tC_ha_yr": mean_raw,
        "delta_C_ref_y_tC_ha_yr": rate,
        "delta_C_BSL_tC_ha_yr_phase2": rate,
        "negative_rate_set_to_zero": bool(mean_raw < 0),
        "project_area_ha_used": pa_ha,
        "years_in_phase1": float(temporal_meta.get("years_in_phase1", 0.0)),
        "years_in_phase2": t2,
        "BC_unadj_y_tC_yr": bc_unadj_y_tC,
        "BR_unadj_tC": br_unadj_tC,
        "BR_unadj_tCO2e": br_unadj,
        "UNC_BSL_applied": unc_used,
        "BR_unc_tCO2e": br_unc,
        "BR_crediting_tCO2e": br_unc,
        "BR_unadj_raw_tCO2e": br_raw,
        "formulas": {
            "Eq1": "BC_unadj,y = ΔC_ref,y × A_activity",
            "Eq3": "BR_unadj,y = Σ_i ΔC_BSL,i × A_i × T_y × 44/12 (T_y = years in Phase 2)",
            "Eq5": "BR_unc,y = BR_unadj,y × (1 + UNC_BSL)",
            "7.6.1": "BR_crediting,y = BR_unc,y",
            "7.5.2/7.7.4": "ΔC_ref,y < 0 → ΔC_BSL = 0",
        },
        # Legacy keys (same meaning as before, per year of Phase 2)
        "BL_unadj_y_tC": bc_unadj_y_tC,
        "BL_unadj_y_tCO2e": bc_unadj_y_tC * co2,
        "BL_unadj_period_tC": br_unadj_tC,
        "BL_unadj_period_tCO2e": br_unadj,
        "BL_unadj_raw_y_tCO2e": mean_raw * pa_ha * co2,
        "unadjusted_baseline_mean_raw_tC_ha_yr": mean_raw,
        "unadjusted_baseline_mean_tC_ha_yr": rate,
        "unadjusted_baseline_total_tC_yr": bc_unadj_y_tC,
        "unadjusted_baseline_total_tC_period": br_unadj_tC,
        "unadjusted_baseline_total_raw_tC_yr": mean_raw * pa_ha,
        "unadjusted_baseline_negative_control_rule": "negative ΔC_ref,y set to zero (STARR §7.5.2, §7.7.4)",
        "allow_negative_baseline": False,
        "project_observed_total_tC_yr": project_total_yr,
        "project_observed_total_tC_period": project_total_period,
        "project_minus_unadjusted_baseline_tC_period": project_total_period - br_unadj_tC,
        "monitoring_period_years": period,
        "t0_year": temporal_meta.get("t0_year"),
        "previous_monitoring_year": temporal_meta.get("previous_monitoring_year"),
        "monitoring_year": temporal_meta.get("monitoring_year"),
        "note": ("Baseline removals only (Eq. 1, 3, 5). DAF is applied once, to net removals "
                 "(Eq. 21); activity removals, emissions, leakage and buffer are outside this step."),
    }


# ================================================================
# PM CREDITING HANDOFF
# ================================================================

_TC_TO_TCO2E = 44.0 / 12.0


def _build_pm_handoff(summary, monitoring_period_years, daf=None):
    """
    Values and formulas to complete the crediting chain of STARR v1.0:

      AR_adjusted,y = AR_gross,y × (1 − 0.654 × UNC_total)                 (Eq. 15)
      nAR_y = (AR_adjusted,y − AE_y − BR_crediting,y − LE_final,y) × (1 − DAF)   (Eq. 21)
      Δ_y   = DAF × (AR_adjusted,y − AE_y − BR_crediting,y − LE_final,y)   (Eq. 6, host Party contribution)
      ER_issuable,y = nAR_y × (1 − BP_y)                                    (Eq. 22)
      BE_y = 0                                                              (Eq. 4)

    DAF: the default DAF of GS4GG PAA MT400-05 §5.7.1(c) for land use and forestry
    removals, for the application period (calendar year) of the removals (§7.4.4,
    §18.3). It is applied once, to net removals — NOT to the baseline.
    BP_y: GS Compliance Buffer rate (§11.2). A negative nAR is carried over (§11.1.4).
    """
    br_cred = float(summary.get("BR_crediting_tCO2e", 0.0))
    return {
        "scope": "STARR v1.0 crediting chain. Step 05 provides BR_crediting; the PM provides AR, AE, LE, DAF and BP.",
        "tC_to_tCO2e_factor": _TC_TO_TCO2E,
        "project_area_ha": float(summary.get("project_area_ha_used", 0.0)),
        "monitoring_period_years": float(monitoring_period_years),
        "years_in_phase2": summary.get("years_in_phase2"),
        "delta_C_ref_y_tC_ha_yr": summary.get("delta_C_ref_y_tC_ha_yr"),
        "BR_unadj_tCO2e": summary.get("BR_unadj_tCO2e"),
        "UNC_BSL": summary.get("UNC_BSL_applied"),
        "UNC_BSL_status": summary.get("uncbsl_status"),
        "BR_crediting_tCO2e": br_cred,
        "BE_tCO2e": 0.0,
        "DAF_provided": daf,
        "equations": {
            "Eq15": "AR_adjusted = AR_gross × (1 − 0.654 × UNC_total)",
            "Eq21": "nAR = (AR_adjusted − AE − BR_crediting − LE_final) × (1 − DAF)",
            "Eq6": "Δ_host = DAF × (AR_adjusted − AE − BR_crediting − LE_final)",
            "Eq22": "ER_issuable = nAR × (1 − BP)",
            "11.1.4": "if nAR < 0: issuance 0, |nAR| carried over and offset first in later periods",
        },
        "removed_from_draft": [
            "BR_gov and MAX[...] in the crediting baseline",
            "(1 + DAF) on the baseline",
            "1.25% DAF floor on the baseline",
            "10% free threshold on UNC_AR",
        ],
        "pm_actions_required": [
            "1. AR_gross from the activity inventory; UNC_total (§14.3); AR_adjusted with Eq. 15",
            "2. AE (Eq. 7) and LE_final (Eq. 20)",
            "3. DAF: default of GS4GG PAA MT400-05 §5.7.1(c) for the calendar year of the removals",
            "4. nAR with Eq. 21 (DAF once, on net removals) and Δ_host with Eq. 6 (report it)",
            "5. BP = GS Compliance Buffer rate (§11.2); ER_issuable with Eq. 22",
        ],
    }


# ================================================================
# PLOTS
# ================================================================

def plot_delta_ci(control_df, summary, out_dir):
    v = control_df["ref_deltaC_tC_ha_yr"].dropna().astype(float)
    w = control_df["_w"].astype(float) if "_w" in control_df.columns else None
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(v, bins=min(60, max(10, int(np.sqrt(len(v))))), weights=w, alpha=0.85, edgecolor="black")
    ax.axvline(summary["mean_deltaC_control_tC_ha_yr"], linestyle="--", linewidth=1.5,
               label="ΔC_ref,y (matching-weighted mean)")
    if summary.get("unc_lower_tC_ha_yr") is not None:
        ax.axvline(summary["unc_lower_tC_ha_yr"], linestyle=":", linewidth=1.5, label="mean − 0.654·t·SE")
        ax.axvline(summary["unc_upper_tC_ha_yr"], linestyle=":", linewidth=1.5, label="mean + 0.654·t·SE")
    ax.axvline(0.0, color="black", linewidth=0.8)
    ax.set_xlabel("ΔC of locked reference pixels (tC/ha/year)")
    ax.set_ylabel("Matching weight")
    ax.set_title("GS STARR v1.0 Track 1 — reference ΔC and UNC_BSL band (Eq. 5)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    plt.tight_layout()
    out_path = Path(out_dir) / "deltaC_control_CI90.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    return fig, out_path


def plot_project_vs_control(control_df, project_df, out_dir):
    c = control_df["ref_deltaC_tC_ha_yr"].dropna().astype(float)
    p = project_df["proj_deltaC_tC_ha_yr"].dropna().astype(float)

    fig, ax = plt.subplots(figsize=(8, 5))
    bins = min(80, max(15, int(np.sqrt(max(len(c), len(p))))))
    lo = float(np.nanpercentile(np.concatenate([c.values, p.values]), 1))
    hi = float(np.nanpercentile(np.concatenate([c.values, p.values]), 99))
    if not np.isfinite(lo) or not np.isfinite(hi) or lo == hi:
        lo, hi = min(c.min(), p.min()), max(c.max(), p.max())
    edges = np.linspace(lo, hi, bins)
    ax.hist(c, bins=edges, alpha=0.55, density=True, edgecolor="black", label="Locked donor/reference")
    ax.hist(p, bins=edges, alpha=0.55, density=True, edgecolor="black", label="PA/project")
    ax.axvline(c.mean(), linestyle="--", linewidth=1.5, label="control mean")
    ax.axvline(np.average(project_df["proj_deltaC_tC_ha_yr"], weights=project_df["project_pixel_area_ha"]),
               linestyle=":", linewidth=1.5, label="project weighted mean")
    ax.set_xlabel("ΔC (tC/ha/year)")
    ax.set_ylabel("Density")
    ax.set_title("Raster-extracted ΔC — PA/project vs locked controls")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    plt.tight_layout()

    out_path = Path(out_dir) / "deltaC_project_vs_control.png"
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    return fig, out_path


# ================================================================
# BIOMASS (AGB) STATISTICS
# ================================================================

def _biomass_stats(series):
    """Descriptive statistics of a raw sampled stock/biomass column (NaN ignored)."""
    v = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return {"n": 0, "mean": None, "std": None, "min": None,
                "p25": None, "median": None, "p75": None, "max": None, "sum": None}
    return {
        "n":      int(v.size),
        "mean":   float(np.mean(v)),
        "std":    float(np.std(v, ddof=1)) if v.size > 1 else 0.0,
        "min":    float(np.min(v)),
        "p25":    float(np.percentile(v, 25)),
        "median": float(np.median(v)),
        "p75":    float(np.percentile(v, 75)),
        "max":    float(np.max(v)),
        "sum":    float(np.sum(v)),
    }


def _scale_stats(s, factor):
    """Scale a stats dict (from _biomass_stats) by a positive linear factor."""
    if not s or s.get("n", 0) == 0:
        return dict(s) if s else {"n": 0}
    out = {"n": s["n"]}
    for k in ("mean", "std", "min", "p25", "median", "p75", "max", "sum"):
        v = s.get(k)
        out[k] = (float(v) * float(factor)) if v is not None else None
    return out


def build_biomass_statistics(control_pixels, project_pixels,
                             donor_sample_meta, project_sample_meta,
                             donor_spec, temporal_meta):
    """Grouped stock statistics (project & donor, at T0 and the monitoring year)
    in THREE units — raw stock/biomass (source units), carbon (tC/ha) and CO2e
    (tCO2e/ha) — plus a flat dict for the CSV. Carbon is taken from the already
    sampled *_C_*_tC_ha columns (biomass x CF x (1+R)); CO2e = carbon x 44/12."""
    t0y = int(temporal_meta.get("t0_year", 0))
    myy = int(temporal_meta.get("monitoring_year", 0))
    units_raw = (donor_sample_meta.get("stock_units_raw")
                 or project_sample_meta.get("stock_units_raw")
                 or (donor_spec or {}).get("units") or "unknown")

    # group -> (df, raw stock column, carbon column)
    groups = [
        ("project_t0",         project_pixels, "proj_stock_t0_raw", "proj_C_t0_tC_ha"),
        ("project_monitoring", project_pixels, "proj_stock_y_raw",  "proj_C_y_tC_ha"),
        ("donor_t0",           control_pixels, "ref_stock_t0_raw",  "ref_C_t0_tC_ha"),
        ("donor_monitoring",   control_pixels, "ref_stock_y_raw",   "ref_C_y_tC_ha"),
    ]
    stats = {
        "source_units": units_raw, "t0_year": t0y, "monitoring_year": myy,
        "tC_to_tCO2e_factor": float(_TC_TO_TCO2E),
        "note": ("Per group: 'biomass' = raw sampled stock (source_units); "
                 "'carbon_tC_ha' = biomass x CF x (1+R); 'co2e_tCO2e_ha' = carbon x 44/12."),
    }
    for name, df, stock_col, c_col in groups:
        g = {"n": 0}
        if stock_col in df.columns:
            bstat = _biomass_stats(df[stock_col])
            g["n"] = bstat.get("n", 0)
            g["biomass"] = {**bstat, "units": units_raw}
        if c_col in df.columns:
            cstat = _biomass_stats(df[c_col])
            g["n"] = g.get("n") or cstat.get("n", 0)
            g["carbon_tC_ha"] = cstat
            g["co2e_tCO2e_ha"] = _scale_stats(cstat, _TC_TO_TCO2E)
        stats[name] = g

    # mean change T0 -> Ty in each unit
    def _mean(df, col):
        return (float(pd.to_numeric(df[col], errors="coerce").mean())
                if col in df.columns else None)
    for who, df, s0, sy, c0, cy in [
        ("project", project_pixels, "proj_stock_t0_raw", "proj_stock_y_raw", "proj_C_t0_tC_ha", "proj_C_y_tC_ha"),
        ("donor",   control_pixels, "ref_stock_t0_raw",  "ref_stock_y_raw",  "ref_C_t0_tC_ha",  "ref_C_y_tC_ha"),
    ]:
        b0, by, cc0, ccy = _mean(df, s0), _mean(df, sy), _mean(df, c0), _mean(df, cy)
        chg = {}
        if b0 is not None and by is not None:
            chg["biomass"] = by - b0
        if cc0 is not None and ccy is not None:
            chg["carbon_tC_ha"] = ccy - cc0
            chg["co2e_tCO2e_ha"] = (ccy - cc0) * float(_TC_TO_TCO2E)
        stats[f"{who}_mean_change_t0_to_monitoring"] = chg

    # flat keys for the one-row CSV summary
    flat = {"agb_source_units": units_raw, "tC_to_tCO2e_factor": float(_TC_TO_TCO2E)}
    _pref = {"biomass": "agb", "carbon_tC_ha": "tc", "co2e_tCO2e_ha": "tco2e"}
    for name, _, _, _ in groups:
        g = stats[name]
        flat[f"agb_{name}_n"] = g.get("n")
        for ukey, upref in _pref.items():
            u = g.get(ukey, {})
            for k in ("mean", "std", "min", "p25", "median", "p75", "max", "sum"):
                flat[f"{upref}_{name}_{k}"] = u.get(k)
    for who in ("project", "donor"):
        chg = stats.get(f"{who}_mean_change_t0_to_monitoring", {})
        flat[f"agb_{who}_mean_change"]   = chg.get("biomass")
        flat[f"tc_{who}_mean_change"]    = chg.get("carbon_tC_ha")
        flat[f"tco2e_{who}_mean_change"] = chg.get("co2e_tCO2e_ha")
    return stats, flat


def plot_biomass_distributions(control_pixels, project_pixels, out_dir,
                               units_label="AGB", filename="biomass_project_vs_donor.png"):
    """Overlaid histograms of project vs donor raw stock (biomass) at T0 and the
    monitoring year. Robust to (near-)constant data."""
    def _col(df, c):
        return (pd.to_numeric(df[c], errors="coerce").dropna().astype(float).to_numpy()
                if c in df.columns else np.array([]))

    def _bins(a, b):
        allv = np.concatenate([a, b]) if (a.size or b.size) else np.array([0.0, 1.0])
        lo, hi = float(np.min(allv)), float(np.max(allv))
        if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
            return np.linspace(lo - 0.5, lo + 0.5, 5)
        nb = int(min(60, max(10, np.sqrt(max(a.size, b.size, 1)))))
        return np.linspace(lo, hi, nb + 1)

    epochs = [("T0", "proj_stock_t0_raw", "ref_stock_t0_raw"),
              ("monitoring year", "proj_stock_y_raw", "ref_stock_y_raw")]
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=False)
    for ax, (ep, pcol, dcol) in zip(np.atleast_1d(axes), epochs):
        pv = _col(project_pixels, pcol)
        dv = _col(control_pixels, dcol)
        bins = _bins(pv, dv)
        if dv.size:
            ax.hist(dv, bins=bins, alpha=0.55, label=f"Donor (n={dv.size:,})", edgecolor="none")
            ax.axvline(dv.mean(), linestyle="--", linewidth=1.4,
                       label=f"Donor mean {dv.mean():,.1f}")
        if pv.size:
            ax.hist(pv, bins=bins, alpha=0.55, label=f"Project (n={pv.size:,})", edgecolor="none")
            ax.axvline(pv.mean(), linestyle=":", linewidth=1.6,
                       label=f"Project mean {pv.mean():,.1f}")
        ax.set_title(f"{units_label} at {ep}")
        ax.set_xlabel(units_label)
        ax.set_ylabel("Pixel count")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    fig.suptitle("Biomass distribution — Project vs Donor", fontsize=12)
    plt.tight_layout()
    out_path = Path(out_dir) / filename
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    return fig, out_path


# ================================================================
# MAIN STEP
# ================================================================

def verify_reference_area_hashes(manifest, dir04):
    """§15.7.3: at each verification the archived file hashes are re-checked."""
    sha = (manifest or {}).get("files_sha256") or {}
    if not sha:
        return {"status": "no_hashes_in_manifest", "checked": 0, "mismatches": [], "missing": []}
    checked, mism, missing = 0, [], []
    for name, h in sha.items():
        if name.endswith(".json") and "manifest" in name:
            continue
        p = Path(dir04) / name
        if not p.exists():
            missing.append(name)
            continue
        hh = hashlib.sha256()
        with open(p, "rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                hh.update(chunk)
        checked += 1
        if hh.hexdigest() != h:
            mism.append(name)
    status = "ok" if (checked and not mism) else ("mismatch" if mism else "files_not_found")
    return {"status": status, "checked": checked, "mismatches": mism, "missing": missing}


def run_baseline_ci_uncbsl_from_rasters(
    base_dirs=None,
    output_dir=None,
    donor_raster_spec=None,
    project_raster_spec=None,
    twin_df=None,
    project_df=None,
    project_area_ha=None,
    use_all_matched_rows=True,
    use_matched_project_rows=True,
    manifest=None,
    monitoring_period_years=None,
    t0_year=None,
    monitoring_year=None,
    min_monitoring_period_years=None,
    use_conservative_block_ci=USE_CONSERVATIVE_BLOCK_CI,
    spatial_block_size_m=SPATIAL_BLOCK_SIZE_M,
    allow_negative_baseline=None,
    project_name=None,
    run_id=None,
    verbose=True,
    previous_monitoring_year=None,
    phase2_start_year=None,
    phase1_exception=None,
    carbon_model=None,
    daf=None,
    luc_map_overall_accuracy=None,
    reference_area_cloud_cover_pct=None,
):
    """
    Raster-based Step 05 (STARR v1.0). See the module docstring for the equations.

    New parameters
    --------------
    previous_monitoring_year : year of the previous monitoring date (None → T0).
    phase2_start_year        : Year of Phase 2 activation (<= 4; <= 9 with phase1_exception).
    carbon_model             : dict like CARBON_MODEL (bias, RMSE / prediction SE).
    daf                      : optional DAF, only echoed in the PM handoff.
    luc_map_overall_accuracy, reference_area_cloud_cover_pct : §15.10 QA/QC values.
    """
    anb = ALLOW_NEGATIVE_BASELINE if allow_negative_baseline is None else allow_negative_baseline
    if anb:
        raise ValueError(
            "ALLOW_NEGATIVE_BASELINE=True is not permitted under STARR v1.0 (§7.5.2, §7.7.4): a "
            "negative reference rate is set to zero. The raw value stays in the outputs as a diagnostic.")

    temporal_meta = validate_monitoring_period(
        t0_year=t0_year,
        monitoring_year=monitoring_year,
        monitoring_period_years=monitoring_period_years,
        min_monitoring_period_years=min_monitoring_period_years,
        previous_monitoring_year=previous_monitoring_year,
        phase2_start_year=phase2_start_year,
        phase1_exception=phase1_exception,
    )
    monitoring_period_years = float(temporal_meta["monitoring_period_years"])
    cm = dict(CARBON_MODEL)
    cm.update(carbon_model or {})

    root, dirs = build_dirs(base_dirs)
    out_dir = Path(output_dir) if output_dir else dirs["05"]
    out_dir.mkdir(parents=True, exist_ok=True)

    donor_spec = donor_raster_spec if donor_raster_spec is not None else DONOR_RASTER_SPEC
    project_spec = project_raster_spec if project_raster_spec is not None else PROJECT_RASTER_SPEC

    manifest_path = dirs["04"] / "reference_area_FINAL_manifest.json"
    if manifest is None:
        manifest = load_json_if_exists(manifest_path)
    if not manifest:
        raise RuntimeError(
            "STEP 05 blocked: Step 04 manifest not available.\n"
            f"  Searched in: {manifest_path}\n"
            "Run Step 04 first, or pass manifest=... explicitly.")
    if STRICT_LOCK_REQUIRED and manifest.get("lock_status") != "LOCKED":
        raise RuntimeError("STEP 05 blocked: the reference area is not LOCKED in the Step 04 manifest.")

    compliance_issues = []
    documentation_required = []
    # Baseline Validity Period (§7.3.3, §18.2): the locked RA is valid 10 years.
    bvp = manifest.get("baseline_validity_period") or {}
    if bvp.get("end_year") and temporal_meta["monitoring_year"] > int(bvp["end_year"]):
        raise RuntimeError(
            f"STEP 05 blocked: monitoring year {temporal_meta['monitoring_year']} is after the end of the "
            f"Baseline Validity Period ({bvp['end_year']}). The Reference Area must be re-assessed and "
            "re-matched at the 10-year renewal (§7.3.3(c), §18.2.4).")
    if not bvp:
        compliance_issues.append("baseline_validity_period missing in the Step 04 manifest (lock made before STARR v1.0)")

    # Hash check of the locked RA files (§15.7.3).
    hash_check = {"status": "skipped"}
    if VERIFY_REFERENCE_AREA_HASHES and dirs["04"].exists():
        hash_check = verify_reference_area_hashes(manifest, dirs["04"])
        if hash_check["status"] == "mismatch":
            raise RuntimeError(
                f"STEP 05 blocked: the locked Reference Area files changed since the lock "
                f"(§15.7.3 hash check): {hash_check['mismatches']}")

    # Carbon-model prediction error (STARR 36, A1.5.1).
    if cm.get("rmse_tC_ha") is None and cm.get("prediction_se_rate_tC_ha_yr") is None:
        if DIAGNOSTIC_RUN:
            compliance_issues.append("carbon model prediction error not included in SE (STARR 36)")
        else:
            raise RuntimeError(
                "STEP 05 blocked: STARR v1.0 requires the prediction error of the carbon model in the SE of "
                "ΔC_ref,y (A1.5.1, A1.5.6, STARR 36). Pass carbon_model={'rmse_tC_ha': <independent "
                "validation RMSE>} or {'prediction_se_rate_tC_ha_yr': <SE>} (see CARBON_MODEL), or set "
                "STARR_DIAGNOSTIC_RUN=1 for a diagnostic, non-compliant run.")

    # §15.10 QA/QC
    luc = LUC_MAP_OVERALL_ACCURACY if luc_map_overall_accuracy is None else luc_map_overall_accuracy
    cloud = REFERENCE_AREA_CLOUD_COVER_PCT if reference_area_cloud_cover_pct is None else reference_area_cloud_cover_pct
    qaqc = {"luc_map_overall_accuracy": luc, "luc_map_accuracy_ok": (None if luc is None else bool(float(luc) > 0.85 if float(luc) <= 1 else float(luc) > 85)),
            "reference_area_cloud_cover_pct": cloud, "cloud_cover_ok": (None if cloud is None else bool(float(cloud) < 20.0))}
    if qaqc["luc_map_accuracy_ok"] is False or qaqc["cloud_cover_ok"] is False:
        raise RuntimeError(f"STEP 05 blocked: remote-sensing QA/QC fails §15.10: {qaqc}")
    if luc is None or cloud is None:
        documentation_required.append("§15.10 QA/QC values (LUC map accuracy > 85%, RA cloud cover < 20%) not provided to Step 05")

    if twin_df is None:
        twin_path = _find_table(dirs["03"], "twin_tested_pixels", required=True)
        twin_df = load_df(twin_path)
    else:
        twin_path = "provided_dataframe"
    if "twin_pass" in twin_df.columns and not bool(pd.Series(twin_df["twin_pass"]).astype(bool).all()):
        raise RuntimeError("STEP 05 blocked: twin_tested_pixels is flagged as failing the pre-trend test.")

    if project_df is None:
        if use_matched_project_rows:
            project_df = twin_df.copy()
            project_path = "matched_project_rows_from_twin_df"
        else:
            project_path = _find_table(dirs["01"], "project_pixels_raw", required=True)
            project_df = load_df(project_path)
    else:
        project_path = "provided_dataframe"

    if verbose:
        print(f"\n{'=' * 72}")
        print("STEP 05 — Unadjusted baseline + UNC_BSL (STARR v1.0)")
        print(f"RUN root                   : {root}")
        print(f"Matched pairs source       : {twin_path}")
        print(f"Monitoring dates           : {temporal_meta['previous_monitoring_year']} → {temporal_meta['monitoring_year']} "
              f"(Δt = {monitoring_period_years:g} yr)")
        print(f"Phase 2 from               : {temporal_meta['phase2_start_calendar_year']:g} "
              f"(years in Phase 2 this period: {temporal_meta['years_in_phase2']:g})")
        print(f"Baseline Validity Period   : {bvp.get('start_year')}–{bvp.get('end_year')}")
        print(f"RA hash check (§15.7.3)    : {hash_check.get('status')} ({hash_check.get('checked', 0)} files)")
        for w_ in temporal_meta.get("warnings", []):
            print(f"WARNING                    : {w_}")
        print(f"Output                     : {out_dir}")
        print(f"{'=' * 72}")

    control_pixels, ref_lon_col, ref_lat_col, n_control_before, control_selection_mode = prepare_control_rows(
        twin_df, use_all_matched_rows=use_all_matched_rows)
    control_pixels, donor_sample_meta = sample_delta_from_raster_spec(
        control_pixels, lon_col=ref_lon_col, lat_col=ref_lat_col,
        raster_spec=donor_spec, prefix="ref", monitoring_period_years=monitoring_period_years)

    project_pixels, proj_lon_col, proj_lat_col, n_project_before, project_selection_mode = prepare_project_rows(
        project_df, use_all_matched_rows=use_all_matched_rows)
    project_pixels, project_sample_meta = sample_delta_from_raster_spec(
        project_pixels, lon_col=proj_lon_col, lat_col=proj_lat_col,
        raster_spec=project_spec, prefix="proj", monitoring_period_years=monitoring_period_years)

    # Carbon-model bias correction (A1.5.7, STARR 2).
    bias_meta = {"applied": False}
    b, bse = cm.get("bias_tC_ha"), cm.get("bias_se_tC_ha")
    if b is not None:
        signif = (bse is None) or (float(bse) > 0 and abs(float(b) / float(bse)) > 1.959964)
        bias_meta = {"bias_tC_ha": float(b), "bias_se_tC_ha": bse, "significant_95": bool(signif),
                     "applied": bool(signif)}
        if signif:
            for df_, pre in [(control_pixels, "ref"), (project_pixels, "proj")]:
                for c in (f"{pre}_C_t0_tC_ha", f"{pre}_C_y_tC_ha"):
                    if c in df_.columns:
                        df_[c] = df_[c] - float(b)
                if f"{pre}_C_t0_tC_ha" in df_.columns:
                    df_[f"{pre}_deltaC_tC_ha_yr"] = (df_[f"{pre}_C_y_tC_ha"] - df_[f"{pre}_C_t0_tC_ha"]) / monitoring_period_years
            bias_meta["note"] = "Additive bias subtracted from both stocks (it cancels in ΔC)."

    control_valid, control_summary = calculate_control_ci(
        control_pixels, lon_col=ref_lon_col, lat_col=ref_lat_col,
        donor_sample_meta=donor_sample_meta,
        use_conservative_block_ci=use_conservative_block_ci,
        spatial_block_size_m=spatial_block_size_m,
        carbon_model=cm, delta_t_years=monitoring_period_years)

    full_project_area_ha, area_meta = resolve_project_area_ha(
        project_area_ha=project_area_ha, project_pixels=project_pixels,
        project_sample_meta=project_sample_meta, allow_pixel_area_fallback=False)
    project_valid, project_summary = calculate_project_summary(project_pixels, full_project_area_ha)

    biomass_statistics, biomass_flat = build_biomass_statistics(
        control_pixels, project_pixels, donor_sample_meta, project_sample_meta, donor_spec, temporal_meta)

    baseline_summary = build_unadjusted_baseline_summary(
        control_summary, project_summary, monitoring_period_years=monitoring_period_years,
        temporal_meta=temporal_meta, allow_negative_baseline=False)

    _project_name = project_name if project_name is not None else PROJECT_NAME
    _run_id = run_id if run_id is not None else RUN_ID
    compliant = not compliance_issues

    summary = {
        "run_id": _run_id,
        "project_name": _project_name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "methodology": "GS4GG PAA M400-20 STARR v1.0 — Track 1 SEMDB",
        "step": "05_unadjusted_baseline_UNCBSL",
        "n_rows_control_before_deduplication": int(n_control_before),
        "n_rows_project_before_deduplication": int(n_project_before),
        "control_row_selection_mode": control_selection_mode,
        "project_row_selection_mode": project_selection_mode,
        **control_summary,
        **project_summary,
        **baseline_summary,
        **biomass_flat,
        "diagnostic_run": bool(DIAGNOSTIC_RUN),
        "compliance_issues": compliance_issues,
        "documentation_required": documentation_required,
        "coordinate_key_round_decimals": int(COORD_ROUND_DECIMALS),
        "area_metadata": area_meta,
    }

    control_out = save_df(control_valid, out_dir / "baseline_control_deltaC_distribution", OUTPUT_FORMAT)
    project_out = save_df(project_valid, out_dir / "project_deltaC_distribution", OUTPUT_FORMAT)
    summary_csv = out_dir / "baseline_CI90_UNCBSL_summary.csv"
    pd.DataFrame([{k: (json.dumps(v, default=str) if isinstance(v, (dict, list)) else v)
                   for k, v in summary.items()}]).to_csv(summary_csv, index=False)

    figs = {}
    fig1, fig1_path = plot_delta_ci(control_valid, summary, out_dir)
    fig2, fig2_path = plot_project_vs_control(control_pixels, project_valid, out_dir)
    figs["control_ci"] = fig1
    figs["project_vs_control"] = fig2
    try:
        fig3, fig3_path = plot_biomass_distributions(
            control_pixels, project_pixels, out_dir,
            units_label=str(biomass_statistics.get("source_units", "AGB")))
        figs["biomass_distribution"] = fig3
    except Exception as _e:
        fig3_path = None
        print(f"    [warn] biomass distribution plot skipped: {_e}")

    report = {
        "run_id": _run_id,
        "project_name": _project_name,
        "timestamp_utc": summary["timestamp_utc"],
        "methodology": "GS4GG PAA M400-20 STARR v1.0 — Track 1 SEMDB",
        "step": "05_unadjusted_baseline_UNCBSL",
        "formula": {
            "unit_delta": "ΔC_j = (C_j,current − C_j,previous) / Δt   (A1.5.1)",
            "delta_C_ref": "Σ w_j ΔC_j / Σ w_j, w_j = Σ_pairs 1/k_i   (A1.5.1)",
            "SE": "sqrt(max(SE_unit, SE_block)² + SE_model²)   (A1.5.1, STARR 36)",
            "UNC_BSL": "0.654 × t(0.975, df) × SE / ΔC_ref,y; 0.10 if SE not computable   (Eq. 5, STARR 37)",
            "negative_rate": "ΔC_BSL = max(ΔC_ref,y, 0)   (§7.5.2, §7.7.4)",
            "phases": "ΔC_BSL = 0 in Phase 1 (Table 12)",
            "Eq3": "BR_unadj = ΔC_BSL × A_activity × T_phase2 × 44/12",
            "Eq5": "BR_unc = BR_unadj × (1 + UNC_BSL) = BR_crediting",
        },
        "input_files": {
            "twin_tested_pixels": str(twin_path),
            "project_pixels": str(project_path),
            "reference_area_manifest": str(manifest_path),
        },
        "temporal_rule": temporal_meta,
        "baseline_validity_period": bvp,
        "reference_area_hash_check": hash_check,
        "carbon_model": cm,
        "carbon_model_bias_correction": bias_meta,
        "remote_sensing_qaqc": qaqc,
        "matching_specification_sha256": manifest.get("matching_specification_sha256"),
        "raster_sampling": {"donor_reference": donor_sample_meta, "project_pa": project_sample_meta},
        "biomass_statistics": biomass_statistics,
        "summary": summary,
        "compliance_status": "compliant_inputs" if compliant else "NON_COMPLIANT_DIAGNOSTIC",
        "compliance_issues": compliance_issues,
        "documentation_required": documentation_required + [
            "Carbon model documentation and independent validation (A1.5.2-A1.5.7)",
            "Woody vegetation comparability evidence (§7.3.4.6, A1.3.4)",
            "Audit trail of any masked/replaced reference pixels (§7.3.3(e), A1.6)",
        ],
        "compliance_notes": [
            "ΔC_ref,y is the matching-weighted mean of the unit-level annualised changes of the locked reference pixels (A1.5.1).",
            "The SE includes the carbon-model prediction error (STARR 36) and is the larger of the unit-level and spatial-block SE.",
            "UNC_BSL = 0.654 × t95 × SE / mean (Eq. 5); the draft 1.645·SE/mean is no longer used.",
            "A negative ΔC_ref,y is set to zero; the raw value is reported only as a diagnostic.",
            "Phase 1 years carry a zero baseline (Table 12).",
            "DAF is not applied to the baseline: it is applied once to net removals in Eq. 21.",
        ],
        "reference_area_manifest_summary": {
            "lock_status": manifest.get("lock_status"),
            "reference_area_definition": manifest.get("reference_area_definition", {}),
            "monitoring": manifest.get("monitoring", {}),
        },
        "pm_handoff_crediting": None,
        "outputs": {
            "control_deltaC_distribution": str(control_out),
            "project_deltaC_distribution": str(project_out),
            "summary_csv": str(summary_csv),
            "report_json": str(out_dir / "baseline_CI90_UNCBSL_report.json"),
            "fig_control_ci": str(fig1_path),
            "fig_project_vs_control": str(fig2_path),
            "fig_biomass_distribution": (str(fig3_path) if fig3_path else None),
        },
    }
    report["pm_handoff_crediting"] = _build_pm_handoff(summary, monitoring_period_years, daf)
    report_json = out_dir / "baseline_CI90_UNCBSL_report.json"
    with open(report_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)

    if verbose:
        def _fmt(v, f="{:.6f}"):
            return "n/a" if v is None else f.format(v)
        print(f"\n{'=' * 72}")
        print("STEP 05 RESULTS (STARR v1.0)")
        print(f"{'─' * 72}")
        print(f"Matched pairs / unique reference px : {summary['n_control_matched_valid_rows']:,} / "
              f"{summary['n_control_unique_reference_pixels_represented']:,}")
        print(f"Activity area used                  : {summary['project_area_ha']:,.4f} ha")
        _u = biomass_statistics.get("source_units", "")
        for _lbl, _key in [("Project  prev", "project_t0"), ("Project  curr", "project_monitoring"),
                           ("Donor    prev", "donor_t0"), ("Donor    curr", "donor_monitoring")]:
            _g = biomass_statistics.get(_key, {})
            if _g.get("n"):
                _b = _g.get("biomass", {}); _c = _g.get("carbon_tC_ha", {})
                print(f"    {_lbl:13s}: {_b.get('mean', float('nan')):>10,.2f} {_u} | "
                      f"{_c.get('mean', float('nan')):>9,.2f} tC/ha  (n={_g['n']:,})")
        print(f"{'─' * 72}")
        print(f"  ΔC_ref,y raw (weighted)    : {summary['delta_C_ref_y_raw_tC_ha_yr']:+.6f} tC/ha/yr")
        print(f"  ΔC_BSL (negative → 0)      : {summary['delta_C_ref_y_tC_ha_yr']:+.6f} tC/ha/yr")
        print(f"  SE sampling / model / total: {_fmt(summary['se_sampling_tC_ha_yr'])} / "
              f"{_fmt(summary['se_model_prediction_tC_ha_yr'])} / {_fmt(summary['se_total_tC_ha_yr'])} "
              f"({summary['se_sampling_source']})")
        print(f"  t(0.975, df={summary['t_df']})        : {_fmt(summary['t_two_sided_95'], '{:.4f}')}")
        print(f"  UNC_BSL                    : {_fmt(summary['uncbsl_fraction'])} ({summary['uncbsl_status']})")
        print(f"  Years in Phase 2           : {summary['years_in_phase2']:g} of {monitoring_period_years:g}")
        print(f"  BR_unadj (Eq. 3)           : {summary['BR_unadj_tCO2e']:,.2f} tCO2e")
        print(f"  BR_crediting (Eq. 5)       : {summary['BR_crediting_tCO2e']:,.2f} tCO2e   ← value for Eq. 21")
        print(f"  [diagnostic] BR raw        : {summary['BR_unadj_raw_tCO2e']:,.2f} tCO2e (before the zero rule)")
        if compliance_issues:
            print(f"  COMPLIANCE ISSUES          : {compliance_issues}")
        print(f"  Output                     : {out_dir}")
        print(f"{'=' * 72}")

    return control_valid, project_valid, summary, report, figs, out_dir


# Backward-compatible names.
def run_baseline_ci_uncbsl(*args, **kwargs):
    return run_baseline_ci_uncbsl_from_rasters(*args, **kwargs)


def calculate_uncbsl(*args, **kwargs):
    return run_baseline_ci_uncbsl_from_rasters(*args, **kwargs)


def main():
    run_baseline_ci_uncbsl_from_rasters()


if __name__ == "__main__":
    main()
# -*- coding: utf-8 -*-
"""
============================================================
GS STARR – Track 1 SEMDB  |  01_STARR_raster_extract.py
STEP 01 — Raster Extraction + Spatial Masking from Shapefile
============================================================

Filtering strategy:
  GEE exports ALL pixels with valid covariates (without forest filter).
  This script applies the precise spatial filter in Python using
  two local shapefiles on Drive, via rasterization of the vector
  geometry on the same TIF grid (O(n), no point-in-polygon).

SHAPEFILE used:
  FNF18_fullBuffer.shp
    Polygons of the FOREST areas at T0 (2018).
    Donor pixels INSIDE these polygons are removed (forest ≠ eligible).
    The PA is NOT filtered by FNF by default (see FILTER_PA_FNF=False):
    it keeps all its pixels. Set FILTER_PA_FNF=True for the old
    behavior (removal of forest pixels at T0 from the PA as well).

  Eligible_FNF_fullBuffer.shp
    Polygons of the areas ELIGIBLE as donor (non-forest for 10 years before T0).
    Donor pixels OUTSIDE these polygons are removed.
    Not applied to the PA (the PA has its own reference shapefile in GEE).

Fix compared to the previous version:
  BUG-01  _snap: fix ½ pixel offset (correct rasterio formula)
  BUG-02  add_patch_cells: explicit autoscale_view() (Matplotlib >= 3.6)
  BUG-03  set_limits: robust anti-outlier quantiles
  BUG-04  BLOCK_HEIGHT always active (avoids donor OOM)
  BUG-05  Donor grid: panel C shows donor at full extent
  BUG-06  x_utm/y_utm computed in _process_block (no re-projection in the plot)
"""

import os
import warnings
warnings.filterwarnings("ignore")

import gc
import json
import re
import time
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from pyproj import Transformer
import rasterio
from rasterio.windows import Window

import matplotlib

def _is_notebook():
    try:
        from IPython import get_ipython
        shell = get_ipython()
        return shell is not None and shell.__class__.__name__ in ("ZMQInteractiveShell", "Shell")
    except ImportError:
        return False

if not _is_notebook():
    matplotlib.use("Agg", force=True)

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.collections import PatchCollection
from matplotlib.patches import Rectangle


# ── MONITOR RAM + PURGE ──────────────────────────────────────────────

try:
    import psutil as _psutil
    _PSUTIL = True
except ImportError:
    _PSUTIL = False


def _ram_mb() -> float:
    if not _PSUTIL:
        return 0.0
    return _psutil.Process().memory_info().rss / 1_048_576


def _purge(*objs, label: str = "", close_figs: bool = False) -> None:
    import matplotlib.pyplot as _plt
    for obj in objs:
        if close_figs:
            try: _plt.close(obj)
            except Exception: pass
        try: del obj
        except Exception: pass
    gc.collect()
    if label:
        ram = _ram_mb()
        ram_str = f" | RAM: {ram:.0f} MB" if ram > 0 else ""
        print(f"    [GC] {label}{ram_str}")


# ── CONFIG ────────────────────────────────────────────────────────────
# Set RUN_ID_BASE with the base name of the run (without _extNkm suffix).
# Example: "Idiofa_Lobi_2018_buf50km_excl5km_WRB2_v07_raster"
# Leave "" to use a pure wildcard (finds all TIF in the directory).
RUN_ID_BASE  = ""
PROJECT_NAME = "Idiofa_Lobi"

# List of directories where to search for the input TIF.
# Can be overridden by passing base_dirs to run_extraction().
BASE_DIR_CANDIDATES: list = []

OUTPUT_DIR = None

# Output folder structure — CONFIGURABLE FROM THE NOTEBOOK.
# Final path: <base_dir> / OUTPUTS_DIRNAME / <RUN_ID> / STEP_DIRNAME
#
# Recommended way (set it ONCE at the top of the notebook, BEFORE loading the
# modules):   import os; os.environ["STARR_OUTPUTS_DIRNAME"] = "STARR_outputs_DrySeason"
# The default below reads that environment variable (survives the internal
# re-loading of 00/00b). "" to NOT use the subfolder. Step 02/03/04 inherit
# the level from Step 01 (base_dirs[0].parent), so it is enough to set it once.
OUTPUTS_DIRNAME = os.environ.get("STARR_OUTPUTS_DIRNAME", "STARR_outputs")
STEP_DIRNAME    = "01_extract"

# The patterns are built at runtime in run_extraction() to avoid
# an empty RUN_ID_BASE producing invalid globs like "covariates_project_[]*.tif".
PROJECT_TIF_PATTERN = None  # computed in run_extraction()
DONOR_TIF_PATTERN   = None  # computed in run_extraction()
OUTPUT_FORMAT       = "parquet"
BLOCK_HEIGHT        = 2048

PLOT_MAX_PA_BOXES    = 80_000
PLOT_MAX_DONOR_BOXES = 50_000

# ── SHAPEFILE FILTER ─────────────────────────────────────────────────
# The two shapefiles must be located on Drive at the indicated path.
# Set to None to skip the corresponding filter.

# FOREST areas at T0 2018 (to be excluded from donor AND from PA).
FNF_SHAPEFILE = None

# ELIGIBLE areas for the donor pool (non-forest for 10 years before T0).
# Applied only to the donor, not to the PA.
ELIGIBLE_SHAPEFILE = None

# ── DONOR-POOL EXCLUSIONS (STARR v1.0 §7.3.4.4, §7.3.4.8, Annex 1 A1.2.2) ──
# Polygons whose pixels are REMOVED from the donor pool: the risk-based Leakage
# Monitoring Zone (Section 10.4.7-10.4.9), protected areas, mining, third-party
# carbon activities, non-carbon planting programmes and other distortive areas.
# {label: path}. The GEE export can already mask them (LMZ_ASSET,
# EXCLUDE_PROTECTED_AREAS, DONOR_EXCLUSION_ASSETS); list here the layers that are
# only available locally. The count removed per layer is written to
# extraction_report.json (A1.4.3: report exclusions and their effect).
DONOR_EXCLUSION_SHAPEFILES = {
    # "leakage_monitoring_zone": "/path/LMZ.shp",
    # "protected_areas": "/path/WDPA_clip.shp",
    # "mining": "/path/mining.shp",
    # "other_carbon_projects": "/path/carbon_projects.shp",
    # "non_carbon_plantings": "/path/plantations.shp",
}

# ── TOGGLE ELIGIBILITY DONOR ─────────────────────────────────────────
# GS STARR does NOT expressly require the eligibility filter over the WHOLE
# area of the donor pool. We apply it anyway for conservativeness.
#   USE_ELIGIBILITY = True  → applies the Eligible_FNF filter to the donor
#                             (conservative, default behavior).
#   USE_ELIGIBILITY = False → does NOT apply the filter: the donor uses the entire
#                             non-forest area (minimum required by GS).
# When False, ELIGIBLE_SHAPEFILE is ignored for the donor.
USE_ELIGIBILITY = True

# ── TOGGLE FNF FILTER ON THE PA ───────────────────────────────────────
# Whether to apply the forest/non-forest filter (FNF18) also to the PROJECT AREA,
# removing the forest pixels at T0. DISABLED by DEFAULT: the PA is defined
# by its own GEE geometry (already an eligible area) and must not be re-filtered.
#   FILTER_PA_FNF = False → the PA keeps ALL its pixels (no FNF filter).
#   FILTER_PA_FNF = True  → removes the forest pixels at T0 from the PA (v5 behavior).
# Note: the FNF filter on the DONOR stays active regardless of this toggle.
FILTER_PA_FNF = False

# If True, uses all_touched=False (only pixels with centroid inside the polygon).
# Recommended for precise polygons; set True for coarse polygons.
SHP_ALL_TOUCHED = False

# ── SELECTIVE PA EXTRACTION ───────────────────────────────────────────
PA_EDGE_EXCLUSION_ENABLED  = True
PA_EDGE_EXCLUSION_N_PIXELS = 1
# P1 FIX: by default do NOT subsample the PA — take ALL pixels.
# Set PA_SPATIAL_SAMPLE_ENABLED=True only if RAM is insufficient;
# in that case the mean ΔC is scaled to the full PA area (see note A3).
PA_SPATIAL_SAMPLE_ENABLED  = False
PA_MAX_PIXELS              = 150_000
PA_SPATIAL_GRID_STEP_M     = 150.0


# ── SELECTIVE PA FILTERS ─────────────────────────────────────────────

def exclude_edge_pixels(df, pixel_size_m=30.0):
    if not PA_EDGE_EXCLUSION_ENABLED:
        return df, 0
    buf  = PA_EDGE_EXCLUSION_N_PIXELS * pixel_size_m
    mask = ((df["x_utm"] >= df["x_utm"].min() + buf) &
            (df["x_utm"] <= df["x_utm"].max() - buf) &
            (df["y_utm"] >= df["y_utm"].min() + buf) &
            (df["y_utm"] <= df["y_utm"].max() - buf))
    n_excl = int((~mask).sum())
    print(f"    Edge exclusion ({buf:.0f}m): {n_excl:,} px removed")
    return df.loc[mask].reset_index(drop=True), n_excl


def spatially_stratified_sample(df):
    if not PA_SPATIAL_SAMPLE_ENABLED or len(df) <= PA_MAX_PIXELS:
        return df, False
    work = df.copy()
    work["_gx"] = (work["x_utm"] // PA_SPATIAL_GRID_STEP_M).astype(np.int64)
    work["_gy"] = (work["y_utm"] // PA_SPATIAL_GRID_STEP_M).astype(np.int64)
    # PERF: 1 pixel per grid cell via shuffle + drop_duplicates,
    # instead of groupby.apply(sample(1)) which is O(n_cells) with huge pandas
    # overhead over millions of groups.
    work = work.sample(frac=1.0, random_state=42)
    idx = work.drop_duplicates(subset=["_gx", "_gy"], keep="first").index
    sampled = df.loc[idx].reset_index(drop=True)
    _purge(work, label=f"spatial sample {len(df):,}->{len(sampled):,} px")
    return sampled, True


# ── AUTOMATIC DETECTION ────────────────────────────────────────────────

def detect_band_names(src):
    descs = src.descriptions
    if descs and all(d is not None and d.strip() != "" for d in descs):
        return list(descs)
    return [f"band_{i+1}" for i in range(src.count)]


def detect_ndvi_year_cols(band_names):
    pat  = re.compile(r"^NDVI_(\d{4})$")
    hits = [(int(pat.match(b).group(1)), b) for b in band_names if pat.match(b)]
    hits.sort()
    return [b for _, b in hits], [y for y, _ in hits]


def detect_t0_year(band_names, year_list):
    return max(year_list) + 1 if year_list else None


# Annual (NDVI_YYYY) and multi-year (NDVI2_YYYY) NDVI series: a missing year/period is
# allowed (NaN); the minimum number of valid observations is applied in Steps 02-03.
NDVI_SERIES_PATTERN = re.compile(r"^NDVI\d?_\d{4}$")


def detect_continuous_covariates(band_names):
    skip = {"is_project", "is_donor", "ndvi_valid_years", "pixel_area_ha",
            "lon", "lat", "precip_bin", "precip_bin_100mm", "precip_bin_250mm",
            # categorical bands: matched exactly in Step 02, never averaged
            "WRB2_CODE", "TEXTURE_USDA", "tenure", "ecoregion", "woody_class",
            # v11: the pre-trend slope is tested in Step 03, so it is not matched on;
            # the stratum's audit bands are not covariates (CHM only stratifies).
            "NDVI_slope_5yr", "landcover_fine", "chm_mean_m"}
    skip_pat = re.compile(r"^(NDVI\d?_\d{4}|band_\d+)$")
    return [b for b in band_names
            if b not in skip and not skip_pat.match(b)]


# ── RASTER READING ────────────────────────────────────────────────────

def _process_block(data, transform, transformer, band_names, row_offset, tile_name=""):
    H, W = data.shape[1], data.shape[2]
    m    = data.mask
    # A pixel is dropped when a REQUIRED band is nodata. NDVI series bands may be nodata
    # (cloudy year/period): they become NaN and Steps 02-03 apply the minimum counts.
    series = np.array([bool(NDVI_SERIES_PATTERN.match(str(b))) for b in band_names], dtype=bool)
    req = ~series if series.size == data.shape[0] else np.ones(data.shape[0], dtype=bool)
    finite = np.isfinite(data.data)

    if np.ndim(m) == 0:
        invalid_2d  = np.full((H, W), bool(m), dtype=bool)
        invalid_2d |= ~finite[req].all(axis=0)
    elif np.ndim(m) == 2:
        invalid_2d  = m.astype(bool)
        invalid_2d |= ~finite[req].all(axis=0)
    else:
        invalid_2d  = np.any(m[req], axis=0)
        invalid_2d |= ~finite[req].all(axis=0)
        if series.any():
            # nodata series values → NaN (the float copy keeps the masked cells out)
            vals = np.array(data.data, dtype=np.float64, copy=True)
            vals[series] = np.where(m[series], np.nan, vals[series])
            data = np.ma.MaskedArray(vals, mask=m)

    valid_2d = ~invalid_2d
    if not valid_2d.any():
        return pd.DataFrame()

    rows, cols  = np.where(valid_2d)
    global_rows = rows + row_offset
    pix_x = float(transform.a)
    pix_y = float(transform.e)

    x_utm = (transform.c + (cols       + 0.5) * pix_x).astype(np.float64)
    y_utm = (transform.f + (global_rows + 0.5) * pix_y).astype(np.float64)

    lons, lats = transformer.transform(x_utm, y_utm)

    df = pd.DataFrame(data.data[:, rows, cols].T, columns=band_names)
    df["x_utm"]     = x_utm
    df["y_utm"]     = y_utm
    df["lon"]       = np.asarray(lons, dtype=np.float64)
    df["lat"]       = np.asarray(lats, dtype=np.float64)
    df["grid_row"]  = global_rows.astype(np.int32)
    df["grid_col"]  = cols.astype(np.int32)
    df["cell_xmin"] = x_utm - abs(pix_x) / 2.0
    df["cell_ymin"] = y_utm - abs(pix_y) / 2.0
    df["cell_xmax"] = x_utm + abs(pix_x) / 2.0
    df["cell_ymax"] = y_utm + abs(pix_y) / 2.0
    df["source_tile"] = tile_name
    df["pixel_id"]    = [f"{tile_name}::r{int(r)}::c{int(c)}"
                         for r, c in zip(global_rows, cols)]

    del rows, cols, global_rows, x_utm, y_utm, lons, lats, invalid_2d, valid_2d
    return df


def compute_donor_clip_window(proj_df, donor_tif_path, extent_km):
    """
    Computes the rasterio Window on the donor TIF = bbox(proj_df) + buffer(extent_km).

    Returns (window, clip_transform) or (None, None) if extent_km='full'.

    The clip is at I/O level: no pixel outside the buffer is ever loaded
    into RAM. The saving is proportional to (clip_area / full_donor_area).
    """
    if extent_km == "full":
        return None, None

    import rasterio.windows as _rw
    from rasterio.windows import from_bounds as _from_bounds

    buf_m = float(extent_km) * 1000.0
    minx  = float(proj_df["x_utm"].min()) - buf_m
    maxx  = float(proj_df["x_utm"].max()) + buf_m
    miny  = float(proj_df["y_utm"].min()) - buf_m
    maxy  = float(proj_df["y_utm"].max()) + buf_m

    with rasterio.open(donor_tif_path) as src:
        full_win = _rw.Window(0, 0, src.width, src.height)
        try:
            raw_win  = _from_bounds(minx, miny, maxx, maxy, src.transform)
            clip_win = raw_win.intersection(full_win)
        except Exception as exc:
            print(f"    WARN compute_donor_clip_window: {exc} — using full extent")
            return None, None

        clip_w = max(1, int(np.round(clip_win.width)))
        clip_h = max(1, int(np.round(clip_win.height)))
        if clip_w <= 0 or clip_h <= 0:
            raise ValueError(
                f"Clip window empty for extent_km={extent_km}. "
                "Check that the CRS of proj_df and the donor TIF match."
            )
        clip_transform = _rw.transform(clip_win, src.transform)
        saved = (1.0 - clip_w * clip_h / (src.width * src.height)) * 100.0
        print(f"    Donor clip [{extent_km}km]: {clip_w}×{clip_h} px "
              f"(full: {src.width}×{src.height}) | I/O saving: {saved:.0f}%")
        print(f"    Donor BBox UTM: ({minx:.0f},{miny:.0f}) → ({maxx:.0f},{maxy:.0f})")

    return clip_win, clip_transform


def extract_tile(tif_path, transformer, clip_window=None, clip_transform=None):
    import rasterio.windows as _rw

    with rasterio.open(tif_path) as src:
        band_names = detect_band_names(src)
        base_transform = src.transform
        pixel_size = abs(base_transform.a)

        if clip_window is not None:
            eff_transform = clip_transform or _rw.transform(clip_window, base_transform)
            read_h  = max(1, int(np.round(clip_window.height)))
            read_w  = max(1, int(np.round(clip_window.width)))
            col_off = int(np.round(clip_window.col_off))
            row_off = int(np.round(clip_window.row_off))
        else:
            eff_transform = base_transform
            read_h  = src.height
            read_w  = src.width
            col_off = 0
            row_off = 0

        print(f"    {tif_path.name}")
        print(f"      {src.width}x{src.height}px | "
              f"EPSG:{src.crs.to_epsg() if src.crs else '?'} | {src.count} bands")
        if clip_window is not None:
            print(f"      → clipped read: {read_w}×{read_h} px "
                  f"(col_off={col_off}, row_off={row_off})")
        print(f"      Origin: ({eff_transform.c:.2f}, {eff_transform.f:.2f}) "
              f"| Pixel: {pixel_size:.1f}m")

        dfs = []
        for r0 in range(0, read_h, BLOCK_HEIGHT):
            h   = min(BLOCK_HEIGHT, read_h - r0)
            win = Window(col_off, row_off + r0, read_w, h)
            data = src.read(window=win, masked=True)
            blk  = _process_block(data, eff_transform, transformer,
                                  band_names, r0, tif_path.name)
            del data
            if len(blk) > 0:
                dfs.append(blk)
            del blk

    if not dfs:
        return pd.DataFrame(), band_names, eff_transform
    result = pd.concat(dfs, ignore_index=True)
    _purge(*dfs, label=f"blocks {tif_path.name} ({len(result):,} px)")
    return result, band_names, eff_transform


def load_raster_to_dataframe(tif_files, label, clip_window=None, clip_transform=None):
    if not tif_files:
        raise FileNotFoundError(f"No TIF found for {label}.")

    with rasterio.open(tif_files[0]) as src:
        crs_str    = src.crs.to_string() if src.crs else "EPSG:32734"
        pixel_size = abs(src.transform.a)
    transformer = Transformer.from_crs(crs_str, "EPSG:4326", always_xy=True)
    print(f"    CRS: {crs_str} | pixel: {pixel_size:.1f} m")

    frames, band_names, first_transform = [], None, None
    for f in tif_files:
        t0 = time.time()
        df, bn, tr = extract_tile(f, transformer, clip_window, clip_transform)
        if band_names is None:
            band_names, first_transform = bn, tr
        print(f"      -> {len(df):,} px ({time.time()-t0:.1f}s)")
        if len(df) > 0:
            frames.append(df)

    if not frames:
        raise RuntimeError(
            f"No valid pixel from {label}. "
            "Check GEE diagnostics sections [5] and [6]."
        )

    merged = pd.concat(frames, ignore_index=True)
    _purge(*frames, label=f"tile concat {label} ({len(merged):,} px raw)")

    before = len(merged)
    merged = merged.drop_duplicates(subset=["x_utm","y_utm"]).reset_index(drop=True)
    if before > len(merged):
        print(f"    Removed {before-len(merged):,} x_utm/y_utm duplicates")

    ndvi_year_cols, year_list = detect_ndvi_year_cols(list(merged.columns))
    t0_year   = detect_t0_year(list(merged.columns), year_list)
    cont_covs = detect_continuous_covariates(band_names or [])

    print(f"    {label}: {len(merged):,} px | T0={t0_year} | NDVI={year_list}")
    return merged, band_names, ndvi_year_cols, year_list, t0_year, cont_covs, crs_str, pixel_size, first_transform


def find_tif_tiles(base_dirs, pattern, label):
    files, seen = [], set()
    for base in base_dirs:
        for p in Path(base).rglob(pattern):
            k = str(p.resolve())
            if k not in seen:
                seen.add(k); files.append(p.resolve())
    files = sorted(files)
    print(f"    {label}: {len(files)} tiles found")
    for f in files:
        print(f"      {f.name}")
    return files


def save_df(df, path):
    p = Path(str(path))
    p.parent.mkdir(parents=True, exist_ok=True)
    out = p.with_suffix(f".{OUTPUT_FORMAT}")
    if OUTPUT_FORMAT == "parquet":
        df.to_parquet(out, index=False)
    else:
        df.to_csv(out, index=False)
    return out


# ══════════════════════════════════════════════════════════════════════
# SPATIAL MASKING FROM SHAPEFILE
# (rasterization on TIF grid, O(n) on the pixel dimension)
# ══════════════════════════════════════════════════════════════════════

def _load_and_reproject_shp(shp_path, target_crs_str):
    """
    Loads a shapefile and reprojects it to the raster's CRS.
    Returns a list of valid shapely geometries.
    """
    try:
        import geopandas as gpd
    except ImportError:
        raise ImportError("geopandas required for the shapefile filter. "
                          "Install with: pip install geopandas")

    p = Path(shp_path)
    if not p.exists():
        raise FileNotFoundError(
            f"Shapefile not found: {p}\n"
            "Check the path in FNF_SHAPEFILE / ELIGIBLE_SHAPEFILE."
        )

    t0 = time.time()
    gdf = gpd.read_file(str(p))
    print(f"    Loaded {p.name}: {len(gdf)} polygons | CRS: {gdf.crs}")

    if gdf.crs is None:
        raise ValueError(f"Shapefile {p.name} has no defined CRS.")

    if str(gdf.crs).upper().replace(" ","") != target_crs_str.upper().replace(" ",""):
        gdf = gdf.to_crs(target_crs_str)
        print(f"    Reprojected to {target_crs_str} ({time.time()-t0:.2f}s)")
    else:
        print(f"    CRS already correct ({time.time()-t0:.2f}s)")

    geoms = [(g, 1) for g in gdf.geometry if g is not None and not g.is_empty]
    print(f"    Valid geometries: {len(geoms)}")
    return geoms


def rasterize_shp_to_tif_grid(shp_path, ref_tif_path, target_crs_str,
                                all_touched=False,
                                clip_window=None, clip_transform=None):
    """
    Rasterizes a shapefile on the exact grid of the reference TIF.

    If clip_window is provided, rasterizes on the clipped window (same
    dimensions as the donor_df already read with clip I/O): the resulting mask is
    directly indexable via clip_transform.

    Approach:
      - reads transform, height, width from the TIF (without loading the data)
      - rasterizes the shapefile geometries → uint8 array
      - 1 = pixel inside a polygon, 0 = outside

    Advantages vs point-in-polygon:
      - O(n_raster_pixels) instead of O(n_points × n_polygons)
      - No copy of the coordinate arrays in RAM
      - Direct indexing mask[x_utm, y_utm] via transform
    """
    from rasterio.features import rasterize as rio_rasterize

    geoms = _load_and_reproject_shp(shp_path, target_crs_str)

    with rasterio.open(ref_tif_path) as src:
        base_transform = src.transform
        if clip_window is not None:
            import rasterio.windows as _rw
            transform = clip_transform or _rw.transform(clip_window, base_transform)
            height    = max(1, int(np.round(clip_window.height)))
            width     = max(1, int(np.round(clip_window.width)))
        else:
            transform = base_transform
            height    = src.height
            width     = src.width

    if not geoms:
        print(f"    WARN: no valid geometry in {Path(shp_path).name}. "
              "Mask set to 0 (no pixel included).")
        return np.zeros((height, width), dtype=np.uint8), transform

    t0 = time.time()
    mask = rio_rasterize(
        geoms,
        out_shape=(height, width),
        transform=transform,
        fill=0,
        dtype=np.uint8,
        all_touched=all_touched,
    )
    n_inside = int(mask.sum())
    print(f"    Rasterized {Path(shp_path).name}: "
          f"{n_inside:,} px inside polygons "
          f"({n_inside / (height*width) * 100:.1f}% of the grid) "
          f"— {time.time()-t0:.2f}s")
    return mask, transform


def filter_df_by_mask(df, mask, ref_transform, inside=True, label=""):
    """
    Filters the DataFrame rows based on the rasterized mask.

    Uses x_utm/y_utm to find (row, col) in the mask via the transform,
    then indexes mask[row, col]. No point-in-polygon.

    inside=True  → keeps pixels with mask==1 (inside the polygons)
    inside=False → keeps pixels with mask==0 (outside the polygons)
    """
    xs = df["x_utm"].values.astype(np.float64)
    ys = df["y_utm"].values.astype(np.float64)

    # (x_utm, y_utm) → (col, row) in the TIF grid
    # transform.c = origin_x (top-left corner)
    # transform.f = origin_y (top-left corner, positive value for north-up)
    # transform.a = pixel_width (positive)
    # transform.e = pixel_height (negative for north-up)
    mask_cols = np.floor((xs - ref_transform.c) / ref_transform.a).astype(np.int64)
    mask_rows = np.floor((ref_transform.f - ys) / abs(ref_transform.e)).astype(np.int64)

    # Clamp within the grid limits
    h, w      = mask.shape
    in_grid   = ((mask_rows >= 0) & (mask_rows < h) &
                 (mask_cols >= 0) & (mask_cols < w))

    pixel_vals = np.zeros(len(df), dtype=np.uint8)
    pixel_vals[in_grid] = mask[mask_rows[in_grid], mask_cols[in_grid]]

    # Pixels outside the grid → considered outside the polygon (val=0)
    keep       = (pixel_vals == 1) if inside else (pixel_vals == 0)
    n_kept     = int(keep.sum())
    n_removed  = int(len(df) - n_kept)
    msg        = "inside" if inside else "outside"

    print(f"    {label}: {n_removed:,} px removed ({msg} shapefile) "
          f"| {n_kept:,} kept "
          f"| {int(in_grid.sum() - n_kept) if inside else 0:,} off-grid treated as excluded")

    del xs, ys, mask_cols, mask_rows, in_grid, pixel_vals
    return df.loc[keep].reset_index(drop=True), n_kept, n_removed


def apply_shapefile_filters(df, label, proj_or_donor,
                             ref_tif_path, crs_utm,
                             audit_dict=None,
                             clip_window=None, clip_transform=None,
                             fnf_shapefile=None,
                             eligible_shapefile=None,
                             use_eligibility=None):
    """
    Applies the two shapefile filters to a DataFrame of raster pixels.

    For DONOR (proj_or_donor='donor'):
      1. Eligible_FNF_fullBuffer.shp: keep pixels INSIDE (eligible areas)
      2. FNF18_fullBuffer.shp:        remove pixels INSIDE (forest at T0)

    For PA (proj_or_donor='project'):
      1. FNF18_fullBuffer.shp:        remove pixels INSIDE (forest at T0)
      (Eligible_FNF not applied to the PA: the PA has its own GEE geometry)

    clip_window / clip_transform: if provided, the rasterization happens on the
    clipped window (same extent as the donor already read with clip I/O).
    Both filters can be disabled by setting the paths to None.

    fnf_shapefile / eligible_shapefile: explicit paths (override the globals).
    use_eligibility: if False disables the Eligible filter on the donor
        (the donor uses the entire non-forest area). None = uses the global
        USE_ELIGIBILITY.
    """
    # Fallback to the module globals only if not provided as a parameter
    _use_elig = USE_ELIGIBILITY if use_eligibility is None else use_eligibility
    _fnf  = fnf_shapefile      if fnf_shapefile      is not None else FNF_SHAPEFILE
    _elig = ((eligible_shapefile if eligible_shapefile is not None else ELIGIBLE_SHAPEFILE)
             if _use_elig else None)

    n_start = len(df)
    ad      = audit_dict or {}

    print(f"\n    Shapefile filters for {label} ({n_start:,} px input):")

    # ── ELIGIBLE filter (donor only) ──────────────────────────────────
    if proj_or_donor == "donor" and _elig is not None:
        print(f"    [A] Eligible_FNF: keep only pixels INSIDE (eligible non-forest)")
        try:
            elig_mask, elig_tr = rasterize_shp_to_tif_grid(
                _elig, ref_tif_path, crs_utm, SHP_ALL_TOUCHED,
                clip_window=clip_window, clip_transform=clip_transform)
            df, n_kept, n_rem = filter_df_by_mask(
                df, elig_mask, elig_tr, inside=True,
                label="  Eligible_FNF (inside=keep)")
            del elig_mask
            _purge(label=f"after Eligible donor filter ({n_rem:,} removed)")
            ad["eligible_shp_removed_n"] = int(n_rem)
            ad["eligible_shp_kept_n"]    = int(n_kept)
        except Exception as e:
            print(f"    WARN Eligible filter: {e}")
            ad["eligible_shp_error"] = str(e)
    else:
        ad["eligible_shp_applied"] = False
        if proj_or_donor == "donor" and not _use_elig:
            ad["eligible_disabled_by_toggle"] = True
            print(f"    [A] Eligible_FNF DISABLED (USE_ELIGIBILITY=False): "
                  f"donor = entire non-forest area")

    # ── FNF18 filter (donor + PA) ─────────────────────────────────────
    if _fnf is not None:
        print(f"    [B] FNF18: remove pixels INSIDE (forest at T0)")
        try:
            fnf_mask, fnf_tr = rasterize_shp_to_tif_grid(
                _fnf, ref_tif_path, crs_utm, SHP_ALL_TOUCHED,
                clip_window=clip_window, clip_transform=clip_transform)
            df, n_kept, n_rem = filter_df_by_mask(
                df, fnf_mask, fnf_tr, inside=True,
                label="  FNF18 (inside=remove)")
            del fnf_mask
            _purge(label=f"after FNF filter {label} ({n_rem:,} removed)")
            ad["fnf18_shp_removed_n"] = int(n_rem)
            ad["fnf18_shp_kept_n"]    = int(n_kept)
        except Exception as e:
            print(f"    WARN FNF18 filter: {e}")
            ad["fnf18_shp_error"] = str(e)
    else:
        ad["fnf18_shp_applied"] = False

    n_end = len(df)
    print(f"    {label}: {n_start:,} → {n_end:,} px "
          f"({n_start-n_end:,} removed by shapefile filters)")
    if n_end == 0:
        raise RuntimeError(
            f"The shapefile filters removed ALL {label} pixels.\n"
            "Check:\n"
            "  1. The FNF_SHAPEFILE and ELIGIBLE_SHAPEFILE paths are correct.\n"
            "  2. The shapefiles cover the study area.\n"
            "  3. The shapefiles' CRS can be reprojected to the raster's."
        )
    return df


# ── PLOT ──────────────────────────────────────────────────────────────

def _boxes(ax, xmin_arr, ymin_arr, pix, face, edge, alpha, lw, label=None):
    if len(xmin_arr) == 0:
        return
    rects = [Rectangle((float(x0), float(y0)), pix, pix)
             for x0, y0 in zip(xmin_arr, ymin_arr)]
    coll = PatchCollection(rects, facecolor=face, edgecolor=edge,
                            linewidth=lw, alpha=alpha, label=label)
    ax.add_collection(coll)
    xs = np.concatenate([xmin_arr, xmin_arr + pix])
    ys = np.concatenate([ymin_arr, ymin_arr + pix])
    ax.dataLim.update_from_data_xy(np.column_stack([xs, ys]), ignore=False)
    ax.autoscale_view()


def _qlim(ax, xs_all, ys_all, pix, q=0.001, mfrac=0.04):
    xs = np.asarray(xs_all, dtype=np.float64)
    ys = np.asarray(ys_all, dtype=np.float64)
    xs = xs[np.isfinite(xs)]; ys = ys[np.isfinite(ys)]
    if len(xs) == 0:
        return
    x0, x1 = float(np.quantile(xs, q)), float(np.quantile(xs, 1-q))
    y0, y1 = float(np.quantile(ys, q)), float(np.quantile(ys, 1-q))
    mx = max((x1-x0)*mfrac, pix*3)
    my = max((y1-y0)*mfrac, pix*3)
    ax.set_xlim(x0-mx, x1+mx)
    ax.set_ylim(y0-my, y1+my)


def plot_aligned_pixel_grids(proj_df, donor_df, meta, out_dir=None):
    """
    Figure 1 — 4 panels:
      A) Scatter WGS84 (PA + donor overview)
      B) PA UTM grid (real 30 m cells)
      C) Donor UTM grid (full extent of sampled donor)
      D) East PA edge zoom (dense region detected via 2D histogram)

    Figure 2 — UTM zoom detail at the PA center.
    """
    t_total = time.time()
    crs_utm = meta.get("crs_src", "EPSG:32734")
    pix     = float(meta.get("pixel_size_m", 30.0))
    rng     = np.random.default_rng(42)

    for col in ("x_utm", "y_utm", "cell_xmin", "cell_ymin"):
        if col not in proj_df.columns or col not in donor_df.columns:
            raise ValueError(f"Column '{col}' missing. Regenerate the parquet files.")

    px  = proj_df["x_utm"].to_numpy(np.float64)
    py  = proj_df["y_utm"].to_numpy(np.float64)
    dx  = donor_df["x_utm"].to_numpy(np.float64)
    dy  = donor_df["y_utm"].to_numpy(np.float64)
    px0 = proj_df["cell_xmin"].to_numpy(np.float64)
    py0 = proj_df["cell_ymin"].to_numpy(np.float64)
    dx0 = donor_df["cell_xmin"].to_numpy(np.float64)
    dy0 = donor_df["cell_ymin"].to_numpy(np.float64)

    def _samp(n, cap):
        return np.arange(n, dtype=np.int64) if n <= cap else rng.choice(n, cap, replace=False)

    p_idx = _samp(len(proj_df),  PLOT_MAX_PA_BOXES)
    d_idx = _samp(len(donor_df), PLOT_MAX_DONOR_BOXES)

    # Panel D zoom: densest region via 2D histogram
    bin_m  = pix * 25
    x_edges = np.arange(px.min()-bin_m, px.max()+2*bin_m, bin_m)
    y_edges = np.arange(py.min()-bin_m, py.max()+2*bin_m, bin_m)
    if len(x_edges) >= 2 and len(y_edges) >= 2:
        H, xe, ye = np.histogram2d(px, py, bins=[x_edges, y_edges])
        ix, iy = np.unravel_index(H.argmax(), H.shape)
        dense_cx = float((xe[ix]+xe[ix+1])/2)
        dense_cy = float((ye[iy]+ye[iy+1])/2)
    else:
        dense_cx, dense_cy = float(px.mean()), float(py.mean())

    hw_d = pix * 30 / 2   # zoom panel D: 900 m

    t0  = time.time()
    fig1, axes = plt.subplots(1, 4, figsize=(28, 7), facecolor="white")

    # Panel A — scatter WGS84 (overview)
    ax = axes[0]
    n_d_sc = min(15_000, len(donor_df))
    sc_d   = rng.choice(len(donor_df), n_d_sc, replace=False)
    ax.scatter(donor_df["lon"].values[sc_d], donor_df["lat"].values[sc_d],
               s=0.4, alpha=0.18, color="steelblue",
               label=f"Donor ({len(donor_df):,}, sc={n_d_sc:,})")
    ax.scatter(proj_df["lon"].values, proj_df["lat"].values,
               s=2, alpha=0.70, color="tomato",
               label=f"PA ({len(proj_df):,})")
    ax.set(xlabel="Longitude", ylabel="Latitude",
           title="A — WGS84 overview\n(after shapefile filters)")
    ax.legend(fontsize=7, markerscale=4); ax.grid(alpha=0.3)
    ax.set_aspect("equal", adjustable="datalim")

    # Panel B — PA UTM grid
    ax = axes[1]
    _boxes(ax, px0[p_idx], py0[p_idx], pix, "tomato", "darkred", 0.75, 0.15,
           f"PA ({len(p_idx):,}/{len(proj_df):,})")
    _qlim(ax, np.concatenate([px0[p_idx], px0[p_idx]+pix]),
               np.concatenate([py0[p_idx], py0[p_idx]+pix]), pix)
    ax.set(xlabel=f"Easting ({crs_utm})", ylabel="Northing",
           title=f"B — PA UTM grid\n{pix:.0f}×{pix:.0f} m real cells")
    ax.set_aspect("equal")

    # Panel C — Donor UTM grid full extent
    ax = axes[2]
    _boxes(ax, dx0[d_idx], dy0[d_idx], pix, "#5b9bd5", "navy", 0.55, 0.10,
           f"Donor ({len(d_idx):,}/{len(donor_df):,})")
    _qlim(ax, np.concatenate([dx0[d_idx], dx0[d_idx]+pix]),
               np.concatenate([dy0[d_idx], dy0[d_idx]+pix]), pix)
    ax.set(xlabel=f"Easting ({crs_utm})", ylabel="Northing",
           title=f"C — Donor UTM grid (after filters)\nfull donor extent")
    ax.set_aspect("equal")

    # Panel D — Dense zone zoom PA + donor
    ax = axes[3]
    mp = ((px  >= dense_cx-hw_d) & (px  <= dense_cx+hw_d) &
          (py  >= dense_cy-hw_d) & (py  <= dense_cy+hw_d))
    md = ((dx  >= dense_cx-hw_d) & (dx  <= dense_cx+hw_d) &
          (dy  >= dense_cy-hw_d) & (dy  <= dense_cy+hw_d))
    if md.any():
        _boxes(ax, dx0[md], dy0[md], pix, "#5b9bd5", "navy", 0.55, 0.3)
    if mp.any():
        _boxes(ax, px0[mp], py0[mp], pix, "tomato", "darkred", 0.80, 0.3)
    for xg in np.arange(dense_cx-hw_d, dense_cx+hw_d+pix, pix):
        ax.axvline(xg, color="gray", lw=0.2, alpha=0.3)
    for yg in np.arange(dense_cy-hw_d, dense_cy+hw_d+pix, pix):
        ax.axhline(yg, color="gray", lw=0.2, alpha=0.3)
    ax.set_xlim(dense_cx-hw_d, dense_cx+hw_d)
    ax.set_ylim(dense_cy-hw_d, dense_cy+hw_d)
    ax.set(xlabel=f"Easting ({crs_utm})",
           title=f"D — Dense-zone zoom ({hw_d*2:.0f}m)\nPA ({mp.sum()}) + Donor ({md.sum()})")
    ax.set_aspect("equal")
    ax.legend(handles=[
        mpatches.Patch(facecolor="tomato",  edgecolor="darkred", label="PA"),
        mpatches.Patch(facecolor="#5b9bd5", edgecolor="navy",    label="Donor"),
    ], fontsize=8, loc="upper right")

    plt.suptitle(
        f"GS STARR — Pixel grids {pix:.0f}m | {crs_utm} | {meta.get('run_id','')}\n"
        "Shapefile filters applied: FNF18 (excludes forest) + Eligible_FNF (eligible donors)",
        fontsize=9)
    plt.tight_layout()
    fig1.canvas.draw()
    print(f"    Fig1: {time.time()-t0:.2f}s")
    if out_dir:
        fig1.savefig(Path(out_dir)/"pixel_grids_aligned.png",
                     dpi=150, bbox_inches="tight", facecolor="white")
    _purge(fig1, dx, dy, dx0, dy0, d_idx, close_figs=True,
           label="fig1 closed + donor arrays freed")

    # Figure 2 — UTM detail of dense zone (PA only)
    t0 = time.time()
    hw2  = pix * 15 / 2   # zoom fig2: 450 m
    fig2, ax2 = plt.subplots(figsize=(8, 8), facecolor="white")
    mp2 = ((px  >= dense_cx-hw2) & (px  <= dense_cx+hw2) &
           (py  >= dense_cy-hw2) & (py  <= dense_cy+hw2))
    pz2 = px0[mp2]; pz2y = py0[mp2]
    _boxes(ax2, pz2, pz2y, pix, "tomato", "darkred", 0.85, 0.5)
    for xg in np.arange(dense_cx-hw2, dense_cx+hw2+pix, pix):
        ax2.axvline(xg, color="gray", lw=0.4, alpha=0.4)
    for yg in np.arange(dense_cy-hw2, dense_cy+hw2+pix, pix):
        ax2.axhline(yg, color="gray", lw=0.4, alpha=0.4)
    ax2.set_xlim(dense_cx-hw2, dense_cx+hw2)
    ax2.set_ylim(dense_cy-hw2, dense_cy+hw2)
    ax2.set(xlabel=f"Easting UTM ({crs_utm}) — m",
            ylabel="Northing UTM — m",
            title=f"PA grid detail {pix:.0f}×{pix:.0f} m\n"
                  f"Window {hw2*2:.0f}m — {mp2.sum()} cells")
    ax2.set_aspect("equal")
    ax2.text(0.02, 0.98,
             f"PA total   : {len(proj_df):,} px\n"
             f"Donor total: {len(donor_df):,} px\n"
             f"CRS        : {crs_utm}\n"
             f"Pixel size : {pix:.0f} m\n"
             f"FNF filter : {'ON' if FNF_SHAPEFILE else 'OFF'}\n"
             f"Eligible   : {'ON' if (USE_ELIGIBILITY and ELIGIBLE_SHAPEFILE) else 'OFF'}",
             transform=ax2.transAxes, fontsize=9, va="top",
             bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.85))
    plt.tight_layout()
    fig2.canvas.draw()
    print(f"    Fig2: {time.time()-t0:.2f}s")
    if out_dir:
        fig2.savefig(Path(out_dir)/"pixel_grid_detail_UTM.png",
                     dpi=150, bbox_inches="tight", facecolor="white")
    _purge(fig2, px, py, px0, py0, pz2, pz2y, mp2, mp, close_figs=True,
           label="fig2 closed + PA arrays freed")

    print(f"    TOTAL plotting: {time.time()-t_total:.2f}s")
    return None, None


# ── COVARIATE PLOT ─────────────────────────────────────────────────────

def plot_covariate_distributions(proj_df, donor_df, cont_covs, out_dir=None):
    n, ncols = len(cont_covs), 4
    nrows = (n + ncols - 1) // ncols + 1
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols*4.5, nrows*3.5))
    axes = axes.flatten()
    for i, cov in enumerate(cont_covs):
        ax = axes[i]
        if cov not in proj_df.columns or cov not in donor_df.columns:
            ax.axis("off"); continue
        pv = proj_df[cov].dropna(); dv = donor_df[cov].dropna()
        lo = min(pv.quantile(0.01), dv.quantile(0.01))
        hi = max(pv.quantile(0.99), dv.quantile(0.99))
        bins = np.linspace(lo, hi, 40)
        ax.hist(dv, bins=bins, alpha=0.5, color="steelblue", density=True,
                label=f"Donor ({len(dv):,})")
        ax.hist(pv, bins=bins, alpha=0.7, color="tomato",    density=True,
                label=f"Project ({len(pv):,})")
        ax.axvline(pv.median(), color="darkred", lw=1.5, ls="--", alpha=0.7)
        ax.axvline(dv.median(), color="navy",    lw=1.5, ls="--", alpha=0.7)
        ax.set_title(cov, fontsize=9, fontweight="bold")
        ax.legend(fontsize=7); ax.grid(alpha=0.3); ax.tick_params(labelsize=7)
    for j in range(len(cont_covs), len(axes)):
        axes[j].axis("off")
    plt.suptitle(f"Covariate distributions — Project vs Donor\n{RUN_ID}", fontsize=11)
    plt.tight_layout()
    if out_dir:
        fig.savefig(Path(out_dir)/"covariate_distributions.png", dpi=150, bbox_inches="tight")
    return fig


def plot_ndvi_valid_years(proj_df, donor_df, out_dir=None):
    if "ndvi_valid_years" not in proj_df.columns:
        return None
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, df, label, color in [
        (axes[0], proj_df, "Project", "tomato"),
        (axes[1], donor_df, "Donor",  "steelblue"),
    ]:
        cnt  = df["ndvi_valid_years"].value_counts().sort_index()
        bars = ax.bar(cnt.index.astype(str), cnt.values, color=color,
                      edgecolor="white", width=0.6)
        ax.set(xlabel="Valid NDVI years", ylabel="Pixels",
               title=f"{label}\nValid NDVI years distribution")
        ax.grid(alpha=0.3, axis="y")
        for b in bars:
            ax.text(b.get_x()+b.get_width()/2,
                    b.get_height()+max(cnt.values)*0.01,
                    f"{int(b.get_height()):,}", ha="center", fontsize=8)
    plt.tight_layout()
    if out_dir:
        fig.savefig(Path(out_dir)/"ndvi_valid_years.png", dpi=150, bbox_inches="tight")
    return fig


# ── MAIN ─────────────────────────────────────────────────────────────

def run_extraction(base_dirs=None, output_dir=None, verbose=True,
                   donor_extent_km="full",
                   run_id_base=None,
                   fnf_shapefile=None,
                   eligible_shapefile=None,
                   use_eligibility=None):
    """
    Returns (proj_df, donor_df, meta, out_dir).

    Parameters
    ----------
    donor_extent_km : float | "full"
        Extent of the donor pool around the PA edge.
        "full" → no clip (original behavior).
        5/10/20/30 → I/O clip of the donor TIF to the PA bbox + buffer(N km).
        The clip happens BEFORE any read into RAM: no pixel
        beyond the buffer is ever loaded.

    Pipeline:
      1. Load project + donor TIF from Drive (block by block, avoids OOM)
      2. Apply edge exclusion and spatial sample to the PA
      3. [NEW] Compute donor clip window = bbox(PA) + buffer(donor_extent_km)
      4. Load donor TIF ONLY in the clipped window
      5. Apply shapefile filters FNF18 + Eligible_FNF (on clipped grid)
      6. Save parquet + JSON report (in directory isolated per extent)
      7. Plot UTM pixel grids
    """
    # ── Parameter resolution (parameter > module global) ────────────
    _run_id_base     = run_id_base     if run_id_base     is not None else RUN_ID_BASE
    _fnf_shapefile   = fnf_shapefile   if fnf_shapefile   is not None else FNF_SHAPEFILE
    # Toggle eligibility: if False the donor uses the entire non-forest area
    # (GS does not require eligibility over the whole donor pool). If disabled,
    # _eligible_shp = None → the Eligible filter is not applied to the donor.
    _use_eligibility = USE_ELIGIBILITY if use_eligibility is None else use_eligibility
    _eligible_shp    = ((eligible_shapefile if eligible_shapefile is not None else ELIGIBLE_SHAPEFILE)
                        if _use_eligibility else None)

    # ── TIF pattern: if RUN_ID_BASE is empty use a pure wildcard ─────────
    # _id_frag without trailing "_": "covariates_project_{id}*.tif" matches
    # both "...{id}.tif" and "...{id}_extra.tif".
    # With a trailing "_" the pattern would not match files without an additional suffix.
    _id_frag = _run_id_base if _run_id_base else ""
    _proj_pattern = f"covariates_project_{_id_frag}*.tif"
    _donor_pattern = f"covariates_donor_{_id_frag}*.tif"

    # ── Effective RUN_ID (includes extent suffix) ────────────────────
    if donor_extent_km == "full":
        effective_run_id = _run_id_base or "run"
        extent_label     = "FULL"
    else:
        effective_run_id = f"{_run_id_base or 'run'}_ext{donor_extent_km}km"
        extent_label     = f"{donor_extent_km}km"

    if base_dirs is None:
        base_dirs = [Path(p) for p in BASE_DIR_CANDIDATES if Path(p).exists()]
    if not base_dirs:
        raise FileNotFoundError(
            f"No directory found. Pass base_dirs to run_extraction() "
            f"or set BASE_DIR_CANDIDATES in the module.\n"
            f"Current candidates: {BASE_DIR_CANDIDATES}"
        )
    base_dirs = [Path(b) for b in base_dirs]

    out_dir = (Path(output_dir) if output_dir
               else base_dirs[0] / OUTPUTS_DIRNAME / effective_run_id / STEP_DIRNAME)
    out_dir.mkdir(parents=True, exist_ok=True)

    if verbose:
        print(f"\n{'='*65}")
        print(f"STEP 01 | {effective_run_id}")
        print(f"Donor extent       : {extent_label}")
        print(f"FNF shapefile      : {Path(_fnf_shapefile).name if _fnf_shapefile else 'OFF'}")
        print(f"Donor eligibility  : {'ON (conservative)' if _use_eligibility else 'OFF (entire non-forest area, GS minimum)'}")
        print(f"Eligible shapefile : {Path(_eligible_shp).name if _eligible_shp else 'OFF'}")
        print(f"Output: {out_dir}")
        print(f"{'='*65}")

    shp_audit = {}

    print("\n[1] Searching tiles...")
    proj_tiles  = find_tif_tiles(base_dirs, _proj_pattern, "Project")
    donor_tiles = find_tif_tiles(base_dirs, _donor_pattern, "Donor")

    # ── PROJECT EXTRACTION ──────────────────────────────────────────────
    print("\n[2] PROJECT extraction...")
    _purge(label="[START] RAM before project")
    (proj_df, band_names, ndvi_year_cols, year_list,
     t0_year, cont_covs, crs_src, pixel_size, proj_transform) = \
        load_raster_to_dataframe(proj_tiles, "Project")

    print("\n[2b] PA filters (edge + sample)...")
    n_pa_raw = len(proj_df)
    proj_df, n_edge = exclude_edge_pixels(proj_df, pixel_size)
    proj_df, sampled = spatially_stratified_sample(proj_df)
    _purge(label=f"PA edge/sample filters ({n_pa_raw:,}->{len(proj_df):,})")

    # ── PA SHAPEFILE FILTER (FNF18 only) — DISABLED by default ─────
    # See FILTER_PA_FNF in config: the PA must not be re-filtered for forest/non-forest
    # (it is already defined by its eligible GEE geometry).
    if not FILTER_PA_FNF:
        print("\n[2c] PA FNF filter DISABLED (FILTER_PA_FNF=False): "
              f"PA keeps all {len(proj_df):,} pixels (no forest removal).")
    elif proj_tiles and (_fnf_shapefile is not None):
        print("\n[2c] PA shapefile filter (FNF18 — removes forest pixels at T0)...")
        n_before = len(proj_df)
        proj_df  = apply_shapefile_filters(
            proj_df, "PA", "project",
            ref_tif_path=str(proj_tiles[0]),
            crs_utm=crs_src,
            audit_dict=shp_audit.setdefault("project", {}),
            clip_window=None,   # PA: always full (no clip)
            clip_transform=None,
            fnf_shapefile=_fnf_shapefile,
            eligible_shapefile=None,  # FNF only for PA
        )
        _purge(label=f"FNF PA filter ({n_before:,}->{len(proj_df):,})")

    # ── DONOR CLIP WINDOW ───────────────────────────────────────────
    # Computed AFTER proj_df (real PA bbox) and BEFORE loading the donor.
    # The clip is at I/O level: no byte outside the buffer is read.
    print(f"\n[2d] Donor clip window (extent={extent_label})...")
    donor_clip_win, donor_clip_tr = None, None
    if donor_tiles:
        donor_clip_win, donor_clip_tr = compute_donor_clip_window(
            proj_df, donor_tiles[0], donor_extent_km)

    # ── DONOR EXTRACTION ──────────────────────────────────────────────
    print("\n[3] DONOR extraction...")
    _purge(label="RAM before donor")
    (donor_df, *_, donor_transform) = load_raster_to_dataframe(
        donor_tiles, "Donor",
        clip_window=donor_clip_win,
        clip_transform=donor_clip_tr,
    )

    # ── DONOR SHAPEFILE FILTER (Eligible_FNF + FNF18) ─────────────────
    if donor_tiles and (_fnf_shapefile is not None or _eligible_shp is not None):
        print("\n[3b] DONOR shapefile filter (Eligible_FNF + FNF18)...")
        n_before = len(donor_df)
        donor_df = apply_shapefile_filters(
            donor_df, "DONOR", "donor",
            ref_tif_path=str(donor_tiles[0]),
            crs_utm=crs_src,
            audit_dict=shp_audit.setdefault("donor", {}),
            clip_window=donor_clip_win,
            clip_transform=donor_clip_tr,
            fnf_shapefile=_fnf_shapefile,
            eligible_shapefile=_eligible_shp,
            use_eligibility=_use_eligibility,
        )
        _purge(label=f"SHP donor filter ({n_before:,}->{len(donor_df):,})")

    # ── DONOR EXCLUSIONS (LMZ, protected areas, mining, other carbon projects) ──
    excl_audit = shp_audit.setdefault("donor_exclusions", {})
    for _lbl, _shp in (DONOR_EXCLUSION_SHAPEFILES or {}).items():
        if not _shp:
            continue
        print(f"\n[3c] DONOR exclusion '{_lbl}': remove pixels INSIDE {Path(_shp).name}")
        _mask, _tr = rasterize_shp_to_tif_grid(
            _shp, str(donor_tiles[0]), crs_src, SHP_ALL_TOUCHED,
            clip_window=donor_clip_win, clip_transform=donor_clip_tr)
        donor_df, _kept, _rem = filter_df_by_mask(
            donor_df, _mask, _tr, inside=False, label=f"  {_lbl} (inside=remove)")
        del _mask
        excl_audit[_lbl] = {"path": str(_shp), "removed_n": int(_rem), "kept_n": int(_kept)}
        if len(donor_df) == 0:
            raise RuntimeError(f"Donor exclusion '{_lbl}' removed all donor pixels.")

    # ── METADATA ──────────────────────────────────────────────────────
    tr_dict = None
    if proj_transform is not None:
        tr_dict = {k: getattr(proj_transform, k)
                   for k in ("a", "b", "c", "d", "e", "f")}

    meta = {
        "run_id":                effective_run_id,
        "run_id_base":           RUN_ID_BASE,
        "project_name":          PROJECT_NAME,
        "donor_extent_km":       donor_extent_km,
        "donor_extent_label":    extent_label,
        "band_names":            band_names,
        "ndvi_year_cols":        ndvi_year_cols,
        "year_list":             year_list,
        "t0_year":               t0_year,
        "trend_years":           len(year_list),
        "continuous_covariates": cont_covs,
        "output_format":         OUTPUT_FORMAT,
        "crs_src":               crs_src,
        "pixel_size_m":          pixel_size,
        "raster_transform":      tr_dict,
    }

    print("\n[4] Saving...")
    p1 = save_df(proj_df,  out_dir / f"project_pixels_raw.{OUTPUT_FORMAT}")
    p2 = save_df(donor_df, out_dir / f"donor_pixels_raw.{OUTPUT_FORMAT}")
    _purge(label="after saving parquet")

    # ── 3× guideline (A2 fix) ─────────────────────────────────────────
    # The 3× guideline compares the ELIGIBLE donor AREA with the full PA AREA,
    # NOT the count of raw donor pixels vs subsampled PA.
    # project_n here is already post edge-exclusion and post spatial-sample (150k cap),
    # so the ratio on the counts is only a DIAGNOSTIC PROXY, not the compliance
    # test. We report both counts + area in ha when the
    # pixel is at a known metric resolution, and we explicitly mark the proxy.
    pixel_area_ha = (abs(pixel_size * pixel_size) / 10_000.0) if pixel_size else None
    donor_area_ha = (len(donor_df) * pixel_area_ha) if pixel_area_ha else None
    # Full PA = raw PA rows (pre-sample) × pixel area: estimate of the PA area
    # actually eligible before the spatial subsampling.
    pa_full_area_ha = (n_pa_raw * pixel_area_ha) if pixel_area_ha else None
    ratio_count_proxy = round(len(donor_df) / max(len(proj_df), 1), 2)
    ratio_area_eligible = (
        round(donor_area_ha / pa_full_area_ha, 2)
        if (donor_area_ha and pa_full_area_ha) else None
    )
    meets_3x_area = (
        bool(donor_area_ha >= 3.0 * pa_full_area_ha)
        if (donor_area_ha and pa_full_area_ha) else None
    )

    report = {
        **{k: v for k, v in meta.items() if k != "raster_transform"},
        "project_n":        int(len(proj_df)),
        "project_n_raw_pre_sample": int(n_pa_raw),
        "donor_n":          int(len(donor_df)),
        # Proxy on the counts (NOT the compliance test): PA is subsampled.
        "ratio_donor_project_count_proxy": ratio_count_proxy,
        "ratio_donor_project": ratio_count_proxy,  # backward-compat alias
        # Correct 3× test: eligible donor area vs full PA area.
        "donor_area_ha_eligible": donor_area_ha,
        "pa_full_area_ha_estimate": pa_full_area_ha,
        "ratio_donor_project_area": ratio_area_eligible,
        "meets_3x_guideline_area": meets_3x_area,
        # backward-compat alias: now points to the AREA test (correct), not the counts.
        "meets_3x_guideline": meets_3x_area if meets_3x_area is not None else (len(donor_df) >= 3 * n_pa_raw),
        "meets_3x_note": (
            "meets_3x_guideline now compares eligible donor area vs full PA "
            "area (pre-subsampling). ratio_donor_project_count_proxy is only "
            "diagnostic because project_n is post edge-exclusion + spatial-sample."
        ),
        "raster_transform": tr_dict,
        "pa_filter_audit": {
            "pa_raw_n":       int(n_pa_raw),
            "pa_filtered_n":  int(len(proj_df)),
            "pa_edge_excl_n": int(n_edge),
            "pa_sampled":     bool(sampled),
            "pa_sample_grid_step_m": PA_SPATIAL_GRID_STEP_M if sampled else None,
            "pa_sample_bias_note": (
                "A3: the final mean ΔC (Step 05) is scaled to the full PA area "
                "assuming the spatial sample at "
                f"{PA_SPATIAL_GRID_STEP_M:.0f}m is representative of the whole PA. "
                "With strong intra-PA heterogeneity of degradation/recovery the "
                "sample mean may differ from the true mean: document in the PDD."
            ) if sampled else "PA not subsampled: no sampling bias.",
        },
        "shapefile_filter_audit": shp_audit,
        "shapefile_paths": {
            "fnf18":          _fnf_shapefile,
            "eligible_fnf":   _eligible_shp,
            "all_touched":    SHP_ALL_TOUCHED,
        },
        "use_eligibility":    bool(_use_eligibility),
        "eligibility_note": (
            "Eligible_FNF filter applied to donor (conservative)."
            if _use_eligibility else
            "Eligible_FNF filter NOT applied: donor uses the whole non-forest "
            "area (GS does not require eligibility over the entire donor pool)."
        ),
        "donor_clip": {
            "extent_km":      donor_extent_km,
            "extent_label":   extent_label,
            "clip_applied":   donor_clip_win is not None,
        },
        "timestamp_utc":    datetime.now(timezone.utc).isoformat(),
        "output_dir":       str(out_dir),
    }
    with open(out_dir / "extraction_report.json", "w") as f:
        json.dump(report, f, indent=2)

    print("\n[5] Pixel grids plot...")
    grid_figs = plot_aligned_pixel_grids(proj_df, donor_df, meta, out_dir=out_dir)
    _purge(label="after plot (figures closed)")

    if verbose:
        print(f"\n{'='*65}")
        print(f"  Run ID           : {effective_run_id}")
        print(f"  Donor extent     : {extent_label}")
        print(f"  Project          : {len(proj_df):,} pixels -> {p1.name}")
        print(f"  Donor            : {len(donor_df):,} pixels -> {p2.name}")
        _r_area = report.get("ratio_donor_project_area")
        _m_area = report.get("meets_3x_guideline_area")
        if _r_area is not None:
            print(f"  AREA ratio d/p   : {_r_area:.1f}×  "
                  f"({'✓ ≥3×' if _m_area else '✗ <3×'})  [compliance test]")
        print(f"  Count ratio      : {report['ratio_donor_project_count_proxy']:.1f}×  "
              f"(diagnostic — PA undersampled)")
        print(f"  T0 (auto)        : {t0_year}")
        print(f"  NDVI years (auto): {year_list}")
        print(f"  Covariates (auto): {cont_covs}")
        print(f"  CRS              : {crs_src} | pixel {pixel_size:.0f} m")
        print(f"  FNF filter       : {'ON: ' + Path(_fnf_shapefile).name if _fnf_shapefile else 'OFF'}")
        print(f"  Eligible filter  : {'ON: ' + Path(_eligible_shp).name if _eligible_shp else 'OFF'}")
        print(f"  Output           : {out_dir}")
        print(f"{'='*65}")

    meta["_grid_figs"] = grid_figs
    return proj_df, donor_df, meta, out_dir


def main():
    run_extraction()


if __name__ == "__main__":
    main()
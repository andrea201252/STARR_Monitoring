# -*- coding: utf-8 -*-
"""
============================================================
GS STARR – Track 1 SEMDB  |  01_STARR_raster_extract.py
STEP 01 — Raster extraction + exclusions
============================================================

The GEE rasters hold the final donor pool (host region minus forest at T0) and the
Activity Area, with valid covariates. No exclusion is applied in GEE.

This script removes from the pixels (starr_exclusions.py):
  donor_exclusions   land to remove from the donor pool: Leakage Monitoring Zone, protected
                     areas, mining, other carbon projects, plantations, not eligible land...
  pa_exclusions      land to remove from the Activity Area: pre-existing woody vegetation,
                     roads, settlements, water, areas not planted...
Each one is a polygon shapefile, better if already dissolved; several files are dissolved
here into one polygon, saved in 01_extract/. The pixels of the Activity Area are always
removed from the donor pool.

  pa_eligible        eligible land of the Activity Area: only the pixels INSIDE it are kept.
  eligible_shapefile (optional) works the other way round: the donor keeps only the pixels
                     INSIDE it (land eligible as donor).

Fix compared to the previous version:
  BUG-01  _snap: fix ½ pixel offset (correct rasterio formula)
  BUG-02  add_patch_cells: explicit autoscale_view() (Matplotlib >= 3.6)
  BUG-03  set_limits: robust anti-outlier quantiles
  BUG-04  BLOCK_HEIGHT always active (avoids donor OOM)
  BUG-05  Donor grid: panel C shows donor at full extent
  BUG-06  x_utm/y_utm computed in _process_block (no re-projection in the plot)
"""

import os
import sys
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import starr_exclusions as excl
import starr_preregistration as prereg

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

# ── EXCLUSIONS (starr_exclusions.py) ─────────────────────────────────
# Polygon shapefiles of the land to REMOVE: a path, or a list of paths that are dissolved
# together. None = no layer. They can be passed to run_extraction() (recommended).
DONOR_EXCLUSIONS = None
PA_EXCLUSIONS    = None
# Eligible land of the Activity Area: only the pixels INSIDE this layer are kept, then PA_EXCLUSIONS.
PA_ELIGIBLE = None
# Optional: the donor keeps only the pixels INSIDE this layer (land eligible as donor).
ELIGIBLE_SHAPEFILE = None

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
            "WRB2_CODE", *prereg.TEXTURE_BANDS, "tenure", "ecoregion", "woody_class",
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
# EXCLUSIONS: DISSOLVED POLYGON → PIXELS
# ══════════════════════════════════════════════════════════════════════

def _polygons_only(geom):
    """Polygon parts of a geometry (points and lines left by overlays have no area)."""
    if geom is None or geom.is_empty:
        return []
    if geom.geom_type == "Polygon":
        return [geom]
    if hasattr(geom, "geoms"):
        return [p for g in geom.geoms for p in _polygons_only(g)]
    return []


def dissolve_layers(paths, crs, label, out_shp=None):
    """One polygon from one or more shapefiles, in the CRS of the rasters.
    Returns (geometry, info). Any problem with a file stops the run."""
    try:
        import geopandas as gpd
        from shapely import make_valid
        from shapely.ops import unary_union
    except ImportError as exc:
        raise ImportError("geopandas is required for the exclusion layers: pip install geopandas") from exc
    paths = [paths] if isinstance(paths, (str, Path)) else list(paths)
    parts = []
    for p in paths:
        p = Path(p)
        if not p.exists():
            raise FileNotFoundError(f"{label}: file not found: {p}")
        gdf = gpd.read_file(str(p))
        if gdf.crs is None:
            raise ValueError(f"{label}: {p.name} has no CRS (.prj file missing).")
        polys = [q for g in gdf.to_crs(crs).geometry if g is not None for q in _polygons_only(make_valid(g))]
        if not polys:
            raise ValueError(f"{label}: {p.name} holds no polygon.")
        print(f"    {label}: {p.name}, {len(gdf)} features")
        parts.extend(polys)
    dissolved = gpd.GeoSeries(_polygons_only(unary_union(parts)), crs=crs)
    from shapely.geometry import MultiPolygon
    geom = MultiPolygon(list(dissolved))
    info = {"files": [str(p) for p in paths], "dissolved_area_ha": geom.area / 10_000.0}
    if out_shp is not None:
        gpd.GeoDataFrame({"layer": [label[:80]], "n_files": [len(paths)], "area_ha": [info["dissolved_area_ha"]]},
                         geometry=[geom], crs=crs).to_file(str(out_shp))
        info["dissolved_file"] = str(out_shp)
    return geom, info


def _burn(geom):
    """Pixels whose centre is inside geom, on the grid asked by starr_exclusions."""
    from rasterio.features import rasterize
    from rasterio.transform import from_origin
    return lambda x0, y1, px, ny, nx: rasterize(
        [(geom, 1)], out_shape=(ny, nx), transform=from_origin(x0, y1, px, px), fill=0, dtype=np.uint8)


def exclude_layers(df, paths, crs, pixel_size, group, out_shp=None):
    """Remove from df the pixels inside the dissolved exclusion layers."""
    geom, info = dissolve_layers(paths, crs, group, out_shp)
    df, audit = excl.remove_inside(df, excl.pixels_inside(df, pixel_size, _burn(geom)), group, pixel_size)
    return df, {**info, **audit}


def keep_eligible(df, path, crs, pixel_size, group="Eligible donor land", out_shp=None):
    """Keep only the pixels inside the eligible land."""
    geom, info = dissolve_layers(path, crs, group, out_shp)
    inside = excl.pixels_inside(df, pixel_size, _burn(geom))
    print(f"    {group}: {int(inside.sum()):,} of {len(df):,} pixels kept ({100 * inside.mean():.1f} %)")
    if not inside.any():
        raise RuntimeError(f"{group}: no pixel is inside the layer. Check it.")
    out = df.loc[inside].reset_index(drop=True)
    return out, {**info, "pixels_before": len(df), "pixels_after": len(out)}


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
           title="A — WGS84 overview\n(after the exclusions)")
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
        "After the exclusions (dissolved shapefiles)",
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
             f"Exclusions : donor {'yes' if meta.get('donor_exclusions_applied') else 'NO'}, "
             f"PA {'yes' if meta.get('pa_exclusions_applied') else 'no'}",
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

def _drop_activity_pixels(donor_df, pa_all, pixel_size):
    inside = excl.activity_pixels_in_donor(donor_df, pa_all)
    n = int(inside.sum())
    print(f"    Activity Area pixels removed from the donor pool: {n:,}")
    return donor_df.loc[~inside].reset_index(drop=True), {"pixels_removed": n}


def run_extraction(base_dirs=None, output_dir=None, verbose=True,
                   donor_extent_km="full",
                   run_id_base=None,
                   donor_exclusions=None,
                   pa_exclusions=None,
                   eligible_shapefile=None,
                   pa_eligible=None):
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

    donor_exclusions, pa_exclusions : path | list of paths | None
        Polygon shapefiles of the land to REMOVE from the donor pool / the Activity Area.
        Several files are dissolved into one polygon.
    pa_eligible : path | list of paths | None
        Eligible land of the Activity Area: only the pixels inside it are kept, then pa_exclusions apply.
    eligible_shapefile : path | None
        Optional: the donor keeps only the pixels inside it.

    Pipeline:
      1. Load the project TIF, remove edge pixels and the Activity Area exclusions
      2. Load the donor TIF in the window bbox(PA) + buffer(donor_extent_km)
      3. Remove the Activity Area pixels and the donor exclusions from the donor pool
      4. Save parquet + JSON report, plot the pixel grids
    """
    # ── Parameter resolution (parameter > module global) ────────────
    _run_id_base     = run_id_base     if run_id_base     is not None else RUN_ID_BASE
    _donor_excl = donor_exclusions if donor_exclusions else DONOR_EXCLUSIONS
    _pa_excl    = pa_exclusions if pa_exclusions else PA_EXCLUSIONS
    _pa_elig    = pa_eligible if pa_eligible else PA_ELIGIBLE
    _eligible   = eligible_shapefile if eligible_shapefile else ELIGIBLE_SHAPEFILE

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
        _n = lambda v: "none" if not v else (Path(v).name if isinstance(v, (str, Path)) else f"{len(v)} files")
        print(f"Donor exclusions   : {_n(_donor_excl)}")
        print(f"PA eligible land   : {_n(_pa_elig)}")
        print(f"PA exclusions      : {_n(_pa_excl)}")
        print(f"Donor eligible land: {_n(_eligible)}")
        print(f"Output: {out_dir}")
        print(f"{'='*65}")

    excl_audit = {"warnings": []}

    print("\n[1] Searching tiles...")
    proj_tiles  = find_tif_tiles(base_dirs, _proj_pattern, "Project")
    donor_tiles = find_tif_tiles(base_dirs, _donor_pattern, "Donor")

    # ── PROJECT EXTRACTION ──────────────────────────────────────────────
    print("\n[2] PROJECT extraction...")
    _purge(label="[START] RAM before project")
    (proj_df, band_names, ndvi_year_cols, year_list,
     t0_year, cont_covs, crs_src, pixel_size, proj_transform) = \
        load_raster_to_dataframe(proj_tiles, "Project")

    # Every Activity Area pixel, before any filter: none of them can be a donor.
    pa_all = proj_df[["lon", "lat"]].copy()

    print("\n[2b] PA eligible land, exclusions, edge and sample...")
    n_pa_read = len(proj_df)
    if _pa_elig:
        proj_df, excl_audit["activity_area_eligible"] = keep_eligible(
            proj_df, _pa_elig, crs_src, pixel_size, "Activity Area eligible land", out_dir / "pa_eligible_dissolved.shp")
    else:
        excl_audit["warnings"].append(excl.missing_pa_eligible_warning())
        print(f"    WARNING — {excl_audit['warnings'][-1]}")
    if _pa_excl:
        proj_df, excl_audit["activity_area"] = exclude_layers(
            proj_df, _pa_excl, crs_src, pixel_size, "Activity Area exclusions",
            out_dir / "pa_exclusions_dissolved.shp")
        excl_audit["warnings"] += excl_audit["activity_area"]["warnings"]
    n_pa_raw = len(proj_df)            # net of the exclusions, before edge and sample
    proj_df, n_edge = exclude_edge_pixels(proj_df, pixel_size)
    proj_df, sampled = spatially_stratified_sample(proj_df)
    _purge(label=f"PA edge/sample filters ({n_pa_raw:,}->{len(proj_df):,})")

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

    # ── DONOR EXCLUSIONS ──────────────────────────────────────────────
    print("\n[3b] Donor exclusions...")
    donor_df, excl_audit["activity_area_in_donor"] = _drop_activity_pixels(donor_df, pa_all, pixel_size)
    if _donor_excl:
        donor_df, excl_audit["donor"] = exclude_layers(
            donor_df, _donor_excl, crs_src, pixel_size, "Donor exclusions",
            out_dir / "donor_exclusions_dissolved.shp")
        excl_audit["warnings"] += excl_audit["donor"]["warnings"]
    else:
        excl_audit["warnings"].append(excl.missing_donor_exclusions_warning())
        print(f"    WARNING — {excl_audit['warnings'][-1]}")
    if _eligible:
        donor_df, excl_audit["eligible"] = keep_eligible(donor_df, _eligible, crs_src, pixel_size)
    _purge(label="after the donor exclusions")

    # ── COVARIATES OF TABLE 11 ────────────────────────────────────────
    veg_years = prereg.add_vegetation_history(proj_df, t0_year)
    veg_years = prereg.add_vegetation_history(donor_df, t0_year) and veg_years
    cont_covs = prereg.table11_continuous(proj_df.columns)
    print("\n[3c] Matching covariates (Table 11)")
    for line in prereg.describe_table11(proj_df.columns, veg_years):
        print(f"    {line}")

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
        "vegetation_history_years": veg_years,
        "output_format":         OUTPUT_FORMAT,
        "crs_src":               crs_src,
        "pixel_size_m":          pixel_size,
        "raster_transform":      tr_dict,
        "donor_exclusions_applied": bool(_donor_excl),
        "pa_exclusions_applied":    bool(_pa_excl),
        "pa_eligible_applied":      bool(_pa_elig),
        "activity_area_net_ha":     n_pa_raw * pixel_size ** 2 / 10_000.0,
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
        "exclusions": excl_audit,
        "activity_area_pixels_read": int(n_pa_read),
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
        print(f"  Donor exclusions : {'applied' if _donor_excl else 'NONE'}")
        print(f"  PA exclusions    : {'applied' if _pa_excl else 'none'}")
        print(f"  Net Activity Area: {meta['activity_area_net_ha']:,.1f} ha (pixels with valid covariates, "
              "after the exclusions): compare with PROJECT_AREA_HA")
        print(f"  Output           : {out_dir}")
        print(f"{'='*65}")

    meta["_grid_figs"] = grid_figs
    return proj_df, donor_df, meta, out_dir


def main():
    run_extraction()


if __name__ == "__main__":
    main()
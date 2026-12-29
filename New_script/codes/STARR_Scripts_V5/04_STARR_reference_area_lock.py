# -*- coding: utf-8 -*-
"""
============================================================
GS STARR – Track 1 SEMDB | 04_STARR_reference_area_lock.py
STEP 04 — Reference Area on Pixel/Block support + Lock
============================================================

Main changes compared to the previous version:
  - The final RA is not a smoothed envelope by default.
  - The matched donor pixels are converted into 30 m square support cells.
  - The output can remain a MultiPolygon. This is intentional and more defensible than
    a large simplified envelope that includes many non-validated donor pixels.
  - The optional block mode can aggregate the matched pixels into larger regular blocks.
  - The monitoring points use by default the centres of the matched donor pixels. A 500 m grid
    over disconnected 30 m cells is usually not useful.

STARR v1.0 (GS4GG PAA M400-20, 23/12/2026) requirements implemented here:
  - The RA is locked only when Step 02 matching is valid (SMD, exact categorical
    matches, Table 11 tolerances, pre-activity vegetation equivalence) AND the
    Step 03 pre-trend test passed (§7.3.4.7-7.3.4.10, A1.3). There is no override.
  - The donor pool, matched units and baseline specification are locked for the
    10-year Baseline Validity Period (§7.3.3(a)/(e), A1.6.1). The manifest records
    the period, the specification SHA-256 and the matching weights.
  - Every file of the fixed Reference Area (shapefile components included) is
    archived with its SHA-256 (§15.7.3); Step 05 re-checks the hashes at each
    verification.

Two geometries, two roles:
  - reference_area_BOUNDARY : the Reference Area as ONE delimited area, drawn from the
    weighted density of the matched pixels (starr_reference_boundary.py). It holds
    every matched pixel plus the eligible, comparable land between them. Use it for
    maps, the PDD and the §5.1.2.2 designation. It never feeds the baseline.
  - reference_area_FINAL : the locked cells of the matched pixels only, i.e. the
    fixed control units on which Step 05 computes ΔC_ref.

Default output:
  reference_area_BOUNDARY.gpkg/shp/geojson   (one feature)
  reference_area_BOUNDARY_zones.gpkg/shp/csv (one feature per separate zone)
  reference_area_BOUNDARY_classes.tif        (1 = matched pixel, 2 = unmatched land)
  reference_area_BOUNDARY_map.png / _sensitivity.csv / _balance.csv
  reference_area_FINAL.gpkg/shp/geojson
  matched_donor_pixels.gpkg
  reference_area_support_cells.gpkg
  monitoring_points_FIXED.gpkg/csv
  covariate_summary.csv
  diagnostics.png
  reference_area_FINAL_manifest.json
  GEE_load_reference_area.js
"""

import warnings
warnings.filterwarnings("ignore")

import json
import os
import sys
import hashlib
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd

import matplotlib
import matplotlib.pyplot as plt

import geopandas as gpd
from shapely.geometry import Point, box, Polygon, MultiPolygon, GeometryCollection
from shapely.ops import unary_union
from shapely.validation import make_valid

sys.path.insert(0, str(Path(__file__).resolve().parent))
import starr_reference_boundary as boundary


def _is_notebook():
    try:
        from IPython import get_ipython
        shell = get_ipython()
        return shell is not None and shell.__class__.__name__ in ("ZMQInteractiveShell", "Shell")
    except ImportError:
        return False


if not _is_notebook():
    matplotlib.use("Agg")


# ================================================================
# USER PARAMETERS
# ================================================================

# "pixel" = each matched donor pixel becomes a 30 m support cell.
# "block" = the matched donor pixels are snapped to regular BLOCK_SIZE_M cells.
RA_SUPPORT_MODE = "pixel"
PIXEL_SIZE_M = 30.0
BLOCK_SIZE_M = 150.0

# Keep these at 0 for final compliance. Increase only if you explicitly want
# a cartographic generalization and therefore to re-validate all pixels inside the RA.
EDGE_BUFFER_M = 0.0
CLOSE_GAPS_M = 0.0
SIMPLIFY_TOL_M = 0.0
MIN_POLYGON_HA = 0.0

# "matched_pixels" is robust for disconnected pixel/block support.
# "grid" creates a systematic grid inside the RA and can return zero points if
# the RA is a set of disconnected 30 m cells.
MONITORING_MODE = "matched_pixels"
MONITORING_SPACING_M = 500.0
MONITORING_SEED = 42

# Extra vector exports. The canonical audit format is GPKG; SHP is added for GIS interoperability.
EXPORT_SUPPORT_CELLS_SHP = True
EXPORT_MATCHED_POINTS_SHP = True
EXPORT_MONITORING_POINTS_SHP = True
EXPORT_NATIVE_MATCHED_CELLS_GPKG = True
EXPORT_NATIVE_MATCHED_CELLS_SHP = True

# Spatialised Reference Area (reference_area_BOUNDARY). None = module defaults
# (500 m kernel SD, core enclosing 95% of the matching weight). Fix the values
# before the lock: the boundary cannot change for 10 years (§7.3.3(a)).
RA_BOUNDARY_ENABLED = True
RA_BOUNDARY_BANDWIDTH_M = None
RA_BOUNDARY_CORE_WEIGHT_PCT = None

CRS_GEO = "EPSG:4326"

# Baseline Validity Period (STARR §7.3.3(a), Definitions): 10 years from the
# year the Reference Area is fixed (design certification). None → the start
# year (t0) of the run metadata.
BASELINE_VALIDITY_START_YEAR = None
BASELINE_VALIDITY_YEARS = 10
SHAPEFILE_SIDECARS = (".shp", ".shx", ".dbf", ".prj", ".cpg")

# Output subfolder of this step — EDITABLE FROM THE NOTEBOOK (s04.STEP_DIRNAME).
# The OUTPUTS_DIRNAME/<RUN_ID> level is inherited from the Step 01/02/03 path.
STEP_DIRNAME = "04_reference_area_lock"


# ================================================================
# IO FUNCTIONS
# ================================================================

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_df(path):
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {p}")
    if p.suffix.lower() == ".parquet":
        return pd.read_parquet(p)
    if p.suffix.lower() == ".csv":
        return pd.read_csv(p)
    raise ValueError(f"Unsupported format: {p.suffix}")


def find_file(base_dirs, stem):
    for base in base_dirs:
        base = Path(base)
        for ext in ["parquet", "csv"]:
            p = base / f"{stem}.{ext}"
            if p.exists():
                print(f"    Found: {p.name}")
                return p
    raise FileNotFoundError(f"'{stem}' not found in {base_dirs}")


def safe_remove(path):
    path = Path(path)
    if path.suffix.lower() == ".shp":
        stem = path.with_suffix("")
        for ext in [".shp", ".shx", ".dbf", ".prj", ".cpg", ".qix"]:
            p = stem.with_suffix(ext)
            if p.exists():
                p.unlink()
    elif path.exists() and path.is_file():
        path.unlink()


def safe_valid(geom):
    if geom is None or geom.is_empty:
        return geom
    if geom.is_valid:
        return geom
    try:
        return make_valid(geom)
    except Exception:
        return geom.buffer(0)


def polygonal_only(geom):
    if geom is None or geom.is_empty:
        return None
    geom = safe_valid(geom)
    if isinstance(geom, (Polygon, MultiPolygon)):
        return geom
    if isinstance(geom, GeometryCollection):
        polys = []
        for g in geom.geoms:
            if isinstance(g, Polygon):
                polys.append(g)
            elif isinstance(g, MultiPolygon):
                polys.extend(list(g.geoms))
        if not polys:
            return None
        return safe_valid(unary_union(polys))
    return None


def geom_union(geoms):
    try:
        return geoms.union_all()
    except Exception:
        return unary_union(list(geoms))


def gdf_is_nonempty(gdf):
    return gdf is not None and len(gdf) > 0


def gdf_nrows(gdf):
    return 0 if gdf is None else int(len(gdf))


def auto_utm(lon, lat):
    zone = int((lon + 180) / 6) + 1
    epsg = 32600 + zone if lat >= 0 else 32700 + zone
    return f"EPSG:{epsg}"


def detect_cont_covs(meta, df):
    covs = meta.get("continuous_covariates", []) if meta else []
    if covs:
        return [c for c in covs if c in df.columns]
    skip = {"lon", "lat", "ref_lon", "ref_lat", "proj_lon", "proj_lat", "pixel_area_ha", "is_project", "is_donor"}
    return [c for c in df.columns if c not in skip and pd.api.types.is_numeric_dtype(df[c])]


# ================================================================
# GEODATAFRAME / SUPPORT CELLS
# ================================================================

def make_points_gdf(df, raster_crs=None):
    """raster_crs: CRS of the Step 01 rasters. The native cell bounds (ref_cell_*) are
    in that CRS, so it is the metric CRS of the step whenever it is projected."""
    if {"ref_lon", "ref_lat"}.issubset(df.columns):
        lon_col, lat_col = "ref_lon", "ref_lat"
    elif {"lon", "lat"}.issubset(df.columns):
        lon_col, lat_col = "lon", "lat"
    else:
        raise ValueError("Reference coordinates not found. Need ref_lon/ref_lat or lon/lat.")

    df_u = df.drop_duplicates(subset=[lon_col, lat_col]).reset_index(drop=True)

    # P2 FIX: PA pixels without a valid donor match carry NaN in the
    # ref_lon/ref_lat coordinates (and in the ref_cell_*). points_from_xy + to_crs fail on NaN.
    # We discard the non-finite rows here, recording how many.
    n_before = len(df_u)
    coord_ok = np.isfinite(df_u[lon_col].to_numpy()) & np.isfinite(df_u[lat_col].to_numpy())
    df_u = df_u.loc[coord_ok].reset_index(drop=True)
    n_dropped = int(n_before - len(df_u))
    if n_dropped > 0:
        print(f"    [P2] {n_dropped:,} rows without valid reference coordinates "
              f"(unmatched pixels) discarded from RA building.")
    if len(df_u) == 0:
        raise RuntimeError(
            "No pixels with valid reference coordinates after the NaN filter. "
            "Check that Step 02 produced valid matches."
        )

    crs_m = auto_utm(float(df_u[lon_col].mean()), float(df_u[lat_col].mean()))
    if raster_crs and gpd.GeoSeries([], crs=raster_crs).crs.is_projected:
        crs_m = raster_crs
    gdf = gpd.GeoDataFrame(
        df_u,
        geometry=gpd.points_from_xy(df_u[lon_col], df_u[lat_col]),
        crs=CRS_GEO,
    ).to_crs(crs_m)
    return gdf, df_u, crs_m, lon_col, lat_col


def _has_native_ref_bounds(gdf):
    cols = {"ref_cell_xmin", "ref_cell_ymin", "ref_cell_xmax", "ref_cell_ymax"}
    return cols.issubset(set(gdf.columns))


def build_support_cells(points_gdf, mode=RA_SUPPORT_MODE):
    if mode not in {"pixel", "block"}:
        raise ValueError("RA_SUPPORT_MODE must be 'pixel' or 'block'.")

    # Preferred audit mode: use the native raster cell bounds propagated from Step 01 → Step 02 → Step 03.
    # This avoids rebuilding a 30 m square starting from a reprojected lon/lat point.
    if mode == "pixel" and _has_native_ref_bounds(points_gdf):
        geoms = []
        attrs = []
        for i, row in points_gdf.reset_index(drop=True).iterrows():
            try:
                x0 = float(row["ref_cell_xmin"])
                y0 = float(row["ref_cell_ymin"])
                x1 = float(row["ref_cell_xmax"])
                y1 = float(row["ref_cell_ymax"])
                geoms.append(box(x0, y0, x1, y1))
                attrs.append({
                    "support_id": i + 1,
                    "support_mode": "pixel_native_bounds",
                    "support_m": PIXEL_SIZE_M,
                    "ref_pixel_id": str(row.get("ref_pixel_id", "")),
                    "ref_grid_row": int(row.get("ref_grid_row", -1)) if pd.notna(row.get("ref_grid_row", np.nan)) else -1,
                    "ref_grid_col": int(row.get("ref_grid_col", -1)) if pd.notna(row.get("ref_grid_col", np.nan)) else -1,
                })
            except Exception:
                p = row.geometry
                half = PIXEL_SIZE_M / 2.0
                geoms.append(box(p.x - half, p.y - half, p.x + half, p.y + half))
                attrs.append({"support_id": i + 1, "support_mode": "pixel_centroid_fallback", "support_m": PIXEL_SIZE_M})
        support = gpd.GeoDataFrame(attrs, geometry=geoms, crs=points_gdf.crs)
        support["area_ha"] = support.geometry.area / 10000.0
        return support

    geoms = []
    attrs = []
    if mode == "pixel":
        half = PIXEL_SIZE_M / 2.0
        for i, p in enumerate(points_gdf.geometry):
            geoms.append(box(p.x - half, p.y - half, p.x + half, p.y + half))
            attrs.append({"support_id": i + 1, "support_mode": "pixel_centroid_fallback", "support_m": PIXEL_SIZE_M})
    else:
        keys = {}
        size = BLOCK_SIZE_M
        for p in points_gdf.geometry:
            x0 = np.floor(p.x / size) * size
            y0 = np.floor(p.y / size) * size
            key = (float(x0), float(y0))
            keys[key] = keys.get(key, 0) + 1
        for i, ((x0, y0), n) in enumerate(keys.items()):
            geoms.append(box(x0, y0, x0 + size, y0 + size))
            attrs.append({"support_id": i + 1, "support_mode": "block", "support_m": size, "n_matched_pts": int(n)})

    support = gpd.GeoDataFrame(attrs, geometry=geoms, crs=points_gdf.crs)
    support["area_ha"] = support.geometry.area / 10000.0
    return support

def build_reference_area(points_gdf, support_gdf, meta=None):
    geom = polygonal_only(geom_union(support_gdf.geometry))
    if geom is None or geom.is_empty:
        raise RuntimeError("Reference Area empty after union of the support cells.")

    method_parts = [f"support_{RA_SUPPORT_MODE}"]
    if EDGE_BUFFER_M > 0:
        geom = polygonal_only(safe_valid(geom.buffer(EDGE_BUFFER_M)))
        method_parts.append(f"edge_buffer_{EDGE_BUFFER_M:g}m")
    if CLOSE_GAPS_M > 0:
        geom = polygonal_only(safe_valid(geom.buffer(CLOSE_GAPS_M).buffer(-CLOSE_GAPS_M)))
        method_parts.append(f"close_gaps_{CLOSE_GAPS_M:g}m")
    if SIMPLIFY_TOL_M > 0:
        geom = polygonal_only(safe_valid(geom.simplify(SIMPLIFY_TOL_M, preserve_topology=True)))
        method_parts.append(f"simplify_{SIMPLIFY_TOL_M:g}m")

    if geom is None or geom.is_empty:
        raise RuntimeError("Reference Area empty after post-processing.")

    # Optional filter on polygon size. The default is 0, i.e. keep all valid matched supports.
    if MIN_POLYGON_HA > 0 and geom.geom_type == "MultiPolygon":
        polys = [p for p in geom.geoms if p.area / 10000.0 >= MIN_POLYGON_HA]
        if not polys:
            raise RuntimeError("All polygons are below MIN_POLYGON_HA.")
        geom = polygonal_only(unary_union(polys))
        method_parts.append(f"min_poly_{MIN_POLYGON_HA:g}ha")

    area_ha = float(geom.area / 10000.0)
    # PERF: vectorized points-inside-RA count (STRtree/sjoin) instead of
    # a Python loop geom.contains(p) for each point (O(N) shapely ops on a
    # potentially huge MultiPolygon → bottleneck with ~150k points).
    try:
        ra_gdf = gpd.GeoDataFrame(geometry=[geom], crs=points_gdf.crs)
        joined = gpd.sjoin(points_gdf[["geometry"]], ra_gdf,
                           how="inner", predicate="intersects")
        n_in = int(joined.index.nunique())
    except Exception:
        # Robust fallback: use STRtree directly
        try:
            from shapely import STRtree
            tree = STRtree(list(points_gdf.geometry))
            n_in = int(len(tree.query(geom, predicate="intersects")))
        except Exception:
            n_in = int(sum(1 for p in points_gdf.geometry
                           if geom.contains(p) or geom.intersects(p)))
    pct_in = float(100.0 * n_in / len(points_gdf)) if len(points_gdf) else 0.0

    meta = meta or {}
    bounds_method = "+".join(method_parts)
    out = gpd.GeoDataFrame({
        "project": [meta.get("project_name", "unknown")],
        "run_id": [meta.get("run_id", "unknown")],
        "bounds_method": [bounds_method],
        "support_mode": [RA_SUPPORT_MODE],
        "support_m": [PIXEL_SIZE_M if RA_SUPPORT_MODE == "pixel" else BLOCK_SIZE_M],
        "total_ha": [round(area_ha, 4)],
        "n_matched_pts": [n_in],
        "pct_pts_inside": [round(pct_in, 2)],
        "lock_status": ["LOCKED"],
        "validity_years": [10],
        "description": [
            "GS STARR locked Reference Area built from the pixel/block support of the matched donors. "
            "The border remains fixed during the ten-year validity period of the baseline."
        ],
    }, geometry=[geom], crs=points_gdf.crs)
    return out, bounds_method, area_ha, n_in, pct_in


# ================================================================
# MONITORING POINTS
# ================================================================

def monitoring_points(bounds_gdf, points_gdf, meta=None):
    meta = meta or {}
    run_id = meta.get("run_id", "")
    proj_name = meta.get("project_name", "")

    if MONITORING_MODE == "matched_pixels":
        gdf = points_gdf.copy()
        gdf = gdf[["geometry"]].copy()
        gdf["point_id"] = np.arange(1, len(gdf) + 1)
        gdf["project"] = proj_name
        gdf["run_id"] = run_id
        gdf["method"] = "matched_pixel_centres"
        gdf["fixed"] = True
        gdf["description"] = "Fixed centre of the matched donor pixel used as a monitoring support point."
        gdf = gdf.to_crs(CRS_GEO)
        gdf["lon"] = gdf.geometry.x
        gdf["lat"] = gdf.geometry.y
        return gdf

    geom = bounds_gdf.geometry.iloc[0]
    minx, miny, maxx, maxy = geom.bounds
    xs = np.arange(minx, maxx, MONITORING_SPACING_M)
    ys = np.arange(miny, maxy, MONITORING_SPACING_M)
    pts = []
    for x in xs:
        for y in ys:
            p = Point(x, y)
            if geom.contains(p):
                pts.append(p)

    if not pts:
        print("    WARNING: grid monitoring returned zero points; falling back to matched pixel centres.")
        gdf = points_gdf.copy()
        gdf = gdf[["geometry"]].copy()
        gdf["point_id"] = np.arange(1, len(gdf) + 1)
        gdf["project"] = proj_name
        gdf["run_id"] = run_id
        gdf["method"] = "matched_pixel_centres_fallback"
        gdf["fixed"] = True
        gdf["description"] = "Fallback fixed centre of the matched donor pixel used as a monitoring support point."
        gdf = gdf.to_crs(CRS_GEO)
        gdf["lon"] = gdf.geometry.x
        gdf["lat"] = gdf.geometry.y
        return gdf

    gdf = gpd.GeoDataFrame({
        "point_id": range(1, len(pts) + 1),
        "project": proj_name,
        "run_id": run_id,
        "method": f"grid_{MONITORING_SPACING_M:g}m",
        "spacing_m": MONITORING_SPACING_M,
        "fixed": True,
        "description": "Fixed systematic monitoring point. Coordinates locked at Year 0.",
    }, geometry=pts, crs=bounds_gdf.crs).to_crs(CRS_GEO)
    gdf["lon"] = gdf.geometry.x
    gdf["lat"] = gdf.geometry.y
    return gdf


# ================================================================
# SUMMARIES / DIAGNOSTICS
# ================================================================

def cov_summary(df, cont_covs):
    rows = []
    for col in cont_covs or []:
        if col not in df.columns:
            continue
        v = df[col].replace([np.inf, -np.inf], np.nan).dropna().astype(float)
        if len(v) == 0:
            continue
        rows.append({
            "covariate": col,
            "n": int(len(v)),
            "mean": round(float(v.mean()), 6),
            "median": round(float(v.median()), 6),
            "std": round(float(v.std()), 6),
            "q02": round(float(v.quantile(0.02)), 6),
            "q98": round(float(v.quantile(0.98)), 6),
        })
    return pd.DataFrame(rows)


def diagnostics_plot(points_gdf, support_gdf, bounds_gdf, mon_gdf, out_dir=None):
    # PA overlay: project pixels associated with the matches (proj_lon/proj_lat, if present),
    # reprojected into the metric CRS of the plot. Shows WHERE the PA is relative to the RA.
    proj_pts = None
    if {"proj_lon", "proj_lat"}.issubset(points_gdf.columns):
        _pp = points_gdf[["proj_lon", "proj_lat"]].dropna()
        _pp = _pp[np.isfinite(_pp["proj_lon"]) & np.isfinite(_pp["proj_lat"])]
        if len(_pp) > 0:
            try:
                proj_pts = gpd.GeoDataFrame(
                    geometry=gpd.points_from_xy(_pp["proj_lon"], _pp["proj_lat"]),
                    crs=CRS_GEO).to_crs(points_gdf.crs)
            except Exception:
                proj_pts = None

    fig, axes = plt.subplots(1, 3, figsize=(21, 7))
    ax = axes[0]
    if proj_pts is not None:
        proj_pts.plot(ax=ax, markersize=1.0, alpha=0.45, color="tomato", label="PA (project)")
    points_gdf.plot(ax=ax, markersize=1.2, alpha=0.65, color="#1f77b4", label="Donor RA")
    ax.set_title(f"1. Donor RA (blue) vs PA (red)\n{len(points_gdf):,} unique RA centres"
                 + (f" | {len(proj_pts):,} PA pts" if proj_pts is not None else ""))
    ax.set_aspect("equal", adjustable="datalim"); ax.grid(alpha=0.3)
    ax.legend(markerscale=6, fontsize=8, loc="best")

    ax = axes[1]
    support_gdf.plot(ax=ax, alpha=0.25, edgecolor="black", linewidth=0.1)
    points_gdf.plot(ax=ax, markersize=0.5, alpha=0.5)
    ax.set_title(f"2. RA support cells\n{len(support_gdf):,} cells/blocks | {support_gdf.geometry.area.sum()/10000:,.2f} ha")
    ax.set_aspect("equal", adjustable="datalim"); ax.grid(alpha=0.3)

    ax = axes[2]
    if proj_pts is not None:
        proj_pts.plot(ax=ax, markersize=1.0, alpha=0.35, color="tomato", label="PA (project)")
    bounds_gdf.plot(ax=ax, alpha=0.25, edgecolor="darkgreen", linewidth=1.0, label="Locked RA")
    if gdf_is_nonempty(mon_gdf):
        mon_gdf.to_crs(bounds_gdf.crs).plot(ax=ax, markersize=1.2, alpha=0.6, color="#1f77b4")
    ax.set_title(f"3. Final locked RA (green) vs PA (red)\n{bounds_gdf.total_ha.iloc[0]:,.2f} ha | monitoring={gdf_nrows(mon_gdf):,}")
    ax.set_aspect("equal", adjustable="datalim"); ax.grid(alpha=0.3)
    plt.tight_layout()
    if out_dir:
        fig.savefig(Path(out_dir) / "diagnostics.png", dpi=160, bbox_inches="tight")
    return fig




def build_native_matched_cells(points_gdf):
    """Returns the matched reference cells as native raster footprints when available."""
    if not _has_native_ref_bounds(points_gdf):
        return None
    geoms = []
    rows = []
    _bcols = ["ref_cell_xmin", "ref_cell_ymin", "ref_cell_xmax", "ref_cell_ymax"]
    for i, row in points_gdf.reset_index(drop=True).iterrows():
        # P2: skip rows with NaN native bounds (unmatched pixels)
        if not all(pd.notna(row.get(c, np.nan)) for c in _bcols):
            continue
        try:
            geoms.append(box(float(row["ref_cell_xmin"]), float(row["ref_cell_ymin"]),
                             float(row["ref_cell_xmax"]), float(row["ref_cell_ymax"])))
            rows.append({
                "cell_id": i + 1,
                "ref_pixel_id": str(row.get("ref_pixel_id", "")),
                "ref_row": int(row.get("ref_grid_row", -1)) if pd.notna(row.get("ref_grid_row", np.nan)) else -1,
                "ref_col": int(row.get("ref_grid_col", -1)) if pd.notna(row.get("ref_grid_col", np.nan)) else -1,
                "ref_lon": float(row.get("ref_lon", row.get("lon", np.nan))) if pd.notna(row.get("ref_lon", row.get("lon", np.nan))) else np.nan,
                "ref_lat": float(row.get("ref_lat", row.get("lat", np.nan))) if pd.notna(row.get("ref_lat", row.get("lat", np.nan))) else np.nan,
                "area_ha": float(box(float(row["ref_cell_xmin"]), float(row["ref_cell_ymin"]),
                                      float(row["ref_cell_xmax"]), float(row["ref_cell_ymax"])).area / 10000.0),
            })
        except Exception:
            continue
    if not rows:
        return None
    return gpd.GeoDataFrame(rows, geometry=geoms, crs=points_gdf.crs)

# ================================================================
# SPATIALISED REFERENCE AREA (one delimited area)
# ================================================================

def _load_step01_table(base_dirs, stem, columns=None):
    """project_pixels_raw / donor_pixels_raw of the same run (None if not found)."""
    for b in base_dirs:
        for d in (Path(b), Path(b).parent / "01_extract"):
            p = d / f"{stem}.parquet"
            if p.exists():
                import pyarrow.parquet as pq
                cols = columns(pq.ParquetFile(p).schema_arrow.names) if columns else None
                return pd.read_parquet(p, columns=cols)
            p = d / f"{stem}.csv"
            if p.exists():
                return pd.read_csv(p, usecols=columns(pd.read_csv(p, nrows=0).columns) if columns else None)
    return None


def _load_exclusion_audit(base_dirs):
    for b in base_dirs:
        p = Path(b).parent / "01_extract" / "extraction_report.json"
        if p.exists():
            with open(p, encoding="utf-8") as fh:
                return json.load(fh).get("exclusions") or {}
    return {}


def _zone_polygons(res, crs):
    """Zone raster → one (Multi)Polygon per zone, exact cell edges, holes kept."""
    from rasterio.features import shapes
    from rasterio.transform import Affine
    from shapely.geometry import shape
    parts = {}
    lab = res["labels"]
    # 4-connected rings are always valid; parts of a zone touching at a corner
    # are collected into the same MultiPolygon.
    for g, v in shapes(lab, mask=lab > 0, connectivity=4,
                       transform=Affine.from_gdal(*res["geotransform"])):
        parts.setdefault(int(v), []).append(shape(g))
    zones = res["zones"]
    geoms = [parts[z][0] if len(parts[z]) == 1 else MultiPolygon(parts[z]) for z in zones["zone_id"]]
    return gpd.GeoDataFrame(zones.copy(), geometry=geoms, crs=crs)


def build_and_write_boundary(passed_df, base_dirs, out_dir, meta, donor_df=None, project_df=None):
    """Builds reference_area_BOUNDARY.* and returns (info for the manifest, files written)."""
    import rasterio
    from rasterio.transform import Affine
    crs = meta.get("crs_src")
    if not crs:
        raise RuntimeError("Reference Area boundary: 'crs_src' missing in the Step 01 metadata.")
    covs = meta.get("continuous_covariates") or []
    cols = lambda available: boundary.donor_columns(available, covs)
    if donor_df is None:
        donor_df = _load_step01_table(base_dirs, "donor_pixels_raw", cols)
    if project_df is None:
        project_df = _load_step01_table(base_dirs, "project_pixels_raw", cols)
    if donor_df is None or project_df is None:
        raise FileNotFoundError(
            "Reference Area boundary: donor_pixels_raw / project_pixels_raw of Step 01 not found next to "
            "the Step 03 folder. They define the land that may enter the area. Re-run Step 01, or set "
            "RA_BOUNDARY_ENABLED = False to lock the matched pixels only.")

    crs_obj = rasterio.crs.CRS.from_user_input(crs)
    res = boundary.build_boundary(
        passed_df, donor_df, project_df, geographic=crs_obj.is_geographic, continuous=covs,
        bandwidth_m=RA_BOUNDARY_BANDWIDTH_M, core_weight_pct=RA_BOUNDARY_CORE_WEIGHT_PCT)
    boundary.print_summary(res)
    info = res["info"]
    audit = _load_exclusion_audit(base_dirs)
    info["step01_donor_exclusions"] = audit
    info["leakage_monitoring_zone"] = (
        "donor exclusion layer applied in Step 01: confirm in the PDD that it holds the Leakage Monitoring Zone"
        if audit.get("donor") else
        "no donor exclusion layer in Step 01: the Leakage Monitoring Zone is still in the donor pool (A1.2.2)")
    if not audit.get("donor"):
        print(f"    WARNING — {info['leakage_monitoring_zone']}")

    zones = _zone_polygons(res, crs)
    polys = [p for g in zones.geometry for p in (g.geoms if g.geom_type == "MultiPolygon" else [g])]
    start = BASELINE_VALIDITY_START_YEAR or meta.get("t0_year")
    # Field names within the 10 characters of a shapefile.
    one = gpd.GeoDataFrame({
        "project": [meta.get("project_name", "unknown")],
        "run_id": [meta.get("run_id", "unknown")],
        "area_ha": [info["total_ha"]],
        "matched_ha": [info["matched_ha"]],
        "unmatch_ha": [info["unmatched_ha"]],
        "match_pct": [info["matched_share_pct"]],
        "n_matched": [info["n_matched_pixels"]],
        "n_core": [info["n_zones_core"]],
        "n_isolated": [info["n_zones_isolated"]],
        "bandw_m": [info["bandwidth_m"]],
        "core_pct": [info["core_weight_pct"]],
        "valid_from": [int(start) if start else -1],
        "valid_to": [int(start) + int(BASELINE_VALIDITY_YEARS) if start else -1],
        "status": ["LOCKED"],
    }, geometry=[MultiPolygon(polys)], crs=crs)

    out_dir = Path(out_dir)
    files = []
    for name, gdf in (("reference_area_BOUNDARY", one), ("reference_area_BOUNDARY_zones", zones)):
        geo = gdf.to_crs(CRS_GEO)
        for ext, driver in ((".gpkg", "GPKG"), (".shp", "ESRI Shapefile"), (".geojson", "GeoJSON")):
            if ext == ".geojson" and gdf is zones:
                continue
            p = out_dir / f"{name}{ext}"
            safe_remove(p)
            geo.to_file(p, driver=driver)
            files.append(p)

    tif = out_dir / "reference_area_BOUNDARY_classes.tif"
    cl = res["classes"]
    with rasterio.open(tif, "w", driver="GTiff", height=cl.shape[0], width=cl.shape[1], count=1,
                       dtype="uint8", crs=crs_obj, transform=Affine.from_gdal(*res["geotransform"]),
                       nodata=boundary.CLASS_OUTSIDE, compress="deflate") as dst:
        dst.write(cl, 1)
        dst.set_band_description(1, "1=matched_pixel_2=unmatched_land")
    files.append(tif)
    files += [out_dir / n for n in boundary.write_tables(res, out_dir)]
    png = out_dir / "reference_area_BOUNDARY_map.png"
    fig = boundary.plot_map(res, donor_df, project_df, png)
    if not _is_notebook():
        plt.close(fig)
    files.append(png)
    return info, files


# ================================================================
# EXPORT + LOCK
# ================================================================

def export_and_lock(bounds_gdf, support_gdf, mon_gdf, points_gdf, df_u, twin_report, out_dir, crs_m, bounds_method, area_ha, n_in, pct_in, meta, matching_summary=None,
                    boundary_info=None, boundary_files=()):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    bounds_geo = bounds_gdf.to_crs(CRS_GEO)
    support_geo = support_gdf.to_crs(CRS_GEO)
    points_geo = points_gdf.to_crs(CRS_GEO)

    run_id = meta.get("run_id", "unknown")
    proj_name = meta.get("project_name", "unknown")
    cont_covs = detect_cont_covs(meta, df_u)
    cov_df = cov_summary(df_u, cont_covs)

    paths = {
        "gpkg": out_dir / "reference_area_FINAL.gpkg",
        "shp": out_dir / "reference_area_FINAL.shp",
        "geojson": out_dir / "reference_area_FINAL.geojson",
        "support": out_dir / "reference_area_support_cells.gpkg",
        "support_shp": out_dir / "reference_area_support_cells.shp",
        "native_cells": out_dir / "matched_reference_native_cells.gpkg",
        "native_cells_shp": out_dir / "matched_reference_native_cells.shp",
        "matched": out_dir / "matched_donor_pixels.gpkg",
        "matched_shp": out_dir / "matched_donor_pixels.shp",
        "mon_gpkg": out_dir / "monitoring_points_FIXED.gpkg",
        "mon_shp": out_dir / "monitoring_points_FIXED.shp",
        "mon_csv": out_dir / "monitoring_points_FIXED.csv",
        "cov": out_dir / "covariate_summary.csv",
        "diag": out_dir / "diagnostics.png",
        "manifest": out_dir / "reference_area_FINAL_manifest.json",
        "gee_js": out_dir / "GEE_load_reference_area.js",
    }
    for p in paths.values():
        if isinstance(p, Path):
            safe_remove(p)

    bounds_geo.to_file(paths["gpkg"], driver="GPKG")
    bounds_geo.to_file(paths["geojson"], driver="GeoJSON")
    shp_cols = ["project", "run_id", "bounds_method", "support_mode", "support_m", "total_ha", "n_matched_pts", "pct_pts_inside", "lock_status", "validity_years", "geometry"]
    bounds_geo[shp_cols].to_file(paths["shp"], driver="ESRI Shapefile")
    support_geo.to_file(paths["support"], driver="GPKG")
    if EXPORT_SUPPORT_CELLS_SHP:
        support_geo.to_file(paths["support_shp"], driver="ESRI Shapefile")

    native_cells = build_native_matched_cells(points_gdf)
    if native_cells is not None and EXPORT_NATIVE_MATCHED_CELLS_GPKG:
        native_cells_geo = native_cells.to_crs(CRS_GEO)
        native_cells_geo.to_file(paths["native_cells"], driver="GPKG")
        if EXPORT_NATIVE_MATCHED_CELLS_SHP:
            native_cells_geo.to_file(paths["native_cells_shp"], driver="ESRI Shapefile")

    points_geo.to_file(paths["matched"], driver="GPKG")
    if EXPORT_MATCHED_POINTS_SHP:
        points_geo.to_file(paths["matched_shp"], driver="ESRI Shapefile")
    if mon_gdf is not None:
        mon_gdf.to_file(paths["mon_gpkg"], driver="GPKG")
        if EXPORT_MONITORING_POINTS_SHP:
            mon_gdf.to_file(paths["mon_shp"], driver="ESRI Shapefile")
        mon_gdf.drop(columns=["geometry"], errors="ignore").to_csv(paths["mon_csv"], index=False)
    cov_df.to_csv(paths["cov"], index=False)

    fig_diag = diagnostics_plot(points_gdf, support_gdf, bounds_gdf, mon_gdf, out_dir)

    safe_proj_name = str(proj_name).replace(" ", "_").replace("-", "_")
    gee_js = (
        f"// GS STARR locked Reference Area - {proj_name}\n"
        f"// RUN_ID: {run_id}\n"
        f"// Area: {area_ha:,.4f} ha\n"
        f"// Bounds method: {bounds_method}\n"
        f"// Load reference_area_FINAL.gpkg/geojson as a GEE asset, then replace the asset path below.\n\n"
        f"// Matched pixels used by the baseline:\n"
        f"var refArea = ee.FeatureCollection(\"users/YOUR_USER/{safe_proj_name}_reference_area_FINAL\");\n"
        f"print(\"Reference Area ha\", refArea.geometry().area().divide(10000));\n"
        f"Map.addLayer(refArea, {{color: \"orange\"}}, \"GS STARR Locked Reference Area\", true);\n"
        f"Map.centerObject(refArea, 10);\n"
        + ("" if not boundary_info else
           f"\n// Reference Area as one delimited area (map only, never sample it for the baseline).\n"
           f"// Upload reference_area_BOUNDARY.shp as an asset.\n"
           f"var refBoundary = ee.FeatureCollection(\"users/YOUR_USER/{safe_proj_name}_reference_area_BOUNDARY\");\n"
           f"Map.addLayer(refBoundary.style({{color: \"1b5e20\", fillColor: \"4caf5055\"}}), {{}}, "
           f"\"GS STARR Reference Area boundary\", true);\n")
    )
    with open(paths["gee_js"], "w", encoding="utf-8") as f:
        f.write(gee_js)

    # §15.7.3: archive every file of the fixed Reference Area with its SHA-256,
    # shapefile components included (the coordinates live in .shp, the ids in .dbf).
    sha = {}
    for p in list(paths.values()) + list(boundary_files):
        if not isinstance(p, Path):
            continue
        cands = [p.with_suffix(ext) for ext in SHAPEFILE_SIDECARS] if p.suffix == ".shp" else [p]
        for c in cands:
            if c.exists() and c.is_file() and c.name not in sha:
                sha[c.name] = sha256_file(c)

    # Matching weights of the locked reference units (A1.5.1).
    weights_path = out_dir / "reference_units_matching_weights.csv"
    w_cols = [c for c in ["ref_pixel_id", "donor_idx", "ref_lon", "ref_lat", "match_weight_total"]
              if c in df_u.columns]
    if w_cols:
        df_u[w_cols].to_csv(weights_path, index=False)
        sha[weights_path.name] = sha256_file(weights_path)

    start = BASELINE_VALIDITY_START_YEAR or meta.get("t0_year")
    validity = {
        "baseline_validity_years": int(BASELINE_VALIDITY_YEARS),
        "start_year": int(start) if start else None,
        "end_year": int(start) + int(BASELINE_VALIDITY_YEARS) if start else None,
        "rule": ("Reference Area boundary, donor pool and matched units fixed for the Baseline "
                 "Validity Period; observations updated at each verification; masking/replacement "
                 "only for a documented trigger with audit trail and VVB review; formal re-matching "
                 "at the 10-year renewal (STARR §7.3.3, A1.6, §18.2.4)."),
    }

    manifest = {
        "run_id": run_id,
        "project": proj_name,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "methodology": "GS4GG PAA M400-20 STARR v1.0 — Track 1 SEMDB",
        "pipeline_version": "v08_starr_v1.0_psm_locked",
        "donor_pool_rule": ("Same L3 ecoregion within the host Party, non-forest at the start date; "
                            "Activity Area and Leakage Monitoring Zone excluded; protected areas, "
                            "mining, third-party carbon activities and non-carbon planting masked "
                            "(STARR §7.3.4.4, §7.3.4.8, A1.2.2)."),
        "baseline_validity_period": validity,
        "matching_specification_sha256": (matching_summary or {}).get("specification_sha256"),
        "matching_specification_file": (matching_summary or {}).get("specification_file"),
        "matching_valid": (matching_summary or {}).get("matching_valid"),
        "matching_summary": {k: (matching_summary or {}).get(k) for k in (
            "matching_method", "caliper_logit_ps", "caliper_rule", "ratio_k", "replacement",
            "exact_strata", "SMD_max", "SMD_all_passed", "pre_activity_vegetation_equivalent",
            "activity_units_retained_pct", "unique_donor_n")},
        "reference_area_definition": {
            "description": "Locked RA built from the native raster pixel/block support of the matched donors, not from a smoothed global envelope.",
            "support_mode": RA_SUPPORT_MODE,
            "pixel_size_m": PIXEL_SIZE_M,
            "block_size_m": BLOCK_SIZE_M,
            "edge_buffer_m": EDGE_BUFFER_M,
            "close_gaps_m": CLOSE_GAPS_M,
            "simplify_tol_m": SIMPLIFY_TOL_M,
            "bounds_method": bounds_method,
            "total_ha": round(float(area_ha), 6),
            "n_matched_pts": int(n_in),
            "pct_pts_inside": round(float(pct_in), 2),
            "validity_years": int(BASELINE_VALIDITY_YEARS),
            "lock_status": "LOCKED",
            "crs_metric": crs_m,
            "native_bounds_used": bool(_has_native_ref_bounds(points_gdf)),
            "vector_exports": {
                "support_cells_gpkg": str(paths["support"]),
                "support_cells_shp": str(paths["support_shp"]) if EXPORT_SUPPORT_CELLS_SHP else None,
                "native_matched_cells_gpkg": str(paths["native_cells"]) if paths["native_cells"].exists() else None,
                "native_matched_cells_shp": str(paths["native_cells_shp"]) if paths["native_cells_shp"].exists() else None,
                "matched_points_gpkg": str(paths["matched"]),
                "matched_points_shp": str(paths["matched_shp"]) if EXPORT_MATCHED_POINTS_SHP else None,
            },
        },
        "reference_area_boundary": boundary_info or {"status": "not built (RA_BOUNDARY_ENABLED = False)"},
        "monitoring": {
            "mode": MONITORING_MODE,
            "spacing_m": MONITORING_SPACING_M,
            "n_points": gdf_nrows(mon_gdf),
            "description": "Fixed monitoring support points. Default is the matched donor pixel centres.",
        },
        "twin_test_summary": twin_report or {},
        "twin_test_compliant": twin_report.get("twin_test_compliant", None) if twin_report else None,
        "covariate_summary": cov_df.set_index("covariate").to_dict() if not cov_df.empty else {},
        "files_sha256": sha,
        "lock_status": "LOCKED",
    }
    with open(paths["manifest"], "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return paths, manifest, fig_diag


# ================================================================
# MAIN STEP
# ================================================================

def load_matching_summary(base_dirs):
    for b in base_dirs:
        for cand in [Path(b) / "matching_summary.json",
                     Path(b).parent / "02_matching" / "matching_summary.json"]:
            if cand.exists():
                with open(cand, encoding="utf-8") as fh:
                    return json.load(fh)
    return None


def run_reference_area_lock(base_dirs=None, output_dir=None, passed_df=None, meta=None,
                            twin_report=None, verbose=True, matching_summary=None,
                            donor_df=None, project_df=None):
    """Returns: bounds_gdf, mon_gdf, fig_diag, out_dir, manifest

    donor_df / project_df: Step 01 tables, read from 01_extract when None. They are
    used only to draw reference_area_BOUNDARY.

    If the twin test is NOT compliant (twin_test_compliant=False in the Step 03 report)
    Step 04 stops: only compliant pixels must be used, there is no override.
    """
    if base_dirs is None:
        raise RuntimeError(
            "base_dirs not provided. Pass base_dirs=[out03] from the runner "
            "or specify the Step 03 output directory."
        )
    base_dirs = [Path(b) for b in base_dirs]
    out_dir = Path(output_dir) if output_dir else base_dirs[0].parent / STEP_DIRNAME
    out_dir.mkdir(parents=True, exist_ok=True)

    if meta is None:
        for candidate in [
            base_dirs[0].parent / "01_extract" / "extraction_report.json",
            base_dirs[0].parent / "02_matching" / "matching_summary.json",
        ]:
            if candidate.exists():
                meta = json.load(open(candidate, encoding="utf-8"))
                break
    meta = meta or {}

    if twin_report is None:
        rp = base_dirs[0] / "twin_test_report.json"
        twin_report = json.load(open(rp, encoding="utf-8")) if rp.exists() else {}

    # STARR v1.0: lock only a valid match (Step 02) that passed the pre-trend test
    # (Step 03). No override (§7.3.4.7: "Matches failing this test are invalid";
    # A1.3.5: failure requires revising the pre-registered design or declaring
    # Track 1 unsuitable).
    if matching_summary is None:
        matching_summary = load_matching_summary(base_dirs)
    if not matching_summary:
        raise RuntimeError("STEP 04 blocked: Step 02 matching_summary.json not found; the "
                           "validity of the match cannot be confirmed.")
    if matching_summary.get("matching_valid") is not True:
        raise RuntimeError(
            "STEP 04 blocked: the Step 02 match is INVALID under the pre-registered "
            f"specification (SMD_all_passed={matching_summary.get('SMD_all_passed')}, "
            f"SMD_max={matching_summary.get('SMD_max')}, "
            f"categorical_exact={matching_summary.get('categorical_exact_all_passed')}, "
            f"table11_tolerances={matching_summary.get('table11_tolerances_all_passed')}, "
            f"pre_activity_vegetation_equivalent={matching_summary.get('pre_activity_vegetation_equivalent')}).\n"
            "STARR §7.3.4.7 / A1.3.3: matches failing the balance tests are invalid. Revise the "
            "pre-registered design before examining outcomes, or declare Track 1 unsuitable.")
    if matching_summary.get("compliance_issues"):
        print(f"    WARNING — diagnostic run, non-compliant items: {matching_summary['compliance_issues']}")
    twin_compliant = twin_report.get("twin_test_compliant", None)
    if twin_compliant is not True:
        raise RuntimeError(
            "STEP 04 blocked: the pre-registered parallel pre-trend test did NOT pass "
            f"(twin_test_compliant={twin_compliant}).\n"
            "STARR §7.3.4.10 / A1.3.5: failure requires revising the pre-registered matching "
            "design or declaring Track 1 unsuitable; selecting a more favourable subset of "
            "pairs is not permitted.")

    if passed_df is None:
        passed_df = load_df(find_file(base_dirs, "twin_tested_pixels"))

    if verbose:
        print(f"\n{'=' * 60}")
        print("STEP 04 - Lock Reference Area on Pixel/Block support")
        print(f"Support mode : {RA_SUPPORT_MODE}")
        print(f"Monitoring   : {MONITORING_MODE}")
        print(f"Output       : {out_dir}")
        print(f"{'=' * 60}")

    if len(passed_df) == 0:
        raise RuntimeError("passed_df is empty. Step 04 cannot build the RA.")

    print(f"    Pixels accepted by the parallel test: {len(passed_df):,}")

    print("\n[1] Reference points")
    if "match_weight" in passed_df.columns:
        _lon = "ref_lon" if "ref_lon" in passed_df.columns else "lon"
        _lat = "ref_lat" if "ref_lat" in passed_df.columns else "lat"
        passed_df = passed_df.copy()
        passed_df["match_weight_total"] = passed_df.groupby([_lon, _lat])["match_weight"].transform("sum")
    points_gdf, df_u, crs_m, lon_col, lat_col = make_points_gdf(passed_df, meta.get("crs_src"))
    print(f"    Coordinates used : {lon_col}, {lat_col}")
    print(f"    Metric CRS       : {crs_m}")
    print(f"    Unique pixels    : {len(points_gdf):,}")

    print("\n[2] Building support cells")
    support_gdf = build_support_cells(points_gdf, RA_SUPPORT_MODE)
    print(f"    Support features : {len(support_gdf):,}")
    print(f"    Support area     : {support_gdf.geometry.area.sum()/10000:,.4f} ha")

    print("\n[3] Building locked RA")
    bounds_gdf, bounds_method, area_ha, n_in, pct_in = build_reference_area(points_gdf, support_gdf, meta)
    print(f"    Reference Area: {area_ha:,.4f} ha | {bounds_method}")
    print(f"    Matched points inside: {n_in:,}/{len(points_gdf):,} ({pct_in:.1f}%)")

    print("\n[4] Monitoring points")
    mon_gdf = monitoring_points(bounds_gdf, points_gdf, meta)
    print(f"    Monitoring points: {gdf_nrows(mon_gdf):,}")

    boundary_info, boundary_files = None, []
    if RA_BOUNDARY_ENABLED:
        print("\n[4b] Spatialised Reference Area (one delimited area)")
        boundary_info, boundary_files = build_and_write_boundary(
            passed_df, base_dirs, out_dir, meta, donor_df, project_df)

    print("\n[5] Export + Lock")
    paths, manifest, fig_diag = export_and_lock(
        bounds_gdf=bounds_gdf,
        support_gdf=support_gdf,
        mon_gdf=mon_gdf,
        points_gdf=points_gdf,
        df_u=df_u,
        twin_report=twin_report,
        out_dir=out_dir,
        crs_m=crs_m,
        bounds_method=bounds_method,
        area_ha=area_ha,
        n_in=n_in,
        pct_in=pct_in,
        meta=meta,
        matching_summary=matching_summary,
        boundary_info=boundary_info,
        boundary_files=boundary_files,
    )

    if verbose:
        print(f"\n{'=' * 60}")
        print("REFERENCE AREA LOCKED")
        if boundary_info:
            print(f"Boundary   : {boundary_info['total_ha']:,.1f} ha (reference_area_BOUNDARY.shp)")
        print(f"Matched px : {area_ha:,.4f} ha")
        print(f"Method     : {bounds_method}")
        print(f"Monitoring : {gdf_nrows(mon_gdf):,} points")
        print(f"Output     : {out_dir}")
        print(f"{'=' * 60}")

    return bounds_gdf, mon_gdf, fig_diag, out_dir, manifest


def main():
    run_reference_area_lock()


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""
GS STARR – Track 1 SEMDB | starr_check_run.py
Independent check of a run, after Step 04. It re-reads the rasters, the shapefiles and the table of the
pairs and recomputes the results with its own formulas (none of the Step 02-03 functions is used), so
that an error that leaves the run "successful" is seen. Written in <run>/run_check.json.
"""

import json
import os

import numpy as np
import pandas as pd

import starr_geo_io as gio

FAIL, NOTE, OK = "FAIL", "NOTE", "OK"


def mosaic_against_tiles(path, meta):
    """A mosaic replaces the original tiles: every pixel of the tiles still in the folder must be in it,
    with the same elevation. The whole mosaic is checked, whatever the donor distance of the run.
    Returns the list of (level, text)."""
    out = []
    skip = [b for b in meta["band_names"] if b != "elevation"]
    for tile in gio.other_tiles(path):
        t, m = gio.read_pixels(tile, alone=True, skip_bands=skip)
        name = os.path.basename(tile)
        if t.empty:
            continue
        x, y = gio.cell_center_coords(m["geotransform"], t["grid_row"].to_numpy(), t["grid_col"].to_numpy())
        try:                                                # the same land, read from the mosaic
            d, _ = gio.read_pixels(path, skip_bands=skip, band_names=meta["band_names"],
                                   bounds=(x.min(), y.min(), x.max(), y.max()))
        except RuntimeError:                                # the mosaic does not reach the tile
            d = t.iloc[:0]
        col, row = gio.world_to_pixel(meta["geotransform"], x, y)
        key = lambda r, c: r.astype(np.int64) * meta["shape"][1] + c
        have = pd.Series(d["elevation"].to_numpy(), index=key(d["grid_row"].to_numpy(), d["grid_col"].to_numpy()))
        v = have.reindex(key(row, col)).to_numpy(np.float64)
        lost = int(np.isnan(v).sum())
        wrong = int((np.abs(v - t["elevation"].to_numpy()) > 0.01).sum())
        level = FAIL if lost > 0.001 * len(t) or wrong else OK
        out.append((level, f"mosaic against {name}: {len(t):,} valid pixels, {lost:,} missing in the mosaic, "
                           f"{wrong:,} with another value"))
    return out


def valid_share_by_quarter(df, meta):
    """Share of valid pixels in the four quarters of the part of the raster that was read: a hole in the
    data is seen at once."""
    c0, r0, c1, r1 = meta["window"]
    rm, cm = (r0 + r1) // 2, (c0 + c1) // 2
    n = np.bincount((df["grid_row"].to_numpy() >= rm) * 2 + (df["grid_col"].to_numpy() >= cm), minlength=4)
    size = [(rm - r0) * (cm - c0), (rm - r0) * (c1 - cm), (r1 - rm) * (cm - c0), (r1 - rm) * (c1 - cm)]
    return dict(zip(("NW", "NE", "SW", "SE"), (100.0 * n / np.maximum(size, 1)).round(1).tolist()))


def _smd(a, r, w):
    mr = np.average(r, weights=w)
    vr = np.average((r - mr) ** 2, weights=w)
    return abs(a.mean() - mr) / np.sqrt((a.var() + vr) / 2.0)


def _against_raster(path, names, lon, lat, expected, wkt, n=300):
    """Largest difference between the table and the raster read again at n random pixels."""
    pick = np.random.default_rng(0).choice(len(lon), min(n, len(lon)), replace=False)
    values = gio.values_at(path, names, lon[pick], lat[pick], list(expected), wkt)
    worst = 0.0
    for c in expected:
        a, b = values[c], expected[c][pick]
        if (np.isnan(a) != np.isnan(b)).any():              # valid in one, nodata in the other
            return float("inf")
        worst = max(worst, float(np.nanmax(np.abs(a - b))) if np.isfinite(b).any() else 0.0)
    return worst


def check_run(pairs, proj, meta, donor_meta, project_raster, donor_raster, d01, years, threshold=0.10):
    """pairs: table written by Step 03. proj: net Activity Area. Returns the list of (level, text)."""
    res = []

    def add(ok, text, level=FAIL):
        res.append((OK if ok else level, text))

    # 1. pairs and weights
    k = pairs.groupby("proj_pixel_id")["match_weight"].agg(["size", "sum"])
    add(np.allclose(k["sum"], 1.0), f"weights: they sum to 1 for each of the {len(k):,} matched pixels")
    add(not pairs.duplicated(["proj_pixel_id", "ref_pixel_id"]).any(), "no pair is repeated")
    add(set(k.index) <= set(proj["pixel_id"]), "every matched pixel is in the net Activity Area")
    p = proj.set_index("pixel_id").loc[pairs["proj_pixel_id"]]
    for c in ("TEXTURE_USDA", "ecoregion", "woody_class"):
        if c in pairs.columns and c in p.columns:
            add((pairs[c].to_numpy() == p[c].to_numpy()).all(), f"{c}: same class in every pair")
    for c, tol in (("elevation", 200.0), ("slope_deg", 10.0)):
        d = float(np.abs(pairs[c].to_numpy() - p[c].to_numpy()).max())
        add(d <= tol + 1e-6, f"{c}: largest difference in a pair {d:.2f} (limit {tol:g})")

    # 2. values against the rasters, at random pixels
    cols = ["elevation", "slope_deg", "precip_mm_yr", "TEXTURE_USDA"] + [f"NDVI_{y}" for y in years]
    wkt = donor_meta["crs"]
    d = _against_raster(donor_raster, donor_meta["band_names"], pairs["ref_lon"].to_numpy(), pairs["ref_lat"].to_numpy(),
                        {c: pairs[c].to_numpy(np.float64) for c in cols if c in pairs.columns}, wkt)
    add(d < 1e-3, f"reference pixels read again from the donor raster: largest difference {d:.6f}")
    d = _against_raster(project_raster, meta["band_names"], proj["lon"].to_numpy(), proj["lat"].to_numpy(),
                        {c: proj[c].to_numpy(np.float64) for c in cols if c in proj.columns}, meta["crs"])
    add(d < 1e-3, f"Activity Area pixels read again from their raster: largest difference {d:.6f}")

    # 3. land that must stay out
    ref = pairs.drop_duplicates("ref_pixel_id")
    rx, ry = ref["x_utm"].to_numpy(), ref["y_utm"].to_numpy()
    donor_shp, elig_shp = (os.path.join(d01, f) for f in ("donor_exclusions_dissolved.shp", "pa_eligible_dissolved.shp"))
    if meta.get("donor_exclusions_applied") and os.path.exists(donor_shp):
        n = int(gio.points_in_shapefile(donor_shp, donor_meta, rx, ry).sum())
        add(n == 0, f"reference pixels inside the donor exclusions: {n:,}")
    if meta.get("pa_eligible_applied") and os.path.exists(elig_shp):
        n = int((~gio.points_in_shapefile(elig_shp, meta, proj["x_utm"].to_numpy(), proj["y_utm"].to_numpy())).sum())
        add(n == 0, f"Activity Area pixels outside the eligible land: {n:,}")
    ax, ay = gio._reproject_xy(4326, wkt, proj["lon"].to_numpy(), proj["lat"].to_numpy()) \
        if not donor_meta["raster_is_geographic"] else (proj["lon"].to_numpy(), proj["lat"].to_numpy())
    from scipy.spatial import cKDTree
    km = cKDTree(np.column_stack([ax, ay])).query(np.column_stack([rx, ry]))[0]
    km = km * (111.32 if donor_meta["raster_is_geographic"] else 0.001)
    add(km.min() * 1000 > 1.0, "no reference pixel is an Activity Area pixel")
    res.append((NOTE, f"distance of the reference pixels from the Activity Area: median {np.median(km):.1f} km, "
                      f"{100 * (km < 1).mean():.0f} % within 1 km, {100 * (km < 5).mean():.0f} % within 5 km. "
                      "The Leakage Monitoring Zone must be in the donor exclusions."))

    # 4. balance and vegetation history from scratch
    ndvi = [f"NDVI_{y}" for y in years]
    w = pairs["match_weight"].to_numpy(np.float64)
    r_mean, a_mean = np.nanmean(pairs[ndvi].to_numpy(np.float64), axis=1), np.nanmean(proj[ndvi].to_numpy(np.float64), axis=1)
    add(np.allclose(r_mean, pairs["NDVI_mean_5yr"], atol=1e-6), f"NDVI_mean_5yr is the mean of {years[0]}-{years[-1]}")
    smd = {c: _smd(proj[c].to_numpy(np.float64), pairs[c].to_numpy(np.float64), w)
           for c in ("elevation", "slope_deg", "precip_mm_yr")}
    smd["NDVI_mean_5yr"] = _smd(a_mean, r_mean, w)
    add(max(smd.values()) < threshold, "SMD recomputed: " + ", ".join(f"{c} {v:.4f}" for c, v in smd.items()))

    # 5. weak strata: a good average can hide them
    keys = [c for c in ("TEXTURE_USDA", "woody_class") if c in pairs.columns]
    weak = []
    a_groups = {g: i for g, i in proj.groupby(keys).indices.items()}
    for g, i in pairs.groupby(keys).indices.items():
        a = proj.iloc[a_groups[g]]
        s = max(_smd(a[c].to_numpy(np.float64), pairs[c].to_numpy(np.float64)[i], w[i]) if a[c].std() > 0 else 0.0
                for c in smd)
        if s >= 0.25:
            weak.append((len(a), "|".join(f"{v:g}" for v in g), s))
    n_weak = sum(n for n, *_ in weak)
    add(not weak, "every stratum is balanced on its own (SMD < 0.25)" if not weak else
        f"strata not balanced on their own (SMD >= 0.25): {n_weak:,} pixels, {100 * n_weak / len(proj):.1f} % of the Activity "
        "Area: " + ", ".join(f"{g} ({n:,} px, {s:.2f})" for n, g, s in sorted(weak, reverse=True)[:6]), NOTE)
    use = pairs.groupby("ref_pixel_id")["match_weight"].sum()
    res.append((NOTE, f"reference pixels {len(use):,}, effective number after the weights {use.sum() ** 2 / (use ** 2).sum():,.0f}, "
                      f"most used {pairs['ref_pixel_id'].value_counts().iloc[0]} times"))
    return res


def write(res, out_dir):
    with open(os.path.join(out_dir, "run_check.json"), "w", encoding="utf-8") as f:
        json.dump([{"level": a, "check": b} for a, b in res], f, indent=2, ensure_ascii=False)

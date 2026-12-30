# -*- coding: utf-8 -*-
"""
GS STARR – Track 1 SEMDB | starr_exclusions.py
Exclusions of the donor pool and of the Activity Area (STARR v1.0 §7.3.4.4, §7.3.4.8, A1.2.2).

Earth Engine only prepares the donor pool (host region minus forest at T0). Every exclusion
is applied HERE, from polygon layers of the LAND TO REMOVE:

  donor exclusions          Leakage Monitoring Zone, protected areas, mining, third-party carbon
                            projects, non-carbon plantations, land that is not eligible...
  Activity Area exclusions  land inside the boundary that does not count: pre-existing woody
                            vegetation, roads, settlements, water, areas not planted...

One layer or several can be given for each group: they are dissolved into ONE polygon, saved in
the run folder. A pixel is removed when its centre falls inside the polygon. Pixels of the
Activity Area are always removed from the donor pool, with or without a layer.

The logic is pure numpy: Colab (geopandas/rasterio) and ArcGIS Pro (arcpy/GDAL) only provide the
dissolved polygon and the function that burns it on the pixel grid.
"""

import numpy as np

# Above this share of removed pixels the layer probably holds the land to KEEP.
SUSPECT_REMOVED_SHARE = 0.60


def pixel_grid(df, pixel_size):
    """Smallest regular grid holding every pixel of df (raster CRS).
    Returns (x_origin, y_origin, n_rows, n_cols, row, col); origin = upper-left corner."""
    px = float(pixel_size)
    x0 = float(df["cell_xmin"].min())
    y1 = float(df["cell_ymax"].max())
    col = np.floor((df["x_utm"].to_numpy(np.float64) - x0) / px).astype(np.int64)
    row = np.floor((y1 - df["y_utm"].to_numpy(np.float64)) / px).astype(np.int64)
    return x0, y1, int(row.max()) + 1, int(col.max()) + 1, row, col


def pixels_inside(df, pixel_size, burn):
    """True for the pixels whose centre is inside the polygon.
    burn(x_origin, y_origin, pixel_size, n_rows, n_cols) returns the 0/1 mask of the polygon.
    The grid is built from the pixels, so exports split in several tiles are covered."""
    x0, y1, ny, nx, row, col = pixel_grid(df, pixel_size)
    mask = np.asarray(burn(x0, y1, float(pixel_size), ny, nx))
    if mask.shape != (ny, nx):
        raise ValueError(f"Mask shape {mask.shape} differs from the pixel grid {(ny, nx)}.")
    return mask[row, col] > 0


def removal_audit(n, removed, group, pixel_size, pixel_ha=None):
    """Report the effect of an exclusion layer that removes `removed` of n pixels.
    pixel_ha: area of a pixel, needed when the raster is in degrees."""
    share = removed / n if n else 0.0
    ha = pixel_size ** 2 / 10_000.0 if pixel_ha is None else float(pixel_ha)
    print(f"    {group}: {removed:,} of {n:,} pixels removed ({100 * share:.1f} %, {removed * ha:,.0f} ha)")
    warnings = []
    if removed == 0:
        warnings.append(f"{group}: the exclusion layer removes no pixel. Check that it overlaps the area.")
    elif share > SUSPECT_REMOVED_SHARE:
        warnings.append(
            f"{group}: the exclusion layer removes {100 * share:.0f} % of the pixels. It must hold the land "
            "to REMOVE, not the land to KEEP.")
    for w in warnings:
        print(f"    WARNING — {w}")
    if removed == n:
        raise RuntimeError(f"{group}: the exclusion layer removes ALL the pixels. {warnings[-1] if warnings else ''}")
    return {"pixels_before": n, "pixels_removed": removed, "pixels_after": n - removed,
            "removed_share": share, "removed_ha": removed * ha, "warnings": warnings}


def remove_inside(df, inside, group, pixel_size, pixel_ha=None):
    """Drop the pixels inside the exclusion polygon and report the effect."""
    audit = removal_audit(len(df), int(inside.sum()), group, pixel_size, pixel_ha)
    return df.loc[~inside].reset_index(drop=True), audit


def activity_pixels_in_donor(donor_df, activity_df):
    """True for the donor pixels that are Activity Area pixels (same export grid)."""
    def key(df):
        # 1e-6 degrees is about 0.1 m, far below the pixel size
        lon = np.rint(df["lon"].to_numpy(np.float64) * 1e6).astype(np.int64)
        lat = np.rint(df["lat"].to_numpy(np.float64) * 1e6).astype(np.int64)
        return lon * 1_000_000_000 + lat
    return np.isin(key(donor_df), key(activity_df))


def missing_donor_exclusions_warning():
    return ("No donor exclusion layer: the Leakage Monitoring Zone, protected areas, mining and other "
            "projects are still in the donor pool. STARR v1.0 requires their exclusion (§7.3.4.4, "
            "§7.3.4.8, A1.2.2).")


def missing_pa_eligible_warning():
    return ("No layer of the eligible land of the Activity Area: every pixel inside the boundary, net of the "
            "exclusions, is treated as eligible. Load the layer of the eligible areas.")

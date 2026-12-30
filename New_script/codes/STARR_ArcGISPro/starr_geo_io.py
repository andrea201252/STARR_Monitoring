"""
starr_geo_io.py — GDAL/pyproj raster & vector I/O for the ArcGIS Pro port of the
GS STARR Track 1 SEMDB pipeline.

Design
------
The heavy statistical core (Step 02 matching, Step 03 twin test, Step 05 CI /
UNCBSL / baseline math) is REUSED UNCHANGED from the Colab modules — same
numpy / pandas / scipy code (no scikit-learn), therefore numerically identical
results. Only the *I/O layer* (raster reading + point sampling + vector output),
which in Colab used `rasterio` / `geopandas`, is re-implemented here on top of
`osgeo.gdal` / `osgeo.ogr` / `pyproj`, ALL of which ship inside the ArcGIS Pro
Python environment (arcgispro-py3) — no extra installation required.

`rasterio` is a thin wrapper over GDAL, so this port is close to mechanical and
the pixel reads are the same values.

Everything that does NOT need GDAL lives in the PURE functions below
(`valid_pixels`, `world_to_pixel`, …) so it can be unit-tested without
ArcGIS. The GDAL-touching wrappers are kept intentionally thin.
"""

from __future__ import annotations
import numpy as np
import pandas as pd

# GDAL / OGR / pyproj are resolved lazily so this file can be imported (and its
# pure functions unit-tested) on a machine without GDAL.
try:
    from osgeo import gdal, ogr, osr
    gdal.UseExceptions()
    _HAS_GDAL = True
except Exception:
    gdal = ogr = osr = None
    _HAS_GDAL = False

try:
    from pyproj import Transformer
    _HAS_PYPROJ = True
except Exception:
    Transformer = None
    _HAS_PYPROJ = False


# ── Reprojection via GDAL/osr (preferred — always present with GDAL; some
#    ArcGIS installs do NOT expose an importable pyproj, so osr is the robust
#    path and pyproj is only a fallback). ──────────────────────────────────────
def _osr_srs(spec):
    """osr.SpatialReference from an EPSG int or a WKT string, forced to
    traditional GIS axis order (x=lon, y=lat) to match pyproj always_xy=True."""
    s = osr.SpatialReference()
    if isinstance(spec, int):
        s.ImportFromEPSG(int(spec))
    else:
        s.ImportFromWkt(str(spec))
    try:
        s.SetAxisMappingStrategy(osr.OAMS_TRADITIONAL_GIS_ORDER)
    except Exception:
        pass
    return s


def _osr_ct(src_spec, dst_spec):
    """Build a GDAL CoordinateTransformation (src/dst = EPSG int or WKT str)."""
    if not _HAS_GDAL:
        raise RuntimeError("GDAL/osr not available for reprojection.")
    return osr.CoordinateTransformation(_osr_srs(src_spec), _osr_srs(dst_spec))


def _ct_apply(ct, x, y, chunk=500_000):
    """Apply a prebuilt osr transform to x/y arrays → (x2, y2) float arrays.
    Chunked so a multi-million-pixel donor raster does not spike memory."""
    x = np.asarray(x, float).ravel()
    y = np.asarray(y, float).ravel()
    n = x.size
    if n == 0:
        return x, y
    ox = np.empty(n, dtype=float)
    oy = np.empty(n, dtype=float)
    for i in range(0, n, chunk):
        j = min(i + chunk, n)
        res = np.asarray(ct.TransformPoints(list(zip(x[i:j].tolist(), y[i:j].tolist()))),
                         dtype=float)
        ox[i:j] = res[:, 0]
        oy[i:j] = res[:, 1]
    return ox, oy


def _reproject_xy(src_spec, dst_spec, x, y):
    """One-shot reprojection with osr, pyproj fallback."""
    if _HAS_GDAL:
        try:
            return _ct_apply(_osr_ct(src_spec, dst_spec), x, y)
        except Exception:
            pass
    if _HAS_PYPROJ:
        def _s(v):
            return f"EPSG:{v}" if isinstance(v, int) else v
        tr = Transformer.from_crs(_s(src_spec), _s(dst_spec), always_xy=True)
        xx, yy = tr.transform(np.asarray(x, float), np.asarray(y, float))
        return np.asarray(xx, float), np.asarray(yy, float)
    raise RuntimeError("Neither GDAL/osr nor pyproj can reproject coordinates. "
                       "The ArcGIS Pro Python normally provides both.")


# ─────────────────────────────────────────────────────────────────────────────
# PURE CORE  (no GDAL — unit-testable)
# ─────────────────────────────────────────────────────────────────────────────

def cell_center_coords(geotransform, rows, cols):
    """
    Cell-CENTER coordinates in the raster CRS for the given (row, col) arrays.

    geotransform: GDAL 6-tuple (ox, pw, rx, oy, ry, ph). North-up rasters have
    rx = ry = 0 and ph < 0 — identical convention to the rasterio Affine used by
    the Colab Step 01 (`x = c + (col+0.5)*a`, `y = f + (row+0.5)*e`).
    """
    ox, pw, rx, oy, ry, ph = [float(v) for v in geotransform]
    x = ox + (cols + 0.5) * pw + (rows + 0.5) * rx
    y = oy + (cols + 0.5) * ry + (rows + 0.5) * ph
    return x.astype(np.float64), y.astype(np.float64)


def valid_pixels(stack, band_names):
    """(H, W) mask of the pixels to keep: every REQUIRED band is finite. Mirrors Step 01
    `_process_block`: the NDVI series (NDVI_YYYY, NDVI2_YYYY) may be NaN (v11)."""
    ok = np.ones(stack.shape[1:], dtype=bool)
    for i, name in enumerate(band_names):
        if not NDVI_SERIES_PATTERN.match(str(name)):
            ok &= np.isfinite(stack[i])
    return ok


def complete_pixels(df, meta, tile_name):
    """Adds to the light table of read_pixels the columns Steps 02-05 expect (coordinates, cell
    bounds, pixel_id). Costly: call it only on the pixels that are really used."""
    gt = meta["geotransform"]
    rows, cols = df["grid_row"].to_numpy(np.int64), df["grid_col"].to_numpy(np.int64)
    out = df.drop(columns=["grid_row", "grid_col"]).astype(np.float64)
    x, y = cell_center_coords(gt, rows, cols)
    lon, lat = make_lonlat_projector(meta["crs"], meta["raster_is_geographic"])(x, y)
    hw, hh = abs(float(gt[1])) / 2.0, abs(float(gt[5])) / 2.0
    out["x_utm"], out["y_utm"] = x, y
    out["lon"], out["lat"] = np.asarray(lon, np.float64), np.asarray(lat, np.float64)
    out["grid_row"], out["grid_col"] = rows.astype(np.int32), cols.astype(np.int32)
    out["cell_xmin"], out["cell_ymin"] = x - hw, y - hh
    out["cell_xmax"], out["cell_ymax"] = x + hw, y + hh
    out["source_tile"] = tile_name
    out["pixel_id"] = [f"{tile_name}::r{r}::c{c}" for r, c in zip(rows.tolist(), cols.tolist())]
    return out.reset_index(drop=True)


def cell_table(df, meta, columns):
    """Cell bounds plus `columns`: what the Reference Area map needs from the whole donor pool."""
    gt = meta["geotransform"]
    x, y = cell_center_coords(gt, df["grid_row"].to_numpy(), df["grid_col"].to_numpy())
    hw, hh = abs(float(gt[1])) / 2.0, abs(float(gt[5])) / 2.0
    out = {"cell_xmin": x - hw, "cell_ymin": y - hh, "cell_xmax": x + hw, "cell_ymax": y + hh}
    out.update({c: df[c].to_numpy() for c in columns if c in df.columns})
    return pd.DataFrame(out, copy=False)


def keep_rows(df, keep):
    """df with only the rows where keep is True, one column at a time: no second copy in memory.
    df is emptied."""
    return pd.DataFrame({c: df.pop(c).to_numpy()[keep] for c in list(df.columns)}, copy=False)


def pixels_at(df, meta, x, y):
    """True for the pixels of df that hold one of the points x, y (CRS of the raster)."""
    n_rows, n_cols = meta["shape"]
    col, row = world_to_pixel(meta["geotransform"], x, y)
    ok = (row >= 0) & (row < n_rows) & (col >= 0) & (col < n_cols)
    mask = np.zeros((n_rows, n_cols), dtype=bool)
    mask[row[ok], col[ok]] = True
    return mask[df["grid_row"].to_numpy(), df["grid_col"].to_numpy()]


def world_to_pixel(geotransform, x, y):
    """Inverse geotransform: world (raster CRS) → fractional (col, row).
    For north-up rasters (rx=ry=0). Returns integer (col, row) of the containing
    pixel via floor — same as gdal/rasterio index()."""
    ox, pw, rx, oy, ry, ph = [float(v) for v in geotransform]
    if rx == 0.0 and ry == 0.0:
        col = np.floor((np.asarray(x, float) - ox) / pw).astype(np.int64)
        row = np.floor((np.asarray(y, float) - oy) / ph).astype(np.int64)
        return col, row
    # general affine inverse
    det = pw * ph - rx * ry
    xx = np.asarray(x, float) - ox
    yy = np.asarray(y, float) - oy
    col = np.floor((ph * xx - rx * yy) / det).astype(np.int64)
    row = np.floor((-ry * xx + pw * yy) / det).astype(np.int64)
    return col, row


NDVI_SERIES_PATTERN = __import__("re").compile(r"^NDVI\d?_\d{4}$")


def detect_continuous_covariates(band_names):
    """EXACT copy of Colab Step 01 detect_continuous_covariates: continuous
    covariates = all bands except the flag/categorical/bookkeeping ones
    (is_project, is_donor, lon, lat, precip bins, …), the NDVI_<year> / band_<n>
    series, and the soil, tenure, ecoregion and woody-class codes."""
    import re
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


def detect_ndvi_year_cols(band_names):
    import re
    pat = re.compile(r"^NDVI_(\d{4})$")
    hits = [(int(pat.match(b).group(1)), b) for b in band_names if pat.match(b)]
    hits.sort()
    return [b for _, b in hits]


# ─────────────────────────────────────────────────────────────────────────────
# GDAL WRAPPERS  (thin — validated inside ArcGIS Pro)
# ─────────────────────────────────────────────────────────────────────────────

def _require_gdal():
    if not _HAS_GDAL:
        raise RuntimeError(
            "GDAL (osgeo) not importable. Run this tool with the ArcGIS Pro "
            "Python (arcgispro-py3), which ships GDAL.")


TILE_NAME = __import__("re").compile(r"(.*)-\d{10}-\d{10}\.tiff?$", __import__("re").I)
GEE_NODATA = -9999.0             # NODATA of Covariate_Extraction.js: never a valid covariate


def _unnamed(names):
    return all(n.lower().replace("_", "").startswith("band") for n in names)


def _names_in_file(ds):
    return [(ds.GetRasterBand(i).GetDescription() or "").strip() or f"band{i}" for i in range(1, ds.RasterCount + 1)]


def _extent(ds):
    g = ds.GetGeoTransform()
    return g[0], g[3] + ds.RasterYSize * g[5], g[0] + ds.RasterXSize * g[1], g[3]


def _same_values(ds, other):
    """Compares, band by band, the pixels two rasters have in common (blocks of 256 x 256 along the
    diagonal). True = equal, None = no valid pixel in common; otherwise the first band that differs."""
    a, b = _extent(ds), _extent(other)
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    px, py = abs(ds.GetGeoTransform()[1]), abs(ds.GetGeoTransform()[5])
    n = int(min(256, (x1 - x0) / px, (y1 - y0) / py))
    if n < 1:
        return None
    seen = 0
    for f in (0.5, 0.3, 0.7, 0.1, 0.9):
        x, y = x0 + f * ((x1 - x0) - n * px), y1 - f * ((y1 - y0) - n * py)
        parts = []
        for d in (ds, other):
            g = d.GetGeoTransform()
            c = min(max(int(round((x - g[0]) / g[1])), 0), d.RasterXSize - n)
            r = min(max(int(round((y - g[3]) / g[5])), 0), d.RasterYSize - n)
            parts.append(d.ReadAsArray(c, r, n, n).reshape(d.RasterCount, n, n).astype(np.float64))
        ok = np.isfinite(parts[0]).all(0) & np.isfinite(parts[1]).all(0)
        for d, v in zip((ds, other), parts):
            nod = d.GetRasterBand(1).GetNoDataValue()
            ok &= ~((v == GEE_NODATA) | (np.abs(v) > 1e30) | (v == nod if nod is not None else False)).any(0)
        for k in range(ds.RasterCount):
            if ok.any() and not np.allclose(parts[0][k][ok], parts[1][k][ok], rtol=1e-5, atol=1e-5):
                return k + 1
        seen += int(ok.sum())
        if seen > 1000:
            break
    return True if seen else None


def _open_raster(path):
    """
    Opens a covariate raster. Returns (dataset, band names, number of tiles, note for the user).

    - Earth Engine splits large exports in tiles (name-0000000000-0000000000.tif): all the tiles of the
      folder are read as one raster, whichever is chosen.
    - A mosaic made in ArcGIS loses the band names: they are taken from the original tiles in the same
      folder, after checking on the common pixels that the values of every band are the same.
    """
    import glob, os
    _require_gdal()
    path = str(path)
    first = gdal.Open(path, gdal.GA_ReadOnly)
    if first is None:
        raise RuntimeError(f"Cannot open raster: {path}")
    m, folder = TILE_NAME.match(path), os.path.dirname(path)
    names, note = _names_in_file(first), ""
    if not m and not _unnamed(names):
        return first, names, 1, note
    files = sorted(glob.glob(os.path.join(glob.escape(folder), "*.tif")) + glob.glob(os.path.join(glob.escape(folder), "*.tiff")))
    base = os.path.basename
    if m:
        files = [f for f in files if TILE_NAME.match(f) and base(TILE_NAME.match(f).group(1)) == base(m.group(1))]
    others = {f: gdal.Open(f, gdal.GA_ReadOnly) for f in files if base(f) != base(path)}
    others = {f: d for f, d in others.items() if d is not None and d.RasterCount == first.RasterCount}
    every = {path: first, **others}

    # One file that covers all the others is a mosaic of them: it is read alone.
    whole, ds = path, first
    if m and others:
        ext = {f: _extent(d) for f, d in every.items()}
        tol = abs(first.GetGeoTransform()[1]) / 2.0
        covers = [f for f, a in ext.items() if all(
            a[0] <= b[0] + tol and a[1] <= b[1] + tol and a[2] >= b[2] - tol and a[3] >= b[3] - tol for b in ext.values())]
        whole = covers[0] if covers else None
    n_tiles = 1
    if whole is None:
        n_tiles = len(every)
        ds = gdal.BuildVRT(f"/vsimem/starr_{base(m.group(1))}.vrt", sorted(every))
        used = [f for f in (ds.GetFileList() or []) if not f.startswith("/vsimem/")] if ds is not None else []
        if len(used) < n_tiles:
            raise RuntimeError(f"Only {len(used)} of the {n_tiles} tiles of {m.group(1)} can be joined: they do not "
                               "have the same bands, pixel type or coordinate system. Use the original files of one export.")
        note = f"{n_tiles} tiles read as one raster"
        names = next((n for n in map(_names_in_file, every.values()) if not _unnamed(n)), names)
    else:
        ds, names = every[whole], _names_in_file(every[whole])
        if whole != path or (m and others):
            note = f"{base(whole)} covers all the tiles: read alone"

    if whole is not None and _unnamed(names):
        checks = {}
        for f, d in every.items():
            if f != whole and not _unnamed(_names_in_file(d)):
                checks[f] = _same_values(ds, d)
                if checks[f] is True:
                    names = _names_in_file(d)
                    note = f"{base(whole)} is a mosaic without band names: taken from {base(f)}, same values in every band"
                    break
        bad = next(((f, k) for f, k in checks.items() if k is not True and k is not None), None)
        if _unnamed(names) and m and bad:
            f, k = bad
            raise RuntimeError(
                f"{base(whole)} has no band names and its values differ from the original {base(f)} "
                f"(band {k}, {_names_in_file(every[f])[k - 1]}). The mosaic changed the data: in ArcGIS, 'Mosaic To New "
                "Raster' writes 8-bit integers unless the pixel type is set to 32-bit float. Use the original files of "
                "GEE: the tool joins them by itself.")
    return ds, names, n_tiles, note


def read_pixels(path, skip_bands=(), bounds=None, fallback_srs_wkt=None, progress=None, band_names=None, alone=False):
    """
    GeoTIFF covariate stack -> (df, meta). One row per valid pixel, in raster order, with grid_row,
    grid_col and one float32 column per band. All the bands are read together, strip by strip: only
    the valid pixels stay in memory, so a whole region fits in a normal computer.

    skip_bands       : bands checked for nodata but not kept in the table.
    bounds           : (xmin, ymin, xmax, ymax) in the CRS of the raster; the rest is not read.
    fallback_srs_wkt : CRS assumed when the raster has none (e.g. the one of an exclusion layer).
    progress         : callable(share between 0 and 1, valid pixels so far).
    band_names       : names to use instead of those written in the file.
    alone            : True = only this file, also when it is one tile of an export.
    """
    import time
    gdal.SetConfigOption("GDAL_NUM_THREADS", "ALL_CPUS") if _HAS_GDAL else None
    if alone:
        ds = gdal.Open(str(path), gdal.GA_ReadOnly)
        names, n_tiles, note = _names_in_file(ds), 1, ""
    else:
        ds, names, n_tiles, note = _open_raster(path)
    names = list(band_names or names)
    gt, srs_wkt = ds.GetGeoTransform(), ds.GetProjection() or fallback_srs_wkt or ""
    width, height = ds.RasterXSize, ds.RasterYSize
    is_geo = False
    if srs_wkt:
        sr = osr.SpatialReference(); sr.ImportFromWkt(srs_wkt)
        is_geo = bool(sr.IsGeographic())
    c0, r0, c1, r1 = 0, 0, width, height
    if bounds is not None:
        (ca, cb), (ra, rb) = world_to_pixel(gt, np.array([bounds[0], bounds[2]]), np.array([bounds[3], bounds[1]]))
        c0, r0, c1, r1 = max(0, int(ca)), max(0, int(ra)), min(width, int(cb) + 1), min(height, int(rb) + 1)
        if c0 >= c1 or r0 >= r1:
            raise RuntimeError(f"No pixel of {path} within the requested distance: check that the two "
                               "covariate rasters have the same coordinate system.")
    nodata = [ds.GetRasterBand(i).GetNoDataValue() for i in range(1, len(names) + 1)]
    keep = [i for i, n in enumerate(names) if n not in set(skip_bands)]
    # Strips aligned with the blocks of the file, about 200 MB each.
    block = max(1, int(ds.GetRasterBand(1).GetBlockSize()[1]))
    strip = max(1, int(200e6 / (4.0 * len(names) * (c1 - c0)) // block)) * block
    gdal.SetCacheMax(max(int(gdal.GetCacheMax()), int(600e6)))
    rows, cols, parts, n_ok, last = [], [], [[] for _ in keep], 0, time.time()
    r = r0
    while r < r1:
        h = min(strip - r % strip, r1 - r)
        a = ds.ReadAsArray(c0, r, c1 - c0, h)
        if a is None:
            raise RuntimeError(f"Cannot read rows {r}-{r + h} of {path}: the file is damaged or incomplete.")
        a = a.reshape(len(names), h, c1 - c0).astype(np.float32, copy=False)
        for i, nod in enumerate(nodata):
            a[i][a[i] == np.float32(GEE_NODATA)] = np.nan           # also when a mosaic forgot the nodata value
            if nod is not None and np.isfinite(nod):
                a[i][a[i] == np.float32(nod)] = np.nan
        rr, cc = np.nonzero(valid_pixels(a, names))
        rows.append((rr + r).astype(np.int32)); cols.append((cc + c0).astype(np.int32))
        for part, i in zip(parts, keep):
            part.append(a[i][rr, cc])
        n_ok += len(rr)
        r += h
        if progress and (time.time() - last > 15 or r >= r1):
            progress((r - r0) / float(r1 - r0), n_ok)
            last = time.time()
    ds = None
    table = {"grid_row": np.concatenate(rows), "grid_col": np.concatenate(cols)}
    for part, i in zip(parts, keep):
        table[names[i]] = np.concatenate(part)
        part.clear()
    meta = {
        "band_names": names,
        "continuous_covariates": detect_continuous_covariates(names),
        "ndvi_year_cols": detect_ndvi_year_cols(names),
        "crs": srs_wkt,
        "pixel_size": abs(float(gt[1])),
        "raster_is_geographic": is_geo,
        "geotransform": gt,
        "shape": (height, width),
        "window": (c0, r0, c1, r1),
        "n_tiles": n_tiles,
        "note": note,
    }
    return pd.DataFrame(table, copy=False), meta


def make_lonlat_projector(srs_wkt, is_geographic):
    """Return callable(x, y) -> (lon, lat). Identity when the raster is already
    geographic; otherwise reproject the raster CRS to EPSG:4326 with GDAL/osr
    (preferred, built once) and pyproj as a fallback."""
    if is_geographic or not srs_wkt:
        return lambda x, y: (np.asarray(x, float), np.asarray(y, float))
    if _HAS_GDAL:
        try:
            ct = _osr_ct(srs_wkt, 4326)               # raster CRS -> lon/lat
            return lambda x, y: _ct_apply(ct, x, y)
        except Exception:
            pass
    if _HAS_PYPROJ:
        tr = Transformer.from_crs(srs_wkt, "EPSG:4326", always_xy=True)
        def _proj(x, y):
            lon, lat = tr.transform(np.asarray(x, float), np.asarray(y, float))
            return np.asarray(lon, float), np.asarray(lat, float)
        return _proj
    raise RuntimeError("Neither GDAL/osr nor pyproj can reproject the raster to "
                       "lon/lat. The ArcGIS Pro Python normally provides both; "
                       "check the raster CRS.")


def other_tiles(path):
    """Original tiles, with band names, in the folder of a raster (the raster itself excluded)."""
    import glob, os
    out = []
    for f in sorted(glob.glob(os.path.join(glob.escape(os.path.dirname(str(path))), "*.tif*"))):
        a, b = TILE_NAME.match(f), TILE_NAME.match(str(path))
        if a and os.path.basename(f) != os.path.basename(str(path)) and (
                b is None or os.path.basename(a.group(1)) == os.path.basename(b.group(1))):
            ds = gdal.Open(f, gdal.GA_ReadOnly)
            if ds is not None and not _unnamed(_names_in_file(ds)):
                out.append(f)
    return out


def points_in_shapefile(shp, meta, x, y):
    """True for the points x, y (CRS of the raster of meta) inside the polygons of shp."""
    gt = meta["geotransform"]
    mask = burn_polygons(shp, gt[0], gt[3], meta["pixel_size"], *meta["shape"])
    col, row = world_to_pixel(gt, x, y)
    ok = (row >= 0) & (row < mask.shape[0]) & (col >= 0) & (col < mask.shape[1])
    out = np.zeros(len(col), dtype=bool)
    out[ok] = mask[row[ok], col[ok]] > 0
    return out


def values_at(path, names, lon, lat, bands, srs_wkt):
    """{band: values} read one pixel at a time from the raster, from lon/lat (NaN outside the raster)."""
    ds = _open_raster(path)[0]
    geographic = bool(srs_wkt and _osr_srs(srs_wkt).IsGeographic())
    x, y = (lon, lat) if geographic else _reproject_xy(4326, srs_wkt, lon, lat)
    col, row = world_to_pixel(ds.GetGeoTransform(), x, y)
    v = np.full((len(col), ds.RasterCount), np.nan)
    for i, (c, r) in enumerate(zip(col, row)):
        if 0 <= c < ds.RasterXSize and 0 <= r < ds.RasterYSize:
            v[i] = ds.ReadAsArray(int(c), int(r), 1, 1).ravel()
    v[v == GEE_NODATA] = np.nan
    return {b: v[:, names.index(b)] for b in bands}


def points_in_pixels(df, meta, x, y):
    """True for the points x, y (CRS of the raster) that fall in one of the pixels of df."""
    n_rows, n_cols = meta["shape"]
    mask = np.zeros((n_rows, n_cols), dtype=bool)
    mask[df["grid_row"].to_numpy(), df["grid_col"].to_numpy()] = True
    col, row = world_to_pixel(meta["geotransform"], x, y)
    ok = (row >= 0) & (row < n_rows) & (col >= 0) & (col < n_cols)
    out = np.zeros(len(col), dtype=bool)
    out[ok] = mask[row[ok], col[ok]]
    return out


def raster_band_names(path):
    """Band names of a raster, without reading its pixels."""
    return _open_raster(path)[1]


def raster_crs(path, fallback_srs_wkt=None):
    """(WKT, is geographic) of a raster."""
    ds = _open_raster(path)[0]
    wkt = ds.GetProjection() or fallback_srs_wkt or ""
    ds = None
    return wkt, bool(wkt and _osr_srs(wkt).IsGeographic())


def pixel_xy(df, meta, dst_wkt):
    """Centres of the pixels of read_pixels in another CRS (unchanged when it is the same)."""
    x, y = cell_center_coords(meta["geotransform"], df["grid_row"].to_numpy(), df["grid_col"].to_numpy())
    if not meta["crs"] or not dst_wkt or _osr_srs(meta["crs"]).IsSame(_osr_srs(dst_wkt)):
        return x, y
    return _reproject_xy(meta["crs"], dst_wkt, x, y)


def vector_srs_wkt(path):
    """CRS (WKT) of a vector dataset (e.g. an exclusion layer), via OGR. None if
    unavailable. Used as a fallback CRS when a covariate raster has no embedded
    CRS."""
    if not _HAS_GDAL or not path:
        return None
    try:
        ds = ogr.Open(str(path))
        lyr = ds.GetLayer(0)
        sr = lyr.GetSpatialRef()
        wkt = sr.ExportToWkt() if sr is not None else None
        ds = None
        return wkt or None
    except Exception:
        return None


def burn_polygons(shp, x_origin, y_origin, pixel_size, n_rows, n_cols):
    """0/1 mask of a polygon shapefile on a north-up grid; a pixel is 1 when its centre is
    inside a polygon. The shapefile must be in the CRS of the grid."""
    _require_gdal()
    src = ogr.Open(str(shp))
    ras = gdal.GetDriverByName("MEM").Create("", int(n_cols), int(n_rows), 1, gdal.GDT_Byte)
    ras.SetGeoTransform((float(x_origin), float(pixel_size), 0.0, float(y_origin), 0.0, -float(pixel_size)))
    gdal.RasterizeLayer(ras, [1], src.GetLayer(0), burn_values=[1])
    mask = ras.GetRasterBand(1).ReadAsArray()
    src = ras = None
    return mask


def sample_raster_at_lonlat(path, lon, lat, band=1, project_from_lonlat=True):
    """
    Sample one band of a raster at lon/lat points (returns np.nan off-raster or
    on nodata). Mirrors rasterio's `src.sample`. If the raster is projected and
    `project_from_lonlat`, the lon/lat are reprojected into the raster CRS first.
    """
    _require_gdal()
    ds = gdal.Open(path, gdal.GA_ReadOnly)
    if ds is None:
        raise RuntimeError(f"Cannot open raster: {path}")
    gt = ds.GetGeoTransform()
    srs_wkt = ds.GetProjection()
    b = ds.GetRasterBand(int(band))
    nod = b.GetNoDataValue()
    W, H = ds.RasterXSize, ds.RasterYSize

    x = np.asarray(lon, float); y = np.asarray(lat, float)
    if project_from_lonlat and srs_wkt:
        sr = osr.SpatialReference(); sr.ImportFromWkt(srs_wkt)
        if not sr.IsGeographic():
            x, y = _reproject_xy(4326, srs_wkt, x, y)   # lon/lat -> raster CRS (osr, pyproj fallback)

    col, row = world_to_pixel(gt, x, y)
    out = np.full(len(np.atleast_1d(col)), np.nan, dtype=np.float64)
    inb = (col >= 0) & (col < W) & (row >= 0) & (row < H)
    arr = b.ReadAsArray().astype(np.float64)
    ci = col[inb]; ri = row[inb]
    vals = arr[ri, ci]
    if nod is not None:
        vals = np.where(vals == nod, np.nan, vals)
    out[inb] = vals
    ds = None
    return out


def raster_pixel_area_ha_gdal(path):
    """Pixel area in hectares. If projected (metres) → |pw*ph|/1e4. If geographic
    → approximate at the raster-centre latitude (deg → m via 111320)."""
    _require_gdal()
    ds = gdal.Open(path, gdal.GA_ReadOnly)
    gt = ds.GetGeoTransform(); srs_wkt = ds.GetProjection()
    H = ds.RasterYSize
    pw, ph = abs(gt[1]), abs(gt[5])
    is_geo = False
    if srs_wkt:
        sr = osr.SpatialReference(); sr.ImportFromWkt(srs_wkt); is_geo = bool(sr.IsGeographic())
    if not is_geo:
        area_m2 = pw * ph
    else:
        lat_c = gt[3] + (H / 2.0) * gt[5]
        m_per_deg_lat = 111320.0
        m_per_deg_lon = 111320.0 * np.cos(np.deg2rad(lat_c))
        area_m2 = (pw * m_per_deg_lon) * (ph * m_per_deg_lat)
    ds = None
    return float(area_m2 / 1e4)


# ─────────────────────────────────────────────────────────────────────────────
# STEP-05 COMPATIBLE SAMPLER  (drop-in replacement for s05.sample_raster_values)
# ─────────────────────────────────────────────────────────────────────────────

def sample_raster_values(points_df, lon_col, lat_col, raster_path,
                         band=None, band_name=None, out_col="value",
                         chunk_size=None):
    """
    GDAL drop-in for s05.sample_raster_values — SAME signature and SAME return
    contract ``(values, meta)`` — so it can be monkeypatched onto the Step 05
    module (``s05.sample_raster_values = starr_geo_io.sample_raster_values``) to
    make the raster-based baseline run under GDAL while every downstream number
    (AGB→C conversion, ΔC, CI, UNCBSL) is computed by the ORIGINAL, unchanged
    Step 05 code.

    Points are lon/lat (WGS84); they are reprojected into the raster CRS when the
    raster is projected. Off-raster / nodata / non-finite → np.nan.
    """
    _require_gdal()
    lons = pd.to_numeric(points_df[lon_col], errors="coerce").to_numpy(np.float64)
    lats = pd.to_numeric(points_df[lat_col], errors="coerce").to_numpy(np.float64)
    if np.isnan(lons).any() or np.isnan(lats).any():
        raise ValueError(f"Found NaN coordinates while sampling {out_col}.")

    ds = gdal.Open(str(raster_path), gdal.GA_ReadOnly)
    if ds is None:
        raise RuntimeError(f"Cannot open raster: {raster_path}")
    gt = ds.GetGeoTransform()
    srs_wkt = ds.GetProjection()
    W, H, count = ds.RasterXSize, ds.RasterYSize, ds.RasterCount

    # resolve band index (explicit index wins; else by GDAL band description)
    if band is not None:
        bidx = int(band)
        if bidx < 1 or bidx > count:
            raise ValueError(f"Invalid band index {bidx} for {raster_path} ({count} bands).")
    elif band_name:
        bidx = None
        for i in range(1, count + 1):
            if (ds.GetRasterBand(i).GetDescription() or "").strip() == str(band_name):
                bidx = i
                break
        if bidx is None:
            raise ValueError(f"band_name '{band_name}' not found in {raster_path}.")
    else:
        bidx = 1

    b = ds.GetRasterBand(bidx)
    nod = b.GetNoDataValue()

    is_geo = False
    xs, ys = lons, lats
    if srs_wkt:
        sr = osr.SpatialReference(); sr.ImportFromWkt(srs_wkt)
        is_geo = bool(sr.IsGeographic())
        if not is_geo:
            xs, ys = _reproject_xy(4326, srs_wkt, lons, lats)   # lon/lat -> raster CRS (osr, pyproj fallback)
            xs = np.asarray(xs, np.float64); ys = np.asarray(ys, np.float64)
    else:
        raise ValueError(f"The raster has no CRS: {raster_path}")

    col, row = world_to_pixel(gt, xs, ys)
    values = np.full(len(points_df), np.nan, dtype=np.float64)
    inb = (col >= 0) & (col < W) & (row >= 0) & (row < H)
    arr = b.ReadAsArray().astype(np.float64)
    v = arr[row[inb], col[inb]]
    if nod is not None:
        v = np.where(np.isclose(v, float(nod)), np.nan, v)
    v = np.where(np.isfinite(v), v, np.nan)
    values[inb] = v

    pixel_area_ha = (float(abs(gt[1] * gt[5]) / 10_000.0) if not is_geo else None)
    meta = {
        "path": str(raster_path),
        "band_index": int(bidx),
        "band_name": band_name,
        "raster_crs": srs_wkt,
        "raster_width": int(W),
        "raster_height": int(H),
        "raster_count": int(count),
        "raster_nodata": None if nod is None else float(nod),
        "pixel_area_ha": pixel_area_ha,
    }
    ds = None
    return values, meta


def raster_pixel_area_ha(path):
    """GDAL drop-in for s05.raster_pixel_area_ha (projected → ha; geographic → None)."""
    _require_gdal()
    ds = gdal.Open(str(path), gdal.GA_ReadOnly)
    if ds is None:
        return None
    gt = ds.GetGeoTransform(); srs_wkt = ds.GetProjection()
    is_geo = True
    if srs_wkt:
        sr = osr.SpatialReference(); sr.ImportFromWkt(srs_wkt); is_geo = bool(sr.IsGeographic())
    ds = None
    if srs_wkt and not is_geo:
        return float(abs(gt[1] * gt[5]) / 10_000.0)
    return None


# ─────────────────────────────────────────────────────────────────────────────
# STEP-04 REFERENCE AREA BOUNDARY  (writes the result of starr_reference_boundary)
# ─────────────────────────────────────────────────────────────────────────────

def write_boundary_files(res, srs_wkt, attrs, out_dir):
    """
    reference_area_BOUNDARY.shp (one feature, fields = attrs),
    reference_area_BOUNDARY_zones.shp (one feature per zone), both EPSG:4326, and
    reference_area_BOUNDARY_classes.tif on the native grid (1 = matched pixel,
    2 = unmatched land). Cell edges are exact and holes are kept.
    """
    import os
    _require_gdal()
    if not srs_wkt:
        raise RuntimeError("Reference Area boundary: the covariate raster has no CRS.")
    src = _osr_srs(srs_wkt)
    lab = np.asarray(res["labels"], dtype=np.int32)
    ny, nx = lab.shape

    def _raster(driver, path, arr, gdal_type, options=()):
        ds = gdal.GetDriverByName(driver).Create(path, nx, ny, 1, gdal_type, list(options))
        ds.SetGeoTransform(res["geotransform"])
        ds.SetProjection(srs_wkt)
        band = ds.GetRasterBand(1)
        band.SetNoDataValue(0)
        band.WriteArray(arr)
        return ds

    ds = _raster("GTiff", os.path.join(out_dir, "reference_area_BOUNDARY_classes.tif"),
                 res["classes"], gdal.GDT_Byte, ["COMPRESS=DEFLATE"])
    ds.GetRasterBand(1).SetDescription("1=matched_pixel_2=unmatched_land")
    ds = None

    # Zone raster -> polygons (4-connected rings are always valid).
    ras = _raster("MEM", "", lab, gdal.GDT_Int32)
    mem = ogr.GetDriverByName("Memory").CreateDataSource("zones")
    lyr = mem.CreateLayer("zones", src, ogr.wkbPolygon)
    lyr.CreateField(ogr.FieldDefn("zone_id", ogr.OFTInteger))
    band = ras.GetRasterBand(1)
    gdal.Polygonize(band, band.GetMaskBand(), lyr, 0, [])
    ct = _osr_ct(srs_wkt, 4326)
    whole = ogr.Geometry(ogr.wkbMultiPolygon)
    by_zone = {}
    for f in lyr:
        g = f.GetGeometryRef().Clone()
        g.Transform(ct)
        whole.AddGeometry(g)
        by_zone.setdefault(f.GetField(0), ogr.Geometry(ogr.wkbMultiPolygon)).AddGeometry(g)
    lyr = mem = ras = band = None

    def _shp(name, records):
        """records: list of (dict of attributes, geometry); fields from the first one."""
        out = ogr.GetDriverByName("ESRI Shapefile").CreateDataSource(os.path.join(out_dir, name + ".shp"))
        layer = out.CreateLayer(name, _osr_srs(4326), ogr.wkbPolygon, ["ENCODING=UTF-8"])
        for k, v in records[0][0].items():
            if isinstance(v, str):
                fd = ogr.FieldDefn(k, ogr.OFTString)
                fd.SetWidth(254)
            elif isinstance(v, (int, np.integer)):
                fd = ogr.FieldDefn(k, ogr.OFTInteger)
            else:
                fd = ogr.FieldDefn(k, ogr.OFTReal)
                fd.SetWidth(20)
                fd.SetPrecision(4)
            layer.CreateField(fd)
        for rec, geom in records:
            feat = ogr.Feature(layer.GetLayerDefn())
            for i, v in enumerate(rec.values()):
                feat.SetField(i, v if isinstance(v, str) else
                              int(v) if isinstance(v, (int, np.integer)) else float(v))
            feat.SetGeometry(geom)
            layer.CreateFeature(feat)
        out = None

    _shp("reference_area_BOUNDARY", [(dict(attrs), whole)])
    _shp("reference_area_BOUNDARY_zones",
         [(z, by_zone[int(z["zone_id"])]) for z in res["zones"].to_dict("records")])

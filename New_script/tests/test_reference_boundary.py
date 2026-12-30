# -*- coding: utf-8 -*-
"""
Tests of the spatialised Reference Area (starr_reference_boundary.py) on a
synthetic donor pool. Run:  python -m pytest New_script/tests -q
The vector tests are skipped when geopandas/rasterio or GDAL (osgeo) are missing.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.ndimage import distance_transform_edt, gaussian_filter

CODES = Path(__file__).resolve().parents[1] / "codes"
V5 = CODES / "STARR_Scripts_V5"
ARC = CODES / "STARR_ArcGISPro"
sys.path.insert(0, str(V5))
import starr_reference_boundary as rb  # noqa: E402

CRS = "EPSG:32734"
PX, X0, Y0 = 30.0, 300_000.0, 9_460_000.0
NY, NX = 320, 260


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def cells(mask, fields):
    r, c = np.nonzero(mask)
    df = pd.DataFrame({"cell_xmin": X0 + c * PX, "cell_xmax": X0 + (c + 1) * PX,
                       "cell_ymin": Y0 - (r + 1) * PX, "cell_ymax": Y0 - r * PX})
    for k, v in fields.items():
        df[k] = v[r, c]
    return df


@pytest.fixture(scope="module")
def scene():
    rng = np.random.default_rng(7)

    def field(s):
        z = gaussian_filter(rng.standard_normal((NY, NX)), s)
        return (z - z.mean()) / z.std()

    yy, xx = np.mgrid[:NY, :NX]
    pa = np.hypot(yy - 160, xx - 130) < 35
    lmz = distance_transform_edt(~pa) * PX < 1000
    forest = field(4) > 1.0
    fields = {"elevation": 600 + 40 * field(30), "slope_deg": np.abs(4 + 2 * field(6)),
              "precip_mm_yr": 1600 + 10 * field(50),
              "TEXTURE_USDA": np.where(field(40) > 1.0, 9.0, 3.0)}
    eligible = ~lmz & ~forest
    score = np.exp(1.5 * field(20)) * eligible * (fields["TEXTURE_USDA"] == 3)
    idx = rng.choice(NY * NX, 1500, replace=False, p=(score / score.sum()).ravel())
    donor, project = cells(eligible, fields), cells(pa, fields)
    r, c = np.unravel_index(np.repeat(idx, 2), (NY, NX))          # donors reused
    matched = pd.DataFrame({"ref_cell_xmin": X0 + c * PX, "ref_cell_xmax": X0 + (c + 1) * PX,
                            "ref_cell_ymin": Y0 - (r + 1) * PX, "ref_cell_ymax": Y0 - r * PX,
                            "match_weight": rng.uniform(0.1, 1.0, len(r))})
    m2 = np.zeros(NY * NX, bool)
    m2[idx] = True
    return dict(donor=donor, project=project, matched=matched, pa=pa, lmz=lmz, eligible=eligible,
                fields=fields, m2=m2.reshape(NY, NX))


@pytest.fixture(scope="module")
def result(scene):
    return rb.build_boundary(scene["matched"], scene["donor"], scene["project"],
                             continuous=["elevation", "slope_deg"])


def full(res):
    """Class raster on the full scene grid (the module crops to the donor bounds)."""
    x0, _, _, y0, _, _ = res["geotransform"]
    r0, c0 = round((Y0 - y0) / PX), round((x0 - X0) / PX)
    out = np.zeros((NY, NX), np.uint8)
    h, w = res["classes"].shape
    out[r0:r0 + h, c0:c0 + w] = res["classes"]
    return out


def test_every_matched_pixel_and_only_eligible_land(scene, result):
    cl = full(result)
    assert np.array_equal(cl == rb.CLASS_MATCHED, scene["m2"])
    assert not (cl[~scene["eligible"]] > 0).any()                 # Activity Area, LMZ, forest
    assert result["info"]["matched_pixels_inside_pct"] == 100.0
    assert result["info"]["unmatched_ha"] > 0


def test_unmatched_land_is_comparable(scene, result):
    un = full(result) == rb.CLASS_UNMATCHED
    for k in rb.ENVELOPE_CONTINUOUS:
        v, m = scene["fields"][k], scene["fields"][k][scene["m2"]]
        assert v[un].min() >= m.min() and v[un].max() <= m.max()
    assert set(scene["fields"]["TEXTURE_USDA"][un]) == {3.0}


def test_core_encloses_the_requested_weight_and_zones_add_up(result):
    z, i = result["zones"], result["info"]
    assert z["weight_pct"].sum() == pytest.approx(100)
    assert z.loc[z.zone_type == "core", "weight_pct"].sum() >= i["core_weight_pct"]
    assert (z["n_matched"] >= 1).all() and z["n_matched"].sum() == i["n_matched_pixels"]
    assert z["area_ha"].sum() == pytest.approx(i["total_ha"], abs=1e-3)
    assert i["total_ha"] == pytest.approx((result["classes"] > 0).sum() * 0.09, abs=1e-3)
    s = result["sensitivity"]
    assert len(s) == 9 and s.loc[s.selected, "area_ha"].item() == pytest.approx(i["total_ha"], abs=0.01)


def test_reproducible_and_row_order_independent(scene, result):
    again = rb.build_boundary(scene["matched"].sample(frac=1, random_state=1),
                              scene["donor"].sample(frac=1, random_state=2), scene["project"])
    assert np.array_equal(again["classes"], result["classes"])
    assert np.array_equal(again["labels"], result["labels"])


def test_inconsistent_inputs_are_refused(scene):
    d, m, p = scene["donor"], scene["matched"], scene["project"]
    with pytest.raises(RuntimeError, match="outside the eligible"):
        rb.build_boundary(m, d[d["cell_xmin"] > X0 + 100 * PX], p)
    as_pa = m.drop_duplicates(["ref_cell_xmin", "ref_cell_ymax"]).head(1)
    as_pa = as_pa.rename(columns=lambda c: c.replace("ref_", ""))
    with pytest.raises(RuntimeError, match="inside the Activity Area"):
        rb.build_boundary(m, d, as_pa)
    shifted = m.assign(ref_cell_xmin=m["ref_cell_xmin"] + 12)
    with pytest.raises(RuntimeError, match="not aligned"):
        rb.build_boundary(shifted, d, p)


def test_geographic_grid_gives_the_same_area(scene, result):
    """Same pixels expressed in degrees: metric area within 1%."""
    def deg(df, pre=""):
        df = df.copy()
        for a in ("xmin", "xmax"):
            df[f"{pre}cell_{a}"] = 20 + (df[f"{pre}cell_{a}"] - X0) / 111320.0
        for a in ("ymin", "ymax"):
            df[f"{pre}cell_{a}"] = (df[f"{pre}cell_{a}"] - Y0) / 111320.0
        return df
    g = rb.build_boundary(deg(scene["matched"], "ref_"), deg(scene["donor"]), deg(scene["project"]),
                          geographic=True)
    assert g["info"]["total_ha"] == pytest.approx(result["info"]["total_ha"], rel=0.01)


def test_v5_polygons_match_the_raster(result):
    pytest.importorskip("rasterio")
    pytest.importorskip("geopandas")
    s04 = load(V5 / "04_STARR_reference_area_lock.py", "s04")
    gdf = s04._zone_polygons(result, CRS)
    assert gdf.geometry.is_valid.all()
    assert np.allclose(gdf.geometry.area / 1e4, gdf["area_ha"])


def test_arcgis_writer_matches_the_raster(result, tmp_path):
    ogr = pytest.importorskip("osgeo.ogr")
    from osgeo import gdal, osr
    gio = load(ARC / "starr_geo_io.py", "gio")
    sr = osr.SpatialReference()
    sr.ImportFromEPSG(32734)
    gio.write_boundary_files(result, sr.ExportToWkt(), {"project": "t", "area_ha": 1.5, "n_core": 2},
                             str(tmp_path))
    back = gio._osr_ct(4326, sr.ExportToWkt())
    for name, n in (("reference_area_BOUNDARY", 1), ("reference_area_BOUNDARY_zones", len(result["zones"]))):
        ds = ogr.Open(str(tmp_path / f"{name}.shp"))
        lyr = ds.GetLayer(0)
        assert lyr.GetFeatureCount() == n
        area = 0.0
        for f in lyr:
            g = f.GetGeometryRef().Clone()
            assert g.IsValid()
            g.Transform(back)
            area += g.GetArea() / 1e4
        assert area == pytest.approx(result["info"]["total_ha"], rel=1e-5)
    tif = gdal.Open(str(tmp_path / "reference_area_BOUNDARY_classes.tif"))
    assert np.array_equal(tif.ReadAsArray(), result["classes"])


def test_both_copies_are_identical():
    a = (V5 / "starr_reference_boundary.py").read_bytes()
    assert a == (ARC / "steps" / "starr_reference_boundary.py").read_bytes()

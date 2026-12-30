# -*- coding: utf-8 -*-
"""
Step 01 exclusions: dissolved layers for the donor pool and the Activity Area.
Run:  python -m pytest New_script/tests -q
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

CODES = Path(__file__).resolve().parents[1] / "codes"
V5 = CODES / "STARR_Scripts_V5"
sys.path.insert(0, str(V5))
gpd = pytest.importorskip("geopandas")
rasterio = pytest.importorskip("rasterio")
from shapely.geometry import GeometryCollection, LineString, Point, box  # noqa: E402

CRS, PX, X0, Y0 = "EPSG:32734", 30.0, 300_000.0, 9_460_000.0
BANDS = ["NDVI_t0", "NDVI_2016", "NDVI_2017", "elevation", "TEXTURE_USDA"]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def write(path, c0, r0, nc, nr):
    from rasterio.transform import from_origin
    with rasterio.open(path, "w", driver="GTiff", height=nr, width=nc, count=len(BANDS), dtype="float32",
                       crs=CRS, nodata=-9999, transform=from_origin(X0 + c0 * PX, Y0 - r0 * PX, PX, PX)) as d:
        d.write(np.ones((len(BANDS), nr, nc), "float32"))
        d.descriptions = tuple(BANDS)


def cells(c0, r0, c1, r1):
    """Rectangle covering columns c0..c1 and rows r0..r1 (end excluded)."""
    return box(X0 + c0 * PX, Y0 - r1 * PX, X0 + c1 * PX, Y0 - r0 * PX)


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("excl")
    write(d / "covariates_project_T.tif", 40, 40, 20, 20)
    # The donor pool covers the Activity Area (no exclusion in GEE), in two export tiles
    write(d / "covariates_donor_T-0.tif", 0, 0, 50, 100)
    write(d / "covariates_donor_T-1.tif", 50, 0, 50, 100)
    # LMZ in lon/lat, with the point and line leftovers that broke the GEE export
    lmz = GeometryCollection([cells(35, 35, 65, 65), Point(X0, Y0), LineString([(X0, Y0), (X0 + 90, Y0)])])
    gpd.GeoDataFrame(geometry=[lmz], crs=CRS).to_crs(4326).to_file(d / "lmz.gpkg")
    gpd.GeoDataFrame(geometry=[cells(60, 60, 90, 90), cells(80, 80, 95, 95)], crs=CRS).to_file(d / "parks.shp")
    gpd.GeoDataFrame(geometry=[cells(45, 45, 50, 50)], crs=CRS).to_file(d / "woods.shp")
    gpd.GeoDataFrame(geometry=[cells(0, 0, 100, 90)], crs=CRS).to_file(d / "land_to_keep.shp")
    return d


def run(data, tmp_path, **kw):
    s01 = load(V5 / "01_STARR_raster_extract.py", "s01x")
    s01.PA_EDGE_EXCLUSION_ENABLED = False
    s01.plot_aligned_pixel_grids = lambda *a, **k: None
    proj, donor, meta, out = s01.run_extraction([data], output_dir=tmp_path / "01_extract", run_id_base="T",
                                                verbose=False, **kw)
    return proj, donor, meta, json.loads((out / "extraction_report.json").read_text()), out


def test_activity_area_is_never_a_donor(data, tmp_path):
    proj, donor, meta, rep, _ = run(data, tmp_path)
    assert len(proj) == 400 and len(donor) == 100 * 100 - 400
    assert any("No donor exclusion layer" in w for w in rep["exclusions"]["warnings"])


def test_layers_are_dissolved_and_applied_on_every_tile(data, tmp_path):
    proj, donor, meta, rep, out = run(data, tmp_path, donor_exclusions=[data / "lmz.gpkg", data / "parks.shp"],
                                      pa_exclusions=data / "woods.shp")
    removed = np.zeros((100, 100), bool)
    for c0, r0, c1, r1 in [(35, 35, 65, 65), (60, 60, 90, 90), (80, 80, 95, 95)]:
        removed[r0:r1, c0:c1] = True
    assert len(donor) == 100 * 100 - removed.sum()
    assert len(proj) == 400 - 25 and meta["activity_area_net_ha"] == pytest.approx(375 * 0.09)
    d = gpd.read_file(out / "donor_exclusions_dissolved.shp")
    assert len(d) == 1 and d.geometry.area.sum() / 900 == pytest.approx(removed.sum(), rel=1e-3)
    assert [w for w in rep["exclusions"]["warnings"] if "eligible land" not in w] == []


def test_layer_of_land_to_keep_is_flagged(data, tmp_path):
    *_, rep, _ = run(data, tmp_path, donor_exclusions=str(data / "land_to_keep.shp"))
    assert any("land to KEEP" in w for w in rep["exclusions"]["warnings"])
    _, donor, *_ = run(data, tmp_path, eligible_shapefile=data / "land_to_keep.shp")
    assert len(donor) == 100 * 90 - 400


def test_activity_area_keeps_only_the_eligible_land(data, tmp_path):
    proj, donor, meta, rep, out = run(data, tmp_path, pa_eligible=data / "woods.shp", donor_exclusions=data / "parks.shp")
    assert len(proj) == 25 and meta["activity_area_net_ha"] == pytest.approx(25 * 0.09) and meta["pa_eligible_applied"]
    assert (out / "pa_eligible_dissolved.shp").exists() and rep["exclusions"]["warnings"] == []
    assert len(donor) == 100 * 100 - 400 - 1025           # the land left out of the Activity Area is still no donor


def test_missing_file_stops_the_run(data, tmp_path):
    with pytest.raises(FileNotFoundError):
        run(data, tmp_path, donor_exclusions=data / "nope.shp")


def test_arcgis_copies_are_identical():
    for f in ["starr_exclusions.py", "starr_preregistration.py", "starr_reference_boundary.py",
              "02_STARR_matching_data_weights.py", "03_STARR_twin_test_selection.py"]:
        assert (V5 / f).read_bytes() == (CODES / "STARR_ArcGISPro" / "steps" / f).read_bytes(), f

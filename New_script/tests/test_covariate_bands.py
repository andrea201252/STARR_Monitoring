# -*- coding: utf-8 -*-
"""
Rasters with the band set of Covariate_Extraction.js v10 through Steps 01 and 02:
categorical bands must be matched exactly and never enter the propensity score.
Run:  python -m pytest New_script/tests -q
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.ndimage import gaussian_filter

CODES = Path(__file__).resolve().parents[1] / "codes"
V5 = CODES / "STARR_Scripts_V5"
sys.path.insert(0, str(V5))

NODATA = -9999.0
N = 90
CATEGORICAL = ["WRB2_CODE", "TEXTURE_USDA", "tenure", "ecoregion", "woody_class"]
# Table 11, and nothing else, enters the propensity score
CONTINUOUS = ["elevation", "slope_deg", "precip_mm_yr", "NDVI_mean_5yr"]
AUDIT_ONLY = ["NDVI_t0", "NDVI_slope_5yr", "dist_roads_km", "canopy_height_m"]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def bands(seed):
    rng = np.random.default_rng(seed)

    def field(mean, sd, s=5):
        z = gaussian_filter(rng.standard_normal((N, N)), s)
        return mean + sd * (z - z.mean()) / z.std()

    ndvi = field(0.45, 0.03)
    out = {"NDVI_t0": ndvi + 0.01, "NDVI_slope_5yr": field(0.002, 0.001)}
    out.update({f"NDVI_{y}": ndvi + 0.002 * (y - 2020) + field(0, 0.004, 1) for y in range(2020, 2025)})
    out.update({
        "elevation": field(300, 20), "slope_deg": np.abs(field(4, 1)),
        "precip_mm_yr": field(1000, 20), "dist_roads_km": np.abs(field(5, 1)),
        "canopy_height_m": np.abs(field(4, 1)),
        # one soil group with two texture classes: the soil group alone cannot tell them apart
        "WRB2_CODE": np.full((N, N), 1.0),
        "TEXTURE_USDA": np.where(field(0, 1) > 0, 11.0, 5.0),
        "tenure": np.where(field(0, 1) > 0, 1.0, 3.0),
        "ecoregion": np.full((N, N), 64.0),
        "woody_class": np.where(field(0, 1) > 0, 1.0, 3.0),
        "ndvi_valid_years": np.full((N, N), 5.0), "pixel_area_ha": np.full((N, N), 0.09),
    })
    return out


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin
    tmp = tmp_path_factory.mktemp("bands")
    for i, kind in enumerate(["project", "donor"]):
        b = bands(i + 1)
        b["is_project"], b["is_donor"] = np.full((N, N), 1.0 - i), np.full((N, N), float(i))
        stack = np.stack(list(b.values())).astype("float32")
        stack[:, :3, :] = NODATA                                    # masked in every band
        stack[list(b).index("NDVI_2021"), 40, 40:50] = NODATA       # one missing NDVI year
        with rasterio.open(tmp / f"covariates_{kind}_T_v10.tif", "w", driver="GTiff", height=N, width=N,
                           count=len(b), dtype="float32", crs="EPSG:32736", nodata=NODATA,
                           transform=from_origin(600_000 + i * 30_000, 8_100_000, 30, 30)) as dst:
            dst.write(stack)
            dst.descriptions = tuple(b)
    s01 = load(V5 / "01_STARR_raster_extract.py", "s01")
    s02 = load(V5 / "02_STARR_matching_data_weights.py", "s02")
    proj, donor, meta, out = s01.run_extraction([tmp], run_id_base="T_v10", verbose=False)
    matched, *_, out2 = s02.run_matching_step([out], proj_df=proj, donor_df=donor, meta=meta, verbose=False)
    return proj, donor, meta, matched, json.loads((out2 / "matching_summary.json").read_text())


def test_nodata_pixels_are_dropped_but_a_missing_ndvi_year_is_kept(run):
    _, donor, *_ = run
    # v11: a pixel is dropped only for a required band; a cloudy NDVI year becomes NaN
    assert len(donor) == N * (N - 3)
    assert int(donor["NDVI_2021"].isna().sum()) == 10
    assert (donor[CATEGORICAL + CONTINUOUS] != NODATA).all().all()


def test_categorical_bands_stay_out_of_the_propensity_score(run):
    _, _, meta, _, summary = run
    assert meta["t0_year"] == 2025
    assert sorted(meta["continuous_covariates"]) == sorted(CONTINUOUS)
    assert sorted(summary["ps_covariates"]) == sorted(CONTINUOUS)
    assert not set(summary["ps_covariates"]) & set(CATEGORICAL + AUDIT_ONLY)


def test_vegetation_history_is_the_mean_of_the_five_years_before_the_start(run):
    proj, donor, meta, *_ = run
    years = [f"NDVI_{y}" for y in range(2020, 2025)]
    assert meta["vegetation_history_years"] == list(range(2020, 2025))
    for df in (proj, donor):                       # one missing year in 10 donor pixels: mean of the other four
        assert np.allclose(df["NDVI_mean_5yr"], df[years].mean(axis=1), atol=1e-6)


def test_vegetation_history_needs_every_year_and_four_valid_values():
    import pandas as pd
    import starr_preregistration as prereg
    df = pd.DataFrame({f"NDVI_{y}": [0.4, np.nan if y < 2015 else 0.5, np.nan if y == 2013 else 0.6]
                       for y in range(2013, 2018)})
    assert prereg.add_vegetation_history(df, 2018) == [2013, 2014, 2015, 2016, 2017]
    assert np.isnan(df["NDVI_mean_5yr"][1]) and np.allclose(df["NDVI_mean_5yr"][[0, 2]], [0.4, 0.6])
    short = df.drop(columns=["NDVI_2013", "NDVI_mean_5yr"])
    assert prereg.add_vegetation_history(short, 2018) == [] and "NDVI_mean_5yr" not in short
    assert any("Vegetation history" in r and r.endswith("MISSING") for r in prereg.describe_table11(short.columns))


def test_categorical_bands_are_matched_exactly(run):
    *_, matched, summary = run
    assert summary["exact_strata"] == ["texture_class", "tenure", "ecoregion", "woody_class"]
    assert set(matched["ref_texture"]) == {"sandy_loam", "clay_loam"}
    assert summary["categorical_exact_all_passed"] and summary["compliance_issues"] == []
    assert summary["texture_source"].startswith("HWSD2 TEXTURE_USDA")


def test_rasters_without_texture_band_still_work():
    import pandas as pd
    s02 = load(V5 / "02_STARR_matching_data_weights.py", "s02b")
    df = s02.assign_texture(pd.DataFrame({"WRB2_CODE": [1.0, 11.0, 34.0]}))
    assert list(df["texture_class"]) == ["sandy_loam", "clay"]


def test_arcgis_copy_detects_the_same_covariates():
    pytest.importorskip("rasterio")
    names = list(bands(1)) + ["is_project", "is_donor", "SOC_g_kg"]
    s01 = load(V5 / "01_STARR_raster_extract.py", "s01b")
    gio = load(CODES / "STARR_ArcGISPro" / "starr_geo_io.py", "gio")
    assert gio.detect_continuous_covariates(names) == s01.detect_continuous_covariates(names)

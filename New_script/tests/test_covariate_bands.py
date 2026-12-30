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
CATEGORICAL = ["TEXTURE_USDA", "tenure", "ecoregion", "woody_class"]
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


def test_soil_texture_is_required_and_the_soil_group_is_not():
    import pandas as pd
    import starr_preregistration as prereg
    s02 = load(V5 / "02_STARR_matching_data_weights.py", "s02b")
    df = s02.assign_texture(pd.DataFrame({"TEXTURE_USDA": [11.0, 5.0, 0.0, np.nan]}))
    assert list(df["texture_class"]) == ["sandy_loam", "clay_loam"]
    good = ["TEXTURE_USDA", "elevation", "slope_deg", "precip_mm_yr"] + [f"NDVI_{y}" for y in range(2013, 2018)]
    prereg.check_bands({"PA": good, "Donor": good}, 2018)
    with pytest.raises(RuntimeError, match="PA: missing soil texture") as e:
        prereg.check_bands({"PA": good[1:] + ["WRB2_CODE"], "Donor": good}, 2018)
    assert "Donor: missing" not in str(e.value)
    with pytest.raises(RuntimeError, match="names were lost"):
        prereg.check_bands({"PA": good, "Donor": [f"band{i}" for i in range(1, 10)]}, 2018)
    with pytest.raises(RuntimeError, match="NDVI_2012"):
        prereg.check_bands({"PA": good, "Donor": good}, 2017)


def test_arcgis_copy_detects_the_same_covariates():
    pytest.importorskip("rasterio")
    names = list(bands(1)) + ["is_project", "is_donor", "SOC_g_kg"]
    s01 = load(V5 / "01_STARR_raster_extract.py", "s01b")
    gio = load(CODES / "STARR_ArcGISPro" / "starr_geo_io.py", "gio")
    assert gio.detect_continuous_covariates(names) == s01.detect_continuous_covariates(names)


def test_donor_rows_chosen_in_advance_are_those_of_step_02():
    """The ArcGIS tool chooses the donor rows before building the full table: same rows, same order."""
    import pandas as pd
    s02 = load(V5 / "02_STARR_matching_data_weights.py", "s02c")
    s02.N_DONOR_SAMPLE = 500
    rng = np.random.default_rng(3)
    n = 6000
    df = pd.DataFrame({
        "TEXTURE_USDA": rng.choice([0, 3, 5, 11, 20], n).astype("float32"),
        "elevation": rng.normal(500, 50, n), "slope_deg": rng.random(n), "precip_mm_yr": rng.normal(1500, 9, n),
        "NDVI_2017": rng.choice([0.4, 0.5, 1.7, np.nan], n), "NDVI_mean_5yr": rng.choice([0.4, 0.5, np.nan], n)})
    df["row"] = np.arange(n)
    old = s02.assign_texture(df)
    old = old.dropna(subset=["elevation", "slope_deg", "precip_mm_yr", "NDVI_mean_5yr"]).reset_index(drop=True)
    old = s02.stratified_donor_cap(s02.drop_invalid_covariate_rows(old, "DONOR"), 500)
    assert 495 <= len(old) <= 500                # rounding by stratum
    assert s02.select_donor_rows(df, df.columns, {}).tolist() == old["row"].tolist()


def test_rasters_are_read_in_strips_and_tiles_are_joined(tmp_path):
    gdal = pytest.importorskip("osgeo.gdal")
    gio = load(CODES / "STARR_ArcGISPro" / "starr_geo_io.py", "gio2")
    names = ["NDVI_2017", "elevation", "NDVI_t0"]
    data = np.random.default_rng(0).random((3, 300, 200)).astype("float32")
    data[0, 5, 5] = data[1, 6, 6] = data[2, 7, 7] = NODATA           # only the last two remove the pixel
    for r in (0, 256):
        part = data[:, r:r + 256]
        ds = gdal.GetDriverByName("GTiff").Create(str(tmp_path / f"cov-{r:010d}-0000000000.tif"), 200, part.shape[1],
                                                  3, gdal.GDT_Float32, ["TILED=YES"])
        ds.SetGeoTransform((600_000, 30, 0, 8_100_000 - 30 * r, 0, -30))
        for i, name in enumerate(names, 1):
            band = ds.GetRasterBand(i)
            band.SetDescription(name); band.SetNoDataValue(NODATA); band.WriteArray(part[i - 1])
        ds = band = None
    df, meta = gio.read_pixels(tmp_path / "cov-0000000256-0000000000.tif", skip_bands=["NDVI_t0"])
    assert meta["n_tiles"] == 2 and meta["shape"] == (300, 200) and len(df) == 300 * 200 - 2
    assert "NDVI_t0" not in df and np.isnan(df.loc[(df.grid_row == 5) & (df.grid_col == 5), "NDVI_2017"]).all()
    assert np.allclose(df["elevation"], data[1, df["grid_row"], df["grid_col"]])


def test_a_mosaic_without_band_names_takes_them_from_the_original_tiles(tmp_path):
    gdal = pytest.importorskip("osgeo.gdal")
    gio = load(CODES / "STARR_ArcGISPro" / "starr_geo_io.py", "gio3")
    names = ["NDVI_2017", "elevation", "TEXTURE_USDA"]
    rng = np.random.default_rng(0)
    data = np.stack([rng.random((300, 300)), 400 + 100 * rng.random((300, 300)), rng.integers(1, 14, (300, 300))]).astype("float32")
    data[:, :40, :90] = NODATA

    def write(name, r, c, part, labels, kind=gdal.GDT_Float32, nodata=NODATA):
        ds = gdal.GetDriverByName("GTiff").Create(str(tmp_path / name), part.shape[2], part.shape[1], 3, kind)
        ds.SetGeoTransform((600_000 + 30 * c, 30, 0, 8_100_000 - 30 * r, 0, -30))
        for i in range(3):
            band = ds.GetRasterBand(i + 1)
            band.SetDescription(labels[i]) if labels else None
            band.SetNoDataValue(nodata) if nodata is not None else None
            band.WriteArray(part[i])

    tile = "cov-{:010d}-{:010d}.tif".format
    for r in (0, 200):
        for c in (0, 200):
            write(tile(r, c), r, c, data[:, r:r + 200, c:c + 200], names)
    full, meta = gio.read_pixels(tmp_path / tile(200, 200))
    assert meta["n_tiles"] == 4 and len(full) == 300 * 300 - 40 * 90
    # the first tile replaced by the mosaic, without names and without the nodata value; any tile can be chosen
    write(tile(0, 0), 0, 0, data, None, nodata=None)
    for chosen in (tile(0, 0), tile(200, 0)):
        df, meta = gio.read_pixels(tmp_path / chosen)
        assert meta["band_names"] == names and meta["n_tiles"] == 1 and "same values" in meta["note"]
        assert df.equals(full)
    # a mosaic with another name in the same folder
    write("mosaic.tif", 0, 0, data, None)
    assert gio.raster_band_names(tmp_path / "mosaic.tif") == names
    # 'Mosaic To New Raster' with its default pixel type: NDVI becomes 0
    write(tile(0, 0), 0, 0, np.clip(data, 0, 255).astype("uint8"), None, gdal.GDT_Byte, None)
    with pytest.raises(RuntimeError, match="NDVI_2017.*32-bit float"):
        gio.read_pixels(tmp_path / tile(0, 0))


def test_matching_within_the_caliper_balances_what_the_score_alone_does_not():
    """One score for the whole region + exact strata: same score, different elevation and rainfall."""
    import copy
    import pandas as pd
    s02 = load(V5 / "02_STARR_matching_data_weights.py", "s02d")
    rng = np.random.default_rng(5)

    def table(n, centre, spread):
        z = centre + spread * rng.standard_normal((n, 4))
        z[:, 1] += 0.8 * z[:, 0]
        d = pd.DataFrame({"elevation": 500 + 60 * z[:, 0], "slope_deg": 6 + z[:, 2], "precip_mm_yr": 1500 + 80 * z[:, 1],
                          "NDVI_mean_5yr": 0.5 + 0.05 * z[:, 3]})
        d["texture_class"] = np.where(z[:, 0] + rng.standard_normal(n) > 0, "sand", "clay")
        d["woody_class"] = np.where(z[:, 3] + z[:, 1] > 0, 41.0, 51.0)
        return d

    pa, donor = table(1500, np.array([0.6, -0.5, 0.2, 0.6]), 0.45), table(60_000, np.zeros(4), 1.0)
    covs = ["elevation", "slope_deg", "precip_mm_yr", "NDVI_mean_5yr"]
    spec = copy.deepcopy(s02.resolve_spec())
    lp, ld, _, _ = s02.fit_propensity(pa, donor, covs, spec)
    caliper, _ = s02.resolve_caliper(lp, ld, spec)
    smd = {}
    for algorithm in ("propensity_score_nearest_neighbour", "mahalanobis_within_propensity_caliper"):
        for replacement in (True, False):
            spec["matching"].update(algorithm=algorithm, replacement=replacement)
            pairs, unmatched, _ = s02.match_on_ps(pa, donor, lp, ld, caliper, ["texture_class", "woody_class"], spec, covs)
            i, j = pairs["proj_idx"], pairs["donor_idx"]
            assert (np.abs(lp[i] - ld[j]) <= caliper).all() and len(pairs) + len(unmatched) == len(pa)
            assert (pa["texture_class"].to_numpy()[i] == donor["texture_class"].to_numpy()[j]).all()
            assert replacement or j.is_unique
            smd[algorithm, replacement] = s02.compute_balance(pa, donor, pairs, covs, 0.1)["SMD"].max()
    assert smd["propensity_score_nearest_neighbour", True] > 0.1
    assert smd["mahalanobis_within_propensity_caliper", True] < 0.05
    assert smd["mahalanobis_within_propensity_caliper", False] < 0.1


def test_the_map_behind_the_strata_is_named():
    import starr_preregistration as prereg
    assert prereg.land_cover_of_strata([0, 3, 0], [51, 41, 52]) == ("map of the project (codes 0, 3)", None)
    source, problem = prereg.land_cover_of_strata([10, 20, 30, 30], [21, 41, 51, 51])
    assert source.startswith("ESA WorldCover") and "25 %" in problem
    assert prereg.land_cover_of_strata([51, 120, 130], [21, 41, 51])[0].startswith("GLC_FCS30D")


def test_a_hole_in_the_mosaic_is_seen(tmp_path):
    gdal = pytest.importorskip("osgeo.gdal")
    sys.path.insert(0, str(CODES / "STARR_ArcGISPro"))
    import starr_check_run as chk
    import starr_geo_io as gio
    data = np.random.default_rng(1).random((2, 400, 400)).astype("float32")

    def write(r, c, part, named):
        ds = gdal.GetDriverByName("GTiff").Create(str(tmp_path / f"cov-{r:010d}-{c:010d}.tif"), part.shape[2], part.shape[1],
                                                  2, gdal.GDT_Float32)
        ds.SetGeoTransform((600_000 + 30 * c, 30, 0, 8_100_000 - 30 * r, 0, -30))
        for i, name in enumerate(["elevation", "slope_deg"]):
            band = ds.GetRasterBand(i + 1)
            band.SetDescription(name) if named else None
            band.SetNoDataValue(NODATA); band.WriteArray(part[i])

    for r, c in ((0, 200), (200, 0), (200, 200)):
        write(r, c, data[:, r:r + 200, c:c + 200], True)
    for hole, level in ((False, ["OK", "OK", "OK"]), (True, ["OK", "OK", "FAIL"])):
        mosaic = data.copy()
        if hole:
            mosaic[:, 210:230, 380:400] = NODATA
        write(0, 0, mosaic, False)
        path = tmp_path / "cov-0000000000-0000000000.tif"
        for bounds in (None, (600_100, 8_098_000, 601_500, 8_099_900)):      # also with a donor distance
            df, meta = gio.read_pixels(path, bounds=bounds)
            assert "mosaic" in meta["note"] and [x[0] for x in chk.mosaic_against_tiles(path, meta)] == level
            assert min(chk.valid_share_by_quarter(df, meta).values()) > 95

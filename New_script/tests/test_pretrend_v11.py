# -*- coding: utf-8 -*-
"""
Step 03 with the spec-2 design (2026-12-28): 10 pre-start years, one 2-year NDVI
composite every 2 years (NDVI2_YYYY), event study, slope correlogram, per-stratum report.
Run:  python -m pytest New_script/tests -q
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.ndimage import gaussian_filter

CODES = Path(__file__).resolve().parents[1] / "codes"
V5 = CODES / "STARR_Scripts_V5"
sys.path.insert(0, str(V5))

YEARS = [2016, 2018, 2020, 2022, 2024]        # T0 2025, pairs (2015-16) ... (2023-24)
COLS = [f"NDVI2_{y}" for y in YEARS]


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


s03 = load(V5 / "03_STARR_twin_test_selection.py", "s03_v11")
prereg = load(V5 / "starr_preregistration.py", "prereg_v11")


def units(n_side, lon0, lat0, extra_slope=0.0, seed=0, corr_px=0):
    """Grid of units 90 m apart; common rainfall-driven year effects + unit noise."""
    rng = np.random.default_rng(seed)
    ii, jj = np.meshgrid(np.arange(n_side), np.arange(n_side), indexing="ij")
    lon = lon0 + jj.ravel() * 90 / 111_320
    lat = lat0 + ii.ravel() * 90 / 110_574
    year_effect = np.array([0.00, -0.02, 0.01, -0.01, 0.015])          # shared shocks
    if corr_px:
        z = gaussian_filter(rng.standard_normal((n_side, n_side)), corr_px).ravel()
        unit_slope = 0.002 + 0.004 * z / z.std()
    else:
        unit_slope = 0.002 + rng.normal(0, 0.002, n_side * n_side)
    t = np.array(YEARS) - YEARS[0]
    Y = (0.45 + rng.normal(0, 0.03, (n_side * n_side, 1)) + year_effect
         + (unit_slope + extra_slope)[:, None] * t + rng.normal(0, 0.005, (n_side * n_side, len(YEARS))))
    df = pd.DataFrame(Y, columns=COLS)
    df["lon"], df["lat"] = lon, lat
    df["woody_class"] = np.where(jj.ravel() < n_side // 2, 42.0, 51.0)
    return df


def reference(df):
    r = df.rename(columns={"lon": "ref_lon", "lat": "ref_lat"}).copy()
    r["weight"] = 1.0
    return r


@pytest.fixture(scope="module")
def spec():
    return prereg.load_spec()


def test_spec2_defaults(spec):
    pt = spec["pre_trend"]
    assert pt["variable_prefix"] == "NDVI2_" and pt["period_years"] == 2 and pt["min_years"] == 10
    assert "NDVI_slope_5yr" in spec["matching"]["ps_covariates_excluded"]


def test_parallel_paths_pass_with_event_study_and_strata(spec):
    act = units(60, 32.0, -18.0, seed=1)                 # ~5.4 km x 5.4 km
    ref = reference(units(90, 32.2, -18.0, seed=2))      # ~8.1 km x 8.1 km
    res, *_ = s03.run_pretrend_tests(act, ref, COLS, YEARS, spec)
    assert res["slope_equivalence"]["passed"], res["slope_equivalence"]
    assert res["passed"]
    es = res["event_study"]
    assert es["reference_year"] == 2024 and len(es["periods"]) == 4 and es["all_equivalent"]
    strata = {s["stratum"] for s in res["by_stratum"]["strata"]}
    assert strata == {42.0, 51.0}
    assert res["slope_correlogram"]["status"] == "computed"


def test_diverging_trend_fails(spec):
    act = units(60, 32.0, -18.0, extra_slope=0.01, seed=1)
    ref = reference(units(90, 32.2, -18.0, seed=2))
    res, *_ = s03.run_pretrend_tests(act, ref, COLS, YEARS, spec)
    assert not res["slope_equivalence"]["passed"]
    assert not res["passed"]
    assert not res["event_study"]["all_equivalent"]


def test_correlogram_flags_a_block_smaller_than_the_correlation_range(spec):
    # slopes correlated over ~2-3 km, blocks of 1 km → SEs too small
    act = units(60, 32.0, -18.0, seed=3, corr_px=12)
    ref = reference(units(90, 32.2, -18.0, seed=4, corr_px=12))
    res, *_ = s03.run_pretrend_tests(act, ref, COLS, YEARS, spec)
    cg = res["slope_correlogram"]
    assert cg["decorrelation_distance_m"] is None or cg["decorrelation_distance_m"] > 1000
    assert cg["block_at_least_decorrelation_distance"] is False


def test_window_shorter_than_registered_is_blocked(tmp_path, spec):
    act = units(20, 32.0, -18.0, seed=1)
    act["pixel_id"] = np.arange(len(act))
    matched = reference(units(20, 32.2, -18.0, seed=2)).drop(columns=["weight"])
    matched["match_weight"] = 1.0
    matched["donor_idx"] = np.arange(len(matched))
    matched["proj_lon"], matched["proj_lat"] = act["lon"], act["lat"]
    short = [c for c in COLS if int(c[-4:]) >= 2020]       # 3 periods = 6 years
    out02 = tmp_path / "02_matching"
    out02.mkdir()
    (out02 / "matching_summary.json").write_text(json.dumps({"t0_year": 2025, "matching_valid": True}))
    with pytest.raises(RuntimeError, match="covers 6 pre-activity years"):
        s03.run_twin_test([out02], matched_df=matched.drop(columns=[c for c in COLS if c not in short]),
                          proj_df=act.drop(columns=[c for c in COLS if c not in short]),
                          meta={"t0_year": 2025}, verbose=False, spec=spec)


def test_runner_timer_writes_timings(tmp_path):
    s00 = load(V5 / "00_STARR_run_steps_01_to_05.py", "s00_v11")
    t = s00.PhaseTimer()
    assert t.run("demo", lambda: sum(range(1000))) == 499500
    t.add_rows("demo", rows=3)
    doc = json.loads(t.write(tmp_path).read_text())
    assert doc["phases"][0]["phase"] == "demo" and doc["phases"][0]["rows"] == 3
    assert doc["phases"][0]["wall_s"] >= 0

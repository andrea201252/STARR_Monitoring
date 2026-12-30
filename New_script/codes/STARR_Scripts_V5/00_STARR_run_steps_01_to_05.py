# -*- coding: utf-8 -*-
"""
GS STARR Track 1 SEMDB — parametric runner (Steps 01-05).

Key parameter: DONOR_EXTENT_KM
─────────────────────────────────
Controls the extent of the donor pool around the PA border.
It is passed to Step 01 which applies the I/O clip BEFORE loading the rasters.
Each extent generates an isolated output directory (run_id includes the suffix).

  "full"  → no clip (original behavior)
  5       → 5 km buffer
  10      → 10 km buffer  (recommended starting point)
  20      → 20 km buffer
  30      → 30 km buffer
  40      → 40 km buffer
  50      → 50 km buffer
  60      → 60 km buffer

Step 02 is intentionally called with donor_df=None.
Step 05 requires the monitored carbon stock change (controlled externally).

STARR v1.0: Step 02 (propensity score matching) and Step 03 (pre-registered
pre-trend tests) must both pass before Step 04 locks the Reference Area. When
they do not, main() stops after Step 03 and returns the diagnostics with
summary["reference_area_locked"] = False (§7.3.4.10: revise the design or
Track 1 is unsuitable). Step 05 is never run on an unlocked Reference Area.
"""

import gc
import importlib.util
import json
import os
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent


# ══════════════════════════════════════════════════════════════════════
# CONFIG — the only section to modify between one run and another
# ══════════════════════════════════════════════════════════════════════

DONOR_EXTENT_KM: float | str = 10   # "full" | 5 | 10 | 20 | 30 | 40 | 50 | 60

# Base run identifier (used for TIF file names and output directory).
# Must match the prefix of the TIFs exported by GEE:
#   covariates_project_<RUN_ID_BASE>*.tif
#   covariates_donor_<RUN_ID_BASE>*.tif
# Leave "" to find any covariates_project_*.tif TIF in the folder.
RUN_ID_BASE: str = ""   # e.g. "Idiofa_Lobi_2018_buf50km_excl5km_WRB2_v07_raster"

# Directory where the GEE TIFs are located (may contain subfolders).
# Add all relevant paths; the first existing one is used as the output base.
BASE_DIR: str = ""  # e.g. "/path/to/my/data"

# Polygon shapefiles of the land to REMOVE (one path, or a list dissolved together).
#   DONOR_EXCLUSIONS: Leakage Monitoring Zone, protected areas, mining, other projects...
#   PA_EXCLUSIONS:    pre-existing woody vegetation, roads, settlements, areas not planted...
DONOR_EXCLUSIONS: str | list | None = None   # e.g. "/path/to/donor_exclusions.shp"
PA_EXCLUSIONS:    str | list | None = None   # e.g. "/path/to/pa_exclusions.shp"
# Eligible land of the Activity Area: only the pixels INSIDE it are kept.
PA_ELIGIBLE:      str | list | None = None   # e.g. "/path/to/pa_eligible.shp"
# Optional: the donor keeps only the land INSIDE this layer.
ELIGIBLE_SHAPEFILE: str | None = None        # e.g. "/path/to/eligible_donor_land.shp"

# ══════════════════════════════════════════════════════════════════════


def load_module(filename: str, name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class PhaseTimer:
    """Wall time, CPU time and memory per pipeline phase → timings.json in the run folder."""

    def __init__(self):
        self.rows = []
        self.t_start = time.perf_counter()

    @staticmethod
    def _rss_mb():
        try:
            import psutil
            return psutil.Process().memory_info().rss / 1_048_576
        except Exception:
            return None

    @staticmethod
    def _peak_mb():
        try:
            import resource
            peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            return peak / 1024.0 if os.name != "darwin" else peak / 1_048_576
        except Exception:
            return None

    def run(self, phase, fn, rows=None):
        print(f"\n[timer] {phase} …")
        t0, c0, m0 = time.perf_counter(), time.process_time(), self._rss_mb()
        try:
            out = fn()
            status = "ok"
            return out
        except Exception as exc:
            status = f"error: {type(exc).__name__}: {exc}"
            raise
        finally:
            row = {"phase": phase, "status": status,
                   "wall_s": round(time.perf_counter() - t0, 3),
                   "cpu_s": round(time.process_time() - c0, 3),
                   "rss_start_mb": m0, "rss_end_mb": self._rss_mb(),
                   "peak_rss_mb_process": self._peak_mb()}
            self.rows.append(row)
            print(f"[timer] {phase}: {row['wall_s']:.1f} s wall, {row['cpu_s']:.1f} s CPU, "
                  f"RSS {row['rss_end_mb'] or 0:.0f} MB ({status})")

    def add_rows(self, phase, **counts):
        for r in reversed(self.rows):
            if r["phase"] == phase:
                r.update(counts)
                break

    def write(self, run_root):
        if not run_root:
            return None
        doc = {"timestamp_utc": datetime.now(timezone.utc).isoformat(),
               "total_wall_s": round(time.perf_counter() - self.t_start, 3),
               "cpu_count": os.cpu_count(), "phases": self.rows}
        p = Path(run_root) / "timings.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as fh:
            json.dump(doc, fh, indent=2, default=str)
        print(f"[timer] total {doc['total_wall_s']:.1f} s → {p}")
        return p


def main(run_step_05: bool = True,
         donor_extent_km: float | str = DONOR_EXTENT_KM,
         run_id_base: str = RUN_ID_BASE,
         base_dir: str = BASE_DIR,
         donor_exclusions: str | list | None = DONOR_EXCLUSIONS,
         pa_exclusions: str | list | None = PA_EXCLUSIONS,
         eligible_shapefile: str | None = ELIGIBLE_SHAPEFILE,
         outputs_dirname: str | None = None,
         pa_eligible: str | list | None = PA_ELIGIBLE) -> dict:
    """
    Runs the complete STARR pipeline with the chosen donor extent.

    Parameters
    ---------
    run_step_05 : bool
        If False, stops after Step 04 (useful for 00b_compare_extents).
    donor_extent_km : float | "full"
        Donor extent. Default = CONFIG value at the top of the file.
    run_id_base : str
        Base run identifier (GEE TIF prefix). Default = RUN_ID_BASE.
    base_dir : str
        Root directory where the TIFs are located. Default = BASE_DIR.
    donor_exclusions, pa_exclusions : str | list | None
        Polygon shapefiles of the land to remove from the donor pool / the Activity Area.
    pa_eligible : str | list | None
        Eligible land of the Activity Area: only the pixels inside it are kept.
    eligible_shapefile : str | None
        Optional: the donor keeps only the land inside this layer.

    Returns
    -----------
    dict with the output path of each step and key metadata.
    """
    s01 = load_module("01_STARR_raster_extract.py",        "s01")
    s02 = load_module("02_STARR_matching_data_weights.py",  "s02")
    s03 = load_module("03_STARR_twin_test_selection.py",    "s03")
    s04 = load_module("04_STARR_reference_area_lock.py",    "s04")

    # Propagates the output folder name (editable from the notebook / from 00b) to
    # the fresh modules loaded HERE. main() reloads its own copies of s01..s05,
    # so setting s01.OUTPUTS_DIRNAME from the notebook is NOT enough: it must be passed as
    # a parameter. Step 02/03/04 inherit the level from Step 01 (base_dirs[0].parent).
    if outputs_dirname is not None:
        s01.OUTPUTS_DIRNAME = outputs_dirname

    # Builds the list of base directories from the single CONFIG path
    _base_dirs = [base_dir] if base_dir else []

    timer = PhaseTimer()

    # ── STEP 01 ───────────────────────────────────────────────────────
    proj_df, donor_df, meta, out01 = timer.run("01_extract", lambda: s01.run_extraction(
        base_dirs=_base_dirs,
        donor_extent_km=donor_extent_km,
        run_id_base=run_id_base,
        donor_exclusions=donor_exclusions,
        pa_exclusions=pa_exclusions,
        eligible_shapefile=eligible_shapefile,
        pa_eligible=pa_eligible,
    ))
    timer.add_rows("01_extract", project_rows=int(len(proj_df)), donor_rows=int(len(donor_df)))
    run_root = Path(out01).parent

    # RAM protection: Step 02 re-reads the donor from disk with only the
    # necessary columns + stratified cap. No need to keep it in RAM.
    del donor_df
    gc.collect()

    # ── STEP 02 ───────────────────────────────────────────────────────
    # base_dirs=[out01] → finds donor_pixels_raw.parquet in the dir
    # isolated for this extent. No logic change.
    try:
        matched_df, weights, imp_df, smd_df, figs02, out02 = timer.run(
            "02_matching", lambda: s02.run_matching_step(
                base_dirs=[out01], proj_df=proj_df, donor_df=None, meta=meta))
    except Exception:
        timer.write(run_root)
        raise
    timer.add_rows("02_matching", pairs=int(len(matched_df)))

    # ── STEP 03 ───────────────────────────────────────────────────────
    try:
        all_pairs, twin_pixels, twin_report, figs03, out03 = timer.run(
            "03_pretrend", lambda: s03.run_twin_test(
                base_dirs=[out02], matched_df=matched_df, proj_df=proj_df, meta=meta))
    except Exception:
        timer.write(run_root)
        raise

    del proj_df
    gc.collect()

    # ── STEP 04 ───────────────────────────────────────────────────────
    # Blocked (RuntimeError) unless matching_valid and twin_test_compliant.
    try:
        bounds_gdf, mon_gdf, fig04, out04, manifest = timer.run(
            "04_lock", lambda: s04.run_reference_area_lock(
                base_dirs=[out03], passed_df=twin_pixels, meta=meta,
                twin_report=twin_report))
        lock_error = None
    except RuntimeError as exc:
        print(f"\n[STOP] Reference Area NOT locked: {exc}")
        out04, manifest, lock_error = None, {}, str(exc)

    match_summary = s04.load_matching_summary([out02]) or {}

    # Aggregate metrics for the 00b comparator
    _ext = meta.get("donor_extent_km", donor_extent_km)
    summary = {
        "donor_extent_km":       _ext,
        "run_id":                meta.get("run_id", ""),
        "donor_n":               int(meta.get("donor_n", 0)),
        "donor_exclusions_applied": meta.get("donor_exclusions_applied"),
        "project_n":             int(meta.get("project_n", 0)),
        "ratio_donor_project":   meta.get("ratio_donor_project", None),
        "ratio_donor_project_area": meta.get("ratio_donor_project_area", None),
        "meets_3x_guideline":    meta.get("meets_3x_guideline", None),
        "meets_3x_guideline_area": meta.get("meets_3x_guideline_area", None),
        "matched_n":             int(len(matched_df)),
        "match_coverage_pct":    match_summary.get("activity_units_retained_pct"),
        "matching_valid":        match_summary.get("matching_valid"),
        "matching_compliance_issues": match_summary.get("compliance_issues"),
        "specification_sha256":  match_summary.get("specification_sha256"),
        "smd_max":               float(smd_df["SMD"].max()) if not smd_df.empty else None,
        "smd_all_passed":        bool(smd_df["passed"].all()) if not smd_df.empty else None,
        "twin_pass_n":           int(len(twin_pixels)),
        "twin_pass_pct":         round(
            len(twin_pixels) / max(1, len(all_pairs)) * 100, 2),
        "twin_aggregate_passed": twin_report.get("aggregate_twin_passed", None),
        "twin_test_compliant":   twin_report.get("twin_test_compliant", None),
        "reference_area_locked": lock_error is None,
        "reference_area_lock_error": lock_error,
        "reference_area_ha":     float(manifest.get("reference_area_definition", {})
                                       .get("total_ha", 0)),
        "reference_area_boundary_ha": (manifest.get("reference_area_boundary") or {}).get("total_ha"),
        "baseline_validity_period": manifest.get("baseline_validity_period"),
        "out01": str(out01),
        "out02": str(out02),
        "out03": str(out03),
        "out04": str(out04) if out04 is not None else "",
    }

    if lock_error is not None or not run_step_05:
        if lock_error is None:
            print(f"\n[STOP] Stopped after Step 04. "
                  f"Step 05 requires the carbon stock change data.")
        summary["timings_file"] = str(timer.write(run_root))
        return {
            "01_extract":        out01,
            "02_matching":       out02,
            "03_twin_test":      out03,
            "04_reference_area": out04,
            "summary":           summary,
        }

    s05 = load_module(
        "05_STARR_baseline_confidence_interval_UNCBSL.py", "s05")
    if outputs_dirname is not None:
        s05.OUTPUTS_DIRNAME = outputs_dirname
    # Step 05 returns 6 values: control_pixels, project_pixels, summary, report, figs, out_dir
    control_pixels, project_pixels, ci_summary, report, fig05, out05 = timer.run(
        "05_baseline", lambda: s05.run_baseline_ci_uncbsl())

    # STARR v1.0 Eq. 3: BR_unadj = ΔC_BSL × A × T(Phase 2 years) × 44/12;
    # BR_crediting = BR_unadj × (1 + UNC_BSL) (Eq. 5, §7.6.1). Absolute tCO2e.
    summary["delta_C_ref_y_tC_ha_yr"]     = ci_summary.get("delta_C_ref_y_tC_ha_yr")
    summary["delta_C_ref_y_raw_tC_ha_yr"] = ci_summary.get("delta_C_ref_y_raw_tC_ha_yr")
    summary["years_in_phase2"]            = ci_summary.get("years_in_phase2")
    summary["BR_unadj_tCO2e"]             = ci_summary.get("BR_unadj_tCO2e")
    summary["BR_crediting_tCO2e"]         = ci_summary.get("BR_crediting_tCO2e")
    summary["project_area_ha"]            = ci_summary.get("project_area_ha_used")
    # UNC_BSL interval (tC/ha/yr): mean ± 0.654 · t95 · SE
    summary["unc_lower_tC_ha_yr"]         = ci_summary.get("unc_lower_tC_ha_yr")
    summary["unc_mean_tC_ha_yr"]          = ci_summary.get("mean_deltaC_control_tC_ha_yr")
    summary["unc_upper_tC_ha_yr"]         = ci_summary.get("unc_upper_tC_ha_yr")
    summary["UNC_BSL"]                    = ci_summary.get("UNC_BSL")
    summary["uncbsl_status"]              = ci_summary.get("uncbsl_status")
    summary["step05_compliance_issues"]   = ci_summary.get("compliance_issues")
    summary["out05"]                      = str(out05)
    summary["timings_file"]               = str(timer.write(run_root))

    return {
        "01_extract":          out01,
        "02_matching":         out02,
        "03_twin_test":        out03,
        "04_reference_area":   out04,
        "05_baseline_CI":      out05,
        "uncbsl_summary":      ci_summary,
        "summary":             summary,
    }


if __name__ == "__main__":
    main(run_step_05=True)
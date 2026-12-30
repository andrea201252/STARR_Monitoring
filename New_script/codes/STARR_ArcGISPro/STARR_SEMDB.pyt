# -*- coding: utf-8 -*-
"""
STARR_SEMDB.pyt — ArcGIS Pro Python Toolbox
GS STARR Track 1 SEMDB — Steps 01–05 (Unadjusted Baseline + UNC_BSL)
Methodology: GS4GG PAA M400-20 STARR v1.0 (23/12/2026).

This is the ArcGIS Pro port of the Colab pipeline. The heavy statistical core
(Step 02 propensity-score matching, Step 03 pre-trend test, Step 05
baseline/UNC_BSL, and the shared pre-registered specification
steps/starr_preregistration.py) is IMPORTED
UNCHANGED from the same step modules used in Colab (folder ./steps), so the
numbers are identical. Only the raster/vector I/O uses GDAL/pyproj (bundled with
ArcGIS Pro) instead of rasterio/geopandas — no extra installation required.

The covariate rasters come from the GEE scripts, which prepare only the donor pool
(host region minus forest at T0). The exclusions of the donor pool and of the Activity
Area are applied here, from dissolved polygon layers. The biomass rasters come from the
stand-alone notebook STARR_Biomass_Monitoring.ipynb or from any other carbon model.

Text of the tooltips and of the step messages: starr_tool_help.py.

STATUS: first ArcGIS build (v0.1) — validate in ArcGIS Pro and report any arcpy
message; the statistical results match the Colab pipeline by construction.
"""

import os
import sys
import json
import importlib.util
import traceback

import arcpy


# ── module loading ──────────────────────────────────────────────────────────
_HERE = os.path.dirname(os.path.abspath(__file__))
_STEPS = os.path.join(_HERE, "steps")
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
sys.modules.pop("starr_tool_help", None)       # see _fresh_imports
from starr_tool_help import STEP_HELP  # noqa: E402

# Groups of fields in the tool dialog. Fields without a group are always visible.
CAT_MATCH = "Matching rules (Step 02)"
CAT_MAP = "Reference Area map (Step 04)"
CAT_DATES = "Baseline: dates and area (Step 05)"
CAT_AGB = "Baseline: biomass rasters (Step 05)"
CAT_ERR = "Baseline: model error and quality checks (Step 05)"


DECIMAL_FIELDS = (                # every field of type GPDouble
    "ra_bandwidth_m", "ra_core_weight_pct", "project_area_ha", "min_monitoring_period_years",
    "biomass_to_carbon_fraction", "root_to_shoot_ratio", "carbon_model_prediction_se",
    "carbon_model_rmse_tC_ha", "carbon_model_bias_tC_ha", "carbon_model_bias_se_tC_ha", "block_size_m",
    "luc_map_overall_accuracy", "ra_cloud_cover_pct")


def _adder(params):
    """add(name, label, datatype, ...) appends a field to params."""
    def add(name, label, dtype, default=None, optional=False, filter_list=None, category=None, multi=False):
        p = arcpy.Parameter(displayName=label, name=name, datatype=dtype,
                            parameterType="Optional" if optional else "Required", direction="Input",
                            multiValue=multi)
        if category:
            p.category = category
        if default is not None:
            p.value = default
        if filter_list is not None:
            p.filter.type = "ValueList"
            p.filter.list = filter_list
        params.append(p)
        return p
    return add


def _step05_params(add, required):
    """Fields of Step 05, the same in the two tools."""
    opt = not required
    add("t0_year", "T0 year (activity start)", "GPLong", 2018, opt, category=CAT_DATES)
    add("previous_monitoring_year", "Previous verification year (empty = T0)", "GPLong", optional=True, category=CAT_DATES)
    add("monitoring_year", "Monitoring year", "GPLong", 2022, opt, category=CAT_DATES)
    add("project_area_ha", "Activity Area, net (ha)", "GPDouble", 15713.91, opt, category=CAT_DATES)
    add("min_monitoring_period_years", "Phase 2 starts in Year", "GPDouble", 4.0, True, category=CAT_DATES)
    add("phase1_exception", "Slow-growth exception (Phase 2 up to Year 9)", "GPBoolean", False, True, category=CAT_DATES)
    add("agb_control_t0", "Biomass, donor pool: first date", "DERasterDataset", optional=opt, category=CAT_AGB)
    add("agb_control_y", "Biomass, donor pool: monitoring year", "DERasterDataset", optional=opt, category=CAT_AGB)
    add("agb_project_t0", "Biomass, Activity Area: first date", "DERasterDataset", optional=opt, category=CAT_AGB)
    add("agb_project_y", "Biomass, Activity Area: monitoring year", "DERasterDataset", optional=opt, category=CAT_AGB)
    add("raster_units", "Unit of the biomass rasters", "GPString", "AGB_Mg_ha", True, ["AGB_Mg_ha", "tC_ha"], CAT_AGB)
    add("biomass_to_carbon_fraction", "Carbon fraction (CF)", "GPDouble", 0.47, True, category=CAT_AGB)
    add("root_to_shoot_ratio", "Root-to-shoot ratio (R)", "GPDouble", 0.4, True, category=CAT_AGB)
    add("carbon_model_prediction_se", "Model error of the mean change (tC/ha/yr)", "GPDouble", optional=True, category=CAT_ERR)
    add("carbon_model_rmse_tC_ha", "or: model RMSE (tC/ha)", "GPDouble", optional=True, category=CAT_ERR)
    add("carbon_model_bias_tC_ha", "Model bias (tC/ha)", "GPDouble", optional=True, category=CAT_ERR)
    add("carbon_model_bias_se_tC_ha", "Standard error of the bias (tC/ha)", "GPDouble", optional=True, category=CAT_ERR)
    add("use_block_ci", "Error by spatial blocks (conservative)", "GPBoolean", True, True, category=CAT_ERR)
    add("block_size_m", "Block size of the error (m)", "GPDouble", 500.0, True, category=CAT_ERR)
    add("luc_map_overall_accuracy", "Land-cover map accuracy (0-1)", "GPDouble", optional=True, category=CAT_ERR)
    add("ra_cloud_cover_pct", "Cloud cover over the Reference Area (%)", "GPDouble", optional=True, category=CAT_ERR)


STEP05_FIELDS = ("t0_year previous_monitoring_year monitoring_year project_area_ha min_monitoring_period_years "
                 "phase1_exception agb_control_t0 agb_control_y agb_project_t0 agb_project_y raster_units "
                 "biomass_to_carbon_fraction root_to_shoot_ratio carbon_model_prediction_se carbon_model_rmse_tC_ha "
                 "carbon_model_bias_tC_ha carbon_model_bias_se_tC_ha use_block_ci block_size_m "
                 "luc_map_overall_accuracy ra_cloud_cover_pct").split()


def _number(text):
    """Number written with a point or a comma. ArcGIS Pro in Italian (French, Spanish...) shows 0,47 and gives the
    script 0.0: the decimals after the comma are lost. The text of the field is always complete."""
    s = str(text).strip().replace("\u00a0", "").replace(" ", "").replace("'", "")
    if "," in s and "." in s:                               # the last one separates the decimals
        s = s.replace("." if s.rfind(",") > s.rfind(".") else ",", "")
    return float(s.replace(",", "."))


def _value(param):
    """Value of a field; decimal numbers are read from the text."""
    if param.name in DECIMAL_FIELDS:
        return _number(param.valueAsText) if param.valueAsText not in (None, "", "#") else None
    return param.value


# Limits outside which a number is certainly a typing error.
NUMBER_LIMITS = {"biomass_to_carbon_fraction": (0.3, 0.6), "root_to_shoot_ratio": (0.0, 3.0), "luc_map_overall_accuracy": (0.0, 1.0),
                 "ra_cloud_cover_pct": (0.0, 100.0), "ra_core_weight_pct": (1.0, 100.0)}


def _check_numbers(p):
    for n, q in p.items():
        try:
            v = _value(q)
        except ValueError:
            q.setErrorMessage(f"'{q.valueAsText}' is not a number.")
            continue
        low, high = NUMBER_LIMITS.get(n, (None, None))
        if v is not None and low is not None and not low <= v <= high:
            q.setErrorMessage(f"{v:g} is not possible here: write a number between {low:g} and {high:g}.")


def _stop_on_wrong_numbers(arcpy, parameters):
    """Same limits when the tool runs; writes in the log the numbers as they were read."""
    read = {q.name: _value(q) for q in parameters if q.name in DECIMAL_FIELDS and q.valueAsText}
    for n, (low, high) in NUMBER_LIMITS.items():
        if n in read and not low <= read[n] <= high:
            raise RuntimeError(f"Field '{n}': read {read[n]:g}, it must be between {low:g} and {high:g}.")
    arcpy.AddMessage("Numbers read: " + "; ".join(f"{n}={v:g}" for n, v in read.items()))


def _check_step05_fields(p):
    """Messages shown next to the fields before the run."""
    t0, prev, year = (p[n].value for n in ("t0_year", "previous_monitoring_year", "monitoring_year"))
    if t0 and year:
        first = prev or t0
        if prev and prev < t0:
            p["previous_monitoring_year"].setErrorMessage("It cannot be before the T0 year.")
        elif year <= first:
            p["monitoring_year"].setErrorMessage(f"It must be after {first}, the first date.")
        elif year - first > 5:
            p["monitoring_year"].setWarningMessage(
                f"{year - first} years after {first}: STARR asks for a verification at least every 5 years (§15.2.1).")
    for n in ("agb_control_t0", "agb_control_y", "agb_project_t0", "agb_project_y"):
        if not p[n].valueAsText:
            p[n].setErrorMessage("Step 05 needs this biomass raster.")
    if not _value(p["project_area_ha"]) or _value(p["project_area_ha"]) <= 0:
        p["project_area_ha"].setErrorMessage("Write the net Activity Area in hectares.")
    limit = 9 if p["phase1_exception"].value else 4
    if _value(p["min_monitoring_period_years"]) and _value(p["min_monitoring_period_years"]) > limit:
        p["min_monitoring_period_years"].setErrorMessage(f"Phase 2 starts at the latest in Year {limit}.")
    _check_numbers(p)
    no_error = not p["carbon_model_prediction_se"].valueAsText and not p["carbon_model_rmse_tC_ha"].valueAsText
    if no_error and not p["diagnostic_run"].value:
        p["carbon_model_prediction_se"].setErrorMessage(
            "Write the model error here, or the RMSE in the next field: STARR requires it in UNC_BSL (A1.5.1).")
    if p["diagnostic_run"].value:
        p["diagnostic_run"].setWarningMessage("Test run: the outputs are marked NON-COMPLIANT.")


def _fresh_imports():
    """ArcGIS Pro keeps one Python open for the whole session: without this, after replacing the tool
    folder a run would mix the new files with the old modules still in memory."""
    for folder in (_HERE, _STEPS):
        while folder in sys.path:
            sys.path.remove(folder)
        sys.path.insert(0, folder)
    own = {f[:-3] for folder in (_HERE, _STEPS) for f in os.listdir(folder) if f.endswith(".py")}
    for name in own:
        sys.modules.pop(name, None)
    importlib.invalidate_caches()


def _load(mod_name, filename, folder=_HERE):
    path = os.path.join(folder, filename)
    if not os.path.exists(path):
        raise RuntimeError(f"Required file not found next to the toolbox: {path}")
    spec = importlib.util.spec_from_file_location(mod_name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Tee:
    """Send every print() from the step modules to BOTH the ArcGIS tool dialog
    (arcpy.AddMessage) and a persistent .log file, line by line."""
    def __init__(self, logfile=None):
        self._buf = ""
        self._fh = logfile
    def write(self, s):
        self._buf += s
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            try:
                arcpy.AddMessage(line)
            except Exception:
                pass
            if self._fh:
                try:
                    self._fh.write(line + "\n"); self._fh.flush()
                except Exception:
                    pass
    def flush(self):
        if self._buf:
            try:
                arcpy.AddMessage(self._buf)
            except Exception:
                pass
            if self._fh:
                try:
                    self._fh.write(self._buf)
                except Exception:
                    pass
            self._buf = ""


def _win_long(path):
    """Windows MAX_PATH (260 char) guard. Deep Google-Drive / shared-drive output
    folders plus a long run id easily exceed 260 characters, which makes
    os.makedirs / file writes fail with WinError 3. On Windows, for a path that
    risks exceeding the limit, return the extended-length form (\\\\?\\ prefix)
    which lifts the 260-char cap; short paths are returned unchanged."""
    if os.name != "nt":
        return path
    p = os.path.abspath(path)
    if p.startswith("\\\\?\\"):
        return p
    if len(p) < 200:            # comfortably short → keep the plain path
        return p
    if p.startswith("\\\\"):    # UNC path \\server\share\...
        return "\\\\?\\UNC\\" + p[2:]
    return "\\\\?\\" + p


def _win_short(path):
    """Strip a \\\\?\\ extended-length prefix. arcpy geoprocessing tools do NOT
    accept extended-length paths, so anything handed to arcpy must be plain."""
    if not path:
        return path
    p = str(path)
    if p.startswith("\\\\?\\UNC\\"):
        return "\\\\" + p[len("\\\\?\\UNC\\"):]
    if p.startswith("\\\\?\\"):
        return p[len("\\\\?\\"):]
    return p


def _open_log(out_dir, name):
    """Create <out_dir>/<name>.log and return an open file handle (or None)."""
    try:
        os.makedirs(out_dir, exist_ok=True)
        import time as _t
        path = os.path.join(out_dir, f"{name}_{_t.strftime('%Y%m%d_%H%M%S')}.log")
        fh = open(path, "w", encoding="utf-8")
        arcpy.AddMessage(f"Log file: {path}")
        return fh
    except Exception as e:
        arcpy.AddWarning(f"Could not create log file: {e}")
        return None


def _install_parquet_fallback():
    """ArcGIS Pro usually ships pyarrow; if not, make DataFrame.to_parquet a safe
    no-op-to-CSV so the pipeline (which writes both parquet and csv) never aborts."""
    try:
        import pyarrow  # noqa: F401
        return "pyarrow"
    except Exception:
        import pandas as pd
        _orig = pd.DataFrame.to_parquet
        def _safe(self, path=None, *a, **k):
            try:
                return _orig(self, path, *a, **k)
            except Exception:
                if path:
                    self.to_csv(str(path).rsplit(".", 1)[0] + ".csv", index=False)
                return None
        pd.DataFrame.to_parquet = _safe
        return "csv_fallback"


# ═════════════════════════════════════════════════════════════════════════════
class Toolbox(object):
    def __init__(self):
        self.label = "STARR SEMDB (GS Track 1)"
        self.alias = "STARR_SEMDB"
        self.tools = [STARRBaselineTool, STARRStep05Tool]


class STARRBaselineTool(object):
    def __init__(self):
        self.label = "STARR SEMDB Baseline (Steps 01-05)"
        self.description = ("GS STARR v1.0 Track 1 SEMDB: covariate extraction, "
                            "pre-registered propensity-score matching, pre-trend "
                            "equivalence test, reference-area lock (10-year Baseline "
                            "Validity Period, SHA-256), and raster-based unadjusted "
                            "baseline with UNC_BSL = 0.654·t·SE/mean.")
        self.canRunInBackground = False

    # ── fields (mirror the Colab §1 form; tooltips in starr_tool_help.py) ──────
    def getParameterInfo(self):
        P = []
        add = _adder(P)
        add("project_name", "Project name", "GPString", "Idiofa_Lobi")
        add("run_id_base", "Run ID", "GPString", "Idiofa_Lobi_2018_STARRv1_v12")
        add("project_raster", "Covariates of the Activity Area (GEE raster)", "DERasterDataset")
        add("donor_raster", "Covariates of the donor pool (GEE raster)", "DERasterDataset")
        add("output_folder", "Output folder", "DEFolder")
        add("donor_exclusions", "Donor exclusions: land to REMOVE (dissolved polygons)", "GPFeatureLayer",
            optional=True, multi=True)
        add("pa_eligible", "Eligible areas of the Activity Area: keep ONLY inside", "GPFeatureLayer", multi=True)
        add("pa_exclusions", "Activity Area exclusions: land to REMOVE (dissolved polygons)", "GPFeatureLayer",
            optional=True, multi=True)
        add("eligible_shapefile", "Eligible donor land: keep ONLY inside (optional)", "GPFeatureLayer", optional=True)
        add("donor_extent_km", "Donor distance from the Activity Area (km)", "GPString", "full", True,
            ["full", "5", "10", "20", "30", "40", "50", "60"])
        add("run_step_05", "Run Step 05 (baseline)", "GPBoolean", True, True)
        add("diagnostic_run", "Test run (NON-COMPLIANT outputs)", "GPBoolean", False, True)
        add("activity_grid_step", "Activity Area: use one pixel every n rows and columns (1 = all)", "GPLong", 1, True,
            category=CAT_MATCH)
        add("k_neighbours", "Reference pixels per Activity Area pixel (k)", "GPLong", 1, True, category=CAT_MATCH)
        add("knn_query_candidates", "Candidates checked per pixel", "GPLong", 150, True, category=CAT_MATCH)
        add("n_donor_sample", "Maximum donor pixels (0 = all)", "GPLong", 800000, True, category=CAT_MATCH)
        add("matching_spec_json", "Matching rules of the project (JSON)", "DEFile", optional=True, category=CAT_MATCH)
        add("registered_spec_json", "Registered matching rules to enforce (JSON)", "DEFile", optional=True, category=CAT_MATCH)
        add("ra_bandwidth_m", "Drawing of the map: smoothing (m)", "GPDouble", 500.0, True, category=CAT_MAP)
        add("ra_core_weight_pct", "Matched pixels in the main zones (%)", "GPDouble", 95.0, True, category=CAT_MAP)
        _step05_params(add, required=False)
        return P

    def isLicensed(self):
        return True

    def updateParameters(self, parameters):
        p = {q.name: q for q in parameters}
        for n in STEP05_FIELDS:                    # T0 is needed also without Step 05
            p[n].enabled = bool(p["run_step_05"].value) or n == "t0_year"
        return

    def updateMessages(self, parameters):
        p = {q.name: q for q in parameters}
        if not p["donor_exclusions"].valueAsText:
            p["donor_exclusions"].setWarningMessage(
                "No layer: the Leakage Monitoring Zone, protected areas and other projects stay in the donor pool. "
                "STARR requires their exclusion (§7.3.4.8, A1.2.2).")
        if p["run_step_05"].value:
            _check_step05_fields(p)
        elif p["diagnostic_run"].value:
            p["diagnostic_run"].setWarningMessage("Test run: the outputs are marked NON-COMPLIANT.")
        return

    # ── main ─────────────────────────────────────────────────────────────────
    def execute(self, parameters, messages):
        p = {q.name: q for q in parameters}

        def val(name):
            return _value(p[name])

        def sval(name):
            v = p[name].valueAsText
            return v if v not in (None, "", "#") else None

        project_name = sval("project_name") or "STARR_project"
        run_id_base = sval("run_id_base") or "run"
        project_raster = sval("project_raster")
        donor_raster = sval("donor_raster")
        out_root = sval("output_folder")
        run_step_05 = bool(val("run_step_05"))

        k_neighbours = int(val("k_neighbours") or 1)
        knn_candidates = int(val("knn_query_candidates") or 150)
        n_donor = int(val("n_donor_sample") or 0)

        t0_year = int(val("t0_year") or 0)
        monitoring_year = int(val("monitoring_year") or 0)
        min_period = float(val("min_monitoring_period_years") or 4.0)
        project_area_ha = float(val("project_area_ha") or 0.0)
        raster_units = sval("raster_units") or "AGB_Mg_ha"

        run_id_full = run_id_base

        # NOTE: the chosen output folder IS the root (no extra 'STARR_outputs'
        # level — that only shortens the path). _win_long lifts the Windows
        # 260-char MAX_PATH limit for deep shared-drive folders + long run ids.
        out_dir = _win_long(os.path.join(out_root, run_id_full))
        d01 = os.path.join(out_dir, "01_extract")
        os.makedirs(d01, exist_ok=True)

        _fresh_imports()

        # logging FIRST (before imports), tee'd to the dialog and a .log file, so
        # even an import error is captured.
        old_stdout = sys.stdout
        logfh = _open_log(out_dir, "STARR_run")
        sys.stdout = _Tee(logfh)
        try:
            arcpy.AddMessage("=" * 64)
            arcpy.AddMessage(f"STARR SEMDB | {project_name} | {run_id_full}")
            arcpy.AddMessage("=" * 64)
            _stop_on_wrong_numbers(arcpy, parameters)
            arcpy.AddMessage("Fields: " + "; ".join(f"{q.name}={q.valueAsText}" for q in parameters if q.valueAsText))

            backend = _install_parquet_fallback()
            arcpy.AddMessage(f"Parquet backend: {backend}")
            _apply_starr_v1_env(val, sval)   # before loading the steps (read at import)
            gio = _load("starr_geo_io", "starr_geo_io.py")
            s02 = _load("s02", "02_STARR_matching_data_weights.py", _STEPS)
            s03 = _load("s03", "03_STARR_twin_test_selection.py", _STEPS)
            s05 = _load("s05", "05_STARR_baseline_confidence_interval_UNCBSL.py", _STEPS)
            srb = _load("srb", "starr_reference_boundary.py", _STEPS)
            excl = _load("starr_exclusions", "starr_exclusions.py", _STEPS)
            chk = _load("starr_check_run", "starr_check_run.py")
            arcpy.AddMessage("Modules loaded (numpy/scipy only).")

            # matching parameters (fresh process — plain attribute set is enough)
            s02.K_NEIGHBOURS = k_neighbours
            s02.KNN_QUERY_CANDIDATES = knn_candidates
            s02.N_DONOR_SAMPLE = (None if n_donor <= 0 else n_donor)

            # ── STEP 01 — covariate extraction (GDAL) ─────────────────────────
            arcpy.AddMessage("\n[STEP 01] " + STEP_HELP["01"])
            donor_layers = _layer_list(p["donor_exclusions"])
            pa_layers = _layer_list(p["pa_exclusions"])
            pa_eligible = _layer_list(p["pa_eligible"])
            # Used only if a covariate raster has no CRS: take it from the exclusion layers.
            _fallback_wkt = next((w for w in (gio.vector_srs_wkt(_catalog_path(arcpy, l))
                                              for l in donor_layers + pa_eligible + pa_layers) if w), None)
            clock = _Clock(arcpy)
            pa_bands = _band_names(arcpy, gio, project_raster)
            donor_bands = _band_names(arcpy, gio, donor_raster)
            s02.prereg.check_bands({f"Activity Area raster ({os.path.basename(project_raster)})": pa_bands,
                                    f"Donor raster ({os.path.basename(donor_raster)})": donor_bands}, t0_year)
            proj, meta = gio.read_pixels(project_raster, fallback_srs_wkt=_fallback_wkt, band_names=pa_bands)
            if proj.empty:
                raise RuntimeError("No valid pixel in the Activity Area raster: check the raster and its band names.")
            meta["run_id"] = run_id_full
            meta["t0_year"] = t0_year
            km = str(sval("donor_extent_km") or "full").lower()
            meta["donor_extent_km"] = "full" if km == "full" else float(km)      # goes in the matching specification
            arcpy.AddMessage(f"  Project pixels : {len(proj):,}")
            clock("Activity Area raster read")

            if km == "full":
                arcpy.AddMessage("  Donor distance : full (the whole donor raster)")
            else:
                arcpy.AddWarning(f"  Donor distance : only within {km} km of the Activity Area. STARR A1.2.2: a distance limit must be "
                                 "justified in the PDD. It is recorded in the matching rules; 'full' needs no justification.")
            # Only the donor pixels in reach are read; the audit bands are not kept in memory.
            donor_wkt, donor_geo = gio.raster_crs(donor_raster, _fallback_wkt)
            pa_x, pa_y = gio.pixel_xy(proj, meta, donor_wkt)
            donor, donor_meta = gio.read_pixels(
                donor_raster, skip_bands=DONOR_BANDS_NOT_KEPT, fallback_srs_wkt=_fallback_wkt, band_names=donor_bands,
                bounds=_donor_bounds(pa_x, pa_y, donor_geo, sval("donor_extent_km")),
                progress=lambda share, n: arcpy.AddMessage(
                    f"    donor raster: {100 * share:.0f} % read, {n:,} valid pixels"))
            if donor.empty:
                raise RuntimeError("No valid pixel in the donor raster: check the raster and its band names.")
            if donor_meta["note"]:
                arcpy.AddMessage(f"  Donor raster: {donor_meta['note']}")
            arcpy.AddMessage(f"  Donor pixels   : {len(donor):,}")
            clock("donor raster read")
            checks = []
            if "mosaic" in donor_meta["note"]:
                checks = chk.mosaic_against_tiles(donor_raster, donor_meta)
                _say_checks(arcpy, checks)
                clock("mosaic compared with the original tiles")
            share = chk.valid_share_by_quarter(donor, donor_meta)
            arcpy.AddMessage("  Valid donor pixels by quarter of the land read: "
                             + ", ".join(f"{q} {v:g} %" for q, v in share.items()))

            veg_years = s02.prereg.add_vegetation_history(proj, t0_year)
            veg_years = s02.prereg.add_vegetation_history(donor, t0_year) and veg_years
            meta["continuous_covariates"] = s02.prereg.table11_continuous(proj.columns)
            meta["vegetation_history_years"] = veg_years
            arcpy.AddMessage("  Matching covariates (Table 11):")
            for line in s02.prereg.describe_table11(proj.columns, veg_years):
                arcpy.AddMessage(f"    {line}")
            if "landcover_fine" in proj.columns and "woody_class" in proj.columns:
                source, problem = s02.prereg.land_cover_of_strata(proj["landcover_fine"], proj["woody_class"])
                if source:
                    arcpy.AddMessage(f"  Land cover of the woody strata: {source}")
                if problem:
                    arcpy.AddWarning("  " + problem)

            pixel_ha = gio.raster_pixel_area_ha_gdal(project_raster)
            if pa_eligible:
                proj = _exclude(arcpy, gio, excl, proj, meta, pa_eligible, project_raster, pixel_ha,
                                d01, "pa_eligible_dissolved", "Activity Area eligible land", keep_inside=True)
                clock("Activity Area eligible land")
            else:
                arcpy.AddWarning("  " + excl.missing_pa_eligible_warning())
            meta["pa_eligible_applied"] = bool(pa_eligible)
            if pa_layers:
                proj = _exclude(arcpy, gio, excl, proj, meta, pa_layers, project_raster, pixel_ha,
                                d01, "pa_exclusions_dissolved", "Activity Area exclusions")
                clock("Activity Area exclusions")
            net_ha = len(proj) * pixel_ha
            meta["pixel_area_ha"] = pixel_ha
            meta["activity_area_net_ha"] = round(net_ha, 4)
            arcpy.AddMessage(f"  Net Activity Area (valid pixels): {net_ha:,.1f} ha")
            if run_step_05 and project_area_ha and abs(net_ha - project_area_ha) > 0.05 * project_area_ha:
                arcpy.AddWarning(f"  'Activity Area, net' is {project_area_ha:,.1f} ha but the valid pixels cover "
                                 f"{net_ha:,.1f} ha: check the field and the exclusions.")

            in_pa = gio.pixels_at(donor, donor_meta, pa_x, pa_y)      # every Activity Area pixel, also the excluded ones
            arcpy.AddMessage(f"  Activity Area pixels removed from the donor pool: {int(in_pa.sum()):,}")
            net_x, net_y = gio.pixel_xy(proj, meta, donor_wkt)
            n_absent = int((~gio.points_in_pixels(donor, donor_meta, net_x, net_y)).sum())
            if n_absent > 0:
                arcpy.AddWarning(
                    f"  {n_absent:,} pixels of the net Activity Area ({n_absent * pixel_ha:,.0f} ha) are not in the donor "
                    "raster: they are forest at T0 or outside the host region. Check them: forest at T0 is not eligible.")
            donor = gio.keep_rows(donor, ~in_pa)
            if donor_layers:
                donor = _exclude(arcpy, gio, excl, donor, donor_meta, donor_layers, donor_raster, pixel_ha,
                                 d01, "donor_exclusions_dissolved", "Donor exclusions")
                clock("donor exclusions")
            else:
                arcpy.AddWarning("  " + excl.missing_donor_exclusions_warning())
            meta["donor_exclusions_applied"] = bool(donor_layers)
            if sval("eligible_shapefile"):
                donor = _exclude(arcpy, gio, excl, donor, donor_meta, [sval("eligible_shapefile")], donor_raster,
                                 pixel_ha, d01, "eligible_dissolved", "Eligible land", keep_inside=True)
                clock("eligible land")

            # The matching uses at most 'Maximum donor pixels': only those get coordinates and ids.
            step = max(1, int(val("activity_grid_step") or 1))
            meta["activity_grid_step"] = step
            proj_all = gio.complete_pixels(proj, meta, "project")
            on_grid = (proj_all["grid_row"] % step == 0) & (proj_all["grid_col"] % step == 0)
            proj_df = proj_all[on_grid].reset_index(drop=True)
            if step > 1:
                arcpy.AddMessage(f"  Analysis units: one pixel every {step} rows and columns, {len(proj_df):,} of {len(proj_all):,} "
                                 "Activity Area pixels. Balance is checked again on all of them at the end.")
            if len(proj_df) < 1000:
                arcpy.AddWarning(f"  Only {len(proj_df):,} analysis units: use a smaller step.")
            rows = s02.select_donor_rows(donor, proj_df.columns, meta)
            donor_df = gio.complete_pixels(donor.iloc[rows], donor_meta, "donor")
            arcpy.AddMessage(f"  Donor pixels in the pool: {len(donor):,}; used by the matching: {len(donor_df):,}")
            clock("Step 01")

            # ── STEP 02 — matching (identical core) ───────────────────────────
            arcpy.AddMessage("\n[STEP 02] " + STEP_HELP["02"])
            d02 = os.path.join(out_dir, "02_matching")
            matched_df, weights, imp_df, smd_df, figs02, out02 = s02.run_matching_step(
                base_dirs=[d01], output_dir=d02,
                proj_df=proj_df, donor_df=donor_df, meta=meta, verbose=True)
            arcpy.AddMessage(f"  Matched pairs : {len(matched_df):,}")
            clock("Step 02")
            if not smd_df.empty:
                arcpy.AddMessage(f"  SMD max      : {round(float(smd_df['SMD'].max()), 4)}")

            # ── STEP 03 — twin / parallel-trends test (identical core) ────────
            arcpy.AddMessage("\n[STEP 03] " + STEP_HELP["03"])
            d03 = os.path.join(out_dir, "03_twin_test")
            all_pairs, twin_pixels, twin_report, figs03, out03 = s03.run_twin_test(
                base_dirs=[out02], output_dir=d03,
                matched_df=matched_df, proj_df=proj_df, meta=meta, verbose=True)
            arcpy.AddMessage(f"  Twin-tested pixels : {len(twin_pixels):,}")
            clock("Step 03")

            # ── STEP 04 — reference-area manifest (LOCK) ──────────────────────
            arcpy.AddMessage("\n[STEP 04] " + STEP_HELP["04"])
            d04 = os.path.join(out_dir, "04_reference_area")
            os.makedirs(d04, exist_ok=True)
            _ms = _read_json(os.path.join(d02, "matching_summary.json"))
            _check_lock_allowed(_ms, twin_report)
            old = _read_json(os.path.join(d04, "reference_area_FINAL_manifest.json")) or {}
            if old.get("lock_status") == "LOCKED":
                arcpy.AddWarning(f"  This run replaces the Reference Area locked on {str(old.get('timestamp_utc'))[:16]}. After the "
                                 "registration never do it: use a new Run ID, or the tool 'Step 05 only'.")
            _write_reference_outputs(arcpy, twin_pixels, d04, meta)
            # The map needs the whole donor pool, not only the pixels used by the matching.
            donor_cells = gio.cell_table(donor, donor_meta,
                                         srb.donor_columns(donor.columns, meta["continuous_covariates"]))
            del donor, donor_df
            boundary_info = _write_reference_boundary(
                arcpy, gio, srb, twin_pixels, donor_cells, proj_all, d04, meta, project_name, run_id_full,
                bandwidth_m=val("ra_bandwidth_m"), core_weight_pct=val("ra_core_weight_pct"))
            manifest = _build_reference_manifest(twin_pixels, meta, project_name, run_id_full,
                                                 matching_summary=_ms, twin_report=twin_report, d04=d04,
                                                 boundary_info=boundary_info)
            with open(os.path.join(d04, "reference_area_FINAL_manifest.json"), "w") as fh:
                json.dump(manifest, fh, indent=2, default=str)
            arcpy.AddMessage(f"  Reference pixels (unique) : "
                             f"{manifest['reference_area_definition'].get('n_unique_pixels')}")
            clock("Step 04")
            area = manifest["reference_area_definition"]
            arcpy.AddMessage(f"  Area of the matched pixels: {area['total_ha'] or 0:,.1f} ha")

            arcpy.AddMessage("\n[CHECK] Independent check: rasters, shapefiles and pairs read again")
            try:
                done = chk.check_run(twin_pixels, proj_all, meta, donor_meta, project_raster, donor_raster, d01, veg_years)
            except Exception as e:                       # the run is complete: say that it was not checked
                done = [("FAIL", f"check not completed: {type(e).__name__}: {e}")]
            _say_checks(arcpy, done)
            chk.write(checks + done, out_dir)
            if _ms.get("compliance_issues"):
                arcpy.AddWarning("  Still to be documented for STARR: " + ", ".join(_ms["compliance_issues"]))
            clock("check")

            # ── STEP 05 — baseline / CI / UNCBSL (identical math, GDAL sampling)
            if run_step_05:
                arcpy.AddMessage("\n[STEP 05] " + STEP_HELP["05"])
                # monkeypatch the samplers → GDAL, keep every downstream number
                s05.sample_raster_values = gio.sample_raster_values
                s05.raster_pixel_area_ha = gio.raster_pixel_area_ha
                s05.PROJECT_NAME = project_name
                s05.RUN_ID = run_id_full
                _r2s = val("root_to_shoot_ratio")
                _cf = val("biomass_to_carbon_fraction")
                if _r2s is not None:
                    s05.ROOT_TO_SHOOT_RATIO = float(_r2s)
                if _cf is not None:
                    s05.BIOMASS_TO_CARBON_FRACTION = float(_cf)
                arcpy.AddMessage(f"  Carbon: CF={s05.BIOMASS_TO_CARBON_FRACTION} R(root:shoot)={s05.ROOT_TO_SHOOT_RATIO}")

                donor_spec = _agb_spec(sval("agb_control_t0"), sval("agb_control_y"), raster_units)
                project_spec = _agb_spec(sval("agb_project_t0"), sval("agb_project_y"), raster_units)
                d05 = os.path.join(out_dir, "05_baseline_CI_UNCBSL")
                _cv, _pv, summ, report, _figs, _od = s05.run_baseline_ci_uncbsl_from_rasters(
                    base_dirs=[out_dir], output_dir=d05,
                    donor_raster_spec=donor_spec, project_raster_spec=project_spec,
                    twin_df=twin_pixels, project_df=None,
                    project_area_ha=project_area_ha,
                    manifest=manifest,
                    t0_year=t0_year, monitoring_year=monitoring_year,
                    min_monitoring_period_years=min_period,
                    use_conservative_block_ci=bool(val("use_block_ci")),
                    spatial_block_size_m=float(val("block_size_m") or 500.0),
                    project_name=project_name, run_id=run_id_full, verbose=True,
                    **_step05_v1_kwargs(val))
                summ = summ if isinstance(summ, dict) else {}
                arcpy.AddMessage("  --- Unadjusted baseline ---")
                for kk in ("delta_C_ref_y_raw_tC_ha_yr", "delta_C_ref_y_tC_ha_yr", "uncbsl_fraction",
                           "years_in_phase2", "BR_unadj_tCO2e", "BR_crediting_tCO2e",
                           "mean_deltaC_project_weighted_tC_ha_yr", "compliance_issues"):
                    if kk in summ:
                        arcpy.AddMessage(f"    {kk}: {summ[kk]}")
                _bs = report.get("biomass_statistics", {}) if isinstance(report, dict) else {}
                if _bs:
                    _u = _bs.get('source_units', '')
                    arcpy.AddMessage(f"  --- stock mean [biomass {_u} | tC/ha | tCO2e/ha] (n) ---")
                    for _lab, _k in [("project T0", "project_t0"), ("project Ty", "project_monitoring"),
                                     ("donor   T0", "donor_t0"), ("donor   Ty", "donor_monitoring")]:
                        _g = _bs.get(_k, {})
                        if _g.get("n"):
                            _b = _g.get("biomass", {}).get("mean")
                            _c = _g.get("carbon_tC_ha", {}).get("mean")
                            _o = _g.get("co2e_tCO2e_ha", {}).get("mean")
                            arcpy.AddMessage(f"    {_lab}: {_b:.2f} | {_c:.2f} | {_o:.2f} (n={_g['n']:,})")

            arcpy.AddMessage("\nDONE. Outputs in: " + out_dir)
        except Exception as e:
            try: sys.stdout.flush()
            except Exception: pass
            sys.stdout = old_stdout
            arcpy.AddError("STARR tool failed: " + str(e))
            arcpy.AddError(traceback.format_exc())
            raise
        finally:
            try: sys.stdout.flush()
            except Exception: pass
            sys.stdout = old_stdout
            try:
                if logfh: logfh.close()
            except Exception: pass
        return


# ═════════════════════════════════════════════════════════════════════════════
class STARRStep05Tool(object):
    """Re-run ONLY Step 05 (baseline / CI / UNCBSL) on an existing run, without
    redoing the matching. Reads twin_tested_pixels (Step 03) and the reference
    manifest (Step 04) from the run folder and samples the AGB rasters."""

    def __init__(self):
        self.label = "STARR — Step 05 only (baseline / UNC_BSL)"
        self.description = ("Recompute the raster-based unadjusted baseline and "
                            "UNC_BSL for an existing locked run at a new verification "
                            "(reuses Steps 03/04 outputs; no re-matching; re-checks "
                            "the Reference Area hashes).")
        self.canRunInBackground = False

    def getParameterInfo(self):
        P = []
        add = _adder(P)
        add("run_folder", "Folder of the locked run", "DEFolder")
        add("project_name", "Project name", "GPString", "Idiofa_Lobi")
        add("run_id", "Run ID", "GPString", "run")
        add("diagnostic_run", "Test run (NON-COMPLIANT outputs)", "GPBoolean", False, True)
        _step05_params(add, required=True)
        return P

    def isLicensed(self):
        return True

    def updateParameters(self, parameters):
        return

    def updateMessages(self, parameters):
        p = {q.name: q for q in parameters}
        folder = p["run_folder"].valueAsText
        if folder and not all(os.path.isdir(os.path.join(folder, d)) for d in ("03_twin_test", "04_reference_area")):
            p["run_folder"].setErrorMessage("This folder has no 03_twin_test and 04_reference_area: choose a locked run.")
        _check_step05_fields(p)
        return

    def execute(self, parameters, messages):
        p = {q.name: q for q in parameters}

        def val(n):
            return _value(p[n])

        def sval(n):
            v = p[n].valueAsText
            return v if v not in (None, "", "#") else None

        run_folder = sval("run_folder")
        project_name = sval("project_name") or "STARR_project"
        run_id = sval("run_id") or "run"
        t0_year = int(val("t0_year") or 0)
        monitoring_year = int(val("monitoring_year") or 0)
        min_period = float(val("min_monitoring_period_years") or 4.0)
        project_area_ha = float(val("project_area_ha") or 0.0)
        raster_units = sval("raster_units") or "AGB_Mg_ha"

        _fresh_imports()
        run_folder = _win_long(run_folder)
        d05 = os.path.join(run_folder, "05_baseline_CI_UNCBSL")

        old_stdout = sys.stdout
        logfh = _open_log(d05, "STARR_step05")
        sys.stdout = _Tee(logfh)
        try:
            arcpy.AddMessage("=" * 64)
            arcpy.AddMessage(f"STARR — Step 05 only | {project_name} | {run_id}")
            arcpy.AddMessage("=" * 64)
            _stop_on_wrong_numbers(arcpy, parameters)
            locked = _read_json(os.path.join(run_folder, "04_reference_area", "reference_area_FINAL_manifest.json")) or {}
            start = (locked.get("baseline_validity_period") or {}).get("start_year")
            if start and int(start) != t0_year:
                raise RuntimeError(f"'T0 year' is {t0_year}, but the locked run starts in {start}: with another year the years in Phase 2 "
                                   "are wrong. Write the start year of the locked run.")
            net = locked.get("activity_area_net_ha")
            if net and abs(net - project_area_ha) > 0.01 * net:
                arcpy.AddWarning(f"  'Activity Area, net' is {project_area_ha:,.1f} ha, but Step 01 found {net:,.1f} ha: check the field.")
            if val("carbon_model_prediction_se") is None:
                arcpy.AddWarning("  'Model error of the mean change' is empty: the error is approximated from the RMSE and is usually too "
                                 "small. Write the value of values_for_step05.json (Model prediction SE of the mean rate).")
            backend = _install_parquet_fallback()
            arcpy.AddMessage(f"Parquet backend: {backend}")
            gio = _load("starr_geo_io", "starr_geo_io.py")
            _apply_starr_v1_env(val, sval, matching=False)
            s05 = _load("s05", "05_STARR_baseline_confidence_interval_UNCBSL.py", _STEPS)

            s05.sample_raster_values = gio.sample_raster_values
            s05.raster_pixel_area_ha = gio.raster_pixel_area_ha
            s05.PROJECT_NAME = project_name
            s05.RUN_ID = run_id
            _r2s = val("root_to_shoot_ratio")
            _cf = val("biomass_to_carbon_fraction")
            if _r2s is not None:
                s05.ROOT_TO_SHOOT_RATIO = float(_r2s)
            if _cf is not None:
                s05.BIOMASS_TO_CARBON_FRACTION = float(_cf)
            arcpy.AddMessage(f"  Carbon: CF={s05.BIOMASS_TO_CARBON_FRACTION} R(root:shoot)={s05.ROOT_TO_SHOOT_RATIO}")

            arcpy.AddMessage("\n[STEP 05] " + STEP_HELP["05"])
            donor_spec = _agb_spec(sval("agb_control_t0"), sval("agb_control_y"), raster_units)
            project_spec = _agb_spec(sval("agb_project_t0"), sval("agb_project_y"), raster_units)
            d05 = os.path.join(run_folder, "05_baseline_CI_UNCBSL")
            _cv, _pv, summ, report, _figs, _od = s05.run_baseline_ci_uncbsl_from_rasters(
                base_dirs=[run_folder], output_dir=d05,
                donor_raster_spec=donor_spec, project_raster_spec=project_spec,
                twin_df=None, project_df=None,          # reloaded from 03_twin_test
                manifest=None,                          # reloaded from 04_reference_area
                project_area_ha=project_area_ha,
                t0_year=t0_year, monitoring_year=monitoring_year,
                min_monitoring_period_years=min_period,
                use_conservative_block_ci=bool(val("use_block_ci")),
                spatial_block_size_m=float(val("block_size_m") or 500.0),
                project_name=project_name, run_id=run_id, verbose=True,
                **_step05_v1_kwargs(val))
            summ = summ if isinstance(summ, dict) else {}
            for kk in ("delta_C_ref_y_raw_tC_ha_yr", "delta_C_ref_y_tC_ha_yr", "uncbsl_fraction",
                       "years_in_phase2", "BR_unadj_tCO2e", "BR_crediting_tCO2e",
                       "mean_deltaC_project_weighted_tC_ha_yr", "compliance_issues"):
                if kk in summ:
                    arcpy.AddMessage(f"    {kk}: {summ[kk]}")
            _bs = report.get("biomass_statistics", {}) if isinstance(report, dict) else {}
            if _bs:
                _u = _bs.get('source_units', '')
                arcpy.AddMessage(f"  --- stock mean [biomass {_u} | tC/ha | tCO2e/ha] (n) ---")
                for _lab, _k in [("project T0", "project_t0"), ("project Ty", "project_monitoring"),
                                 ("donor   T0", "donor_t0"), ("donor   Ty", "donor_monitoring")]:
                    _g = _bs.get(_k, {})
                    if _g.get("n"):
                        _b = _g.get("biomass", {}).get("mean")
                        _c = _g.get("carbon_tC_ha", {}).get("mean")
                        _o = _g.get("co2e_tCO2e_ha", {}).get("mean")
                        arcpy.AddMessage(f"    {_lab}: {_b:.2f} | {_c:.2f} | {_o:.2f} (n={_g['n']:,})")
            arcpy.AddMessage("\nDONE. Outputs in: " + d05)
        except Exception as e:
            try: sys.stdout.flush()
            except Exception: pass
            sys.stdout = old_stdout
            arcpy.AddError("STARR Step 05 tool failed: " + str(e))
            arcpy.AddError(traceback.format_exc())
            raise
        finally:
            try: sys.stdout.flush()
            except Exception: pass
            sys.stdout = old_stdout
            try:
                if logfh: logfh.close()
            except Exception: pass
        return


# ── helpers (arcpy / gdal) ───────────────────────────────────────────────────
def _agb_spec(t0_path, y_path, units):
    return {
        "delta_raster": None, "stock_raster": None,
        "stock_t0_raster": t0_path, "stock_y_raster": y_path,
        "stock_t0_band": 1, "stock_y_band": 1,
        "stock_t0_band_name": None, "stock_y_band_name": None,
        "units": units,
    }


def _apply_starr_v1_env(val, sval, matching=True):
    def _opt(name):
        try:
            return sval(name)
        except Exception:
            return None
    try:
        diag = bool(val("diagnostic_run"))
    except Exception:
        diag = False
    os.environ["STARR_DIAGNOSTIC_RUN"] = "1" if diag else "0"
    if matching:
        for env, name in (("STARR_SPEC_PATH", "matching_spec_json"),
                          ("STARR_REGISTERED_SPEC", "registered_spec_json")):
            v = _opt(name)
            if v:
                os.environ[env] = v
            else:
                os.environ.pop(env, None)


def _step05_v1_kwargs(val):
    def _v(name):
        try:
            return val(name)
        except Exception:
            return None
    cm = {}
    for key, name in (("rmse_tC_ha", "carbon_model_rmse_tC_ha"),
                      ("prediction_se_rate_tC_ha_yr", "carbon_model_prediction_se"),
                      ("bias_tC_ha", "carbon_model_bias_tC_ha"),
                      ("bias_se_tC_ha", "carbon_model_bias_se_tC_ha")):
        v = _v(name)
        if v is not None:
            cm[key] = float(v)
    prev = _v("previous_monitoring_year")
    return {
        "previous_monitoring_year": int(prev) if prev else None,
        "phase1_exception": bool(_v("phase1_exception") or False),
        "carbon_model": cm,
        "luc_map_overall_accuracy": _v("luc_map_overall_accuracy"),
        "reference_area_cloud_cover_pct": _v("ra_cloud_cover_pct"),
    }


def _read_json(path):
    try:
        with open(path, encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return None


def _check_lock_allowed(matching_summary, twin_report):
    """STARR v1.0: lock only a valid match that passed the pre-trend test (no override)."""
    if not matching_summary or matching_summary.get("matching_valid") is not True:
        raise RuntimeError(
            "STEP 04 blocked: Step 02 match INVALID under the pre-registered specification "
            f"(SMD_max={None if not matching_summary else matching_summary.get('SMD_max')}, "
            f"NDVI equivalence={None if not matching_summary else matching_summary.get('pre_activity_vegetation_equivalent')}). "
            "STARR §7.3.4.7 / A1.3.3: revise the pre-registered design or declare Track 1 unsuitable.")
    if not twin_report or twin_report.get("twin_test_compliant") is not True:
        raise RuntimeError(
            "STEP 04 blocked: the pre-registered pre-trend test did not pass (STARR §7.3.4.10, A1.3.5). "
            "Selecting a more favourable subset of pairs is not permitted.")


def _build_reference_manifest(twin_pixels, meta, project_name, run_id,
                              matching_summary=None, twin_report=None, d04=None,
                              boundary_info=None):
    import hashlib
    from datetime import datetime, timezone
    n_unique = None
    if {"ref_lon", "ref_lat"}.issubset(twin_pixels.columns):
        n_unique = int(twin_pixels[["ref_lon", "ref_lat"]].drop_duplicates().shape[0])
    px_ha = meta.get("pixel_area_ha")
    total_ha = (float(n_unique) * float(px_ha)) if (n_unique and px_ha) else None
    sha = {}
    if d04 and os.path.isdir(d04):
        for f in sorted(os.listdir(d04)):
            fp = os.path.join(d04, f)
            if os.path.isfile(fp) and not f.endswith("_manifest.json") and not f.endswith(".log"):
                h = hashlib.sha256()
                with open(fp, "rb") as fh:
                    for chunk in iter(lambda: fh.read(65536), b""):
                        h.update(chunk)
                sha[f] = h.hexdigest()
    start = meta.get("t0_year")
    ms = matching_summary or {}
    return {
        "project_name": project_name,
        "run_id": run_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "methodology": "GS4GG PAA M400-20 STARR v1.0 — Track 1 SEMDB",
        "lock_status": "LOCKED",
        "area_source": "matched_reference_pixels_passing_pretrend_test",
        "reference_area_definition": {
            "n_unique_pixels": n_unique,
            "pixel_area_ha": px_ha,
            "total_ha": total_ha,
            "validity_years": 10,
        },
        "reference_area_boundary": boundary_info,
        "baseline_validity_period": {
            "baseline_validity_years": 10,
            "start_year": int(start) if start else None,
            "end_year": int(start) + 10 if start else None,
        },
        "matching_specification_sha256": ms.get("specification_sha256"),
        "matching_valid": ms.get("matching_valid"),
        "compliance_issues": ms.get("compliance_issues"),
        "activity_area_net_ha": meta.get("activity_area_net_ha"),
        "twin_test_compliant": (twin_report or {}).get("twin_test_compliant"),
        "files_sha256": sha,
    }


def _uniq_xy(lon, lat, decimals=6):
    """Unique finite (lon, lat) pairs (dedup reused donors / K:1 duplicates)."""
    import numpy as _np
    lon = _np.asarray(lon, float); lat = _np.asarray(lat, float)
    m = _np.isfinite(lon) & _np.isfinite(lat)
    lon, lat = lon[m], lat[m]
    if lon.size == 0:
        return lon, lat
    key = _np.round(lon, decimals).astype("float64") + 1j * _np.round(lat, decimals).astype("float64")
    _, idx = _np.unique(key, return_index=True)
    idx.sort()
    return lon[idx], lat[idx]


def _move_shp_from_temp(arcpy, tmpd, name, out_dir):
    """Move a shapefile's real sidecars from a short temp dir to out_dir (which
    may be a \\\\?\\ long path). Skips arcpy's transient .lock files. Returns the
    number of files moved."""
    import shutil as _sh, glob as _glob
    moved = 0
    for f in _glob.glob(os.path.join(tmpd, name + ".*")):
        if ".lock" in os.path.basename(f).lower():
            continue
        dest = os.path.join(out_dir, os.path.basename(f))
        try:
            if os.path.exists(dest):
                os.remove(dest)
            _sh.move(f, dest)
            moved += 1
        except Exception as _me:
            arcpy.AddWarning(f"    (skipped sidecar {os.path.basename(f)}: {_me})")
    return moved


def _write_point_shp(arcpy, lon, lat, out_dir, name):
    """POINT shapefile in EPSG:4326 (short temp + move to out_dir)."""
    import tempfile as _tf, shutil as _sh
    tmpd = _tf.mkdtemp(prefix="starr_shp_")
    try:
        sr = arcpy.SpatialReference(4326)
        arcpy.management.CreateFeatureclass(tmpd, name + ".shp", "POINT", spatial_reference=sr)
        with arcpy.da.InsertCursor(os.path.join(tmpd, name + ".shp"), ["SHAPE@XY"]) as cur:
            for x, y in zip(lon, lat):
                cur.insertRow([(float(x), float(y))])
        del cur
        try:
            arcpy.management.ClearWorkspaceCache()
        except Exception:
            pass
        n = _move_shp_from_temp(arcpy, tmpd, name, out_dir)
        arcpy.AddMessage(f"  {name}.shp written ({len(lon):,} points)" if n
                         else f"  {name}.shp NOT written; use the CSV.")
    except Exception as e:
        arcpy.AddWarning(f"{name}.shp not written ({e}).")
    finally:
        _sh.rmtree(tmpd, ignore_errors=True)


def _write_grid_shp(arcpy, lon, lat, hlon, hlat, out_dir, name):
    """POLYGON grid (one square cell per pixel, ±half-pixel) in EPSG:4326."""
    import tempfile as _tf, shutil as _sh
    tmpd = _tf.mkdtemp(prefix="starr_shp_")
    try:
        sr = arcpy.SpatialReference(4326)
        arcpy.management.CreateFeatureclass(tmpd, name + ".shp", "POLYGON", spatial_reference=sr)
        with arcpy.da.InsertCursor(os.path.join(tmpd, name + ".shp"), ["SHAPE@"]) as cur:
            for x, y in zip(lon, lat):
                x = float(x); y = float(y)
                arr = arcpy.Array([
                    arcpy.Point(x - hlon, y - hlat), arcpy.Point(x + hlon, y - hlat),
                    arcpy.Point(x + hlon, y + hlat), arcpy.Point(x - hlon, y + hlat),
                    arcpy.Point(x - hlon, y - hlat)])
                cur.insertRow([arcpy.Polygon(arr, sr)])
        del cur
        try:
            arcpy.management.ClearWorkspaceCache()
        except Exception:
            pass
        n = _move_shp_from_temp(arcpy, tmpd, name, out_dir)
        arcpy.AddMessage(f"  {name}.shp written ({len(lon):,} cells)" if n
                         else f"  {name}.shp NOT written.")
    except Exception as e:
        arcpy.AddWarning(f"{name}.shp not written ({e}).")
    finally:
        _sh.rmtree(tmpd, ignore_errors=True)


def _half_pixel_deg(meta, ref_lat):
    """Half a pixel expressed in degrees (lon, lat) from the raster pixel size."""
    import numpy as _np
    px = float(meta.get("pixel_size") or 0.0)
    if px <= 0:
        return 0.00013, 0.00013            # ~15 m fallback
    if bool(meta.get("raster_is_geographic")):
        return px / 2.0, px / 2.0          # already degrees
    half_m = px / 2.0                       # projected (metres)
    lat0 = float(ref_lat) if _np.isfinite(ref_lat) else 0.0
    hlat = half_m / 111320.0
    hlon = half_m / (111320.0 * max(0.1, _np.cos(_np.deg2rad(lat0))))
    return hlon, hlat


def _write_reference_outputs(arcpy, df, out_dir, meta):
    """Write reference AND project (PA) outputs: points + pixel grids (as
    EPSG:4326 shapefiles) plus CSV fallbacks. Pixels are de-duplicated (reused
    donors / K:1 repeats collapse to unique cells)."""
    import numpy as _np
    # ---- CSVs (always reliable) ----
    if {"ref_lon", "ref_lat"}.issubset(df.columns):
        keep = [c for c in ("ref_lon", "ref_lat", "proj_lon", "proj_lat",
                            "ref_texture", "proj_texture", "match_distance") if c in df.columns]
        try:
            df[keep].to_csv(os.path.join(out_dir, "reference_points.csv"), index=False)
        except Exception as e:
            arcpy.AddWarning(f"Could not write reference_points.csv: {e}")
    if {"proj_lon", "proj_lat"}.issubset(df.columns):
        try:
            df[[c for c in ("proj_lon", "proj_lat", "proj_texture") if c in df.columns]].to_csv(
                os.path.join(out_dir, "project_points.csv"), index=False)
        except Exception as e:
            arcpy.AddWarning(f"Could not write project_points.csv: {e}")

    mean_lat = float(_np.nanmean(df["ref_lat"])) if "ref_lat" in df.columns else 0.0
    hlon, hlat = _half_pixel_deg(meta, mean_lat)

    # ---- Reference (donor/control) points + grid ----
    if {"ref_lon", "ref_lat"}.issubset(df.columns):
        rlon, rlat = _uniq_xy(df["ref_lon"], df["ref_lat"])
        if rlon.size:
            _write_point_shp(arcpy, rlon, rlat, out_dir, "reference_points")
            _write_grid_shp(arcpy, rlon, rlat, hlon, hlat, out_dir, "reference_grid")
    # ---- Project (PA) points + grid ----
    if {"proj_lon", "proj_lat"}.issubset(df.columns):
        plon, plat = _uniq_xy(df["proj_lon"], df["proj_lat"])
        if plon.size:
            _write_point_shp(arcpy, plon, plat, out_dir, "project_points")
            _write_grid_shp(arcpy, plon, plat, hlon, hlat, out_dir, "project_grid")


def _write_reference_boundary(arcpy, gio, srb, df, donor_df, proj_df, out_dir, meta,
                              project_name, run_id, bandwidth_m=None, core_weight_pct=None):
    """Reference Area as ONE delimited area (same core as the Colab Step 04):
    reference_area_BOUNDARY.shp, _zones.shp, _classes.tif, map and CSV tables."""
    import tempfile as _tf, shutil as _sh
    res = srb.build_boundary(
        df, donor_df, proj_df, geographic=bool(meta.get("raster_is_geographic")),
        continuous=meta.get("continuous_covariates") or [],
        bandwidth_m=(float(bandwidth_m) if bandwidth_m else None),
        core_weight_pct=(float(core_weight_pct) if core_weight_pct else None))
    srb.print_summary(res)
    info = res["info"]
    info["leakage_monitoring_zone"] = (
        "donor exclusion layer applied in Step 01: confirm in the PDD that it holds the Leakage Monitoring Zone"
        if meta.get("donor_exclusions_applied") else
        "no donor exclusion layer in Step 01: the Leakage Monitoring Zone is still in the donor pool (A1.2.2)")
    start = meta.get("t0_year")
    # Field names within the 10 characters of a shapefile.
    attrs = {"project": project_name, "run_id": run_id, "area_ha": info["total_ha"],
             "matched_ha": info["matched_ha"], "unmatch_ha": info["unmatched_ha"],
             "match_pct": info["matched_share_pct"], "n_matched": info["n_matched_pixels"],
             "n_core": info["n_zones_core"], "n_isolated": info["n_zones_isolated"],
             "bandw_m": info["bandwidth_m"], "core_pct": info["core_weight_pct"],
             "valid_from": int(start) if start else -1, "valid_to": int(start) + 10 if start else -1,
             "status": "LOCKED"}
    tmpd = _tf.mkdtemp(prefix="starr_shp_")     # short path, then move (Windows long paths)
    try:
        gio.write_boundary_files(res, meta["crs"], attrs, tmpd)
        for name in ("reference_area_BOUNDARY", "reference_area_BOUNDARY_zones",
                     "reference_area_BOUNDARY_classes"):
            if not _move_shp_from_temp(arcpy, tmpd, name, out_dir):
                raise RuntimeError(f"{name} could not be written to {out_dir}")
    finally:
        _sh.rmtree(tmpd, ignore_errors=True)
    srb.write_tables(res, out_dir)
    try:
        import matplotlib.pyplot as _plt
        _plt.close(srb.plot_map(res, donor_df, proj_df,
                                os.path.join(out_dir, "reference_area_BOUNDARY_map.png")))
    except Exception as e:
        arcpy.AddWarning(f"Reference Area map not drawn ({e}).")
    arcpy.AddMessage(f"  reference_area_BOUNDARY.shp written ({info['total_ha']:,.1f} ha)")
    return info


# Bands of the GEE export that no step uses for the donor pool (their nodata still removes the pixel).
DONOR_BANDS_NOT_KEPT = ("is_project", "is_donor", "NDVI_t0", "NDVI_slope_5yr", "ndvi_valid_years", "pixel_area_ha",
                        "landcover_fine", "chm_mean_m", "WRB2_CODE")


def _band_names(arcpy, gio, path):
    """Band names of a raster. When GDAL finds none in the file, those shown by ArcGIS."""
    names = gio.raster_band_names(path)
    if any(n.lower().startswith("band") for n in names):
        try:
            shown = [str(n).strip() for n in arcpy.Raster(path).bandNames]
        except Exception:
            shown = []
        if len(shown) == len(names) and not any(n.lower().startswith("band") for n in shown):
            return shown
    return names


def _say_checks(arcpy, checks):
    for level, text in checks:
        (arcpy.AddWarning if level == "FAIL" else arcpy.AddMessage)(f"  {level:<5s}{text}")


class _Clock:
    """Writes how long each part took, so that a slow one is visible in the messages and in the log."""

    def __init__(self, arcpy):
        import time
        self._now, self._say = time.time, arcpy.AddMessage
        self._start = self._last = time.time()

    def __call__(self, what):
        now = self._now()
        self._say(f"  [time] {what}: {(now - self._last) / 60:.1f} min (total {(now - self._start) / 60:.1f} min)")
        self._last = now


def _donor_bounds(x, y, geographic, extent_km):
    """Box around the Activity Area, extent_km wider on each side; None = the whole donor raster."""
    import numpy as np
    if not extent_km or str(extent_km).lower() == "full":
        return None
    dx = dy = float(extent_km) * 1000.0
    if geographic:
        dy = float(extent_km) / 111.0
        dx = dy / max(0.1, np.cos(np.deg2rad(float(np.mean(y)))))
    return float(x.min() - dx), float(y.min() - dy), float(x.max() + dx), float(y.max() + dy)


def _layer_list(param):
    """Layers of a multi-value field (paths with spaces come between quotes)."""
    text = param.valueAsText
    return [t.strip().strip("'\"") for t in text.split(";") if t.strip()] if text else []


def _catalog_path(arcpy, layer):
    try:
        return arcpy.Describe(layer).catalogPath
    except Exception:
        return layer


def _dissolve_layers(arcpy, layers, raster, wkt, out_shp, group):
    """One dissolved polygon shapefile, in the CRS of the raster, from one or more layers."""
    import time
    start = time.time()
    sr = arcpy.Describe(raster).spatialReference
    if sr is None or sr.name in ("", "Unknown"):
        sr = arcpy.SpatialReference()
        sr.loadFromString(wkt)
    parts = []
    with arcpy.EnvManager(outputCoordinateSystem=sr, overwriteOutput=True, addOutputsToMap=False):
        for i, layer in enumerate(layers):
            d = arcpy.Describe(layer)
            if d.shapeType != "Polygon":
                raise RuntimeError(f"{group}: '{layer}' is not a polygon layer ({d.shapeType}).")
            if d.spatialReference.name in ("", "Unknown"):
                raise RuntimeError(f"{group}: '{layer}' has no coordinate system. Set it with Define Projection.")
            copy = f"memory/starr_excl_{i}"
            arcpy.management.CopyFeatures(layer, copy)
            arcpy.management.RepairGeometry(copy, "DELETE_NULL")
            parts.append(copy)
            arcpy.AddMessage(f"  {group}: {layer}")
        merged = parts[0]
        if len(parts) > 1:
            merged = "memory/starr_excl_merged"
            arcpy.management.Merge(parts, merged)
            parts.append(merged)
        read_min = (time.time() - start) / 60
        if int(str(arcpy.management.GetCount(merged)[0])) == 1:       # already dissolved
            arcpy.management.CopyFeatures(merged, out_shp)
        else:
            arcpy.management.Dissolve(merged, out_shp, multi_part="MULTI_PART")
    total = (time.time() - start) / 60
    if total > 1:
        arcpy.AddMessage(f"  {group}: layers read and repaired in {read_min:.1f} min, dissolved in {total - read_min:.1f} min. "
                         f"Next time load {os.path.basename(out_shp)} from the folder 01_extract: it is much faster.")
    for f in parts:
        arcpy.management.Delete(f)


def _exclude(arcpy, gio, excl, df, meta, layers, raster, pixel_ha, out_dir, name, group, keep_inside=False):
    """Remove the pixels inside the dissolved layers (or keep only them, for the eligible land).
    df, meta: result of gio.read_pixels for `raster`."""
    import shutil as _sh, tempfile as _tf
    tmpd = _tf.mkdtemp(prefix="starr_shp_")            # short path, then move (Windows long paths)
    try:
        shp = os.path.join(tmpd, name + ".shp")
        _dissolve_layers(arcpy, layers, raster, meta["crs"], shp, group)
        gt = meta["geotransform"]
        mask = gio.burn_polygons(shp, gt[0], gt[3], meta["pixel_size"], *meta["shape"])
        inside = mask[df["grid_row"].to_numpy(), df["grid_col"].to_numpy()] > 0
        del mask
        if keep_inside:
            arcpy.AddMessage(f"  {group}: {int(inside.sum()):,} of {len(df):,} pixels kept "
                             f"({100 * inside.mean():.1f} %, {int(inside.sum()) * pixel_ha:,.0f} ha)")
            if not inside.any():
                raise RuntimeError(f"{group}: no pixel is inside the layer. Check it.")
            out = gio.keep_rows(df, inside)
        else:
            audit = excl.removal_audit(len(df), int(inside.sum()), group, meta["pixel_size"], pixel_ha)
            out = gio.keep_rows(df, ~inside)
            for w in audit["warnings"]:
                arcpy.AddWarning("  " + w)
        _move_shp_from_temp(arcpy, tmpd, name, out_dir)
    finally:
        _sh.rmtree(tmpd, ignore_errors=True)
    return out

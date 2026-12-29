# STARR SEMDB — ArcGIS Pro Python Toolbox

ArcGIS Pro port of the GS STARR Track 1 SEMDB pipeline, aligned to the final
methodology **GS4GG PAA M400-20 STARR v1.0 (published 23/12/2026)** (Steps 01–05:
covariate extraction → pre-registered propensity-score matching → pre-trend
equivalence test → reference-area lock (10-year Baseline Validity Period, SHA-256)
→ unadjusted baseline + UNC_BSL).

## STARR v1.0 in one table

| Requirement | Where |
|---|---|
| Pre-registered matching spec, frozen with SHA-256; spec search refused (§7.3.3(d), A1.2) | `steps/starr_preregistration.py`, `02_matching/matching_specification.json`, tool fields *Matching specification JSON* / *Registered …* |
| Propensity-score matching, caliper on logit PS (§7.3.4.5, A1.3.2, footnote 3) | Step 02 |
| Exact texture, tenure (mandatory), ecoregion; elevation ±200 m, slope ±10° (Table 11) | Step 02 |
| SMD < 0.10 for every continuous covariate incl. mean annual precipitation (§7.3.4.7) | Step 02 `SMD_table.csv` |
| Pre-activity NDVI equivalence (TOST, pre-registered margin) (Table 11) | Step 02 `pre_activity_vegetation_equivalence.json` |
| Pre-trend slope-equivalence + placebo, no pair trimming (§7.3.4.10, A1.3.5) | Step 03 `twin_test_report.json` |
| Lock only valid matches; 10-yr validity; hashes (§7.3.3, §15.7.3) | Step 04 manifest; Step 05 re-checks hashes |
| ΔC_ref = matching-weighted mean; SE with model error; UNC_BSL = 0.654·t·SE/mean; negative → 0; Phase 1 = 0 (A1.5, Eq. 1-5, Table 12) | Step 05 |
| DAF once on net removals (Eq. 21) | Step 05 report, `pm_handoff_crediting` |

## Why the results are identical to the Colab version

The statistical core is **the same code**. This package reuses, unchanged, the
Colab step modules:

- `steps/starr_preregistration.py` — pre-registered specification + statistics helpers
- `steps/02_STARR_matching_data_weights.py` — propensity-score matching + balance tests
- `steps/03_STARR_twin_test_selection.py` — pre-trend slope-equivalence / placebo test
- `steps/05_STARR_baseline_confidence_interval_UNCBSL.py` — baseline, UNC_BSL
- `steps/starr_reference_boundary.py` — spatialised Reference Area (Step 04)

Only the **I/O layer** is different: instead of `rasterio` / `geopandas` (not in
ArcGIS Pro) it uses **GDAL / OGR / pyproj**, which ship inside the ArcGIS Pro
Python environment (`arcgispro-py3`) — **no installation required**. `rasterio`
is a thin wrapper over GDAL, so the pixel reads are the same values, and the
carbon math (AGB→C, ΔC, CI, UNCBSL) is executed by the original functions.
The Step 05 raster sampler is swapped for a GDAL one via a monkeypatch, so every
downstream number is produced by the unchanged Step 05 code.

## Requirements

- ArcGIS Pro 3.x, using its bundled Python `arcgispro-py3`. Needs only packages
  that are **always present**: numpy, pandas, scipy, matplotlib, GDAL/osgeo.
- **pyproj is NOT required.** Coordinate reprojection uses GDAL/osr (always
  present with GDAL); pyproj is only a fallback if it happens to be importable.
  If a covariate raster has no embedded CRS, the tool falls back to the **FNF
  shapefile's CRS**.
- **scikit-learn is NOT required.** The propensity model (logistic regression by
  IRLS) and the matching are written in numpy/scipy.
- No extension is required (the default donor point-in-polygon filter uses core arcpy).
- The GEE covariate/AGB GeoTIFFs (produced by the unchanged `Covariate_Extraction.js`).

## Logs

Every step's console output is shown live in the tool dialog **and** written to a
timestamped `.log` file in the output folder (`STARR_run_*.log`, or
`STARR_step05_*.log` for the Step-05-only tool), so you always have the full log
even after the dialog closes.

## Install

1. Copy the whole `STARR_ArcGISPro/` folder somewhere stable (keep
   `STARR_SEMDB.pyt`, `starr_geo_io.py` and the `steps/` folder together).
2. In ArcGIS Pro: **Catalog** ▸ right-click **Toolboxes** ▸ *Add Toolbox* ▸ pick
   `STARR_SEMDB.pyt`.
3. Open **STARR SEMDB Baseline (Steps 01-05)**.

## Inputs (tool dialog — mirrors the Colab §1 form)

| Field | Notes |
|---|---|
| Project name / Run ID | appear in every output / JSON |
| Project covariate raster | `covariates_project_*.tif` from GEE (multi-band) |
| Donor covariate raster | `covariates_donor_*.tif` from GEE (multi-band) |
| Output folder | outputs go to `<folder>/STARR_outputs/<run_id>/…` |
| FNF / Eligible shapefile | optional donor spatial filters |
| Donor extent (km) | `full` or 5/10/20/30 around the PA edge |
| Matching ratio k | PSM with replacement, up to k controls per activity pixel (weights 1/k). Part of the pre-registered spec |
| PS candidates | nearest logit-PS candidates screened per activity pixel |
| Donor sample cap | 0 = use all donors |
| T0 / monitoring year, Phase 2 start, project area (ha) | Step 05. Phase 2 start ≤ Year 4 (≤ Year 9 only with the §7.3.7.3(a) exception box) |
| Previous monitoring year | blank for the first verification (= T0); otherwise the previous verification year |
| Carbon model RMSE (or prediction SE), bias and its SE | **Required** (STARR 36): model prediction error goes into the SE of ΔC_ref; a significant bias is corrected |
| LUC map accuracy, RA cloud cover | §15.10 checks (> 85 %, < 20 %) |
| Matching specification JSON / Registered spec | optional overrides of the default spec; the registered file is enforced (no spec search) |
| Diagnostic run | lets the tool run without tenure data or model error; outputs are flagged NON-COMPLIANT |
| AGB rasters (control/project × T0/Y) + units | Step 05 (`AGB_Mg_ha` or `tC_ha`) |
| Root:shoot ratio R, carbon fraction CF | Step 05 carbon conversion: C = AGB × CF × (1+R). Set **R = 0** if the raster already includes roots or is already total carbon. |

## Output folder & Windows long paths

The output folder you pick **is** the run root; the tool writes
`<output folder>/<run id>/01_extract`, `…/02_matching`, … directly under it (no
extra `STARR_outputs` level). Deep shared-drive folders (e.g. `G:\Drive
condivisi\…`) plus a long run id can exceed the Windows 260-character path limit;
the tool automatically switches to Windows extended-length paths (`\\?\`) so this
no longer fails. If you still hit a path error, pick a shorter output folder.

**Band names matter**: the covariate GeoTIFF must carry band descriptions
(`WRB2_CODE`, `SOC_g_kg`, `NDVI_t0`, `elevation`, `slope_deg`, `dist_roads_km`,
`precip_mm_yr`, `NDVI_<year>`, and `tenure` — mandatory under Table 11 unless the
specification declares the donor pool restricted to the same tenure upstream;
optional `ecoregion`, `woody_class`). GEE exports these; GDAL reads
them. If a raster has generic band names, set them once with
`gdal_edit`/`arcpy` or re-export from GEE with band names.

## Outputs

Same layout and files as Colab, under `<output>/STARR_outputs/<run_id>/`:
`01_extract/`, `02_matching/`, `03_twin_test/`, `04_reference_area/`,
`05_baseline_CI_UNCBSL/` (with `baseline_CI90_UNCBSL_report.json` +
`…_summary.csv`). See `STARR_Step05_output_variables.md` for every field.

`04_reference_area/` also holds the geometry of the matched pixels (EPSG:4326,
de-duplicated), for both the reference (donor/control) and the project (PA):
`reference_points.shp` / `project_points.shp` (pixel centres) and
`reference_grid.shp` / `project_grid.shp` (one square cell per pixel, ±½ pixel),
plus `reference_points.csv` / `project_points.csv` as fallbacks. Shapefiles are
written in a short temp folder and moved to the (possibly very long) output path.

`reference_area_BOUNDARY.shp` is the Reference Area as **one delimited area** built from
the distribution of the matched pixels (`steps/starr_reference_boundary.py`, same code as
the Colab Step 04). It holds every matched pixel plus the eligible, comparable land between
them; excluded land stays out. Next to it: `_zones.shp` (one feature per zone),
`_classes.tif` (1 = matched pixel, 2 = unmatched land), `_map.png`, `_sensitivity.csv` and
`_balance.csv`. The baseline still uses only the matched pixels. The tool fields *kernel
bandwidth* (500 m) and *% of matching weight* (95) control the drawing; fix them before the
lock. Method and limits: section 10.0 of the repository README.

## Two tools in this toolbox

1. **STARR SEMDB Baseline (Steps 01-05)** — the full pipeline.
2. **STARR — Step 05 only (baseline / UNC_BSL)** — recompute the baseline at a new
   verification for an existing locked run (reuses the Steps 03/04 outputs, no
   re-matching, re-checks the Reference Area hashes and the Baseline Validity
   Period). Point it at the run folder + the stock rasters of the previous and
   current monitoring dates.

## Status & known limits (ArcGIS build v0.2)

- The **statistical results match the Colab pipeline by construction** (same
  modules). Validated offline: pixel-grid/coordinate math identical to Step 01;
  Step 05 GDAL sampler reproduces the AGB→C→ΔC math exactly; matching (per-texture
  KNN + K:1) verified; **conservative block-based CI works** (via pyproj, no rasterio).
- **Needs a first run inside ArcGIS Pro** to validate the arcpy/GDAL calls on your
  machine (I cannot run arcpy offline). Send me any `arcpy`/GDAL message and I fix it.
- The optional **donor shapefile filter** uses an arcpy point-in-polygon on a
  temporary point layer; for very large donor pools prefer the GEE pre-clip
  (ecoregion ∩ buffer ∩ eligible) already applied at export, plus the `Donor
  extent (km)` box.
- **Covariate extraction stays raster-based** (GEE). Moving the covariate
  generation itself into ArcGIS was intentionally left out of scope.

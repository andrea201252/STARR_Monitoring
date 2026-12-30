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
| Propensity-score matching: nearest in Mahalanobis distance within the caliper on logit PS (§7.3.4.5, A1.3.2, footnote 3) | Step 02 |
| Exact texture and ecoregion, tenure when a band exists; elevation ±200 m, slope ±10° (Table 11) | Step 02 |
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
  If a covariate raster has no embedded CRS, the tool falls back to the CRS of the
  exclusion layers.
- **scikit-learn is NOT required.** The propensity model (logistic regression by
  IRLS) and the matching are written in numpy/scipy.
- No extension is required.
- The covariate GeoTIFFs of `Covariate_Extraction.js` (v12) and, for Step 05, the biomass GeoTIFFs.

## Logs

Every step's console output is shown live in the tool dialog **and** written to a
timestamped `.log` file in the output folder (`STARR_run_*.log`, or
`STARR_step05_*.log` for the Step-05-only tool), so you always have the full log
even after the dialog closes.

## Install

1. Copy the whole `STARR_ArcGISPro/` folder somewhere stable (keep
   `STARR_SEMDB.pyt`, the two `.pyt.xml` files, `starr_geo_io.py`, `starr_tool_help.py` and the
   `steps/` folder together).
2. In ArcGIS Pro: **Catalog** ▸ right-click **Toolboxes** ▸ *Add Toolbox* ▸ pick
   `STARR_SEMDB.pyt`.
3. Open **STARR SEMDB Baseline (Steps 01-05)**.

## Inputs and tooltips

Every field has a tooltip (the **i** next to it) with its purpose and what to load. Warnings and errors
appear next to the fields before the run, for example when the donor exclusions or a biomass raster are
missing. Each step starts with a line that says what it does and what to check.

The texts are in `starr_tool_help.py`. After changing a text or a field run `python make_tool_help.py`
(any Python): it rewrites the `.pyt.xml` files read by ArcGIS Pro.

*Eligible areas of the Activity Area* is required: only the pixels inside this layer are kept.

Exclusions: *Donor exclusions* and *Activity Area exclusions* take one or more polygon layers of the land
to **remove**. They are dissolved into one polygon, saved in `01_extract/`. Activity Area pixels are always
removed from the donor pool. Layers of land to keep do not go there.

**Large regions**: the donor raster is read strip by strip and only the pixels used by the matching get
coordinates and ids. About 50 million pixels need about 9 GB of free memory and a few minutes for Steps 01-04 from a
local disk. Copy the rasters to a local disk first: from a synchronised or network folder the reading is as slow
as the connection. If Earth Engine split the export in tiles (`...-0000000000-0000000000.tif`), keep them all in one
folder and choose any of them: they are read as one raster. The `[time]` lines show how long each part took.

**Band names matter**: the covariate GeoTIFF must carry band descriptions
(`TEXTURE_USDA`, `ecoregion`, `elevation`, `slope_deg`, `precip_mm_yr`, `NDVI_<year>` for the
5 years before the start, `woody_class`). The tool computes `NDVI_mean_5yr`, the vegetation history of Table 11,
and lists how each covariate is used. GEE exports these bands; GDAL reads
them. If a raster has generic band names, set them once with
`gdal_edit`/`arcpy` or re-export from GEE with band names.

**Independent check**: at the end of Step 04 the tool reads rasters, shapefiles and pairs again and recomputes
weights, classes, tolerances, SMD and vegetation history with other formulas (`starr_check_run.py`, results in
`run_check.json`). Any `FAIL` line means that the run must not be used, even when it says `DONE`.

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

## Status & known limits (ArcGIS build v0.3)

- The **statistical results match the Colab pipeline by construction** (same
  modules). Validated offline: pixel-grid/coordinate math identical to Step 01;
  Step 05 GDAL sampler reproduces the AGB→C→ΔC math exactly; matching (per-texture
  KNN + K:1) verified; **conservative block-based CI works** (via pyproj, no rasterio).
- **Needs a first run inside ArcGIS Pro** to validate the arcpy/GDAL calls on your
  machine (I cannot run arcpy offline). Send me any `arcpy`/GDAL message and I fix it.
- **Covariate extraction stays raster-based** (GEE). Moving the covariate
  generation itself into ArcGIS was intentionally left out of scope.

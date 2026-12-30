# GS STARR Track 1 SEMDB — Raster-first Matching Pipeline

This repository implements a raster-first workflow for the Gold Standard STARR Track 1 SEMDB approach.

Google Earth Engine prepares only the donor pool (host region minus forest at T0) and the covariates. The pipeline then reads the project and donor pixels, removes the exclusions with dissolved shapefiles, performs pre-registered propensity score matching, runs pre-registered pre-trend tests, locks the final reference area, and calculates the reference-area rate ΔC_ref, `UNC_BSL` and the baseline removals `BR_unadj` / `BR_crediting` from the locked matched reference pixels.

**Methodology version.** The code follows the final **GS4GG PAA M400-20 STARR v1.0** (published 23/12/2026). Main differences from the consultation draft that the code used before:

| Topic | STARR v1.0 rule | Where |
|---|---|---|
| Matching method | Propensity score matching: nearest donor in Mahalanobis distance within the PS caliper declared ex ante (Rosenbaum & Rubin 1985) | Step 02, §7.3.4.5, A1.3.2 |
| Pre-registration | Whole matching specification frozen before outcomes (`matching_specification.json` + SHA-256; `STARR_REGISTERED_SPEC` enforces it) | `starr_preregistration.py`, §7.3.3(d), A1.2.1 |
| Table 11 | Texture, L3 ecoregion exact (tenure only when a tenure band exists); elevation ±200 m; slope ±10°; MAP under SMD < 0.1; pre-activity NDVI equivalence (TOST) + woody structure evidence | Step 02 |
| Balance | SMD < 0.1 on every continuous covariate; failure → design invalid (no trimming) | Step 02, §7.3.4.7 |
| Pre-trends | ≥ 5 pre-activity years, slope-equivalence or placebo test with pre-registered margins, serial correlation, effect size | Step 03, §7.3.4.10, A1.3.5 |
| Donor pool | Host region minus forest at T0 in GEE; Activity Area, Leakage Monitoring Zone, protected areas, mining, other projects removed in Step 01 | GEE script 1, Step 01, §7.3.4.4 |
| ΔC_ref | Matching-weighted mean of per-pixel (C_t − C_prev)/Δt; carbon-model prediction error in the SE; bias correction if significant | Step 05, A1.5 |
| UNC_BSL | `0.654 × t95 × SE / mean`, fallback 0.10 (draft used 1.645·SE/mean) | Step 05, Eq. 5 |
| Negative rate | Set to zero; no override | Step 05, §7.5.2, §7.7.4 |
| Phases | Phase 1 (Years 0–3) baseline 0; Phase 2 from Year 4 (exception up to Year 9) | Step 05, Table 12, §7.3.7 |
| Crediting | `BR_crediting = BR_unadj × (1 + UNC_BSL)`; DAF once on net removals (Eq. 21); no BR_gov / 1.25 % floor | Step 05 handoff |
| Validity | Baseline Validity Period 10 years; Step 04 files hashed and re-checked at each verification | Step 04/05, §15.7.3 |

Values the methodology leaves to the project (caliper multiple, equivalence margins, ratio k, cluster size, donor cap) are in `DEFAULT_SPEC` of `starr_preregistration.py`, marked `PROPOSAL`, and must be confirmed before the specification is registered.

The most important implementation rule is that all paths, run IDs, raster names and output folders must remain aligned across all steps.

---

# 1. Pipeline overview

The workflow is organized into sequential scripts.

| Step | Script | Purpose |
|---|---|---|
| GEE 0 | `STARR_GEE_00_Settings.js` | Project, run ID, assets, ecoregions, country: the only GEE file to edit |
| GEE 1 | `STARR_GEE_01_HostRegion.js` | Final donor pool = buffer ∩ ecoregion ∩ country, minus forest at T0 (value 1 of the T0 map). No exclusion |
| GEE 2 | `Covariate_Extraction.js` | Covariates on the final donor pool and on the Activity Area only |
| 00 | `00_STARR_run_steps_01_to_05.py` | Main parametric runner for Steps 01–05 |
| 00b | `00b_STARR_compare_extents.py` | Optional multi-extent comparison runner |
| 01 | `01_STARR_raster_extract.py` | Raster extraction and spatial masking |
| 02 | `02_STARR_matching_data_weights.py` | Pre-registered propensity score matching + balance + NDVI equivalence |
| – | `starr_preregistration.py` | Pre-registered specification (DEFAULT_SPEC) and shared statistics |
| 03 | `03_STARR_twin_test_selection.py` | Pre-registered pre-trend tests (no pair trimming) |
| 04 | `04_STARR_reference_area_lock.py` | Final reference area construction and lock |
| – | `STARR_Biomass_Monitoring.ipynb` (stand-alone) | Monitoring only: AGB of the locked pixels at the two dates from GEDI L4A and Satellite Embedding, and the carbon model for Step 05 |
| 05 | `05_STARR_baseline_confidence_interval_UNCBSL.py` | ΔC_ref, UNC_BSL (Eq. 5), BR_unadj (Eq. 3), BR_crediting |
| 05 alternative | `05_STARR_baseline_uncertainty.py` | Extended baseline uncertainty + BR calculation variant |

Recommended entry point:

```bash
python 00_STARR_run_steps_01_to_05.py
```

Optional donor extent comparison:

```bash
python 00b_STARR_compare_extents.py
```

---

# 2. Repository structure

Recommended repository layout:

```text
STARR_pipeline/
├── README.md
├── 00_STARR_run_steps_01_to_05.py
├── 00b_STARR_compare_extents.py
├── 01_STARR_raster_extract.py
├── 02_STARR_matching_data_weights.py
├── 03_STARR_twin_test_selection.py
├── 04_STARR_reference_area_lock.py
├── 05_STARR_baseline_confidence_interval_UNCBSL.py
├── 05_STARR_baseline_uncertainty.py
├── STARR_pipeline.ipynb
└── docs/
    ├── expected_inputs.md
    ├── output_structure.md
    └── troubleshooting.md
```

Recommended external data layout:

```text
/data_or_drive_root/
├── covariates_project_<RUN_ID_BASE>.tif
├── covariates_donor_<RUN_ID_BASE>.tif
├── donor_exclusions.shp
├── pa_exclusions.shp
└── STARR_outputs/
    └── <effective_run_id>/
        ├── 01_extract/
        ├── 02_matching/
        ├── 03_twin_test/
        ├── 04_reference_area/
        └── 05_baseline_CI_UNCBSL/
```

Do not store heavy rasters, shapefiles or generated outputs directly in GitHub unless using Git LFS.

---

# 3. Critical naming and path alignment

This pipeline depends on strict alignment between:

1. `RUN_ID_BASE`
2. GEE raster filenames
3. `BASE_DIR`
4. `DONOR_EXTENT_KM`
5. effective output run directory
6. internal `RUN_ID` used by Step 05, if Step 05 is executed independently

If these are not aligned, the scripts may read rasters or outputs from the wrong run.

---

## 3.1 Required GEE raster naming convention

The exported GEE rasters must follow this naming structure:

```text
covariates_project_<RUN_ID_BASE>*.tif
covariates_donor_<RUN_ID_BASE>*.tif
```

Example:

```text
covariates_project_Idiofa_Lobi_2018_buf50km_excl5km_WRB2_v07_raster.tif
covariates_donor_Idiofa_Lobi_2018_buf50km_excl5km_WRB2_v07_raster.tif
```

Then the runner must use:

```python
RUN_ID_BASE = "Idiofa_Lobi_2018_buf50km_excl5km_WRB2_v07_raster"
```

Correct:

```python
RUN_ID_BASE = "Idiofa_Lobi_2018_buf50km_excl5km_WRB2_v07_raster"
```

Wrong:

```python
RUN_ID_BASE = "Idiofa_Lobi_2018_buf50km_excl5km_WRB2_v07_raster_"
```

Do not add an extra underscore at the end of `RUN_ID_BASE`.

If:

```python
RUN_ID_BASE = ""
```

the script uses a wildcard and searches for any:

```text
covariates_project_*.tif
covariates_donor_*.tif
```

This is useful for testing but not recommended for reproducible production runs.

---

## 3.2 Effective run ID

The effective run ID depends on `RUN_ID_BASE` and `DONOR_EXTENT_KM`.

If:

```python
RUN_ID_BASE = "Idiofa_Lobi_2018_buf50km_excl5km_WRB2_v07_raster"
DONOR_EXTENT_KM = 10
```

the effective run ID becomes:

```text
Idiofa_Lobi_2018_buf50km_excl5km_WRB2_v07_raster_ext10km
```

For `DONOR_EXTENT_KM = "full"`, the effective run ID remains:

```text
<RUN_ID_BASE>
```

For numeric extents:

```text
<RUN_ID_BASE>_ext5km
<RUN_ID_BASE>_ext10km
<RUN_ID_BASE>_ext20km
<RUN_ID_BASE>_ext30km
```

This effective run ID becomes the output folder name:

```text
BASE_DIR/STARR_outputs/<effective_run_id>/
```

---

# 4. Main runner configuration

The main configuration is inside:

```text
00_STARR_run_steps_01_to_05.py
```

Edit only the configuration block before running:

```python
DONOR_EXTENT_KM = 10

RUN_ID_BASE = "your_run_id_base"

BASE_DIR = "/path/to/folder/containing/gee/tifs"

DONOR_EXCLUSIONS = "/path/to/donor_exclusions.shp"

PA_EXCLUSIONS = "/path/to/pa_exclusions.shp"
```

---

## 4.1 `DONOR_EXTENT_KM`

`DONOR_EXTENT_KM` controls the donor search extent around the project area.

Allowed values:

```python
DONOR_EXTENT_KM = "full"
DONOR_EXTENT_KM = 5
DONOR_EXTENT_KM = 10
DONOR_EXTENT_KM = 20
DONOR_EXTENT_KM = 30
```

Meaning:

| Value | Meaning |
|---|---|
| `"full"` | Use the full donor raster |
| `5` | Clip donor raster to project bbox + 5 km |
| `10` | Clip donor raster to project bbox + 10 km |
| `20` | Clip donor raster to project bbox + 20 km |
| `30` | Clip donor raster to project bbox + 30 km |

The donor clip is applied before loading donor pixels into memory. This reduces RAM pressure and avoids loading the full donor raster when a smaller donor search window is sufficient.

---

## 4.2 `BASE_DIR`

`BASE_DIR` must point to the folder containing the GEE-exported raster files.

Example:

```python
BASE_DIR = "/content/drive/MyDrive/STARR_Idiofa_New_V2"
```

Expected files:

```text
/content/drive/MyDrive/STARR_Idiofa_New_V2/
├── covariates_project_<RUN_ID_BASE>.tif
├── covariates_donor_<RUN_ID_BASE>.tif
├── donor_exclusions.shp
└── pa_exclusions.shp
```

The same directory is also used as the root where `STARR_outputs/` is created.

---

## 4.3 `DONOR_EXCLUSIONS` and `PA_EXCLUSIONS`

Polygon shapefiles of the land to **remove**, better if already dissolved. A list of paths is dissolved into one polygon.

| Input | Content |
|---|---|
| `DONOR_EXCLUSIONS` | Leakage Monitoring Zone (required), protected areas, mining, other carbon projects, non-carbon plantations, land that is not eligible |
| `PA_EXCLUSIONS` | pre-existing woody vegetation, roads, settlements, water, areas not planted |

A pixel is removed when its centre is inside the polygon. Activity Area pixels are always removed from the donor pool. The dissolved polygons are saved in `01_extract/` and the effect of each one in `extraction_report.json`. A missing file, a file without CRS or without polygons stops the run.

Layers of land to **keep** do not go here. Step 01 warns when a layer removes more than 60 % of the pixels.

## 4.4 `PA_ELIGIBLE`

Eligible areas of the Activity Area, required in the notebook and in the ArcGIS tool: only the pixels inside this layer are kept, then `PA_EXCLUSIONS` are removed. Saved as `pa_eligible_dissolved.shp`.

## 4.5 `ELIGIBLE_SHAPEFILE`

Optional, it works the other way round: the donor keeps only the pixels inside it (land eligible as donor). `None` = off.

---

# 5. Output directory structure

Each run writes outputs to:

```text
BASE_DIR/STARR_outputs/<effective_run_id>/
```

Example:

```text
/content/drive/MyDrive/STARR_Idiofa_New_V2/
└── STARR_outputs/
    └── Idiofa_Lobi_2018_buf50km_excl5km_WRB2_v07_raster_ext10km/
        ├── 01_extract/
        ├── 02_matching/
        ├── 03_twin_test/
        ├── 04_reference_area/
        └── 05_baseline_CI_UNCBSL/
```

Each step writes its outputs into a dedicated subfolder.

---

# 6. Required input raster bands

The project and donor rasters must contain consistent band names.

Bands written by `New_script/codes/Covariate_Extraction.js` (v12, STARR v1.0):

| Band | Content | Use in Step 02 |
|---|---|---|
| `NDVI_YYYY` (5 bands) | NDVI of the 5 years before the start date. Step 01 adds their mean, `NDVI_mean_5yr` (Table 11, vegetation history) | mean: propensity score, SMD, equivalence test; yearly values: pre-trend |
| `NDVI_t0`, `NDVI_slope_5yr` | latest NDVI before the start date, 5-year slope | diagnostic only, not matched on |
| `elevation`, `slope_deg` | SRTM | ±200 m, ±10°, SMD |
| `precip_mm_yr` | mean annual precipitation | SMD |
| `TEXTURE_USDA` | USDA texture class of the dominant soil (HWSD2) | exact |
| `ecoregion` | RESOLVE `ECO_ID` | exact |
| `woody_class` | 10 × land-cover group + canopy-height class (1–3). Groups come from `LULC_GROUPS` in Settings: 1 cropland, 3 forest, 4 shrubland, 5 grassland, 8 bare soil | exact |
| `canopy_height_m` | canopy height, only if the map is older than T0 | SMD |
| `dist_roads_km`, `SOC_g_kg` | additional covariates (`SOC_g_kg` is optional and in t/ha) | SMD |
| `ndvi_valid_years`, `pixel_area_ha`, `is_project`, `is_donor` | bookkeeping | - |

No band uses images acquired on or after `START_DATE` (A1.3.1). `NDVI_<T0-k>` is the k-th year before the start date; the exact dates are in `data_sources_<RUN_ID>.csv`.

The script also exports `data_sources_<RUN_ID>.csv` (provider, version, dates, resolution, processing, limits of each layer, A1.4.1) and `run_parameters_<RUN_ID>.csv` (parameters and inputs still missing). Script 1 exports `donor_area_<RUN_ID>.shp`, one feature, for maps.

Project values are set in `STARR_GEE_00_Settings.js`. The console ends with the list of the missing inputs.

Project and donor rasters must use the same schema.

If one covariate exists in the project raster but not in the donor raster, Step 02 will fail or produce invalid matching results.

Annual NDVI bands must follow this format:

```text
NDVI_YYYY
```

Examples:

```text
NDVI_2013
NDVI_2014
NDVI_2015
NDVI_2016
NDVI_2017
```

`TEXTURE_USDA` is mandatory: Step 02 matches the texture class exactly (Table 11). The soil group `WRB2_CODE` is not used.

Categorical codes (`tenure`, `ecoregion`, `woody_class`, `TEXTURE_USDA`) never enter the propensity score.

---

# 7. Step 01 — Raster extraction and exclusions

Script:

```text
01_STARR_raster_extract.py
```

Purpose:

Step 01 reads the GEE-exported project and donor covariate rasters, converts valid raster pixels into tabular pixel records, applies spatial filters, and writes the extracted project/donor datasets.

---

## 7.1 Main operations

Step 01:

1. Searches for project and donor TIFs using:

```text
covariates_project_<RUN_ID_BASE>*.tif
covariates_donor_<RUN_ID_BASE>*.tif
```

2. Loads project raster pixels block-by-block.
3. Detects band names from raster descriptions.
4. Detects NDVI annual bands.
5. Detects the T0 year from available NDVI bands.
6. Detects continuous covariates.
7. Converts raster pixels into a tabular dataframe.
8. Adds:
   - UTM x/y coordinates;
   - lon/lat coordinates;
   - grid row/column;
   - native raster cell bounds;
   - pixel ID;
   - source tile.
9. Applies project-area edge exclusion.
10. Optionally applies spatial sampling to the project pixels if the PA is too large.
11. Removes `PA_EXCLUSIONS` from the project area (before the edge exclusion).
12. Computes the donor clip window from project bbox + `DONOR_EXTENT_KM`.
13. Loads only the clipped donor raster window.
14. Removes the Activity Area pixels and `DONOR_EXCLUSIONS` from the donor pool; keeps only `ELIGIBLE_SHAPEFILE`, when given.
15. Saves extracted pixel tables and diagnostic outputs.

---

## 7.2 Important Step 01 parameters

```python
RUN_ID_BASE = ""
PROJECT_NAME = "Idiofa_Lobi"

BASE_DIR_CANDIDATES = []

OUTPUT_FORMAT = "parquet"
BLOCK_HEIGHT = 2048

DONOR_EXCLUSIONS = None
PA_EXCLUSIONS = None
PA_ELIGIBLE = None
ELIGIBLE_SHAPEFILE = None

PA_EDGE_EXCLUSION_ENABLED = True
PA_EDGE_EXCLUSION_N_PIXELS = 1

PA_SPATIAL_SAMPLE_ENABLED = False
PA_MAX_PIXELS = 150_000
PA_SPATIAL_GRID_STEP_M = 150.0
```

---

## 7.3 Step 01 outputs

```text
01_extract/
├── project_pixels_raw.parquet
├── donor_pixels_raw.parquet
├── extraction_report.json
├── pixel_grid_diagnostics.png
└── ndvi_valid_years.png
```

The most important outputs are:

```text
project_pixels_raw.parquet
donor_pixels_raw.parquet
extraction_report.json
```

These are used directly by Step 02.

---

## 7.4 Step 01 validation checks

Before moving to Step 02, verify:

```text
[ ] project_pixels_raw.parquet exists.
[ ] donor_pixels_raw.parquet exists.
[ ] extraction_report.json exists.
[ ] project_n > 0.
[ ] donor_n > 0.
[ ] TEXTURE_USDA exists.
[ ] NDVI_YYYY bands were detected.
[ ] continuous_covariates is not empty.
[ ] CRS and transform are correct.
[ ] shapefile filters did not remove all valid pixels.
```

If Step 01 returns empty project or donor tables, check:

```text
[ ] wrong RUN_ID_BASE;
[ ] wrong BASE_DIR;
[ ] missing TIF files;
[ ] shapefile path incorrect;
[ ] shapefile CRS incorrect;
[ ] shapefile does not overlap raster extent;
[ ] donor extent too small;
[ ] invalid raster mask;
[ ] missing or mismatched raster bands.
```

---

# 8. Step 02 — Pre-registered propensity score matching

Script:

```text
02_STARR_matching_data_weights.py   (+ starr_preregistration.py)
```

Purpose: build the matched reference set required by STARR v1.0 §7.3.4.5 and A1.3.2.

## 8.1 Main operations

1. Loads the specification (`DEFAULT_SPEC`, or the JSON in `STARR_SPEC_PATH`). If `STARR_REGISTERED_SPEC` points to the registered specification, any difference stops the run.
2. Loads Activity Area and donor pixels from Step 01; reads the texture class from `TEXTURE_USDA`.
3. Requires the Table 11 columns: texture, elevation, slope, mean annual precipitation, 5-year mean NDVI, and tenure when a band exists (without it the run goes on and records `tenure_not_matched`; it is not recorded if tenure is declared uniform, or in a diagnostic run).
4. Fits a logistic propensity model (IRLS, numpy/scipy only) on the continuous covariates of Table 11: elevation, slope, mean annual precipitation, `NDVI_mean_5yr`.
5. Caliper on the logit PS: `0.2 × pooled SD` (Austin 2011) unless a fixed value is registered.
6. Matches each Activity Area pixel to its k nearest donors in Mahalanobis distance on the PS covariates, among those within the caliper, inside exact strata (texture, ecoregion, tenure, woody class), with replacement, and checks elevation ±200 m and slope ±10° pair by pair.
7. Balance: SMD < 0.1 on every continuous covariate, Activity Area vs matching-weighted reference set.
8. Pre-activity vegetation: TOST equivalence of the 5-year mean NDVI with the registered margin (cluster-robust SE). Woody-structure evidence must be added by the project (NDVI alone is not enough).
9. Freezes the specification (`matching_specification.json` + SHA-256) and writes `matching_summary.json` with `matching_valid`.

## 8.2 Outputs

```text
reference_area_pixels.parquet/csv   matched pairs with match_weight = 1/k
unmatched_project_pixels.csv        Activity Area pixels without a match and why
SMD_table.csv                       before / after / retained SMD per covariate
propensity_model_coefficients.csv
caliper_audit.csv, strata_summary.csv, texture_summary.csv
pre_activity_vegetation_equivalence.json
matching_specification.json         frozen specification + SHA-256
matching_summary.json               matching_valid, compliance_issues, caliper, retained %, …
```

## 8.3 What happens when matching fails

`matching_valid = False` stops Step 04. STARR v1.0 does not allow trimming pairs or relaxing margins after outcomes are seen: the design must be revised (covariates, donor pool, strata) and re-registered, or Track 1 is not suitable (§7.3.4.10).

---

# 9. Step 03 — Pre-registered pre-trend tests

Script:

```text
03_STARR_twin_test_selection.py
```

Operations (A1.3.5, §7.3.4.10):

1. Per-pixel OLS slope of NDVI over the ≥ 5 pre-activity years (minimum valid observations per pixel from the specification).
2. Slope-equivalence TOST: Activity Area vs matching-weighted reference pixels, cluster-robust SE, registered margin (per year).
3. Placebo difference-in-differences at mid-window, TOST with the registered margin.
4. Serial correlation (lag-1 autocorrelation of the mean-gap residuals) and effect size (Cohen's d) reported.
5. No pair is removed. `twin_tested_pixels` is the full matched set; `twin_test_compliant` is True only when the tests pass and `matching_valid` is True.

Outputs: `twin_tested_pixels.*`, `twin_test_report.json`, parallel-trend and slope plots.

---

# 10. Step 04 — Reference area construction and lock

Script:

```text
04_STARR_reference_area_lock.py
```

Purpose:

Step 04 builds the final locked reference area from the twin-tested matched reference pixels.

The default approach is pixel-support based. Each accepted matched donor/reference pixel is converted into a 30 m support cell.

This avoids creating a smoothed hull that includes unvalidated donor pixels.

Step 04 writes two geometries with two different roles:

| File | What it is | Used for |
|---|---|---|
| `reference_area_BOUNDARY.*` | The Reference Area as **one delimited area**, drawn from where the matched pixels fall | Maps, PDD, Reference Area designation (§5.1.2.2) |
| `reference_area_FINAL.*` | The 30 m cells of the matched pixels only | Baseline ΔC_ref in Step 05 (§7.3.3(e), §7.3.4.11) |

---

## 10.0 Spatialised Reference Area (`starr_reference_boundary.py`)

1. The density of the matched pixels is computed on the raster grid with a Gaussian kernel, weighted by the matching weights.
2. The core of the area is the land above the density level that encloses 95 % of the matching weight.
3. Core land enters only if it is an eligible Step 01 donor pixel, and only if its elevation, slope, precipitation, soil, tenure, ecoregion and woody class are within those of the matched pixels. The Activity Area, the Leakage Monitoring Zone, forest and all other masked land stay out, as holes when needed.
4. Every matched pixel is inside. Those outside the core are kept as their own cell (`zone_type = isolated`). None is dropped after the tests (A1.3.5).
5. Patches without any matched pixel are discarded.

The land between the matched pixels is reported as `unmatch_ha` and never enters the baseline. The area can have several zones: it is one feature, not a bounding box or a hull.

```python
RA_BOUNDARY_ENABLED = True
RA_BOUNDARY_BANDWIDTH_M = None      # None = 500 m (the Step 05 spatial block)
RA_BOUNDARY_CORE_WEIGHT_PCT = None  # None = 95 %
```

Fix both values before the lock, because the boundary cannot change for 10 years (§7.3.3(a)). STARR v1.0 does not prescribe how to draw the boundary: the method and the two values are a project choice to justify in the PDD. `reference_area_BOUNDARY_sensitivity.csv` reports the area for 250/500/1000 m and 90/95/99 %. `reference_area_BOUNDARY_balance.csv` compares the Activity Area with the matched pixels and with the whole area.

Step 04 needs `donor_pixels_raw` and `project_pixels_raw` of the same run in `01_extract/`. It stops if matched pixels fall outside the donor pool or inside the Activity Area. The Leakage Monitoring Zone is out only if it is in `DONOR_EXCLUSIONS` (Step 01); without donor exclusions a warning is printed and written to the manifest.

---

## 10.1 Main Step 04 parameters

```python
RA_SUPPORT_MODE = "pixel"
PIXEL_SIZE_M = 30.0
BLOCK_SIZE_M = 150.0

EDGE_BUFFER_M = 0.0
CLOSE_GAPS_M = 0.0
SIMPLIFY_TOL_M = 0.0
MIN_POLYGON_HA = 0.0

MONITORING_MODE = "matched_pixels"
MONITORING_SPACING_M = 500.0
MONITORING_SEED = 42
```

Recommended final-compliance setting:

```python
RA_SUPPORT_MODE = "pixel"
EDGE_BUFFER_M = 0.0
CLOSE_GAPS_M = 0.0
SIMPLIFY_TOL_M = 0.0
MIN_POLYGON_HA = 0.0
MONITORING_MODE = "matched_pixels"
```

---

## 10.2 Main operations

Step 04:

1. Loads `twin_tested_pixels` from Step 03.
2. Builds reference points from:
   - `ref_lon`
   - `ref_lat`
3. Uses the CRS of the Step 01 rasters (automatic UTM zone if they are not projected).
4. Converts accepted reference pixels into support cells.
5. Uses native raster bounds if available:
   - `ref_cell_xmin`
   - `ref_cell_ymin`
   - `ref_cell_xmax`
   - `ref_cell_ymax`
6. Builds the final reference area geometry.
7. Exports matched donor pixels.
8. Exports support cells.
9. Exports the final locked reference area and the spatialised `reference_area_BOUNDARY`.
10. Generates monitoring points.
11. Writes covariate summaries.
12. Writes the final lock manifest.
13. Writes a GEE loading helper script.

---

## 10.3 Pixel-native support cells

Step 04 prefers native raster bounds propagated from Step 01 to Step 03.

Preferred columns:

```text
ref_cell_xmin
ref_cell_ymin
ref_cell_xmax
ref_cell_ymax
ref_pixel_id
ref_grid_row
ref_grid_col
```

If these columns exist, Step 04 reconstructs exact native raster cells.

If they do not exist, Step 04 falls back to building square cells around reprojected lon/lat points.

The native-bound method is preferred because it preserves exact raster support.

---

## 10.4 Step 04 outputs

```text
04_reference_area/
├── reference_area_BOUNDARY.gpkg / .shp / .geojson   (one feature)
├── reference_area_BOUNDARY_zones.gpkg / .shp / .csv (one feature per zone)
├── reference_area_BOUNDARY_classes.tif              (1 = matched pixel, 2 = unmatched land)
├── reference_area_BOUNDARY_map.png
├── reference_area_BOUNDARY_sensitivity.csv
├── reference_area_BOUNDARY_balance.csv
├── reference_area_FINAL.gpkg
├── reference_area_FINAL.shp
├── reference_area_FINAL.geojson
├── matched_donor_pixels.gpkg
├── matched_donor_pixels.shp
├── reference_area_support_cells.gpkg
├── reference_area_support_cells.shp
├── monitoring_points_FIXED.gpkg
├── monitoring_points_FIXED.shp
├── monitoring_points_FIXED.csv
├── covariate_summary.csv
├── diagnostics.png
├── reference_area_FINAL_manifest.json
└── GEE_load_reference_area.js
```

Important files:

```text
reference_area_FINAL.gpkg
reference_area_FINAL_manifest.json
monitoring_points_FIXED.csv
GEE_load_reference_area.js
```

---

## 10.5 Step 04 validation checks

Before moving to Step 05, verify:

```text
[ ] reference_area_BOUNDARY.shp exists and its map looks right.
[ ] the Leakage Monitoring Zone was excluded upstream (see the manifest).
[ ] reference_area_FINAL.gpkg exists.
[ ] reference_area_FINAL_manifest.json exists.
[ ] final reference area has non-zero area.
[ ] final reference area is based only on twin-tested matched controls.
[ ] monitoring_points_FIXED.csv exists.
[ ] support cells were generated correctly.
[ ] CRS is valid.
[ ] MultiPolygon output is accepted.
```

A MultiPolygon reference area is valid and expected when the reference area is made of disconnected matched pixel-support cells.

Avoid smoothing or generalizing the reference area unless all newly included pixels are revalidated.

---

# 11. Step 05 — Baseline confidence interval / UNCBSL

Canonical script:

```text
05_STARR_baseline_confidence_interval_UNCBSL.py
```

Purpose:

Step 05 calculates the reference-area rate ΔC_ref from the locked matched reference pixels, its uncertainty `UNC_BSL` (STARR v1.0 Eq. 5) and the baseline removals `BR_unadj` (Eq. 3) and `BR_crediting` (§7.6.1).

This step intentionally stops at baseline uncertainty. It does not calculate:

```text
activity removals
UNCAR
leakage
net verified removals
final issuable GSVERs
```

---

## 11.1 Formula

```text
ΔC_ref,y   = Σ w_j ΔC_j / Σ w_j        (w_j = Σ 1/k over the pairs using reference pixel j)
SE         = sqrt(SE_sampling² + SE_model²)
             SE_sampling = max(unit-level SE, spatial-block cluster SE)
             SE_model    = carbon-model prediction error (STARR 36)
UNC_BSL    = 0.654 × t(0.975, df) × SE / ΔC_ref,y      (fallback 0.10)
ΔC_BSL     = max(ΔC_ref,y, 0)                          (§7.5.2, §7.7.4)
BR_unadj   = ΔC_BSL × A × T_phase2 × 44/12             (Eq. 3)
BR_crediting = BR_unadj × (1 + UNC_BSL)                (Eq. 5, §7.6.1)
```

Phase 1 years (Years 0–3) carry a zero baseline; `T_phase2` counts only Phase 2 years inside the monitoring period.

---

## 11.2 Critical implementation rules

```text
[ ] Use only the locked matched reference pixels, with their matching weights.
[ ] Never use the full donor pool.
[ ] Supply the carbon-model accuracy (RMSE or prediction SE, bias); otherwise the run stops.
[ ] A negative ΔC_ref is set to zero; ALLOW_NEGATIVE_BASELINE=True is refused.
[ ] The monitoring year must be inside the 10-year Baseline Validity Period.
[ ] The Step 04 file hashes must match.
[ ] Verification at least every 5 years (§15.2.1(d)).
```

---

## 11.3 Accepted carbon-change schemas

Direct annual carbon-stock change columns:

```text
deltaC_control_tC_ha_yr
deltaC_ref_tC_ha_yr
deltaC_tC_ha_yr
delta_C_tC_ha_yr
dC_tC_ha_yr
```

Stock columns in `tC/ha`:

```text
C_ref_t0_tC_ha + C_ref_y_tC_ha
C_control_t0_tC_ha + C_control_y_tC_ha
carbon_t0_tC_ha + carbon_y_tC_ha
C_t0_tC_ha + C_y_tC_ha
```

AGB columns in `Mg dry matter/ha`:

```text
AGB_ref_t0_Mg_ha + AGB_ref_y_Mg_ha
AGB_control_t0_Mg_ha + AGB_control_y_Mg_ha
agb_t0_Mg_ha + agb_y_Mg_ha
AGB_t0_Mg_ha + AGB_y_Mg_ha
```

When AGB is used:

```text
C = AGB * BIOMASS_TO_CARBON_FRACTION * (1 + ROOT_TO_SHOOT_RATIO)
```

Default carbon fraction:

```python
BIOMASS_TO_CARBON_FRACTION = 0.47
```

---

## 11.3b Biomass from GEDI L4A and Satellite Embedding

`New_script/codes/STARR_Biomass_Monitoring.ipynb` is stand-alone and works for any project: only §1 is edited, then *Run all*. It stops with a message when something is missing and resumes from the finished work. Earth Engine only writes CSV tables: GEDI footprints from the vector tables `LARSE/GEDI/GEDI04_A_002`, and the embedding of the pixels to map. The model (ridge, LightGBM or XGBoost, chosen by spatial CV) runs in Colab.

- **Part A, region** (before or during Steps 01-04): training, independent validation, signal check, biomass maps of the donor pool at the two dates, by 30 km zones. Each CSV is deleted after use unless `KEEP_CSV = True`.
- **Part B, baseline** (after the lock): bias at the locked pixels, field plots, prediction error, values for Step 05. It needs `twin_tested_pixels` of the locked run.

```text
<OUT_DIR>/
├── AGB_DONOR_<year>_GEDI_EMB.tif, AGB_PROJECT_<year>_GEDI_EMB.tif   (Mg/ha, 30 m, locked pixels, bias corrected)
├── values_for_step05.json, carbon_model_report.json                  (values to copy; Annex 9 table, open issues)
├── carbon_model.joblib, carbon_model_specification.json              (frozen model, SHA-256: A1.5.2)
├── model_selection.joblib                                            (saved CV and model, reused by later runs)
├── validation_by_*.csv, validation_scatter.png                       (A1.5.3)
└── mappa_regione/AGB_<year>_region_raw.tif, _region_corrected.tif    (whole region)
```

The bias correction is already in the rasters, date by date, so `bias_tC_ha` stays `None` in Step 05. Without field plots the report keeps A1.5.5 as an open issue. Values marked `PROPOSAL` in `DEFAULT_BIOMASS_SPEC` (§2 of the notebook) must be confirmed before ΔC_ref is examined.

---

## 11.4 Required carbon input file

Step 05 expects monitored carbon-stock change for the locked reference pixels.

A file named:

```text
control_carbon_stock_change.parquet
```

or:

```text
control_carbon_stock_change.csv
```

can be placed in one of these folders:

```text
STARR_outputs/<RUN_ID>/05_baseline_CI_UNCBSL/
STARR_outputs/<RUN_ID>/04_reference_area/
STARR_outputs/<RUN_ID>/03_twin_test/
STARR_outputs/<RUN_ID>/02_matching/
```

Alternatively, a dataframe can be passed directly to:

```python
run_baseline_ci_uncbsl(control_change_df=your_dataframe)
```

---

## 11.5 Step 05 outputs

```text
05_baseline_CI_UNCBSL/
├── baseline_control_deltaC_distribution.parquet
├── baseline_CI90_UNCBSL_summary.csv
├── baseline_CI90_UNCBSL_report.json
└── deltaC_control_CI90.png
```

Important files:

```text
baseline_CI90_UNCBSL_summary.csv
baseline_CI90_UNCBSL_report.json
deltaC_control_CI90.png
```

---

## 11.6 Step 05 path warning

The main runner currently calls Step 05 as:

```python
s05.run_baseline_ci_uncbsl()
```

This means Step 05 may use its internal:

```python
RUN_ID
BASE_DIR_CANDIDATES
```

Before running Step 05, make sure the internal Step 05 `RUN_ID` is aligned with the effective run ID created by Step 01.

Example:

```python
RUN_ID = "Idiofa_Lobi_2018_buf50km_excl5km_WRB2_v07_raster_ext10km"
```

If this is not aligned, Step 05 may read carbon data or manifests from the wrong run directory.

Recommended improvement:

Modify the main runner so Step 05 receives the current run root explicitly.

Example:

```python
run_root = Path(out01).parent

control_pixels, ci_summary, report, fig05, out05 = s05.run_baseline_ci_uncbsl(
    base_dirs=[run_root],
    twin_df=twin_pixels,
    manifest=manifest,
)
```

This removes ambiguity and prevents Step 05 from using stale internal paths.

---

# 12. Alternative Step 05 — Extended baseline uncertainty

Alternative script:

```text
05_STARR_baseline_uncertainty.py
```

This script extends the baseline uncertainty calculation and includes additional baseline-removal related calculations such as:

```text
BR_unadj
DAF_TOTAL
BR_GOV_Y_TCO2E
PROJECT_AREA_HA
```

It also applies a no-avoided-degradation safeguard:

```python
APPLY_NO_AVOIDED_DEGRADATION_SAFEGUARD = True
```

Recommended repository handling:

```text
Keep only one canonical Step 05 in the main pipeline.
Rename the alternative script to:
05b_STARR_baseline_uncertainty_extended.py

or move it to:
archive/
```

This avoids confusion between:

```text
05_STARR_baseline_confidence_interval_UNCBSL.py
05_STARR_baseline_uncertainty.py
```

---

# 13. Optional Step 00b — Donor extent comparison

Script:

```text
00b_STARR_compare_extents.py
```

Purpose:

Runs Steps 01–04 across multiple donor extents and identifies the smallest extent that satisfies all sufficiency criteria.

Default tested extents:

```python
COMPARE_EXTENTS = ["full", 5, 10, 20, 30]
```

---

## 13.1 Sufficiency criteria

The extent is considered sufficient only if all criteria are satisfied:

```text
n_donor / n_project >= 3
match_coverage_pct >= 90%        (project heuristic)
matching_valid = True            (Step 02)
twin_test_compliant = True       (Step 03)
smd_max < 0.10
```

These thresholds are configured as:

```python
THRESH_RATIO_3X = 3.0
THRESH_MATCH_COV_PCT = 90.0
THRESH_SMD_MAX = 0.10
```

The former `twin_pass_pct >= 30%` criterion is gone: STARR v1.0 does not allow trimming pairs after the pre-trend test.

---

## 13.2 Step 00b outputs

```text
comparison_summary.json
comparison_plots.png
recommendation.txt
```

The comparison runner reads metrics from:

```text
01_extract/extraction_report.json
02_matching/matching_summary.json
03_twin_test/twin_test_report.json
04_reference_area/reference_area_FINAL_manifest.json
```

---

## 13.3 How to interpret extent comparison

If the smallest sufficient extent is 10 km:

```python
DONOR_EXTENT_KM = 10
```

If no extent passes:

```text
[ ] check donor eligibility masks;
[ ] check that the exclusion shapefiles hold the land to remove, not the land to keep;
[ ] check raster alignment;
[ ] check donor/project covariate overlap;
[ ] check exact strata and Table 11 tolerances (unmatched_project_pixels.csv);
[ ] check NDVI trend quality;
[ ] consider testing extent > 30 km.
```

---

# 14. Recommended execution order

## 14.1 Single production run

Set the config in:

```text
00_STARR_run_steps_01_to_05.py
```

Then run:

```bash
python 00_STARR_run_steps_01_to_05.py
```

---

## 14.2 Donor extent comparison

Set:

```python
COMPARE_EXTENTS = ["full", 5, 10, 20, 30]
```

Then run:

```bash
python 00b_STARR_compare_extents.py
```

After reviewing the output recommendation, set the selected extent in:

```python
DONOR_EXTENT_KM = 10
```

or the selected value.

---

## 14.3 Manual step-by-step execution

Example:

```python
# Step 01
proj_df, donor_df, meta, out01 = s01.run_extraction(
    base_dirs=[BASE_DIR],
    donor_extent_km=DONOR_EXTENT_KM,
    run_id_base=RUN_ID_BASE,
    donor_exclusions=DONOR_EXCLUSIONS,
    pa_exclusions=PA_EXCLUSIONS,
    eligible_shapefile=ELIGIBLE_SHAPEFILE,
)

# Step 02
matched_df, weights, imp_df, smd_df, figs02, out02 = s02.run_matching_step(
    base_dirs=[out01],
    proj_df=proj_df,
    donor_df=None,
    meta=meta,
)

# Step 03
all_pairs, twin_pixels, twin_report, figs03, out03 = s03.run_twin_test(
    base_dirs=[out02],
    matched_df=matched_df,
    proj_df=proj_df,
    meta=meta,
)

# Step 04
bounds_gdf, mon_gdf, fig04, out04, manifest = s04.run_reference_area_lock(
    base_dirs=[out03],
    passed_df=twin_pixels,
    meta=meta,
    twin_report=twin_report,
)

# Step 05
run_root = Path(out01).parent

control_pixels, ci_summary, report, fig05, out05 = s05.run_baseline_ci_uncbsl(
    base_dirs=[run_root],
    twin_df=twin_pixels,
    manifest=manifest,
)
```

---

# 15. Pre-run checklist

Before running the pipeline:

```text
[ ] RUN_ID_BASE matches the GEE raster names.
[ ] Project raster exists: covariates_project_<RUN_ID_BASE>*.tif.
[ ] Donor raster exists: covariates_donor_<RUN_ID_BASE>*.tif.
[ ] BASE_DIR points to the folder containing the TIF files.
[ ] DONOR_EXCLUSIONS holds the Leakage Monitoring Zone.
[ ] The exclusion shapefiles have a valid CRS.
[ ] The exclusion shapefiles overlap the raster extent.
[ ] Project and donor rasters have the expected CRS and resolution.
[ ] Project and donor rasters contain the same covariate bands.
[ ] TEXTURE_USDA exists.
[ ] Annual NDVI bands follow the format NDVI_YYYY.
[ ] DONOR_EXTENT_KM is selected intentionally.
[ ] START_DATE is set in Covariate_Extraction.js.
[ ] Evidence of the same tenure status is ready for the PDD (Table 11): tenure is not extracted from GEE.
[ ] Leakage Monitoring Zone and donor exclusion layers are set (Step 01 / GEE).
[ ] The matching specification is reviewed and registered before outcomes are seen.
[ ] If running Step 05, carbon-stock change data and the carbon-model accuracy (RMSE, bias) are available.
[ ] If running Step 05, RUN_ID inside Step 05 matches the effective run ID.
[ ] Output folder does not contain stale outputs from a different run.
```

---

# 16. Post-run checklist

After the run:

```text
[ ] 01_extract/project_pixels_raw.parquet exists.
[ ] 01_extract/donor_pixels_raw.parquet exists.
[ ] 01_extract/extraction_report.json exists.
[ ] 02_matching/reference_area_pixels.parquet exists.
[ ] 02_matching/matching_summary.json exists.
[ ] 02_matching/SMD_table.csv exists.
[ ] 02_matching/matching_specification.json exists (keep its SHA-256 with the registration).
[ ] 03_twin_test/twin_tested_pixels.parquet exists.
[ ] 03_twin_test/twin_test_report.json exists.
[ ] 04_reference_area/reference_area_FINAL.gpkg exists.
[ ] 04_reference_area/reference_area_FINAL_manifest.json exists.
[ ] 04_reference_area/monitoring_points_FIXED.csv exists.
[ ] 05_baseline_CI_UNCBSL/baseline_CI90_UNCBSL_report.json exists, if Step 05 was run.
```

Recommended metric checks:

```text
[ ] n_donor / n_project >= 3.
[ ] match_coverage_pct >= 90%.
[ ] SMD_max < 0.10 and matching_valid = True.
[ ] pre-activity NDVI equivalence test passed.
[ ] twin_test_compliant = True.
[ ] reference_area_ha > 0 and the manifest has a baseline_validity_period.
[ ] Step 05 compliance_issues is empty.
```

---

# 17. Common failure points and fixes

## 17.1 No TIF found

Cause:

```text
RUN_ID_BASE does not match raster file names.
```

Fix:

Check that raster names follow:

```text
covariates_project_<RUN_ID_BASE>*.tif
covariates_donor_<RUN_ID_BASE>*.tif
```

Also check:

```text
BASE_DIR
file extension
hidden spaces
extra underscores
wrong run version
```

---

## 17.2 Project or donor dataframe is empty

Possible causes:

```text
wrong raster mask
wrong shapefile path
wrong shapefile CRS
shapefile does not overlap raster
donor extent too small
The exclusion layer removes everything (is it a layer of land to keep?)
```

Fix:

Run Step 01 without one spatial mask at a time:

```python
DONOR_EXCLUSIONS = None
PA_EXCLUSIONS = None
ELIGIBLE_SHAPEFILE = None
```

Then re-enable one filter at a time.

---

## 17.3 `TEXTURE_USDA` missing

Cause:

```text
One of the two covariate rasters has no TEXTURE_USDA band, or the band names were lost (mosaic, clip or copy in ArcGIS).
```

Fix:

Use the files exported by GEE as they are, from the same run. If the band is missing, export both rasters again with `Covariate_Extraction.js`.

---

## 17.4 Missing NDVI years

Cause:

```text
NDVI bands do not follow the NDVI_YYYY naming format.
```

Fix:

Rename or re-export bands using:

```text
NDVI_2013
NDVI_2014
NDVI_2015
NDVI_2016
NDVI_2017
```

---

## 17.5 Low match coverage

Possible causes: donor pool too small or too restrictive (extent, eligibility mask, exclusions), exact strata too narrow (texture, ecoregion, tenure), elevation/slope tolerances, caliper too tight, too few PS candidates.

Fix before the specification is registered: enlarge the donor extent, check the masks, increase `KNN_QUERY_CANDIDATES`. After registration the specification cannot change without a new registration.

---

## 17.6 SMD of 0.10 or more

The design is invalid (`matching_valid = False`). Check covariate units and outliers, the donor pool, and the propensity model covariates; then revise and re-register the design.

---

## 17.7 Pre-trend test fails

`twin_test_compliant = False`. Check the NDVI composites (years, cloud/shadow masking) and the pre-activity dynamics of the donor pool. Margins cannot be relaxed after the results are seen; revise the design or conclude that Track 1 is not suitable (§7.3.4.10).

---

## 17.8 Step 04 creates fragmented MultiPolygon

This is expected.

The final reference area is based on matched pixel-support cells. If matched pixels are spatially disconnected, the reference area will be a MultiPolygon.

Do not force a smoothed hull unless all included pixels are revalidated.

---

## 17.9 Step 05 reads wrong outputs

Cause:

```text
Step 05 internal RUN_ID does not match the effective run ID.
```

Fix:

Set:

```python
RUN_ID = "<RUN_ID_BASE>_ext10km"
```

or pass the run root explicitly from the main runner.

---

# 18. Methodological notes

The workflow follows these principles:

```text
[ ] The donor pool must represent eligible non-project control conditions.
[ ] Forest-at-T0 pixels are excluded from both project and donor where applicable.
[ ] Land that is not eligible is in DONOR_EXCLUSIONS, or ELIGIBLE_SHAPEFILE is set.
[ ] Matching is pre-registered propensity score matching (STARR v1.0 §7.3.4.5).
[ ] Balance is checked using SMD < 0.1 on every continuous covariate.
[ ] Pre-trends are tested with pre-registered equivalence / placebo tests; no pair trimming.
[ ] The final reference area is built from the full matched set, locked and hashed.
[ ] UNC_BSL is calculated from the locked matched reference pixels with their matching weights.
[ ] The carbon-model prediction error is part of the SE.
[ ] A negative reference rate is set to zero (no avoided-degradation credit).
```

---

# 19. GitHub implementation notes

Keep paths out of committed code where possible.

Recommended pattern:

```python
# config_local.py
# This file should be ignored by git.

RUN_ID_BASE = "Idiofa_Lobi_2018_buf50km_excl5km_WRB2_v07_raster"
BASE_DIR = "/content/drive/MyDrive/STARR_Idiofa_New_V2"
DONOR_EXTENT_KM = 10
DONOR_EXCLUSIONS = "/content/drive/MyDrive/STARR_Idiofa_New_V2/donor_exclusions.shp"
PA_EXCLUSIONS = "/content/drive/MyDrive/STARR_Idiofa_New_V2/pa_exclusions.shp"
```

Recommended `.gitignore`:

```text
# Local config
config_local.py
.env
*.env

# Outputs
STARR_outputs/
outputs/
logs/

# Heavy rasters
*.tif
*.tiff
*.vrt

# Vector data
*.gpkg
*.shp
*.shx
*.dbf
*.prj
*.cpg
*.qix

# Tables
*.parquet
*.csv

# Figures
*.png
*.jpg
*.jpeg

# Python
__pycache__/
*.pyc
.ipynb_checkpoints/

# OS
.DS_Store
Thumbs.db
```

Commit:

```text
scripts
README
lightweight configuration templates
small example metadata files
```

Do not commit:

```text
raw rasters
generated parquet files
full shapefile outputs
large diagnostics
project-specific private paths
```

---

# 20. Minimal reproducible configuration example

Example production configuration:

```python
DONOR_EXTENT_KM = 10

RUN_ID_BASE = "Idiofa_Lobi_2018_buf50km_excl5km_WRB2_v07_raster"

BASE_DIR = "/content/drive/MyDrive/STARR_Idiofa_New_V2"

DONOR_EXCLUSIONS = "/content/drive/MyDrive/STARR_Idiofa_New_V2/donor_exclusions.shp"
PA_EXCLUSIONS = "/content/drive/MyDrive/STARR_Idiofa_New_V2/pa_exclusions.shp"
```

Expected raster files:

```text
/content/drive/MyDrive/STARR_Idiofa_New_V2/
├── covariates_project_Idiofa_Lobi_2018_buf50km_excl5km_WRB2_v07_raster.tif
└── covariates_donor_Idiofa_Lobi_2018_buf50km_excl5km_WRB2_v07_raster.tif
```

Expected output folder:

```text
/content/drive/MyDrive/STARR_Idiofa_New_V2/
└── STARR_outputs/
    └── Idiofa_Lobi_2018_buf50km_excl5km_WRB2_v07_raster_ext10km/
```

If `DONOR_EXTENT_KM = "full"`:

```text
/content/drive/MyDrive/STARR_Idiofa_New_V2/
└── STARR_outputs/
    └── Idiofa_Lobi_2018_buf50km_excl5km_WRB2_v07_raster/
```

---

# 21. Final operational rule

Every run must be traceable through one consistent naming chain:

```text
RUN_ID_BASE
→ covariates_project_<RUN_ID_BASE>.tif
→ covariates_donor_<RUN_ID_BASE>.tif
→ DONOR_EXTENT_KM
→ effective_run_id
→ STARR_outputs/<effective_run_id>/
→ Step 01 outputs
→ Step 02 outputs
→ Step 03 outputs
→ Step 04 locked reference area
→ Step 05 UNCBSL report
```

If this chain is broken, the result is not reproducible and may combine files from different runs.

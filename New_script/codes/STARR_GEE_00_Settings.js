// ============================================================
// GOLD STANDARD STARR – Track 1 SEMDB
// GEE SCRIPT 0 — SETTINGS (the only file to edit for a new project)
//
// Order:  00 Settings → 01 Host region → 02 Covariates → Colab notebook or ArcGIS tool
//   01  STARR_GEE_01_HostRegion.js   final donor pool = host region minus forest at T0
//   02  Covariate_Extraction.js      covariates on that donor pool and on the Activity Area
// Exclusions (leakage zone, protected areas, mining, other projects...) are NOT set here:
// they are applied in the notebook / ArcGIS tool as one dissolved shapefile for the donor and
// one for the Activity Area.
//
// Save this file in the Code Editor and write its path in SETTINGS_PATH of scripts 01 and 02,
// e.g. 'users/<owner>/<repo>:STARR/00_Settings'.
// ============================================================

// ── 1. PROJECT ──
var PROJECT_NAME = 'Idiofa_Lobi';
var RUN_ID       = 'Idiofa_Lobi_2018_STARRv1_v12';    // in every asset and file name: no spaces
var T0_YEAR      = 2018;                              // year of the activity start
var START_DATE   = '';                                // 'YYYY-MM-DD' in T0_YEAR; '' = 1 January

// ── 2. ASSETS ──
var ASSET_FOLDER  = 'projects/giscentral-gee/assets/Idiofa_lobi';   // the scripts save here
var PROJECT_ASSET = ASSET_FOLDER + '/Final_PA_NoPlant_ForGEE';      // Activity Area (polygons)
// Forest / non-forest or land-cover map at T0 (image, first band). VALUE 1 IS ALWAYS FOREST.
// One id, or a list of ids mosaicked in order (the first one wins where they overlap).
var LULC_T0_ASSET = '';
var LULC_T0_YEAR  = null;                             // year of that map, e.g. 2018
// 'fnf'  = forest / non-forest only. The woody stratum of script 02 then uses a global map.
// 'lulc' = several land-cover classes. The same map also gives the woody stratum (§7.3.4.6):
//          write its legend in LULC_GROUPS. Classes left out (settlements, water) are dropped
//          from the covariates of the donor pool and of the Activity Area.
//          Code 0 counts as a class only when it is listed here; otherwise it is "no data".
var LULC_T0_TYPE  = 'lulc';
var LULC_GROUPS   = [
  // group: 1 cropland, 3 forest, 4 shrubland, 5 grassland, 8 bare soil | codes: values of YOUR map
  { group: 5, codes: [0] },   // grassland
  { group: 3, codes: [1] },   // forest (always 1)
  { group: 4, codes: [3] }    // shrubland          (2 = settlements: dropped)
];
// Tenure (Table 11): a layer, or ONE documented regime for the whole host region.
var TENURE_ASSET            = '';
var TENURE_DECLARED_UNIFORM = '';                     // e.g. 'Communal (customary)'

// ── 3. HOST REGION ──
var ECOREGION_NAMES = ['Southern Congolian forest-savanna'];        // RESOLVE 2017, ECO_NAME
var COUNTRY_NAME    = 'Democratic Republic of the Congo';           // FAO GAUL 2015, ADM0_NAME
var HOST_BUFFER_KM  = 100;                                          // around the Activity Area

// ── 4. EXPORT ──
var EXPORT_FOLDER = 'Idiofa_Lobi_v12';                // Google Drive folder
var EXPORT_CRS    = 'EPSG:32734';                     // UTM zone of the project
var SCALE_M       = 30;


// ────────────────────────────────────────────────────────────
// Nothing to edit below
// ────────────────────────────────────────────────────────────
exports.settings = {
  PROJECT_NAME: PROJECT_NAME, RUN_ID: RUN_ID, T0_YEAR: T0_YEAR, START_DATE: START_DATE,
  ASSET_FOLDER: ASSET_FOLDER, PROJECT_ASSET: PROJECT_ASSET,
  LULC_T0_ASSET: LULC_T0_ASSET, LULC_T0_YEAR: LULC_T0_YEAR, LULC_T0_TYPE: LULC_T0_TYPE,
  LULC_GROUPS: LULC_GROUPS, TENURE_ASSET: TENURE_ASSET, TENURE_DECLARED_UNIFORM: TENURE_DECLARED_UNIFORM,
  ECOREGION_NAMES: ECOREGION_NAMES, COUNTRY_NAME: COUNTRY_NAME, HOST_BUFFER_KM: HOST_BUFFER_KM,
  EXPORT_FOLDER: EXPORT_FOLDER, EXPORT_CRS: EXPORT_CRS, SCALE_M: SCALE_M,
  // Written by script 01, read by script 02
  HOST_REGION_ASSET: ASSET_FOLDER + '/STARR_host_region_' + RUN_ID,
  DONOR_ASSET:       ASSET_FOLDER + '/STARR_donor_' + RUN_ID
};

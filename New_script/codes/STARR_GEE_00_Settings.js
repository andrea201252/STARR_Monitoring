// ============================================================
// GOLD STANDARD STARR – Track 1 SEMDB
// GEE SCRIPT 0 — PROJECT SETTINGS (the only file edited by hand for a new project)
//
// Loaded with require() by:
//   STARR_GEE_01_HostRegion.js   (host region + exclusions -> assets, run once)
//   Covariate_Extraction.js      (covariates clipped to those assets)
// Keep this file in the same Code Editor repository; both scripts point to it with
// SETTINGS_PATH, e.g. 'users/UI_Applicability/Tools:GoldStandard_STARR/00_Settings'.
// Any key left out here takes the default written in the calling script.
// Methodological constants (pre-trend years, NDVI season, cloud filter, CHM breaks...) are
// NOT here: they belong to the pre-registered specification, not to the project.
// ============================================================

var PROJECT_NAME = 'Idiofa_Lobi';
var T0_YEAR      = 2018;
var RUN_ID       = 'Idiofa_Lobi_2018_STARRv1_v11';
var ASSET_FOLDER = 'projects/giscentral-gee/assets/Idiofa_lobi';

exports.settings = {
  PROJECT_NAME: PROJECT_NAME,

  // ── Project and dates ──
  PROJECT_ASSET: ASSET_FOLDER + '/Final_PA_NoPlant_ForGEE',
  T0_YEAR:       T0_YEAR,
  START_DATE:    '',                     // 'YYYY-MM-DD' in T0_YEAR; '' = 1 January (flagged)
  RUN_ID:        RUN_ID,

  // ── Host region (§7.3.4.4) ──
  ECOREGION_NAMES: ['Southern Congolian forest-savanna'],     // RESOLVE 2017 ECO_NAME
  COUNTRY_NAME:    'Democratic Republic of the Congo',        // FAO GAUL 2015 ADM0_NAME
  CLIP_TO_COUNTRY: true,
  HOST_BUFFER_KM:  100,                  // script 1 (fixed buffer)
  MAX_DISTANCE_FROM_PROJECT_KM: 100,     // script 2 when it builds the region itself

  // ── Outputs ──
  ASSET_FOLDER:  ASSET_FOLDER,
  EXPORT_FOLDER: 'Idiofa_Lobi_v11',      // Google Drive folder
  EXPORT_CRS:    'EPSG:32734',           // UTM 34S (Idiofa); Muraca 'EPSG:32736'
  SCALE_M:       30,
  // Written by script 1, read by script 2 (derived: nothing to copy by hand).
  HOST_REGION_ASSET: ASSET_FOLDER + '/STARR_host_region_' + RUN_ID,
  EXCLUSION_ASSET:   ASSET_FOLDER + '/STARR_exclusions_' + RUN_ID,

  // ── Donor exclusions (§7.3.4.8, A1.2.2) ──
  LMZ_ASSET:               '',           // Leakage Monitoring Zone; '' = provisional buffer below
  CONTROL_EXCLUSION_KM:    5,
  EXCLUDE_PROTECTED_AREAS: true,
  WDPA_ASSET:              'WCMC/WDPA/current/polygons',   // use a dated version before the lock
  DONOR_EXCLUSION_ASSETS: {
    mining: ['projects/sat-io/open-datasets/global-mining/global_mining_polygons',
             'projects/sat-io/open-datasets/global-mining/global_mining_footprints'],
    third_party_carbon:  [],
    non_carbon_planting: [],
    other:               []
  },
  DONOR_EXCLUSION_NONE_FOUND: [],

  // ── Eligibility (polygon tables uploaded as assets) ──
  ELIGIBLE_ASSET:  '',                   // Eligible_FNF_fullBuffer: keep the donor inside it
  FOREST_T0_ASSET: '',                   // FNF18_fullBuffer: remove; '' if ELIGIBLE_ASSET has no forest
  // Donor shapefile (one feature); the exact donor area stays the 30 m exclusion raster
  DONOR_POLYGON_SCALE_M: 90,
  DONOR_MIN_PATCH_HA:    5,

  // ── Tenure (Table 11) ──
  TENURE_ASSET:            '',
  TENURE_DECLARED_UNIFORM: '',           // e.g. 'Communal (customary)' with documentation

  // ── Land cover for the woody stratum (own classification, year before the start) ──
  LANDCOVER_SOURCE: 'own',               // 'own' | 'auto' (global maps, tests only)
  OWN_LULC_ASSET:   '',                  // id, or list; entries may be {id, from: [..], to: [..]}
  OWN_LULC_YEAR:    null,                // e.g. 2017 for Idiofa
  OWN_LULC_GROUPS:  [],                  // [{ group: 3, codes: [1] }, ...] from the legend
  ALLOW_POST_START_STRATUM: false,       // true only as a documented deviation (A1.3.1)

  // ── Canopy height for the stratum ──
  CHM_SOURCE:            'glad_epoch',   // GLAD 30 m, latest epoch before T0 (Idiofa -> 2015)
  CHM_PRECOMPUTED_ASSET: '',

  // ── Optional / cost ──
  INCLUDE_SOC:      false,
  SOC_ASSET:        '',
  HEAVY_GEE_AUDITS: false,
  MAP_PREVIEW:      false
};

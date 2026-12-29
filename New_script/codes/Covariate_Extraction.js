// ============================================================
// GOLD STANDARD STARR – Track 1 SEMDB
// RASTER-FIRST PIPELINE — v11, aligned with STARR v1.0 (GS4GG PAA M400-20, 23/12/2026)
//
// GEE export strategy: export ALL pixels with valid covariates and
// non-permanent-water. The forest/non-forest filter and eligible areas are
// applied in Python (Step 01) using two local shapefiles on Drive.
//
// COVARIATES (Table 11, §7.3.4.6, Annex 1 A1.3.1)      band             use in Step 02
//   Soil texture (USDA class, HWSD2)                   TEXTURE_USDA     exact
//   Soil group (non-soil mask, fallback for texture)   WRB2_CODE        -
//   Elevation / slope (SRTM)                           elevation, slope_deg   ±200 m / ±10° + SMD
//   Mean annual precipitation (WorldClim)              precip_mm_yr     SMD
//   Level-3 ecoregion (RESOLVE ECO_ID)                 ecoregion        exact
//   Tenure status (project layer)                      tenure           exact
//   NDVI of the 5 years before the start date          NDVI_YYYY        equivalence (Table 11)
//   NDVI, 2-year composites over the 10 years before   NDVI2_YYYY       pre-trend test (Step 03)
//   Latest pre-start NDVI                              NDVI_t0          PS + SMD
//   5-year NDVI slope                                  NDVI_slope_5yr   diagnostic only, NOT in the PS
//   Land cover x canopy-height stratum (WorldCover     woody_class      exact (stratification only)
//     2021, or GLC_FCS30D for starts up to 2021,       landcover_fine, chm_mean_m: audit only
//     x canopy-height class, GLAD 30 m by default)
//   Additional (OFF by default since v11): soil carbon     SOC_g_kg   SMD
//   Distance to roads: REMOVED (Andrea, 2026-12-29)
//
// NEW IN v11 (thread "Rivedere la pipeline e testarla su dati reali", 2026-12-28):
//   - Pre-trend test over PRETREND_YEARS = 10 pre-start years, one 2-year composite every
//     2 years (NDVI2_<last year of the pair>). Those years are not used by the matching,
//     except through NDVI_t0 and the Table 11 5-year mean, so the test is no longer circular.
//   - NDVI_slope_5yr stays as an audit band but is no longer a propensity-score covariate.
//   - Dynamic World removed (Andrea: not accurate enough for African landscapes). Woody
//     stratum = land-cover group x canopy-height class (CHM_SOURCE, GLAD 30 m default). Land cover = the project's
//     own supervised LULC classification of the year before the start (default); global maps
//     (WorldCover 2021, or GLC_FCS30D for starts up to 2021) only for tests. The CHM is used only
//     to stratify, never as a continuous covariate.
//   - Precipitation is checked through SMD < 0.1 only (Table 11); the optional donor cut
//     DONOR_PRECIP_MARGIN_MM is off by default.
//   - Canopy height from GLAD 30 m by default (CHM_SOURCE): Meta 1 m aggregated on the fly
//     cost ~10^5 EECU-s on a 9,000 km2 buffer.
//   - SOC OFF by default, distance to roads removed (not in Table 11); TENURE_DECLARED_UNIFORM for
//     host regions with one documented regime and no tenure layer.
//   - Landsat 9 on, scene cloud filter 70% (pixel QA masks the clouds), QA cirrus and
//     dilated-cloud bits masked.
//
// NEW IN v10:
//   - START_DATE: no covariate uses images acquired on or after the activity start
//     date (A1.3.1). NDVI_t0 used to be the season AFTER 1 January of T0.
//   - New bands: tenure, ecoregion, TEXTURE_USDA, woody_class, canopy_height_m
//   - Donor exclusions by category, exported as a map and with their effect on the
//     donor pool and on the covariate balance (§7.3.4.8, A1.4.3)
//   - Data-source table and run parameters exported as CSV (A1.4.1)
//   - Fixed 30 m grid and explicit nodata value in the exported rasters (A1.1.2)
//   - The console ends with the list of inputs that are still missing
// ============================================================


// ────────────────────────────────────────────────────────────
// 0. USER INPUTS
// ────────────────────────────────────────────────────────────

// ── SETTINGS (nested code) ──
// Project values are set by hand ONCE in STARR_GEE_00_Settings.js and loaded here with
// require(). Copy that script into the Code Editor and put its path below (Owner repo path +
// ':' + folder/script). '' = use the defaults written in this script.
var SETTINGS_PATH = '';   // e.g. 'users/<owner>/<repo>:STARR/00_Settings'
var S = SETTINGS_PATH !== '' ? require(SETTINGS_PATH).settings : {};
function setting(name, dflt) { return S[name] !== undefined ? S[name] : dflt; }
if (SETTINGS_PATH !== '') print('Settings loaded from ' + SETTINGS_PATH + ' (project: ' + S.PROJECT_NAME + ')');

// GEE SCRIPT 2 OF 2. Run STARR_GEE_01_HostRegion.js first (same RUN_ID, EXPORT_CRS, SCALE_M)
// and set the two assets it writes: the covariates are then clipped to the saved host region
// and the saved exclusion raster, instead of rebuilding buffers, intersections and exclusion
// masks in every export task. '' = old behaviour (everything built here).
var HOST_REGION_ASSET = setting('HOST_REGION_ASSET', '');   // e.g. 'projects/giscentral-gee/assets/Idiofa_lobi/STARR_host_region_<RUN_ID>'
var EXCLUSION_ASSET   = setting('EXCLUSION_ASSET', '');   // e.g. 'projects/giscentral-gee/assets/Idiofa_lobi/STARR_exclusions_<RUN_ID>'

var PROJECT_ASSET = setting('PROJECT_ASSET', 'projects/giscentral-gee/assets/Idiofa_lobi/Final_PA_NoPlant_ForGEE');

// RESOLVE 2017 ecoregion(s) that contain the Activity Area. With more than one,
// Step 02 still matches only inside the same ecoregion.
var ECOREGION_NAMES = setting('ECOREGION_NAMES', ['Southern Congolian forest-savanna']);
var COUNTRY_NAME    = setting('COUNTRY_NAME', 'Democratic Republic of the Congo');

var T0_YEAR     = setting('T0_YEAR', 2018);
// Activity start date, 'YYYY-MM-DD', in T0_YEAR. If empty, 1 January of T0_YEAR is
// used, so that nothing observed during T0_YEAR enters the covariates.
var START_DATE  = setting('START_DATE', '');
// Table 11 vegetation history: annual NDVI of the MATCH_YEARS years before the start.
var MATCH_YEARS = 5;
// Pre-trend test (Step 03, §7.3.4.9-10): PRETREND_YEARS before the start, one composite
// every PRETREND_STEP_YEARS years. Andrea, 2026-12-29: back to the STARR minimum of 5 years
// (10 years of Landsat cost too much and are not required). With 5 years and step 1 the
// test reuses the annual NDVI_<year> bands: no extra composites are computed.
var PRETREND_YEARS      = 5;
var PRETREND_STEP_YEARS = 1;
// A pixel needs at least this many valid 2-year composites (out of PRETREND_YEARS / step).
var MIN_VALID_PERIODS   = 4;
var SCALE_M     = setting('SCALE_M', 30);

var RUN_ID        = setting('RUN_ID', 'Idiofa_Lobi_2018_STARRv1_v11');
var EXPORT_FOLDER = setting('EXPORT_FOLDER', 'Idiofa_Lobi_v11');

// Donor search buffer around the PA (ignored when HOST_REGION_ASSET is set: script 1 fixes it).
var MAX_DISTANCE_FROM_PROJECT_KM = setting('MAX_DISTANCE_FROM_PROJECT_KM', 100);

// ── TENURE (Table 11: matched units share the same Tenure Status) ──
// Project-specific layer covering the Activity Area AND the donor search zone.
// Polygons: TENURE_PROPERTY holds one of the values in TENURE_CLASSES. The band is a
// sum of 1, 2, 4, ... (order of the list), so land under two regimes gets its own
// value (e.g. Communal + Private = 3). Pixels without tenure information are dropped.
// Image: set TENURE_IS_IMAGE = true; integer class codes in the first band, 0 = unknown.
var TENURE_ASSET    = setting('TENURE_ASSET', '');
var TENURE_IS_IMAGE = setting('TENURE_IS_IMAGE', false);
var TENURE_PROPERTY = setting('TENURE_PROPERTY', 'tenure');
var TENURE_CLASSES  = setting('TENURE_CLASSES', ['Communal', 'Private', 'State']);
// Without a tenure layer (the usual case in rural Africa): when the whole host region is under
// ONE documented regime (e.g. customary/communal land), declare it here. No band is exported;
// concessions, protected areas and private titles must be masked (DONOR_EXCLUSION_ASSETS),
// the regime documented with legal sources and community consultation, and Step 02 run with
// matching.tenure_declared_uniform = true in the specification JSON. Confirm with the VVB.
var TENURE_DECLARED_UNIFORM = setting('TENURE_DECLARED_UNIFORM', '');   // e.g. 'Communal (customary)'; '' = not declared

// ── LAND COVER AND WOODY STRUCTURE STRATUM (before the start date) ──
// (§7.3.4.4, §7.3.4.6, Table 11, A1.1.2, A1.3.4)
// 'glc_chm' = land-cover group x canopy-height class, matched exactly in Step 02:
//    woody_class = 10 x land-cover group + height class (1: < CHM_BREAKS_M[0],
//    2: between, 3: >= CHM_BREAKS_M[1]); e.g. 42 = shrubland, 2-5 m.
//    Land cover (Andrea, 2026-12-28), LANDCOVER_SOURCE:
//      'own'  = DEFAULT and preferred: the project's own supervised LULC classification
//               (the one built for eligibility), covering the Activity Area AND the whole
//               donor search zone, dated the year before the start, with its own accuracy
//               assessment. Codes are mapped to groups with OWN_LULC_GROUPS. Method, classes
//               and accuracy are pre-registered before the matching.
//      'auto' = global maps, only for tests or when 'own' is not ready:
//      - start after WORLDCOVER_YEAR (all current projects but Idiofa): ESA WorldCover 2021,
//        10 m → dominant class of the 30 m pixel; mixed (group 0) when its share is below
//        WORLDCOVER_MIXED_SHARE. Groups: 1 cropland (40), 2 tree cover (10), 4 shrubland (20),
//        5 grassland (30), 6 sparse/bare (60), 7 wetland (90, 95), 9 moss and lichen (100);
//        dropped: built-up (50), snow (70), water (80).
//      - older starts (Idiofa, 2018): GLC_FCS30D (Zhang et al. 2024, Landsat 30 m, annual
//        2000-2022), year before the start date. Groups (PROPOSAL, LCCS codes):
//      1 cropland (10, 11, 12, 20)        2 open forest (51, 61, 71, 81, 91)
//      3 closed forest (52, 62, 72, 82, 92)   4 shrubland (120, 121, 122)
//      5 grassland (130)                   6 sparse vegetation (140, 150, 152, 153)
//      7 wetland (181-187)                 8 bare (200, 201, 202)
//      dropped: impervious (190), water (210), ice (220), fill (0, 250)
//    Canopy height = CHM_SOURCE (GLAD 30 m default; see the cost note there), used ONLY for this
//    stratification (Andrea, 2026-12-28), never as a continuous covariate.
//    Dynamic World is not used (Andrea: not accurate enough for African landscapes).
// 'asset' = locally validated map: integer classes in the first band of WOODY_CLASS_ASSET,
//    dated before the start date.
// 'none'  = no band: the evidence must then come from outside the pipeline.
var WOODY_SOURCE       = 'glc_chm';
var WOODY_CLASS_ASSET  = '';
var LANDCOVER_SOURCE   = setting('LANDCOVER_SOURCE', 'own');                    // 'own' | 'auto'
// Own classification: image asset id, or a LIST of ids (e.g. project area + donor pool
// tiles, same legend) mosaicked in order (first listed wins where they overlap).
// First band = class code, 0 = nodata. An entry can also be { id: '...', from: [..], to: [..] }
// to recode a map with another legend onto the common one (codes not in 'from' are dropped;
// use this when 0 is a real class). Year of the classification below.
var OWN_LULC_ASSET     = setting('OWN_LULC_ASSET', '');
var OWN_LULC_YEAR      = setting('OWN_LULC_YEAR', null);                     // e.g. 2024 for a 2025 start, 2017 for Idiofa
// Class code of the asset → stratum group (same group numbers as below). Adapt to the
// legend of the classification; codes not listed (e.g. water, built-up) are dropped.
var OWN_LULC_GROUPS = setting('OWN_LULC_GROUPS', [
  { group: 3, codes: [1] },   // forest
  { group: 4, codes: [2] },   // shrubland
  { group: 1, codes: [3] },   // cropland
  { group: 5, codes: [4] },   // grassland
  { group: 8, codes: [6] }    // bare soil   (5 = water: dropped)
]);
var WORLDCOVER_ASSET   = 'ESA/WorldCover/v200';
var WORLDCOVER_YEAR    = 2021;
var WORLDCOVER_MIXED_SHARE = 0.6;                  // PROPOSAL: fix in the pre-registration.
var WORLDCOVER_GROUPS = [
  { group: 1, codes: [40] }, { group: 2, codes: [10] }, { group: 4, codes: [20] },
  { group: 5, codes: [30] }, { group: 6, codes: [60] }, { group: 7, codes: [90, 95] },
  { group: 9, codes: [100] }
];
var GLC_ASSET          = 'projects/sat-io/open-datasets/GLC-FCS30D/annual';  // b1 = 2000 ... b23 = 2022
var GLC_FIRST_YEAR     = 2000;
var GLC_LAST_YEAR      = 2022;
var GLC_GROUPS = [
  { group: 1, codes: [10, 11, 12, 20] },
  { group: 2, codes: [51, 61, 71, 81, 91] },
  { group: 3, codes: [52, 62, 72, 82, 92] },
  { group: 4, codes: [120, 121, 122] },
  { group: 5, codes: [130] },
  { group: 6, codes: [140, 150, 152, 153] },
  { group: 7, codes: [181, 182, 183, 184, 185, 186, 187] },
  { group: 8, codes: [200, 201, 202] }
];
// Canopy height used ONLY for the height class of the stratum. COST: the stratum is computed
// on every 30 m pixel of the donor search zone, so the CHM resolution drives the bill.
//   'glad' (DEFAULT): GLAD Landsat-GEDI forest height 2019, native 30 m (Potapov et al. 2021),
//          no resampling -> cheap. Trees >= 3 m; lower vegetation reads ~0, so the first break is 3 m.
//   'eth'  : ETH 10 m canopy height 2020 (Lang et al. 2023), 9 px per 30 m pixel -> moderate.
//   'meta' : Meta/WRI 1 m (Tolan et al. 2024), ~900 px per 30 m pixel -> VERY expensive on a
//          large buffer (hundreds of thousands of EECU-s). Use only via CHM_PRECOMPUTED_ASSET.
// CHM_PRECOMPUTED_ASSET: a 30 m height image already exported once (any source); if set, it is
// used as is and no CHM is computed here.
//   'glad_epoch' (DEFAULT): GLAD GLCLU2020 forest height 2000/2005/2010/2015/2020, 30 m, single
//          images; the latest epoch BEFORE the start year is used (Idiofa 2018 -> 2015,
//          Muraca 2025 -> 2020), so the stratum stays pre-start (A1.3.1) at no resampling cost.
var CHM_SOURCE            = setting('CHM_SOURCE', 'glad_epoch');         // 'glad_epoch' | 'glad' | 'eth' | 'meta'
var CHM_PRECOMPUTED_ASSET = setting('CHM_PRECOMPUTED_ASSET', '');
var GLAD_EPOCH = [2020, 2015, 2010, 2005, 2000].filter(function (y) { return y < T0_YEAR; })[0] || 2000;
var CHM_SOURCES = {
  glad_epoch: { asset: 'projects/glad/GLCLU2020/Forest_height_' + GLAD_EPOCH, year: GLAD_EPOCH,
          native_m: 30, image: true, breaks: [3, 5],
          label: 'GLAD GLCLU2020 forest height ' + GLAD_EPOCH + ' (Landsat-GEDI, 30 m)' },
  glad: { asset: 'projects/sat-io/open-datasets/GLAD/GEDI_V27', year: 2019, native_m: 30,
          label: 'GLAD forest height 2019 (Landsat-GEDI, 30 m)', breaks: [3, 5] },
  eth:  { asset: 'users/nlang/ETH_GlobalCanopyHeight_2020_10m_v1', year: 2020, native_m: 10,
          label: 'ETH canopy height 2020 (10 m)', breaks: [2, 5] },
  meta: { asset: 'projects/sat-io/open-datasets/facebook/meta-canopy-height', year: 2020, native_m: 1,
          label: 'Meta/WRI canopy height (1 m, imagery mostly 2018-2020)', breaks: [2, 5] }
};
var CHM_ASSET          = CHM_PRECOMPUTED_ASSET !== '' ? CHM_PRECOMPUTED_ASSET : CHM_SOURCES[CHM_SOURCE].asset;
var CHM_LATEST_YEAR    = CHM_SOURCES[CHM_SOURCE].year;
var CHM_BREAKS_M       = CHM_SOURCES[CHM_SOURCE].breaks;   // PROPOSAL: fix in the pre-registration.
// Use the CHM even when its imagery is NOT older than the start date (e.g. Idiofa, start
// 2018, imagery up to 2020). A1.3.1 asks for pre-start covariates: this is a DEVIATION to
// justify in the PDD. The export then adds a contamination check (dry-season NDVI change
// from the last pre-start year to CHM_LATEST_YEAR, Activity Area vs donor, per stratum).
var ALLOW_POST_START_STRATUM = setting('ALLOW_POST_START_STRATUM', false);

// ── ADDITIONAL COVARIATES (not in Table 11) — OFF by default (Andrea, 2026-12-28) ──
// SOC: image in t/ha (band keeps the name SOC_g_kg because the Python steps look for it).
var INCLUDE_SOC           = setting('INCLUDE_SOC', false);
var SOC_ASSET             = setting('SOC_ASSET', '');

// ── DONOR-POOL EXCLUSIONS (STARR v1.0 §7.3.4.4, §7.3.4.8, Annex 1 A1.2.2) ──
// Leakage Monitoring Zone: risk-based polygon delineated under Section 10.4.7-10.4.9
// (mobility of displaced activities, land suitability, tenure, access...).
// It MUST be excluded from the donor pool. Upload it as an asset and set its id here.
var LMZ_ASSET = setting('LMZ_ASSET', '');
// Provisional only: used when LMZ_ASSET is empty. STARR v1.0 replaced the fixed
// 5 km exclusion with the risk-based LMZ; a fixed distance does not replace it
// (A1.2.2), so the export prints a warning until LMZ_ASSET is set.
var CONTROL_EXCLUSION_KM = setting('CONTROL_EXCLUSION_KM', 5);
// Protected areas are masked from the donor pool (WDPA, polygons). 'current' changes
// every month: before locking the donor pool, set a dated version
// ('WCMC/WDPA/YYYYMM/polygons') so that the export can be reproduced.
var EXCLUDE_PROTECTED_AREAS = setting('EXCLUDE_PROTECTED_AREAS', true);
var WDPA_ASSET = setting('WDPA_ASSET', 'WCMC/WDPA/current/polygons');
// Other areas to mask (FeatureCollection asset ids, polygons), by category. The mining
// layers are global and incomplete: add local concessions. The other lists are
// project-specific; the console warns while they are empty.
var DONOR_EXCLUSION_ASSETS = setting('DONOR_EXCLUSION_ASSETS', {
  mining: [
    'projects/sat-io/open-datasets/global-mining/global_mining_polygons',
    'projects/sat-io/open-datasets/global-mining/global_mining_footprints'
  ],
  third_party_carbon:  [],
  non_carbon_planting: [],
  other:               []
});
// Categories checked by the project with no such area found in the donor search zone
// (keep the evidence for the PDD), e.g. ['third_party_carbon'].
var DONOR_EXCLUSION_NONE_FOUND = setting('DONOR_EXCLUSION_NONE_FOUND', []);

var CLIP_TO_COUNTRY = setting('CLIP_TO_COUNTRY', true);

// Mean annual precipitation: Table 11 sets NO threshold. It asks for the same L3 ecoregion
// and treats precipitation as a continuous covariate balanced under SMD < 0.1 (Step 02).
// So no precipitation cut by default. Optional host-region cut (Activity Area range ± margin,
// mm/yr) only if justified and pre-registered; null = off (default, Andrea 2026-12-28).
var DONOR_PRECIP_MARGIN_MM = null;

var WATER_OCCURRENCE_THRESHOLD = 60;


// Scene-level filter only: clouds are masked per pixel with QA_PIXEL. 10% left too few
// scenes in the rainy season.
var CLOUD_COVER_MAX = 70;
var MIN_VALID_YEARS = 4;

var EXPORT_CRS = setting('EXPORT_CRS', 'EPSG:32734');   // UTM 34S (Idiofa); Muraca = 'EPSG:32736'

// Nodata value of the exported rasters. Step 01 drops a pixel if any band is nodata.
var NODATA = -9999;

var DIAGNOSTIC_SCALE_M = 1000;
// Scale of the exported audit table.
var AUDIT_SCALE_M = 100;
// COST CONTROL. Every console print, polygon export or audit table that reads the covariate
// stack makes Earth Engine recompute the whole stack (10 years of Landsat composites, the
// stratum...) over the full donor zone: each one costs about as much as the raster export.
// false (DEFAULT): only the two covariate rasters, the boundaries, the exclusion map and the
// metadata tables (sources, parameters) are exported; area/balance audits are computed in
// Python from the downloaded rasters. true: also the console diagnostics, the valid-area
// polygons and the audit_areas_/audit_balance_ tables (several times the cost).
var HEAVY_GEE_AUDITS = setting('HEAVY_GEE_AUDITS', false);
// Map layers are computed tile by tile while you look at them and are billed too.
var MAP_PREVIEW = setting('MAP_PREVIEW', false);

// ── NDVI compositing: SEASON + STATISTIC ──────────────────
// Southern hemisphere (Mozambique). Choose the annual NDVI composite window:
//   'growing' (A) = growing season: dec(year-1) → apr(year)  [green peak]
//   'dry'     (C) = dry season:      may → sep (same year)  [stable, few clouds]
//   'annual'      = the 12 months of each year before the start date
// Change ONLY this line to test A vs C without touching anything else.
var NDVI_SEASON         = 'growing';   // 'growing' | 'dry' | 'annual'
// Statistic of the seasonal composite:
//   'median' (robust), 'p90' (near the peak), 'max' (greenest pixel)
var NDVI_COMPOSITE_STAT = 'median';    // 'median' | 'p90' | 'max'

// Landsat 8 + 9 (L9 from 2021-10). Same sensor design and Collection 2 scaling.
var USE_L9 = true;                     // false = only L8 | true = L8 + L9
// Pre-2013 windows (e.g. Idiofa, start 2018, 10 pre-trend years back to 2008): Landsat 5 TM
// and Landsat 7 ETM+ C2 L2, harmonised to OLI with Roy et al. (2016) OLS coefficients
// (ETM+ -> OLI; TM treated as ETM+). Used only before LEGACY_LANDSAT_END, i.e. where L8 is
// missing; Landsat 7 SLC-off stripes (since 2003-05-31) are filled by the multi-scene composite.
var USE_LEGACY_LANDSAT = true;
var LEGACY_LANDSAT_END = '2013-06-01';


// ────────────────────────────────────────────────────────────
// 1. HELPERS
// ────────────────────────────────────────────────────────────

// Inputs still missing for STARR v1.0. Printed at the end and exported.
var GAPS = [];
function gap(msg) { GAPS.push(msg); }

function isoDate(y, m, d) {
  return new Date(Date.UTC(y, m - 1, d)).toISOString().slice(0, 10);
}

function fcFromGeom(geom) {
  return ee.FeatureCollection([ee.Feature(geom)]);
}

function safeIntersect(g1, g2) {
  return ee.Geometry(g1).intersection(ee.Geometry(g2), ee.ErrorMargin(100));
}

// Client-side list of {property: value} → table without geometry.
function tableFc(rows) {
  return ee.FeatureCollection(rows.map(function (r) { return ee.Feature(null, r); }));
}

// Intersections and differences leave points and lines where two borders only touch. They
// have no area, and a shapefile refuses them.
function polygonsOnly(geom) {
  var parts = ee.Geometry(geom).geometries().map(function (g) {
    g = ee.Geometry(g);
    return ee.Feature(g, { gtype: g.type() });
  });
  return ee.FeatureCollection(parts)
    .filter(ee.Filter.inList('gtype', ['Polygon', 'MultiPolygon']))
    .geometry(ee.ErrorMargin(1));
}
function cleanGeom(geom) {
  return polygonsOnly(ee.Geometry(geom)
    .buffer(0,    ee.ErrorMargin(1))
    .dissolve(    ee.ErrorMargin(1))
    .buffer(0,    ee.ErrorMargin(1)));
}

function addAreaHa(f) {
  return f.set('area_ha', f.geometry().area(ee.ErrorMargin(1)).divide(10000));
}

function areaHa(maskImg, geom, scale) {
  return ee.Image.pixelArea().divide(10000)
    .updateMask(maskImg)
    .reduceRegion({
      reducer: ee.Reducer.sum(),
      geometry: geom,
      scale: scale,
      maxPixels: 1e13,
      bestEffort: true,
      tileScale: 4
    }).get('area');
}

function polygonOnlyFc(fc, label) {
  fc = ee.FeatureCollection(fc).map(function(f) {
    // buffer(0) on a GeometryCollection returns a MultiPolygon
    // keeping only the polygonal parts — it is the most robust way in GEE
    var g0 = ee.Geometry(f.geometry()).buffer(0, ee.ErrorMargin(10));
    return ee.Feature(g0, f.toDictionary())
      .set('_gtype0', g0.type())
      .set('_src', label);
  });

  print(label + ' geometry type histogram:', fc.aggregate_histogram('_gtype0'));

  var out = fc
    .filter(ee.Filter.inList('_gtype0', ['Polygon', 'MultiPolygon']))
    .map(function(f) {
      return ee.Feature(cleanGeom(f.geometry()), {
        runid: RUN_ID, t0: T0_YEAR, src: label, typ: 'PA'
      });
    }).map(addAreaHa);

  print(label + ' polygon features kept:', out.size());
  return out;
}

function maskToPolygonFc(maskImg, geom, label, scale) {
  var maskBinary = ee.Image(1)
    .updateMask(maskImg)
    .rename('mask')
    .toByte()
    .clip(geom);
  var vectors = maskBinary.reduceToVectors({
    geometry: geom,
    crs: EXPORT_CRS,
    scale: scale,
    geometryType: 'polygon',
    eightConnected: true,
    labelProperty: 'maskval',
    reducer: ee.Reducer.countEvery(),
    maxPixels: 1e13,
    tileScale: 8,
    bestEffort: false
  });
  return vectors.map(function(f) {
    return ee.Feature(
      ee.Geometry(f.geometry()).buffer(0, ee.ErrorMargin(1)),
      { name: label, typ: label, runid: RUN_ID, t0: T0_YEAR,
        scale_m: scale, pixcnt: f.get('count') }
    );
  }).map(addAreaHa);
}


// ────────────────────────────────────────────────────────────
// 1b. ACTIVITY START DATE
// ────────────────────────────────────────────────────────────

if (START_DATE === '') {
  START_DATE = isoDate(T0_YEAR, 1, 1);
  gap('START_DATE is empty: ' + START_DATE + ' was used. Set the activity start date.');
}
var START_YMD = START_DATE.split('-').map(Number);
if (isoDate(START_YMD[0], START_YMD[1], START_YMD[2]) !== START_DATE || START_YMD[0] !== T0_YEAR) {
  throw new Error('START_DATE must be a valid YYYY-MM-DD date in T0_YEAR (' + T0_YEAR + ').');
}


// ────────────────────────────────────────────────────────────
// 2. GEOMETRIES
// ────────────────────────────────────────────────────────────

var projectFc   = ee.FeatureCollection(PROJECT_ASSET);
var projectGeom = projectFc.geometry();
print('Project geometry type:', projectGeom.type());

var ecoregionFc = ee.FeatureCollection('RESOLVE/ECOREGIONS/2017')
  .filter(ee.Filter.inList('ECO_NAME', ECOREGION_NAMES));
print('Ecoregions that intersect the Activity Area (compare with ECOREGION_NAMES):',
  ee.FeatureCollection('RESOLVE/ECOREGIONS/2017').filterBounds(projectGeom)
    .aggregate_array('ECO_NAME'));
var ecoGeom = cleanGeom(ecoregionFc.geometry());
var analysisEcoGeom = ecoGeom;
if (CLIP_TO_COUNTRY) {
  var countryFc = ee.FeatureCollection('FAO/GAUL_SIMPLIFIED_500m/2015/level0')
    .filter(ee.Filter.eq('ADM0_NAME', COUNTRY_NAME));
  analysisEcoGeom = cleanGeom(safeIntersect(ecoGeom, countryFc.geometry()));
}

var projectBufferGeom    = cleanGeom(
  projectGeom.buffer(MAX_DISTANCE_FROM_PROJECT_KM * 1000, ee.ErrorMargin(100)));
var projectExclusionGeom;
if (LMZ_ASSET !== '') {
  var lmzFc = ee.FeatureCollection(LMZ_ASSET);
  projectExclusionGeom = cleanGeom(projectGeom.union(lmzFc.geometry(), ee.ErrorMargin(10)));
  print('Donor exclusion: Activity Area + Leakage Monitoring Zone (' + LMZ_ASSET + ')');
} else {
  projectExclusionGeom = cleanGeom(
    projectGeom.buffer(CONTROL_EXCLUSION_KM * 1000, ee.ErrorMargin(100)));
  gap('LMZ_ASSET is empty: a provisional ' + CONTROL_EXCLUSION_KM + ' km exclusion was used. ' +
      'Set the risk-based Leakage Monitoring Zone (Sections 10.4.7-10.4.9, A1.2.2).');
}

// Landsat analysis zone (wide — needed to collect images)
var rawDonorSearchGeom = cleanGeom(
  safeIntersect(projectBufferGeom, analysisEcoGeom));

// Donor export zone: buffer ∩ ecoregion \ (Activity Area ∪ Leakage Monitoring Zone)
// Does not apply forest/eligible filters — Python handles that with the shapefiles.
var donorExportGeom = cleanGeom(
  rawDonorSearchGeom.difference(projectExclusionGeom, ee.ErrorMargin(100)));

if (HOST_REGION_ASSET !== '') {
  var hostFc = ee.FeatureCollection(HOST_REGION_ASSET);
  rawDonorSearchGeom = hostFc.filter(ee.Filter.eq('zone', 'search')).geometry();
  donorExportGeom    = hostFc.filter(ee.Filter.eq('zone', 'donor')).geometry();
  print('Host region read from ' + HOST_REGION_ASSET + ' (buffer, ecoregion, country, LMZ fixed by script 1)');
}

print('RUN_ID:', RUN_ID, '| Start date:', START_DATE, '| CRS:', EXPORT_CRS, '| Scale:', SCALE_M, 'm');
print('NDVI season:', NDVI_SEASON, '| stat:', NDVI_COMPOSITE_STAT, '| USE_L9:', USE_L9);
print('Donor export geometry type:', donorExportGeom.type());
print('Forest/eligible filters: applied in Python (Step 01) with Drive shapefiles.');


// ────────────────────────────────────────────────────────────
// 3. LANDSAT — QA MASKING AND NDVI (seasonal, selectable)
// ────────────────────────────────────────────────────────────

function maskL89_QA(img) {
  var qa  = img.select('QA_PIXEL');
  var msk = qa.bitwiseAnd(1 << 0).eq(0)      // fill
    .and(qa.bitwiseAnd(1 << 1).eq(0))        // dilated cloud
    .and(qa.bitwiseAnd(1 << 2).eq(0))        // cirrus
    .and(qa.bitwiseAnd(1 << 3).eq(0))        // cloud
    .and(qa.bitwiseAnd(1 << 4).eq(0));       // cloud shadow
  return img.updateMask(msk).updateMask(img.select('QA_RADSAT').eq(0));
}

function prepL89(img) {
  img = maskL89_QA(img);
  var red   = img.select('SR_B4').multiply(0.0000275).add(-0.2).rename('red');
  var nir   = img.select('SR_B5').multiply(0.0000275).add(-0.2).rename('nir');
  var denom = nir.add(red);
  return nir.subtract(red)
    .divide(denom)
    .rename('NDVI')
    .updateMask(denom.abs().gt(1e-6))
    .toFloat()
    .copyProperties(img, ['system:time_start']);
}

// Landsat 5/7 → NDVI on the OLI scale (Roy et al. 2016, Table 2, OLS ETM+ → OLI).
function prepL57(img) {
  img = maskL89_QA(img);                       // same QA_PIXEL / QA_RADSAT bits in C2 L2
  var red = img.select('SR_B3').multiply(0.0000275).add(-0.2).multiply(0.9047).add(0.0061).rename('red');
  var nir = img.select('SR_B4').multiply(0.0000275).add(-0.2).multiply(0.8462).add(0.0412).rename('nir');
  var denom = nir.add(red);
  return nir.subtract(red).divide(denom).rename('NDVI')
    .updateMask(denom.abs().gt(1e-6)).toFloat()
    .copyProperties(img, ['system:time_start']);
}
function legacyCollection(startDate, endDate, geom) {
  var end = endDate < LEGACY_LANDSAT_END ? endDate : LEGACY_LANDSAT_END;
  var out = ee.ImageCollection([]);
  if (!USE_LEGACY_LANDSAT || startDate >= end) return out;
  ['LANDSAT/LT05/C02/T1_L2', 'LANDSAT/LE07/C02/T1_L2'].forEach(function (id) {
    out = out.merge(ee.ImageCollection(id).filterDate(startDate, end).filterBounds(geom)
      .filter(ee.Filter.lte('CLOUD_COVER', CLOUD_COVER_MAX)).map(prepL57));
  });
  return out;
}

// Landsat collection. USE_L9=false → only L8 (request). true → L8 + L9. Plus L5/L7 before
// LEGACY_LANDSAT_END when USE_LEGACY_LANDSAT.
function l89Collection(startDate, endDate, geom) {
  return l89Only(startDate, endDate, geom).merge(legacyCollection(startDate, endDate, geom));
}
function l89Only(startDate, endDate, geom) {
  var l8 = ee.ImageCollection('LANDSAT/LC08/C02/T1_L2')
    .filterDate(startDate, endDate)
    .filterBounds(geom)
    .filter(ee.Filter.lte('CLOUD_COVER', CLOUD_COVER_MAX))
    .map(prepL89);
  if (!USE_L9) return l8;
  var l9 = ee.ImageCollection('LANDSAT/LC09/C02/T1_L2')
    .filterDate(startDate, endDate)
    .filterBounds(geom)
    .filter(ee.Filter.lte('CLOUD_COVER', CLOUD_COVER_MAX))
    .map(prepL89);
  return l8.merge(l9);
}

// Window of the k-th year before the start date (k = 1 is the most recent).
// Always ends on or before the start date ('end' is exclusive).
// Seasons: the latest complete season that ends within that year.
function preStartWindow(k) {
  var y = START_YMD[0] - (k - 1);
  var limit = isoDate(y, START_YMD[1], START_YMD[2]);
  if (NDVI_SEASON === 'annual') {
    return { start: isoDate(y - 1, START_YMD[1], START_YMD[2]), end: limit };
  }
  if (NDVI_SEASON === 'growing') {
    // A — southern hemisphere growing season: dec(y-1) → apr(y) inclusive
    if (isoDate(y, 5, 1) > limit) y -= 1;
    return { start: isoDate(y - 1, 12, 1), end: isoDate(y, 5, 1) };
  }
  if (NDVI_SEASON === 'dry') {
    // C — dry season: may → sep (same year)
    if (isoDate(y, 10, 1) > limit) y -= 1;
    return { start: isoDate(y, 5, 1), end: isoDate(y, 10, 1) };
  }
  throw new Error("NDVI_SEASON must be 'growing', 'dry' or 'annual'.");
}

// Statistic of the composite → 'NDVI' band.
function compositeNDVI(col) {
  if (NDVI_COMPOSITE_STAT === 'p90') {
    return col.reduce(ee.Reducer.percentile([90])).rename('NDVI');
  } else if (NDVI_COMPOSITE_STAT === 'max') {
    return col.max().rename('NDVI');
  }
  return col.median().rename('NDVI');
}

function annualNDVI(k) {
  var w   = preStartWindow(k);
  var col = l89Collection(w.start, w.end, rawDonorSearchGeom);
  return compositeOrEmpty(col);
}

// Composite of the seasonal windows of years kOld..kNew before the start (kOld >= kNew).
function periodNDVI(kOld, kNew) {
  var col = l89Collection(preStartWindow(kNew).start, preStartWindow(kNew).end, rawDonorSearchGeom);
  for (var k = kNew + 1; k <= kOld; k++) {
    col = col.merge(l89Collection(preStartWindow(k).start, preStartWindow(k).end, rawDonorSearchGeom));
  }
  return compositeOrEmpty(col);
}

function compositeOrEmpty(col) {
  var empty = ee.Image.constant(0).toFloat().rename('NDVI')
               .updateMask(ee.Image.constant(0));
  return ee.Image(ee.Algorithms.If(
    col.size().gt(0),
    compositeNDVI(col).toFloat().clip(rawDonorSearchGeom),
    empty
  ));
}

// Pre-start years, oldest first. The band NDVI_<T0-k> holds the k-th year before the
// start date; its exact dates are printed here and exported in the data-source table.
var ndviYears = [];
for (var kYr = MATCH_YEARS; kYr >= 1; kYr--) {
  ndviYears.push({ k: kYr, year: T0_YEAR - kYr, band: 'NDVI_' + (T0_YEAR - kYr),
                   window: preStartWindow(kYr) });
}

// Pre-trend periods, oldest first: years kOld..kNew before the start, band named after the
// most recent calendar year of the pair (NDVI2_<T0-kNew>).
if (PRETREND_YEARS % PRETREND_STEP_YEARS !== 0) {
  throw new Error('PRETREND_YEARS must be a multiple of PRETREND_STEP_YEARS.');
}
var trendPeriods = [];
// Step 1 within the annual window: the pre-trend test reads the NDVI_<year> bands themselves.
var PRETREND_FROM_ANNUAL = PRETREND_STEP_YEARS === 1 && PRETREND_YEARS <= MATCH_YEARS;
for (var kOld = PRETREND_YEARS; !PRETREND_FROM_ANNUAL && kOld >= PRETREND_STEP_YEARS; kOld -= PRETREND_STEP_YEARS) {
  var kNew = kOld - PRETREND_STEP_YEARS + 1;
  trendPeriods.push({ kOld: kOld, kNew: kNew, year: T0_YEAR - kNew,
                      band: 'NDVI' + PRETREND_STEP_YEARS + '_' + (T0_YEAR - kNew),
                      start: preStartWindow(kOld).start, end: preStartWindow(kNew).end });
}

print('--- Landsat scenes (' + (USE_L9 ? 'L8+L9' : 'only L8')
      + ') per pre-start year [' + NDVI_SEASON + '] ---');
ndviYears.forEach(function (n) {
  print(n.band + ' [' + n.window.start + ' → ' + n.window.end + '):',
        l89Collection(n.window.start, n.window.end, rawDonorSearchGeom).size());
});
print('--- Landsat scenes per pre-trend period [' + NDVI_SEASON + '] ---');
trendPeriods.forEach(function (p) {
  var n = ee.Number(0);
  for (var k = p.kNew; k <= p.kOld; k++) {
    n = n.add(l89Collection(preStartWindow(k).start, preStartWindow(k).end, rawDonorSearchGeom).size());
  }
  print(p.band + ' [' + p.start + ' → ' + p.end + '):', n);
});
var OLDEST_NDVI_START = trendPeriods.length > 0 && trendPeriods[0].start < ndviYears[0].window.start
  ? trendPeriods[0].start : ndviYears[0].window.start;
if (OLDEST_NDVI_START < '2013-03-18' && !USE_LEGACY_LANDSAT) {
  gap('Landsat 8 starts on 2013-03-18: the oldest NDVI window (from ' + OLDEST_NDVI_START +
      ') is incomplete. Set USE_LEGACY_LANDSAT = true (harmonised Landsat 5/7).');
}
if (OLDEST_NDVI_START < LEGACY_LANDSAT_END && USE_LEGACY_LANDSAT) {
  gap('Pre-2013 NDVI from Landsat 5/7 harmonised to OLI (Roy et al. 2016). Cross-sensor bias ' +
      'affects Activity and Reference alike, but check the event study for a break at 2013.');
}


// ────────────────────────────────────────────────────────────
// 4. MASKS — PERMANENT WATER ONLY
//
// In this version NO forest/nonforest filter is applied
// in GEE. All pixels with valid covariates are exported.
// The forest/eligible filtering is applied in Python (Step 01)
// using the shapefiles on Drive:
//   FNF18_fullBuffer.shp       -> excludes forest areas at T0
//   Eligible_FNF_fullBuffer.shp -> keeps only eligible areas
// ────────────────────────────────────────────────────────────

var permanentWaterMask = ee.Image('JRC/GSW1_4/GlobalSurfaceWater')
  .select('occurrence')
  .unmask(0)
  .gte(WATER_OCCURRENCE_THRESHOLD)
  .clip(rawDonorSearchGeom)
  .rename('permanent_water');

// Mask only permanent water; the forest filter is delegated to Python.
var baseMaskDonor   = permanentWaterMask.not().clip(donorExportGeom);
var baseMaskProject = permanentWaterMask.not().clip(projectGeom);


// ────────────────────────────────────────────────────────────
// 5. STATIC COVARIATES
// ────────────────────────────────────────────────────────────

var elevation = ee.Image("USGS/SRTMGL1_003")
  .select('elevation').rename('elevation').toFloat().clip(rawDonorSearchGeom);

var slopeDeg = ee.Terrain.slope(elevation)
  .rename('slope_deg').toFloat().clip(rawDonorSearchGeom);

var precip = ee.Image('WORLDCLIM/V1/BIO')
  .select('bio12').rename('precip_mm_yr').toFloat().clip(rawDonorSearchGeom);

// SOC in t/ha. Mask the nodata/0 so they do not enter the pool as zeros.
var socSource = !INCLUDE_SOC ? null
              : SOC_ASSET !== '' ? ee.Image(SOC_ASSET)
              : (typeof SOC !== 'undefined' ? ee.Image(SOC) : null);
var soc = null;
if (socSource !== null) {
  socSource = socSource.select([0]);
  soc = socSource.updateMask(socSource.gt(0))
    .rename('SOC_g_kg').toFloat().clip(rawDonorSearchGeom);
} else {
  print('SOC not exported (INCLUDE_SOC = ' + INCLUDE_SOC + '; not required by Table 11).');
}

var hwsdSmu = ee.Image('projects/sat-io/open-datasets/FAO/HWSD_V2_SMU');
var hwsd2 = hwsdSmu
  .select('WRB2_CODE').rename('WRB2_CODE').toFloat().clip(rawDonorSearchGeom);

// USDA texture class of the dominant soil (1-13, HWSD2 legend). Read directly: the soil
// group alone does not give it (Acrisols are 55% sandy loam and 43% clay loam).
var textureUsda = hwsdSmu.select('TEXTURE_USDA');
textureUsda = textureUsda.updateMask(textureUsda.gte(1).and(textureUsda.lte(13)))
  .rename('TEXTURE_USDA').toFloat().clip(rawDonorSearchGeom);

var ecoregion = ee.Image(0).float()
  .paint(ecoregionFc, 'ECO_ID')
  .selfMask()
  .rename('ecoregion').toFloat().clip(rawDonorSearchGeom);



// ────────────────────────────────────────────────────────────
// 5b. TENURE
// ────────────────────────────────────────────────────────────

var tenure = null;
var tenureLegend = '';
if (TENURE_ASSET !== '') {
  if (TENURE_IS_IMAGE) {
    tenure = ee.Image(TENURE_ASSET).select([0]);
    tenureLegend = 'class codes of the source image';
  } else {
    var tenureFc = ee.FeatureCollection(TENURE_ASSET).filterBounds(rawDonorSearchGeom);
    tenure = ee.Image(0).int();
    TENURE_CLASSES.forEach(function (name, i) {
      var code = 1 << i;
      tenure = tenure.add(ee.Image(0).int()
        .paint(tenureFc.filter(ee.Filter.eq(TENURE_PROPERTY, name)), code));
      tenureLegend += (i ? ', ' : '') + code + ' = ' + name;
    });
    tenureLegend += '; sums = overlapping regimes';
    print('Tenure values in the layer (all must be in TENURE_CLASSES):',
          tenureFc.aggregate_histogram(TENURE_PROPERTY));
  }
  tenure = tenure.selfMask().rename('tenure').toFloat().clip(rawDonorSearchGeom);
  print('Tenure legend:', tenureLegend);
} else if (TENURE_DECLARED_UNIFORM !== '') {
  gap('Tenure declared uniform over the host region: "' + TENURE_DECLARED_UNIFORM + '". Document it ' +
      '(legal sources, community consultation), mask concessions and titled land, set ' +
      'matching.tenure_declared_uniform = true for Step 02 and confirm with the VVB (Table 11).');
} else {
  gap('TENURE_ASSET is empty: no tenure band. Table 11 requires the same Tenure Status, ' +
      'and Step 02 stops without it. If the host region has one regime, set TENURE_DECLARED_UNIFORM.');
}


// ────────────────────────────────────────────────────────────
// 5c. LAND USE, WOODY VEGETATION TYPE AND STRUCTURE (before the start date)
// ────────────────────────────────────────────────────────────

var woodyClass = null, landcoverFine = null, chmMean = null;
var OWN_LULC_LIST = (Array.isArray(OWN_LULC_ASSET) ? OWN_LULC_ASSET : [OWN_LULC_ASSET])
  .filter(function (a) { return a !== ''; })
  .map(function (a) { return typeof a === 'string' ? { id: a } : a; });
var USE_OWN_LULC = LANDCOVER_SOURCE === 'own' && OWN_LULC_LIST.length > 0;
if (LANDCOVER_SOURCE === 'own' && OWN_LULC_LIST.length === 0) {
  gap('OWN_LULC_ASSET is empty: the woody stratum uses a global map (WorldCover / GLC_FCS30D), ' +
      'acceptable only for tests. Set the project\'s own LULC classification of the year before the start.');
}
if (USE_OWN_LULC && OWN_LULC_YEAR === START_YMD[0] && ALLOW_POST_START_STRATUM) {
  gap('DEVIATION (A1.3.1): the LULC classification is of the start year ' + OWN_LULC_YEAR +
      ', not the year before. Allowed only because ALLOW_POST_START_STRATUM = true; justify in the PDD.');
} else if (USE_OWN_LULC && !(OWN_LULC_YEAR < START_YMD[0])) {
  throw new Error('OWN_LULC_YEAR must be set and earlier than the start year (' + START_YMD[0] +
                  '), or equal to it with ALLOW_POST_START_STRATUM = true (documented deviation).');
}
var USE_WORLDCOVER = !USE_OWN_LULC && START_YMD[0] > WORLDCOVER_YEAR;
var GLC_YEAR = Math.min(START_YMD[0] - 1, GLC_LAST_YEAR);
var LANDCOVER_LABEL = USE_OWN_LULC ? 'own LULC classification ' + OWN_LULC_YEAR + ' (' + OWN_LULC_LIST.map(function (a) { return a.id; }).join(' + ') + ')'
  : USE_WORLDCOVER ? 'ESA WorldCover ' + WORLDCOVER_YEAR : 'GLC_FCS30D ' + GLC_YEAR;
function groupImage(codesImg, groups) {
  var img = ee.Image(0);
  groups.forEach(function (g) {
    img = img.where(codesImg.remap(g.codes, g.codes.map(function () { return 1; }), 0).eq(1), g.group);
  });
  return img;
}
// Fixed 30 m grid of the exports (A1.1.2); used to aggregate the 1 m CHM.
var GRID_30 = { crs: EXPORT_CRS, crsTransform: [SCALE_M, 0, 0, 0, -SCALE_M, 0] };
if (WOODY_SOURCE === 'glc_chm') {
  var chmPostStart = CHM_LATEST_YEAR >= START_YMD[0];
  if (!USE_OWN_LULC && !USE_WORLDCOVER && GLC_YEAR < GLC_FIRST_YEAR) {
    gap('GLC_FCS30D starts in ' + GLC_FIRST_YEAR + ': no annual land-cover map before ' + START_DATE +
        '. Use a local map (WOODY_SOURCE = "asset").');
  } else if (chmPostStart && !ALLOW_POST_START_STRATUM) {
    gap('The canopy-height imagery (up to ' + CHM_LATEST_YEAR + ') is not older than the start date (' +
        START_DATE + '): no woody stratum. Check the tile dates, use a local map, or set ' +
        'ALLOW_POST_START_STRATUM = true (declared deviation).');
  } else {
    if (chmPostStart) {
      gap('DEVIATION (A1.3.1): canopy-height classes from imagery up to ' + CHM_LATEST_YEAR +
          ', start ' + START_DATE + '. Justify in the PDD and check audit_stratum_contamination_' +
          RUN_ID + '.csv.');
    }
    var lcGroup;
    if (USE_OWN_LULC) {
      // Mosaic in listed order: the first asset is on top.
      landcoverFine = ee.ImageCollection(OWN_LULC_LIST.slice().reverse().map(function (a) {
        var im = ee.Image(a.id).select([0]);
        im = a.from ? im.remap(a.from, a.to) : im.updateMask(im.gt(0));
        return im.rename('landcover_fine').toFloat();
      })).mosaic().rename('landcover_fine');
      lcGroup = groupImage(landcoverFine, OWN_LULC_GROUPS);
      lcGroup = lcGroup.updateMask(lcGroup.gt(0));
    } else if (USE_WORLDCOVER) {
      var WC_CODES = [10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100];
      var wc10 = ee.ImageCollection(WORLDCOVER_ASSET).first().select(0);
      var wcArr = ee.Image.cat(WC_CODES.map(function (c) {
        return wc10.eq(c).rename('wc_' + c).toFloat();
      })).reduceResolution({ reducer: ee.Reducer.mean(), maxPixels: 64 }).reproject(GRID_30).toArray();
      var wcShare = wcArr.arrayReduce(ee.Reducer.max(), [0]).arrayGet([0]);
      landcoverFine = ee.Image.constant(WC_CODES).toArray()
        .arrayGet(wcArr.arrayArgmax().arrayGet([0])).rename('landcover_fine').toFloat();
      var wcDropped = landcoverFine.eq(50).or(landcoverFine.eq(70)).or(landcoverFine.eq(80));
      lcGroup = groupImage(landcoverFine, WORLDCOVER_GROUPS)
        .where(wcShare.lt(WORLDCOVER_MIXED_SHARE), 0)       // mixed pixel: height class only
        .updateMask(wcDropped.not());
    } else {
      landcoverFine = ee.ImageCollection(GLC_ASSET).filterBounds(rawDonorSearchGeom).mosaic()
        .select('b' + (GLC_YEAR - GLC_FIRST_YEAR + 1)).rename('landcover_fine').toFloat();
      lcGroup = groupImage(landcoverFine, GLC_GROUPS);
      lcGroup = lcGroup.updateMask(lcGroup.gt(0));
    }
    // Canopy height on the 30 m grid (see CHM_SOURCE for the cost of each option).
    if (CHM_PRECOMPUTED_ASSET !== '') {
      chmMean = ee.Image(CHM_PRECOMPUTED_ASSET).select([0]);
    } else if (CHM_SOURCE === 'glad_epoch') {
      chmMean = ee.Image(CHM_ASSET).select([0]);
      chmMean = chmMean.updateMask(chmMean.lte(60));            // > 60 = no data / water codes
    } else if (CHM_SOURCE === 'glad') {
      // Native 30 m: nearest-neighbour onto the export grid, no aggregation.
      // Image collection of 7 regional tiles (EPSG:4326, ~27.8 m): mosaic, then nearest-neighbour.
      chmMean = ee.ImageCollection(CHM_ASSET).filterBounds(rawDonorSearchGeom).mosaic().select([0]);
      chmMean = chmMean.updateMask(chmMean.lte(60));            // > 60 = no data / water codes
    } else if (CHM_SOURCE === 'eth') {
      var eth = ee.Image(CHM_ASSET).select([0]);
      chmMean = eth.reduceResolution({ reducer: ee.Reducer.mean(), maxPixels: 16 }).reproject(GRID_30);
    } else if (CHM_SOURCE === 'meta') {
      gap('CHM_SOURCE = meta: 1 m canopy height aggregated on the fly over the whole buffer is very ' +
          'expensive. Export it once to a 30 m asset and set CHM_PRECOMPUTED_ASSET.');
      var chmCol = ee.ImageCollection(CHM_ASSET);
      chmMean = chmCol.filterBounds(rawDonorSearchGeom).mosaic()
        .setDefaultProjection(chmCol.first().projection())
        .reduceResolution({ reducer: ee.Reducer.mean(), maxPixels: 1500, bestEffort: true })
        .reproject(GRID_30);
    } else {
      throw new Error("CHM_SOURCE must be 'glad_epoch', 'glad', 'eth' or 'meta'.");
    }
    chmMean = chmMean.rename('chm_mean_m').toFloat();
    var hClass = ee.Image(1).where(chmMean.gte(CHM_BREAKS_M[0]), 2)
      .where(chmMean.gte(CHM_BREAKS_M[1]), 3);
    woodyClass = lcGroup.multiply(10).add(hClass).updateMask(chmMean.mask());
    print('Land cover: ' + LANDCOVER_LABEL + ' | CHM: ' +
          (CHM_PRECOMPUTED_ASSET !== '' ? CHM_PRECOMPUTED_ASSET : CHM_SOURCES[CHM_SOURCE].label) +
          ', classes at', CHM_BREAKS_M, 'm');
  }
} else if (WOODY_SOURCE === 'asset') {
  if (WOODY_CLASS_ASSET === '') throw new Error('WOODY_SOURCE = "asset" needs WOODY_CLASS_ASSET.');
  woodyClass = ee.Image(WOODY_CLASS_ASSET).select([0]);
} else if (WOODY_SOURCE !== 'none') {
  throw new Error("WOODY_SOURCE must be 'glc_chm', 'asset' or 'none'.");
}
if (woodyClass !== null) {
  woodyClass = woodyClass.rename('woody_class').toFloat().clip(rawDonorSearchGeom);
}
if (woodyClass === null) {
  gap('No woody vegetation stratum. NDVI alone is not accepted (§7.3.4.6, A1.3.4).');
}


// ────────────────────────────────────────────────────────────
// 6. ANNUAL NDVI STACK
// ────────────────────────────────────────────────────────────

// Most recent composite before the start date (same image as NDVI_<T0-1>).
var ndviT0 = annualNDVI(1).rename('NDVI_t0').toFloat();

var ndviAnnualStack = ee.Image.cat(ndviYears.map(function (n) {
  return annualNDVI(n.k).rename(n.band).toFloat();
}));

var ndviPeriodStack = null, ndviPeriodEnoughData = null;
if (!PRETREND_FROM_ANNUAL) {
  ndviPeriodStack = ee.Image.cat(trendPeriods.map(function (p) {
    return periodNDVI(p.kOld, p.kNew).rename(p.band).toFloat();
  }));
  ndviPeriodEnoughData = ndviPeriodStack.reduce(ee.Reducer.count())
    .gte(MIN_VALID_PERIODS).rename('ndvi_periods_enough');
}

var trendCollection = ee.ImageCollection(ndviYears.map(function (n) {
  return ee.Image.constant(1).rename('constant').toFloat()
    .addBands(ee.Image.constant(n.year).rename('year').toFloat())
    .addBands(ndviAnnualStack.select(n.band).rename('NDVI'));
}));

var ndviSlope = trendCollection
  .reduce(ee.Reducer.linearRegression({ numX: 2, numY: 1 }))
  .select('coefficients')
  .arrayProject([0])
  .arrayFlatten([['intercept', 'slope']])
  .select('slope')
  .rename('NDVI_slope_5yr').toFloat();

var ndviAnnualValidCount = ndviAnnualStack
  .reduce(ee.Reducer.count()).rename('ndvi_valid_years').toFloat();

var ndviAnnualEnoughData = ndviAnnualValidCount
  .gte(MIN_VALID_YEARS).rename('ndvi_enough_data');

print('Annual NDVI bands:', ndviYears.map(function (n) { return n.band; }));
print('Pre-trend NDVI bands:', PRETREND_FROM_ANNUAL
  ? ndviYears.map(function (n) { return n.band; }) : trendPeriods.map(function (p) { return p.band; }));


// ────────────────────────────────────────────────────────────
// 7. COVARIATE STACK + VALIDITY MASKS
//
// validCovMask requires:
//   - valid NDVI (at least MIN_VALID_YEARS cloud-free years)
//   - valid elevation, slope, precip, soil (WRB2, texture), ecoregion and, when
//     exported, tenure, woody_class, canopy height, SOC
//   - no nodata/null data
//
// Note: a missing NDVI year or period is exported as nodata and kept by Step 01 (v11);
// the minimum numbers of valid years / periods are applied here and in Steps 02-03.
//
// Does not include forest/nonforest filter — handled in Python.
// ────────────────────────────────────────────────────────────

var pixelAreaHa = ee.Image.pixelArea().divide(10000)
  .rename('pixel_area_ha').toFloat();

var covStackCore = ndviT0
  .addBands(ndviSlope)
  .addBands(ndviAnnualStack)
  .addBands(elevation)
  .addBands(slopeDeg)
  .addBands(precip)
  .addBands(hwsd2)
  .addBands(textureUsda)
  .addBands(ecoregion)

  .addBands(ndviAnnualValidCount)
  .addBands(pixelAreaHa);
[ndviPeriodStack, soc, tenure, woodyClass, landcoverFine, chmMean].forEach(function (img) {
  if (img !== null) covStackCore = covStackCore.addBands(img);
});
covStackCore = covStackCore.clip(rawDonorSearchGeom).toFloat();

// Continuous covariates (SMD in Step 02): used for the statistics below.
// NDVI_slope_5yr is not here: it is no longer a matching covariate (v11).
var CONTINUOUS_BANDS = ['NDVI_t0', 'elevation', 'slope_deg', 'precip_mm_yr'];
if (soc !== null)          CONTINUOUS_BANDS.push('SOC_g_kg');

print('Covariate bands:', covStackCore.bandNames());

// WRB2_CODE valid as DONOR. HWSD2 v2.0 legend (table D_WRB2code).
// The non-soils are excluded (12 Glaciers, 16 Islands, 34 Open Water, 35 No Data,
// besides 0=nodata) and Technosols (31): they are a REAL but anthropic soil
// (not a natural analog) and lacking texture data in HWSD2 → not valid as
// donor (they would be discarded anyway in Step 02).
var hwsdCode     = hwsd2.unmask(0);
var hwsdSoilMask = hwsdCode.gt(0)
  .and(hwsdCode.neq(12))   // Glaciers (non-soil)
  .and(hwsdCode.neq(16))   // Islands (non-soil)
  .and(hwsdCode.neq(31))   // Technosols (anthropic, without HWSD2 texture)
  .and(hwsdCode.neq(34))   // Open Water (non-soil)
  .and(hwsdCode.neq(35));  // No Data

// Every condition a pixel must meet, by name: the area that passes each one is
// exported, so that discarded units have a recorded reason (A1.3.3).
var VALIDITY_CHECKS = [
  { name: 'NDVI_t0',        mask: ndviT0.mask() },
  { name: 'NDVI_years>=' + MIN_VALID_YEARS, mask: ndviAnnualEnoughData },
  { name: 'elevation',      mask: elevation.mask() },
  { name: 'slope_deg',      mask: slopeDeg.mask() },
  { name: 'precip_mm_yr',   mask: precip.mask() },
  { name: 'soil_group',     mask: hwsdSoilMask },
  { name: 'TEXTURE_USDA',   mask: textureUsda.mask() },
  { name: 'ecoregion',      mask: ecoregion.mask() }
];
if (ndviPeriodEnoughData !== null) VALIDITY_CHECKS.push({ name: 'NDVI_periods>=' + MIN_VALID_PERIODS, mask: ndviPeriodEnoughData });
if (soc !== null)          VALIDITY_CHECKS.push({ name: 'SOC_g_kg',        mask: soc.mask() });
if (tenure !== null)       VALIDITY_CHECKS.push({ name: 'tenure',          mask: tenure.mask() });
if (woodyClass !== null)   VALIDITY_CHECKS.push({ name: 'woody_class',     mask: woodyClass.mask() });

var validCovMask = VALIDITY_CHECKS.reduce(function (acc, c) {
  return acc.and(c.mask);
}, ee.Image(1)).rename('valid_covariate_mask');

// Donor exclusion masks (§7.3.4.8, A1.2.2), one per category: 1 = excluded.
// The Activity Area and the Leakage Monitoring Zone are already outside
// donorExportGeom; they appear here only for the exclusion map.
function paintMask(fcs) {
  return fcs.reduce(function (img, fc) { return img.paint(fc, 1); }, ee.Image(0).byte());
}

var EXCLUSIONS = [];
if (EXCLUSION_ASSET !== '') {
  // Saved by script 1: bit 1 = Activity Area + LMZ (already outside donorExportGeom), other bits
  // = donor exclusions.
  EXCLUSIONS.push({ name: 'host_region_exclusions', code: 0, assets: [EXCLUSION_ASSET],
    mask: ee.Image(EXCLUSION_ASSET).select(0).unmask(0).bitwiseAnd(254).gt(0).byte() });
} else if (EXCLUDE_PROTECTED_AREAS) {
  EXCLUSIONS.push({ name: 'protected_areas', code: 2, assets: [WDPA_ASSET],
    mask: paintMask([ee.FeatureCollection(WDPA_ASSET)
      .filterBounds(rawDonorSearchGeom)
      .filter(ee.Filter.neq('STATUS', 'Proposed'))]) });
  print('Protected areas known only as points, NOT masked (add their boundaries to "other"):',
    ee.FeatureCollection(WDPA_ASSET.replace('/polygons', '/points'))
      .filterBounds(donorExportGeom).aggregate_array('NAME'));
} else {
  gap('EXCLUDE_PROTECTED_AREAS = false: protected areas shall be excluded (§7.3.4.8).');
}
['mining', 'third_party_carbon', 'non_carbon_planting', 'other'].forEach(function (cat, i) {
  if (EXCLUSION_ASSET !== '') return;   // already in the saved exclusion raster
  var assets = DONOR_EXCLUSION_ASSETS[cat] || [];
  if (assets.length > 0) {
    EXCLUSIONS.push({ name: cat, code: 4 << i, assets: assets,
      mask: paintMask(assets.map(function (a) {
        return ee.FeatureCollection(a).filterBounds(rawDonorSearchGeom);
      })) });
  } else if (cat !== 'other' && DONOR_EXCLUSION_NONE_FOUND.indexOf(cat) < 0) {
    gap('No layer for "' + cat + '" in DONOR_EXCLUSION_ASSETS (§7.3.4.8). If the check found ' +
        'none in the donor zone, add it to DONOR_EXCLUSION_NONE_FOUND.');
  }
});

if (DONOR_PRECIP_MARGIN_MM !== null) {
  var paPrecip = precip.reduceRegion({ reducer: ee.Reducer.minMax(), geometry: projectGeom,
    scale: 1000, maxPixels: 1e10, bestEffort: true });
  var pMin = ee.Number(paPrecip.get('precip_mm_yr_min')).subtract(DONOR_PRECIP_MARGIN_MM);
  var pMax = ee.Number(paPrecip.get('precip_mm_yr_max')).add(DONOR_PRECIP_MARGIN_MM);
  print('Donor precipitation band (mm/yr, Activity Area range ± ' + DONOR_PRECIP_MARGIN_MM + '):', pMin, pMax);
  EXCLUSIONS.push({ name: 'outside_precip_band', code: 64, assets: ['WORLDCLIM/V1/BIO bio12'],
    mask: precip.lt(pMin).or(precip.gt(pMax)).unmask(0).byte() });
}

var exclusionCode = paintMask([fcFromGeom(projectExclusionGeom)]);        // 1 = PA + LMZ
var donorExclusionMask = ee.Image(0).byte();
EXCLUSIONS.forEach(function (e) {
  donorExclusionMask = donorExclusionMask.or(e.mask);
  exclusionCode = exclusionCode.add(e.mask.multiply(e.code));
});
donorExclusionMask = donorExclusionMask.rename('donor_excluded');
exclusionCode = exclusionCode.rename('exclusion_code').toByte().clip(rawDonorSearchGeom);
var exclusionLegend = '1 = Activity Area + Leakage Monitoring Zone' +
  EXCLUSIONS.map(function (e) { return ', ' + e.code + ' = ' + e.name; }).join('') +
  '; sums = overlaps, 0 = not excluded';
print('Donor exclusion map legend:', exclusionLegend);

// Final masks: valid covariates + no permanent water + not excluded
// No forest filter — Python handles it.
var donorBeforeExclusions = validCovMask.and(baseMaskDonor).clip(donorExportGeom);
var donorValidMask   = donorBeforeExclusions.and(donorExclusionMask.not())
  .clip(donorExportGeom).rename('donor_valid_mask');
var projectValidMask = validCovMask.and(baseMaskProject)
  .clip(projectGeom).rename('project_valid_mask');


if (HEAVY_GEE_AUDITS) {
// ────────────────────────────────────────────────────────────
// 8. DIAGNOSTICS — PROJECT
// ────────────────────────────────────────────────────────────

print('');
print('=== PROJECT DIAGNOSTICS (@ ' + DIAGNOSTIC_SCALE_M + ' m) ===');
print('[1] Total PA area ha:',
  areaHa(ee.Image.constant(1).clip(projectGeom), projectGeom, DIAGNOSTIC_SCALE_M));
VALIDITY_CHECKS.forEach(function (c) {
  print('[2] PA ha with valid ' + c.name + ':',
    areaHa(c.mask.clip(projectGeom), projectGeom, DIAGNOSTIC_SCALE_M));
});
print('[4] permanentWater.not() inside PA ha:',
  areaHa(permanentWaterMask.not().clip(projectGeom), projectGeom, DIAGNOSTIC_SCALE_M));
print('[5] PROJECT valid mask (covariates + no water) ha:',
  areaHa(projectValidMask, projectGeom, DIAGNOSTIC_SCALE_M));


// ────────────────────────────────────────────────────────────
// 8b. DIAGNOSTICS — DONOR (added in v07)
// ────────────────────────────────────────────────────────────

var _pixHa = (SCALE_M * SCALE_M) / 10000.0;   // ha per pixel (30m -> 0.09 ha)

print('');
print('=== DONOR DIAGNOSTICS (@ ' + DIAGNOSTIC_SCALE_M + ' m) ===');
print('[D1] Donor search area (buffer∩eco \\ excl) ha:',
  areaHa(ee.Image.constant(1).clip(donorExportGeom), donorExportGeom, DIAGNOSTIC_SCALE_M));
print('[D2] WRB valid inside DONOR ha:',
  areaHa(hwsdSoilMask.clip(donorExportGeom), donorExportGeom, DIAGNOSTIC_SCALE_M));
print('[D3] ndviAnnualEnoughData inside DONOR ha:',
  areaHa(ndviAnnualEnoughData.clip(donorExportGeom), donorExportGeom, DIAGNOSTIC_SCALE_M));
print('[D4] permanentWater.not() inside DONOR ha:',
  areaHa(permanentWaterMask.not().clip(donorExportGeom), donorExportGeom, DIAGNOSTIC_SCALE_M));
print('[D5] DONOR valid mask ha (before the Python forest/eligible filter):',
  areaHa(donorValidMask, donorExportGeom, DIAGNOSTIC_SCALE_M));
print('[D6] DONOR valid pixel estimate (~area_ha / ' + _pixHa.toFixed(3) + '):',
  ee.Number(areaHa(donorValidMask, donorExportGeom, DIAGNOSTIC_SCALE_M)).divide(_pixHa).round());
print('NOTE: the forest/eligible filter is applied in Python (Step 01).');
print('      FNF18_fullBuffer.shp -> excludes forest areas at T0');
print('      Eligible_FNF_fullBuffer.shp -> keeps only eligible donor areas');


// ────────────────────────────────────────────────────────────
// 8c. COVARIATE STATISTICS — PA vs DONOR (mean/stdDev/min/max)
//     To verify the QUALITY of the data and where the imbalance originates
//     directly at the source (before download).
// ────────────────────────────────────────────────────────────

function covStats(band, mask, geom) {
  return covStackCore.select(band).updateMask(mask).reduceRegion({
    reducer: ee.Reducer.mean()
      .combine({ reducer2: ee.Reducer.stdDev(), sharedInputs: true })
      .combine({ reducer2: ee.Reducer.minMax(),  sharedInputs: true }),
    geometry: geom,
    scale: DIAGNOSTIC_SCALE_M,
    maxPixels: 1e13,
    bestEffort: true,
    tileScale: 4
  });
}

print('');
print('=== PA vs DONOR COVARIATE STATISTICS (@ ' + DIAGNOSTIC_SCALE_M + ' m, indicative) ===');
CONTINUOUS_BANDS.forEach(function (b) {
  print('  PA  » ' + b, covStats(b, projectValidMask, projectGeom));
  print('  DON » ' + b, covStats(b, donorValidMask,   donorExportGeom));
});


}  // HEAVY_GEE_AUDITS (sections 8-8c)

// ────────────────────────────────────────────────────────────
// 9. FINAL RASTERS
// ────────────────────────────────────────────────────────────

var projectRaster = covStackCore
  .addBands(ee.Image.constant(1).rename('is_project').toFloat())
  .addBands(ee.Image.constant(0).rename('is_donor').toFloat())
  .updateMask(projectValidMask)
  .toFloat().unmask(NODATA, false);

var donorRaster = covStackCore
  .addBands(ee.Image.constant(0).rename('is_project').toFloat())
  .addBands(ee.Image.constant(1).rename('is_donor').toFloat())
  .updateMask(donorValidMask)
  .toFloat().unmask(NODATA, false);

print('Project raster bands:', projectRaster.bandNames());
print('Donor raster bands:', donorRaster.bandNames());


// ────────────────────────────────────────────────────────────
// 10. EXPORT BOUNDARY SHAPEFILES
// ────────────────────────────────────────────────────────────

var projectBoundaryFc = projectFc.map(function(f) {
  return ee.Feature(f.geometry(), {
    name: 'project', typ: 'PA', runid: RUN_ID, t0: T0_YEAR
  });
}).map(addAreaHa);

var donorPoolBoundaryFc = ee.FeatureCollection([
  ee.Feature(donorExportGeom, {
    name: 'donorpool', typ: 'DON_DOM', runid: RUN_ID, t0: T0_YEAR,
    buf_km: MAX_DISTANCE_FROM_PROJECT_KM,
    excl: LMZ_ASSET !== '' ? 'LMZ' : 'provisional_' + CONTROL_EXCLUSION_KM + 'km',
    fnf_filter: 'applied_in_python_FNF18_fullBuffer',
    eligible_filter: 'applied_in_python_Eligible_FNF_fullBuffer'
  })
]).map(addAreaHa);

Export.table.toDrive({
  collection: projectBoundaryFc,
  description: 'STARR_project_area_boundary_' + RUN_ID,
  folder: EXPORT_FOLDER,
  fileNamePrefix: 'project_area_boundary_' + RUN_ID,
  fileFormat: 'SHP'
});

// Outer limit only, exclusions NOT removed. With script 1 use donor_area_<RUN_ID>.shp instead.
if (HOST_REGION_ASSET === '') Export.table.toDrive({
  collection: donorPoolBoundaryFc,
  description: 'STARR_donor_pool_boundary_' + RUN_ID,
  folder: EXPORT_FOLDER,
  fileNamePrefix: 'donor_pool_boundary_' + RUN_ID,
  fileFormat: 'SHP'
});

if (HEAVY_GEE_AUDITS) {
Export.table.toDrive({
  collection: maskToPolygonFc(projectValidMask, projectGeom, 'PA_VALID', SCALE_M),
  description: 'STARR_project_valid_area_' + RUN_ID,
  folder: EXPORT_FOLDER,
  fileNamePrefix: 'project_valid_area_' + RUN_ID,
  fileFormat: 'SHP'
});

Export.table.toDrive({
  collection: maskToPolygonFc(donorValidMask, donorExportGeom, 'DON_VALID', SCALE_M),
  description: 'STARR_donor_valid_area_pre_python_filter_' + RUN_ID,
  folder: EXPORT_FOLDER,
  fileNamePrefix: 'donor_valid_area_pre_python_' + RUN_ID,
  fileFormat: 'SHP'
});
}


// ────────────────────────────────────────────────────────────
// 11. EXPORT COVARIATE RASTERS
// ────────────────────────────────────────────────────────────

// Fixed grid (multiples of SCALE_M from the CRS origin): project, donor and any later
// export of the same area share the same pixels (A1.1.2).
var EXPORT_GRID = [SCALE_M, 0, 0, 0, -SCALE_M, 0];

Export.image.toDrive({
  image: projectRaster,
  description: 'STARR_project_covariates_raster_' + RUN_ID,
  folder: EXPORT_FOLDER,
  fileNamePrefix: 'covariates_project_' + RUN_ID,
  region: projectGeom,
  crs: EXPORT_CRS, crsTransform: EXPORT_GRID, maxPixels: 1e13,
  fileFormat: 'GeoTIFF',
  formatOptions: { cloudOptimized: true, noData: NODATA }
});

Export.image.toDrive({
  image: donorRaster,
  description: 'STARR_donor_covariates_raster_' + RUN_ID,
  folder: EXPORT_FOLDER,
  fileNamePrefix: 'covariates_donor_' + RUN_ID,
  region: donorExportGeom,
  crs: EXPORT_CRS, crsTransform: EXPORT_GRID, maxPixels: 1e13,
  fileFormat: 'GeoTIFF',
  formatOptions: { cloudOptimized: true, noData: NODATA }
});

if (EXCLUSION_ASSET === '') Export.image.toDrive({
  image: exclusionCode,
  description: 'STARR_donor_exclusion_map_' + RUN_ID,
  folder: EXPORT_FOLDER,
  fileNamePrefix: 'exclusion_map_' + RUN_ID,
  region: rawDonorSearchGeom,
  crs: EXPORT_CRS, crsTransform: EXPORT_GRID, maxPixels: 1e13,
  fileFormat: 'GeoTIFF',
  formatOptions: { cloudOptimized: true }
});


// ────────────────────────────────────────────────────────────
// 11b. AUDIT TABLES (CSV)
// ────────────────────────────────────────────────────────────

// (a) Area by step: which pixels are lost and why (A1.3.3, A1.4.3).
function areaRow(group, step, maskImg, geom) {
  return { group: group, step: step, area_ha: areaHa(maskImg, geom, AUDIT_SCALE_M) };
}
function areaRows(group, geom, finalMask) {
  var all = ee.Image(1).clip(geom);
  return [areaRow(group, 'total', all, geom)]
    .concat(VALIDITY_CHECKS.map(function (c) {
      return areaRow(group, 'valid: ' + c.name, c.mask.clip(geom), geom);
    }))
    .concat([
      areaRow(group, 'valid: not permanent water', permanentWaterMask.not().clip(geom), geom),
      areaRow(group, 'exported', finalMask, geom)
    ]);
}
var areaTable = tableFc(
  areaRows('activity_area', projectGeom, projectValidMask)
    .concat(areaRows('donor_pool', donorExportGeom, donorValidMask))
    .concat([areaRow('donor_pool', 'valid before exclusions', donorBeforeExclusions, donorExportGeom)])
    .concat(EXCLUSIONS.map(function (e) {
      return areaRow('donor_pool', 'excluded: ' + e.name,
                     donorBeforeExclusions.and(e.mask), donorExportGeom);
    })));

// (b) Effect of the exclusions on the covariate balance (§7.3.4.8), before matching.
function groupStats(maskImg, geom) {
  return covStackCore.select(CONTINUOUS_BANDS).updateMask(maskImg).reduceRegion({
    reducer: ee.Reducer.mean().combine({ reducer2: ee.Reducer.stdDev(), sharedInputs: true }),
    geometry: geom, crs: EXPORT_CRS, scale: AUDIT_SCALE_M, maxPixels: 1e13, tileScale: 8
  });
}
var statsPa     = groupStats(projectValidMask, projectGeom);
var statsBefore = groupStats(donorBeforeExclusions, donorExportGeom);
var statsAfter  = groupStats(donorValidMask, donorExportGeom);
function smd(a, b, band) {
  var sd = ee.Number(a.get(band + '_stdDev')).pow(2)
    .add(ee.Number(b.get(band + '_stdDev')).pow(2)).divide(2).sqrt();
  return ee.Number(a.get(band + '_mean')).subtract(b.get(band + '_mean')).abs().divide(sd);
}
var balanceTable = tableFc(CONTINUOUS_BANDS.map(function (b) {
  return {
    covariate: b,
    activity_mean:         statsPa.get(b + '_mean'),
    activity_sd:           statsPa.get(b + '_stdDev'),
    donor_mean_before:     statsBefore.get(b + '_mean'),
    donor_sd_before:       statsBefore.get(b + '_stdDev'),
    donor_mean_after:      statsAfter.get(b + '_mean'),
    donor_sd_after:        statsAfter.get(b + '_stdDev'),
    smd_before_exclusions: smd(statsPa, statsBefore, b),
    smd_after_exclusions:  smd(statsPa, statsAfter, b)
  };
}));

// (c) Data sources (A1.4.1).
var LANDSAT_SOURCE = (USE_L9 ? 'LANDSAT/LC08 + LC09 /C02/T1_L2' : 'LANDSAT/LC08/C02/T1_L2') +
  (USE_LEGACY_LANDSAT ? ' + LT05/LE07 C02 T1_L2 before ' + LEGACY_LANDSAT_END + ' (Roy et al. 2016)' : '');
var NDVI_PROCESSING = NDVI_COMPOSITE_STAT + ' of the ' + NDVI_SEASON + ' window; scenes with ' +
  'CLOUD_COVER <= ' + CLOUD_COVER_MAX + '%; QA_PIXEL fill, dilated cloud, cirrus, cloud, shadow and saturated pixels masked';
function source(band, use, provider, dataset, period, resolution, processing, limits) {
  return { band: band, use: use, provider: provider, dataset: dataset, period: period,
           native_resolution: resolution, processing: processing, limitations: limits };
}
var sourceRows = ndviYears.map(function (n) {
  return source(n.band, 'equivalence test and pre-trend', 'USGS', LANDSAT_SOURCE,
    n.window.start + ' to ' + n.window.end + ' (end excluded)', '30 m', NDVI_PROCESSING,
    'General vegetation index: not evidence of woody condition on its own (A1.4.2)');
}).concat(trendPeriods.map(function (p) {
  return source(p.band, 'pre-trend test (Step 03)', 'USGS', LANDSAT_SOURCE,
    p.start + ' to ' + p.end + ' (end excluded), ' + PRETREND_STEP_YEARS + ' seasonal windows pooled',
    '30 m', NDVI_PROCESSING, 'General vegetation index: proxy of the woody-biomass trend (A1.4.2)');
})).concat([
  source('NDVI_t0', 'continuous', 'USGS', LANDSAT_SOURCE,
    preStartWindow(1).start + ' to ' + preStartWindow(1).end + ' (end excluded)', '30 m',
    NDVI_PROCESSING, 'Same image as NDVI_' + (T0_YEAR - 1)),
  source('NDVI_slope_5yr', 'audit only (not a PS covariate)', 'USGS', LANDSAT_SOURCE,
    ndviYears[0].window.start + ' to ' + preStartWindow(1).end, '30 m',
    'Linear regression on the annual composites', 'At least ' + MIN_VALID_YEARS + ' valid years'),
  source('elevation', 'continuous, ±200 m', 'NASA / USGS', 'USGS/SRTMGL1_003', '2000-02', '30 m',
    'None', 'Surface model: includes part of the canopy'),
  source('slope_deg', 'continuous, ±10 degrees', 'NASA / USGS', 'USGS/SRTMGL1_003', '2000-02', '30 m',
    'ee.Terrain.slope', 'As elevation'),
  source('precip_mm_yr', 'continuous', 'WorldClim', 'WORLDCLIM/V1/BIO bio12', '1960-1990 normals',
    '1 km', 'None', 'Climate normal older than the pre-activity period'),
  source('WRB2_CODE', 'non-soil mask', 'FAO & IIASA', 'HWSD v2.0 SMU (sat-io community catalog)',
    'published 2023', '1 km', 'Codes 12, 16, 31, 34, 35 excluded',
    'Dominant soil of each map unit; licence CC BY-NC-SA 3.0'),
  source('TEXTURE_USDA', 'exact', 'FAO & IIASA', 'HWSD v2.0 SMU (sat-io community catalog)',
    'published 2023', '1 km', '1 clay (heavy), 2 silty clay, 3 clay (light), 4 silty clay loam, ' +
    '5 clay loam, 6 silt, 7 silt loam, 8 sandy clay, 9 loam, 10 sandy clay loam, 11 sandy loam, ' +
    '12 loamy sand, 13 sand', 'Dominant soil of each map unit; licence CC BY-NC-SA 3.0'),
  source('ecoregion', 'exact', 'RESOLVE', 'RESOLVE/ECOREGIONS/2017 (ECO_ID)', '2017', 'vector',
    ECOREGION_NAMES.join(', '), 'None recorded'),
  source('permanent water mask', 'mask', 'EC JRC', 'JRC/GSW1_4/GlobalSurfaceWater', '1984-2021',
    '30 m', 'occurrence >= ' + WATER_OCCURRENCE_THRESHOLD + '%', 'None recorded')
]);
if (soc !== null) sourceRows.push(source('SOC_g_kg', 'continuous', 'to be completed',
  SOC_ASSET !== '' ? SOC_ASSET : 'SOC image of the GEE Imports: record its asset id',
  'to be completed', 'to be completed', 'Values <= 0 masked', 'Unit is t/ha despite the band name'));
if (tenure !== null) sourceRows.push(source('tenure', 'exact', 'to be completed', TENURE_ASSET,
  'to be completed', TENURE_IS_IMAGE ? 'raster' : 'vector', tenureLegend,
  'Pixels without tenure information are dropped'));
if (woodyClass !== null) sourceRows.push(WOODY_SOURCE === 'glc_chm'
  ? source('woody_class', 'exact (stratification only)',
      (USE_OWN_LULC ? 'project' : USE_WORLDCOVER ? 'ESA' : 'Zhang et al. 2024') + ' / ' + (CHM_PRECOMPUTED_ASSET ? 'precomputed CHM' : CHM_SOURCES[CHM_SOURCE].label),
      (USE_OWN_LULC ? OWN_LULC_LIST.map(function (a) { return a.id; }).join(' + ') : USE_WORLDCOVER ? WORLDCOVER_ASSET : GLC_ASSET) + ' x ' + CHM_ASSET,
      LANDCOVER_LABEL + '; CHM ' + CHM_LATEST_YEAR,
      (USE_OWN_LULC ? 'native' : USE_WORLDCOVER ? '10 m' : '30 m') + ' and ' + CHM_SOURCES[CHM_SOURCE].native_m + ' m CHM',
      '10 x land-cover group + height class (1 < ' + CHM_BREAKS_M[0] + ' m, 2, 3 >= ' + CHM_BREAKS_M[1] +
      ' m); groups in ' + (USE_OWN_LULC ? 'OWN_LULC_GROUPS' : USE_WORLDCOVER ? 'WORLDCOVER_GROUPS, mixed = group 0 (share < ' +
      WORLDCOVER_MIXED_SHARE + ')' : 'GLC_GROUPS'),
      (USE_OWN_LULC ? 'Own classification: report its accuracy assessment; CHM MAE about 2.8 m'
        : 'Global maps (CHM MAE about 2.8 m' + (USE_WORLDCOVER ? '' : '; GLC_FCS30D overall accuracy 80.88%') +
          '): check local accuracy with high-resolution imagery or field data') + ' (§7.3.4.6)')
  : source('woody_class', 'exact', 'to be completed', WOODY_CLASS_ASSET, 'to be completed',
      'to be completed', 'Class codes of the source map', 'to be completed'));
EXCLUSIONS.forEach(function (e) {
  sourceRows.push(source('exclusion: ' + e.name, 'donor mask', 'see dataset', e.assets.join(' ; '),
    'version of the export date', 'vector', 'Painted on the 30 m grid',
    e.name === 'protected_areas' ? 'Commercial use needs written permission from UNEP-WCMC'
    : e.name === 'outside_precip_band' ? 'Activity Area range ± ' + DONOR_PRECIP_MARGIN_MM + ' mm/yr'
                                 : 'Check completeness locally'));
});

// (d) Run parameters and missing inputs, to keep with the pre-registration (A1.2.1).
var PARAMETERS = {
  RUN_ID: RUN_ID, PROJECT_ASSET: PROJECT_ASSET, START_DATE: START_DATE, T0_YEAR: T0_YEAR,
  MATCH_YEARS: MATCH_YEARS, MIN_VALID_YEARS: MIN_VALID_YEARS, PRETREND_YEARS: PRETREND_YEARS,
  PRETREND_STEP_YEARS: PRETREND_STEP_YEARS, MIN_VALID_PERIODS: MIN_VALID_PERIODS, NDVI_SEASON: NDVI_SEASON,
  NDVI_COMPOSITE_STAT: NDVI_COMPOSITE_STAT, USE_L9: USE_L9, CLOUD_COVER_MAX: CLOUD_COVER_MAX,
  COUNTRY_NAME: COUNTRY_NAME, CLIP_TO_COUNTRY: CLIP_TO_COUNTRY,
  ECOREGION_NAMES: ECOREGION_NAMES.join(', '),
  MAX_DISTANCE_FROM_PROJECT_KM: MAX_DISTANCE_FROM_PROJECT_KM,
  LMZ_ASSET: LMZ_ASSET !== '' ? LMZ_ASSET : 'missing, provisional ' + CONTROL_EXCLUSION_KM + ' km',
  TENURE_ASSET: TENURE_ASSET !== '' ? TENURE_ASSET : 'missing',
  TENURE_DECLARED_UNIFORM: TENURE_DECLARED_UNIFORM || 'not declared',
  INCLUDE_SOC: INCLUDE_SOC, CHM_SOURCE: CHM_PRECOMPUTED_ASSET || CHM_SOURCE,
  WOODY_SOURCE: WOODY_SOURCE, LANDCOVER_SOURCE: LANDCOVER_SOURCE, LANDCOVER: LANDCOVER_LABEL,
  WORLDCOVER_MIXED_SHARE: WORLDCOVER_MIXED_SHARE, CHM_ASSET: CHM_ASSET,
  ALLOW_POST_START_STRATUM: ALLOW_POST_START_STRATUM,
  CHM_BREAKS_M: CHM_BREAKS_M.join(', '),
  DONOR_EXCLUSION_NONE_FOUND: DONOR_EXCLUSION_NONE_FOUND.join(', ') || 'none declared',
  DONOR_PRECIP_MARGIN_MM: String(DONOR_PRECIP_MARGIN_MM),
  EXCLUSION_MAP_LEGEND: exclusionLegend, EXPORT_CRS: EXPORT_CRS, SCALE_M: SCALE_M, NODATA: NODATA
};
// (e) Post-start stratum contamination check (only with ALLOW_POST_START_STRATUM).
// Mean change of dry-season NDVI (May-Sep) from the last pre-start year to CHM_LATEST_YEAR,
// per woody stratum, Activity Area vs donor. A much larger change in the Activity Area means
// the stratum map already reflects the activity there.
var contaminationRows = null;
if (ALLOW_POST_START_STRATUM && woodyClass !== null && CHM_LATEST_YEAR >= START_YMD[0]) {
  var dryNDVI = function (y) {
    return compositeOrEmpty(l89Collection(isoDate(y, 5, 1), isoDate(y, 10, 1), rawDonorSearchGeom));
  };
  var dNdvi = dryNDVI(CHM_LATEST_YEAR).subtract(dryNDVI(START_YMD[0] - 1)).rename('dNDVI');
  var byStratum = function (mask, geom, group) {
    var d = ee.List(dNdvi.addBands(woodyClass).updateMask(mask).reduceRegion({
      reducer: ee.Reducer.mean().combine({ reducer2: ee.Reducer.count(), sharedInputs: true })
        .group({ groupField: 1, groupName: 'woody_class' }),
      geometry: geom, scale: AUDIT_SCALE_M, maxPixels: 1e13, bestEffort: true, tileScale: 4
    }).get('groups'));
    return ee.FeatureCollection(d.map(function (g) {
      g = ee.Dictionary(g);
      return ee.Feature(null, { group: group, woody_class: g.get('woody_class'),
        dNDVI_mean: g.get('mean'), n_cells: g.get('count'),
        from_year: START_YMD[0] - 1, to_year: CHM_LATEST_YEAR });
    }));
  };
  contaminationRows = byStratum(projectValidMask, projectGeom, 'activity')
    .merge(byStratum(donorValidMask, donorExportGeom, 'donor'));
}

if (!HEAVY_GEE_AUDITS) {
  print('HEAVY_GEE_AUDITS = false: no console diagnostics, valid-area polygons or audit_areas_/' +
        'audit_balance_ tables from GEE (cost). Area losses and SMD are reported by Steps 01-02.');
}
PARAMETERS.HEAVY_GEE_AUDITS = HEAVY_GEE_AUDITS;
var parameterRows = Object.keys(PARAMETERS).map(function (key) {
  return { type: 'parameter', name: key, value: String(PARAMETERS[key]) };
}).concat(GAPS.map(function (g, i) {
  return { type: 'missing input', name: String(i + 1), value: g };
}));

(HEAVY_GEE_AUDITS ? [
  { prefix: 'audit_areas_',        fc: areaTable,           cols: ['group', 'step', 'area_ha'] },
  { prefix: 'audit_balance_',      fc: balanceTable,
    cols: ['covariate', 'activity_mean', 'activity_sd', 'donor_mean_before', 'donor_sd_before',
           'donor_mean_after', 'donor_sd_after', 'smd_before_exclusions', 'smd_after_exclusions'] }
] : []).concat([
  { prefix: 'data_sources_',       fc: tableFc(sourceRows),
    cols: ['band', 'use', 'provider', 'dataset', 'period', 'native_resolution', 'processing',
           'limitations'] },
  { prefix: 'run_parameters_',     fc: tableFc(parameterRows), cols: ['type', 'name', 'value'] }
]).concat(contaminationRows === null ? [] : [
  { prefix: 'audit_stratum_contamination_', fc: contaminationRows,
    cols: ['group', 'woody_class', 'dNDVI_mean', 'n_cells', 'from_year', 'to_year'] }
]).forEach(function (t) {
  Export.table.toDrive({
    collection: t.fc,
    description: 'STARR_' + t.prefix + RUN_ID,
    folder: EXPORT_FOLDER,
    fileNamePrefix: t.prefix + RUN_ID,
    fileFormat: 'CSV',
    selectors: t.cols
  });
});

print('');
print('=== Export tasks created ===');
print('Raster project  :', 'covariates_project_' + RUN_ID);
print('Raster donor    :', 'covariates_donor_' + RUN_ID,
      '(all pixels with valid covariates, without forest filter)');
print('');
print('After the download, Step 01 Python applies:');
print('  FNF18_fullBuffer.shp       -> excludes forest areas at T0 from donor and PA');
print('  Eligible_FNF_fullBuffer.shp -> keeps only eligible donor areas');
print('');
print(GAPS.length === 0
  ? '=== No missing input for STARR v1.0 ==='
  : '=== ' + GAPS.length + ' INPUTS TO COMPLETE BEFORE THE FINAL EXPORT (STARR v1.0) ===');
GAPS.forEach(function (g, i) { print((i + 1) + '. ' + g); });


// ────────────────────────────────────────────────────────────
// 12. MAP PREVIEW
// ────────────────────────────────────────────────────────────

if (MAP_PREVIEW) {
  Map.centerObject(projectFc, 10);
  Map.addLayer(projectFc,               { color: 'red'    }, 'PA AOI', true);
  Map.addLayer(fcFromGeom(donorExportGeom), { color: '00ffff' }, 'Donor export geom', false);
  Map.addLayer(fcFromGeom(projectExclusionGeom), { color: 'ff9900' },
    LMZ_ASSET !== '' ? 'PA + Leakage Monitoring Zone' : 'Provisional exclusion ' + CONTROL_EXCLUSION_KM + ' km', false);
  Map.addLayer(donorExclusionMask.selfMask().clip(donorExportGeom), { palette: ['cc00cc'] }, 'Donor exclusions', false);
  if (woodyClass !== null) {
    Map.addLayer(woodyClass.randomVisualizer(), {}, 'Woody stratum (' + LANDCOVER_LABEL + ' x CHM)', false);
  }
  Map.addLayer(permanentWaterMask.selfMask(), { palette: ['0000ff'] }, 'Permanent water', false);
  Map.addLayer(ndviAnnualValidCount.clip(rawDonorSearchGeom), {
    min: 0, max: MATCH_YEARS, palette: ['red','orange','yellow','lime','green']
  }, 'NDVI valid years', true);
  Map.addLayer(validCovMask.selfMask(),    { palette: ['00aaff'] }, 'Valid covariates', false);
  Map.addLayer(projectValidMask.selfMask(), { palette: ['ff2200'] }, 'Project → export', true);
  Map.addLayer(donorValidMask.selfMask(),   { palette: ['00aa00'] }, 'Donor → export (pre Python filter)', false);
  Map.addLayer(ndviT0, { min: 0, max: 0.8, palette: ['brown','yellow','darkgreen'] }, 'NDVI T0', false);
}

// ============================================================
// END v11
// ============================================================

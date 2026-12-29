// ============================================================
// GOLD STANDARD STARR – Track 1 SEMDB
// GEE SCRIPT 2 — COVARIATES (v12, STARR v1.0, GS4GG PAA M400-20, 23/12/2026)
//
// Covariates are extracted ONLY on the final donor pool saved by script 1 (host region minus
// forest at T0) and on the Activity Area. A pixel is exported when all its covariates are valid
// and it is not permanent water. No exclusion is applied here: leakage zone, protected areas,
// mining, other projects... are removed in the notebook / ArcGIS tool with dissolved shapefiles.
//
// OUTPUT (Drive): covariates_project_<RUN_ID>.tif, covariates_donor_<RUN_ID>.tif,
//                 data_sources_<RUN_ID>.csv, run_parameters_<RUN_ID>.csv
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
//   - Precipitation is checked through SMD < 0.1 only (Table 11).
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
//   - Data-source table and run parameters exported as CSV (A1.4.1)
//   - Fixed 30 m grid and explicit nodata value in the exported rasters (A1.1.2)
//   - The console ends with the list of inputs that are still missing
// ============================================================


// ────────────────────────────────────────────────────────────
// 0. USER INPUTS
// ────────────────────────────────────────────────────────────

// Path of the settings script, e.g. 'users/<owner>/<repo>:STARR/00_Settings'. Project values are
// set there, once; the options below are methodological and rarely change.
var SETTINGS_PATH = '';

if (SETTINGS_PATH === '') throw new Error('Set SETTINGS_PATH to the path of your 00_Settings script.');
var S = require(SETTINGS_PATH).settings;
function setting(name, dflt) { return S[name] !== undefined ? S[name] : dflt; }
print('Project: ' + S.PROJECT_NAME + ' | run: ' + S.RUN_ID);

var PROJECT_ASSET     = S.PROJECT_ASSET;
var HOST_REGION_ASSET = S.HOST_REGION_ASSET;      // written by script 1
var DONOR_ASSET       = S.DONOR_ASSET;            // written by script 1
var ECOREGION_NAMES   = S.ECOREGION_NAMES;
var COUNTRY_NAME      = S.COUNTRY_NAME;

var T0_YEAR     = S.T0_YEAR;
// Activity start date, 'YYYY-MM-DD', in T0_YEAR. If empty, 1 January of T0_YEAR is
// used, so that nothing observed during T0_YEAR enters the covariates.
var START_DATE  = S.START_DATE;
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
var SCALE_M     = S.SCALE_M;

var RUN_ID        = S.RUN_ID;
var EXPORT_FOLDER = S.EXPORT_FOLDER;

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
// concessions, protected areas and private titles must be in the donor exclusion shapefile,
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
// Own classification = LULC_T0_ASSET of Settings (value 1 = forest), when LULC_T0_TYPE is 'lulc'.
var OWN_LULC_ASSET  = setting('LULC_T0_TYPE', 'lulc') === 'lulc' ? S.LULC_T0_ASSET : '';
var OWN_LULC_YEAR   = S.LULC_T0_YEAR;
var OWN_LULC_GROUPS = S.LULC_GROUPS;
// 0 is "no data" unless the legend lists it as a class (e.g. 0 = grassland).
var ZERO_IS_CLASS = OWN_LULC_GROUPS.some(function (g) { return g.codes.indexOf(0) >= 0; });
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

var WATER_OCCURRENCE_THRESHOLD = 60;


// Scene-level filter only: clouds are masked per pixel with QA_PIXEL. 10% left too few
// scenes in the rainy season.
var CLOUD_COVER_MAX = 70;
var MIN_VALID_YEARS = 4;

var EXPORT_CRS = S.EXPORT_CRS;   // UTM 34S (Idiofa); Muraca = 'EPSG:32736'

// Nodata value of the exported rasters. Step 01 drops a pixel if any band is nodata.
var NODATA = -9999;

var DIAGNOSTIC_SCALE_M = 1000;
// Scale of the exported audit table.
var AUDIT_SCALE_M = 100;
// COST CONTROL. Every console print, polygon export or audit table that reads the covariate
// stack makes Earth Engine recompute the whole stack (10 years of Landsat composites, the
// stratum...) over the full donor zone: each one costs about as much as the raster export.
// false (DEFAULT): only the two rasters and the metadata tables; area losses and SMD are reported
// by Steps 01-02. true: also the console diagnostics and the audit_areas_ table.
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


// Client-side list of {property: value} → table without geometry.
function tableFc(rows) {
  return ee.FeatureCollection(rows.map(function (r) { return ee.Feature(null, r); }));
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
var projectGeom = projectFc.geometry(ee.ErrorMargin(1));
var hostGeom    = ee.FeatureCollection(HOST_REGION_ASSET).geometry();       // outline, script 1
var ecoregionFc = ee.FeatureCollection('RESOLVE/ECOREGIONS/2017')
  .filter(ee.Filter.inList('ECO_NAME', ECOREGION_NAMES));

// Final donor pool of script 1 (1 = donor) and Activity Area: nothing is computed elsewhere.
var donorArea   = ee.Image(DONOR_ASSET).select(0).eq(1).unmask(0, false);
var projectArea = ee.Image(0).byte().paint(projectFc, 1);
var studyArea   = donorArea.or(projectArea);

print('RUN_ID:', RUN_ID, '| Start date:', START_DATE, '| CRS:', EXPORT_CRS, '| Scale:', SCALE_M, 'm');
print('NDVI season:', NDVI_SEASON, '| stat:', NDVI_COMPOSITE_STAT, '| USE_L9:', USE_L9);
print('Donor pool: ' + DONOR_ASSET);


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
  return img.updateMask(msk).updateMask(img.select('QA_RADSAT').eq(0)).updateMask(studyArea);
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
  var col = l89Collection(w.start, w.end, hostGeom);
  return compositeOrEmpty(col);
}

// Composite of the seasonal windows of years kOld..kNew before the start (kOld >= kNew).
function periodNDVI(kOld, kNew) {
  var col = l89Collection(preStartWindow(kNew).start, preStartWindow(kNew).end, hostGeom);
  for (var k = kNew + 1; k <= kOld; k++) {
    col = col.merge(l89Collection(preStartWindow(k).start, preStartWindow(k).end, hostGeom));
  }
  return compositeOrEmpty(col);
}

function compositeOrEmpty(col) {
  var empty = ee.Image.constant(0).toFloat().rename('NDVI')
               .updateMask(ee.Image.constant(0));
  return ee.Image(ee.Algorithms.If(
    col.size().gt(0),
    compositeNDVI(col).toFloat().clip(hostGeom),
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
        l89Collection(n.window.start, n.window.end, hostGeom).size());
});
print('--- Landsat scenes per pre-trend period [' + NDVI_SEASON + '] ---');
trendPeriods.forEach(function (p) {
  var n = ee.Number(0);
  for (var k = p.kNew; k <= p.kOld; k++) {
    n = n.add(l89Collection(preStartWindow(k).start, preStartWindow(k).end, hostGeom).size());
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
// 4. MASKS — PERMANENT WATER
// ────────────────────────────────────────────────────────────

var permanentWaterMask = ee.Image('JRC/GSW1_4/GlobalSurfaceWater')
  .select('occurrence')
  .unmask(0)
  .gte(WATER_OCCURRENCE_THRESHOLD)
  .clip(hostGeom)
  .rename('permanent_water');

var baseMaskDonor   = permanentWaterMask.not().and(donorArea);
var baseMaskProject = permanentWaterMask.not().and(projectArea);


// ────────────────────────────────────────────────────────────
// 5. STATIC COVARIATES
// ────────────────────────────────────────────────────────────

var elevation = ee.Image("USGS/SRTMGL1_003")
  .select('elevation').rename('elevation').toFloat().clip(hostGeom);

var slopeDeg = ee.Terrain.slope(elevation)
  .rename('slope_deg').toFloat().clip(hostGeom);

var precip = ee.Image('WORLDCLIM/V1/BIO')
  .select('bio12').rename('precip_mm_yr').toFloat().clip(hostGeom);

// SOC in t/ha. Mask the nodata/0 so they do not enter the pool as zeros.
var socSource = !INCLUDE_SOC ? null
              : SOC_ASSET !== '' ? ee.Image(SOC_ASSET)
              : (typeof SOC !== 'undefined' ? ee.Image(SOC) : null);
var soc = null;
if (socSource !== null) {
  socSource = socSource.select([0]);
  soc = socSource.updateMask(socSource.gt(0))
    .rename('SOC_g_kg').toFloat().clip(hostGeom);
} else {
  print('SOC not exported (INCLUDE_SOC = ' + INCLUDE_SOC + '; not required by Table 11).');
}

var hwsdSmu = ee.Image('projects/sat-io/open-datasets/FAO/HWSD_V2_SMU');
var hwsd2 = hwsdSmu
  .select('WRB2_CODE').rename('WRB2_CODE').toFloat().clip(hostGeom);

// USDA texture class of the dominant soil (1-13, HWSD2 legend). Read directly: the soil
// group alone does not give it (Acrisols are 55% sandy loam and 43% clay loam).
var textureUsda = hwsdSmu.select('TEXTURE_USDA');
textureUsda = textureUsda.updateMask(textureUsda.gte(1).and(textureUsda.lte(13)))
  .rename('TEXTURE_USDA').toFloat().clip(hostGeom);

var ecoregion = ee.Image(0).float()
  .paint(ecoregionFc, 'ECO_ID')
  .selfMask()
  .rename('ecoregion').toFloat().clip(hostGeom);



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
    var tenureFc = ee.FeatureCollection(TENURE_ASSET).filterBounds(hostGeom);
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
  tenure = tenure.selfMask().rename('tenure').toFloat().clip(hostGeom);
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
  gap("LULC_T0_TYPE is 'fnf': the woody stratum uses a global map (WorldCover / GLC_FCS30D), " +
      'acceptable only for tests. Use a land-cover map with several classes at T0.');
}
if (USE_OWN_LULC && !(OWN_LULC_YEAR <= START_YMD[0])) {
  throw new Error('LULC_T0_YEAR must be set in Settings and not later than the start year (' + START_YMD[0] + ').');
}
if (USE_OWN_LULC && OWN_LULC_YEAR === START_YMD[0]) {
  gap('DEVIATION (A1.3.1): the land-cover map is of the start year ' + OWN_LULC_YEAR +
      ', not of the year before. Justify in the PDD that it does not show the activity.');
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
        im = a.from ? im.remap(a.from, a.to) : ZERO_IS_CLASS ? im : im.updateMask(im.neq(0));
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
      landcoverFine = ee.ImageCollection(GLC_ASSET).filterBounds(hostGeom).mosaic()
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
      chmMean = ee.ImageCollection(CHM_ASSET).filterBounds(hostGeom).mosaic().select([0]);
      chmMean = chmMean.updateMask(chmMean.lte(60));            // > 60 = no data / water codes
    } else if (CHM_SOURCE === 'eth') {
      var eth = ee.Image(CHM_ASSET).select([0]);
      chmMean = eth.reduceResolution({ reducer: ee.Reducer.mean(), maxPixels: 16 }).reproject(GRID_30);
    } else if (CHM_SOURCE === 'meta') {
      gap('CHM_SOURCE = meta: 1 m canopy height aggregated on the fly over the whole buffer is very ' +
          'expensive. Export it once to a 30 m asset and set CHM_PRECOMPUTED_ASSET.');
      var chmCol = ee.ImageCollection(CHM_ASSET);
      chmMean = chmCol.filterBounds(hostGeom).mosaic()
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
  woodyClass = woodyClass.rename('woody_class').toFloat().clip(hostGeom);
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
// Forest at T0 is already out of the donor pool (script 1).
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
covStackCore = covStackCore.updateMask(studyArea).toFloat();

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

// Final masks: valid covariates, no permanent water, inside the donor pool / Activity Area.
var donorValidMask   = validCovMask.and(baseMaskDonor).rename('donor_valid_mask');
var projectValidMask = validCovMask.and(baseMaskProject).rename('project_valid_mask');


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
print('[D1] Final donor pool ha:', areaHa(donorArea, hostGeom, DIAGNOSTIC_SCALE_M));
print('[D2] WRB valid inside DONOR ha:',
  areaHa(hwsdSoilMask.clip(hostGeom), hostGeom, DIAGNOSTIC_SCALE_M));
print('[D3] ndviAnnualEnoughData inside DONOR ha:',
  areaHa(ndviAnnualEnoughData.clip(hostGeom), hostGeom, DIAGNOSTIC_SCALE_M));
print('[D4] permanentWater.not() inside DONOR ha:',
  areaHa(permanentWaterMask.not().clip(hostGeom), hostGeom, DIAGNOSTIC_SCALE_M));
print('[D5] DONOR valid mask ha:',
  areaHa(donorValidMask, hostGeom, DIAGNOSTIC_SCALE_M));
print('[D6] DONOR valid pixel estimate (~area_ha / ' + _pixHa.toFixed(3) + '):',
  ee.Number(areaHa(donorValidMask, hostGeom, DIAGNOSTIC_SCALE_M)).divide(_pixHa).round());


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
  print('  DON » ' + b, covStats(b, donorValidMask,   hostGeom));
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
  region: hostGeom,
  crs: EXPORT_CRS, crsTransform: EXPORT_GRID, maxPixels: 1e13,
  fileFormat: 'GeoTIFF',
  formatOptions: { cloudOptimized: true, noData: NODATA }
});



// ────────────────────────────────────────────────────────────
// 11b. AUDIT TABLES (CSV)
// ────────────────────────────────────────────────────────────

// (a) Area by step: which pixels are lost and why (A1.3.3, A1.4.3).
function areaRow(group, step, maskImg, geom) {
  return { group: group, step: step, area_ha: areaHa(maskImg, geom, AUDIT_SCALE_M) };
}
function areaRows(group, geom, finalMask) {
  var all = group === 'donor_pool' ? donorArea : projectArea;
  return [areaRow(group, 'total', all, geom)]
    .concat(VALIDITY_CHECKS.map(function (c) {
      return areaRow(group, 'valid: ' + c.name, all.and(c.mask), geom);
    }))
    .concat([
      areaRow(group, 'valid: not permanent water', all.and(permanentWaterMask.not()), geom),
      areaRow(group, 'exported', finalMask, geom)
    ]);
}
var areaTable = tableFc(
  areaRows('activity_area', projectGeom, projectValidMask)
    .concat(areaRows('donor_pool', hostGeom, donorValidMask)));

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
sourceRows.push(source('donor pool', 'donor mask', 'project', DONOR_ASSET, 'T0 map of ' + S.LULC_T0_YEAR,
  SCALE_M + ' m', 'Host region (' + S.HOST_BUFFER_KM + ' km, ecoregion, country) minus forest (value 1) of ' +
  [].concat(S.LULC_T0_ASSET).join(' + '), 'Report the accuracy of the T0 map'));

// (d) Run parameters and missing inputs, to keep with the pre-registration (A1.2.1).
var PARAMETERS = {
  RUN_ID: RUN_ID, PROJECT_ASSET: PROJECT_ASSET, START_DATE: START_DATE, T0_YEAR: T0_YEAR,
  MATCH_YEARS: MATCH_YEARS, MIN_VALID_YEARS: MIN_VALID_YEARS, PRETREND_YEARS: PRETREND_YEARS,
  PRETREND_STEP_YEARS: PRETREND_STEP_YEARS, MIN_VALID_PERIODS: MIN_VALID_PERIODS, NDVI_SEASON: NDVI_SEASON,
  NDVI_COMPOSITE_STAT: NDVI_COMPOSITE_STAT, USE_L9: USE_L9, CLOUD_COVER_MAX: CLOUD_COVER_MAX,
  COUNTRY_NAME: COUNTRY_NAME, HOST_BUFFER_KM: S.HOST_BUFFER_KM,
  ECOREGION_NAMES: ECOREGION_NAMES.join(', '),
  DONOR_ASSET: DONOR_ASSET, LULC_T0_ASSET: [].concat(S.LULC_T0_ASSET).join(' + '),
  LULC_T0_YEAR: S.LULC_T0_YEAR, LULC_T0_TYPE: S.LULC_T0_TYPE,
  TENURE_ASSET: TENURE_ASSET !== '' ? TENURE_ASSET : 'missing',
  TENURE_DECLARED_UNIFORM: TENURE_DECLARED_UNIFORM || 'not declared',
  INCLUDE_SOC: INCLUDE_SOC, CHM_SOURCE: CHM_PRECOMPUTED_ASSET || CHM_SOURCE,
  WOODY_SOURCE: WOODY_SOURCE, LANDCOVER_SOURCE: LANDCOVER_SOURCE, LANDCOVER: LANDCOVER_LABEL,
  WORLDCOVER_MIXED_SHARE: WORLDCOVER_MIXED_SHARE, CHM_ASSET: CHM_ASSET,
  ALLOW_POST_START_STRATUM: ALLOW_POST_START_STRATUM,
  CHM_BREAKS_M: CHM_BREAKS_M.join(', '),
  EXCLUSIONS: 'applied in Step 01 (dissolved shapefiles)', EXPORT_CRS: EXPORT_CRS, SCALE_M: SCALE_M, NODATA: NODATA
};
// (e) Post-start stratum contamination check (only with ALLOW_POST_START_STRATUM).
// Mean change of dry-season NDVI (May-Sep) from the last pre-start year to CHM_LATEST_YEAR,
// per woody stratum, Activity Area vs donor. A much larger change in the Activity Area means
// the stratum map already reflects the activity there.
var contaminationRows = null;
if (ALLOW_POST_START_STRATUM && woodyClass !== null && CHM_LATEST_YEAR >= START_YMD[0]) {
  var dryNDVI = function (y) {
    return compositeOrEmpty(l89Collection(isoDate(y, 5, 1), isoDate(y, 10, 1), hostGeom));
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
    .merge(byStratum(donorValidMask, hostGeom, 'donor'));
}

if (!HEAVY_GEE_AUDITS) {
  print('HEAVY_GEE_AUDITS = false: area losses and SMD are reported by Steps 01-02.');
}
PARAMETERS.HEAVY_GEE_AUDITS = HEAVY_GEE_AUDITS;
var parameterRows = Object.keys(PARAMETERS).map(function (key) {
  return { type: 'parameter', name: key, value: String(PARAMETERS[key]) };
}).concat(GAPS.map(function (g, i) {
  return { type: 'missing input', name: String(i + 1), value: g };
}));

(HEAVY_GEE_AUDITS ? [
  { prefix: 'audit_areas_',        fc: areaTable,           cols: ['group', 'step', 'area_ha'] }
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
print('Raster donor    :', 'covariates_donor_' + RUN_ID, '(final donor pool)');
print('Next: open the Colab notebook or the ArcGIS tool, load the two rasters and the dissolved');
print('exclusion shapefiles (donor and Activity Area).');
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
  Map.addLayer(donorArea.selfMask(), { palette: ['00ffff'] }, 'Final donor pool', false);
  if (woodyClass !== null) {
    Map.addLayer(woodyClass.randomVisualizer(), {}, 'Woody stratum (' + LANDCOVER_LABEL + ' x CHM)', false);
  }
  Map.addLayer(permanentWaterMask.selfMask(), { palette: ['0000ff'] }, 'Permanent water', false);
  Map.addLayer(ndviAnnualValidCount.clip(hostGeom), {
    min: 0, max: MATCH_YEARS, palette: ['red','orange','yellow','lime','green']
  }, 'NDVI valid years', true);
  Map.addLayer(validCovMask.selfMask(),    { palette: ['00aaff'] }, 'Valid covariates', false);
  Map.addLayer(projectValidMask.selfMask(), { palette: ['ff2200'] }, 'Project → export', true);
  Map.addLayer(donorValidMask.selfMask(),   { palette: ['00aa00'] }, 'Donor → export', false);
  Map.addLayer(ndviT0, { min: 0, max: 0.8, palette: ['brown','yellow','darkgreen'] }, 'NDVI T0', false);
}

// ============================================================
// END v12
// ============================================================

// ============================================================
// GOLD STANDARD STARR – Track 1 SEMDB
// RASTER-FIRST PIPELINE — v10, aligned with STARR v1.0 (GS4GG PAA M400-20, 23/12/2026)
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
//   NDVI of the 5 years before the start date          NDVI_YYYY        equivalence + pre-trend
//   Latest pre-start NDVI, 5-year slope                NDVI_t0, NDVI_slope_5yr   SMD
//   Land-use / woody vegetation type before the start  woody_class      exact
//   Woody structure before the start                   canopy_height_m  SMD
//   Additional: soil carbon, distance to roads         SOC_g_kg, dist_roads_km   SMD
//
// NEW IN v10:
//   - START_DATE: no covariate uses images acquired on or after the activity start
//     date (A1.3.1). NDVI_t0 used to be the season AFTER 1 January of T0.
//   - New bands: tenure, ecoregion, TEXTURE_USDA, woody_class, canopy_height_m
//   - Donor exclusions by category, exported as a map and with their effect on the
//     donor pool and on the covariate balance (§7.3.4.8, A1.4.3)
//   - Data-source table and run parameters exported as CSV (A1.4.1)
//   - dist_roads_km: roads outside the donor search zone now count
//   - Fixed 30 m grid and explicit nodata value in the exported rasters (A1.1.2)
//   - The console ends with the list of inputs that are still missing
// ============================================================


// ────────────────────────────────────────────────────────────
// 0. USER INPUTS
// ────────────────────────────────────────────────────────────

var PROJECT_ASSET = 'projects/giscentral-gee/assets/Mim_Murraca_Caia/ProjectArea_Muraca';

// RESOLVE 2017 ecoregion(s) that contain the Activity Area. With more than one,
// Step 02 still matches only inside the same ecoregion.
var ECOREGION_NAMES = ['Zambezian-Limpopo mixed woodlands'];
var COUNTRY_NAME    = 'Mozambique';

var T0_YEAR     = 2025;
// Activity start date, 'YYYY-MM-DD', in T0_YEAR. If empty, 1 January of T0_YEAR is
// used, so that nothing observed during T0_YEAR enters the covariates.
var START_DATE  = '';
var TREND_YEARS = 5;
var SCALE_M     = 30;

var RUN_ID        = 'Muraca_Caia_2025_buf50km_STARRv1_v10_raster';
var EXPORT_FOLDER = 'Muraca_Caia_New_V2';

// Donor search buffer around the PA.
var MAX_DISTANCE_FROM_PROJECT_KM = 50;

// ── TENURE (Table 11: matched units share the same Tenure Status) ──
// Project-specific layer covering the Activity Area AND the donor search zone.
// Polygons: TENURE_PROPERTY holds one of the values in TENURE_CLASSES. The band is a
// sum of 1, 2, 4, ... (order of the list), so land under two regimes gets its own
// value (e.g. Communal + Private = 3). Pixels without tenure information are dropped.
// Image: set TENURE_IS_IMAGE = true; integer class codes in the first band, 0 = unknown.
var TENURE_ASSET    = '';
var TENURE_IS_IMAGE = false;
var TENURE_PROPERTY = 'tenure';
var TENURE_CLASSES  = ['Communal', 'Private', 'State'];

// ── LAND USE AND WOODY VEGETATION BEFORE THE START DATE ──
// (§7.3.4.4, §7.3.4.6, Table 11, A1.1.2, A1.3.4)
// 'dynamicworld' = dominant class over the WOODY_LOOKBACK_MONTHS before the start date:
//    1 herbaceous or bare | 2 cropland | 3 shrub | 4 tree | 9 mixed
//    (built-up, water and snow are dropped). Available from mid-2015.
// 'asset' = locally validated map (preferred by STARR where it exists): integer
//    classes in the first band of WOODY_CLASS_ASSET, dated before the start date.
// 'none'  = no band: the evidence must then come from outside the pipeline.
var WOODY_SOURCE          = 'dynamicworld';
var WOODY_CLASS_ASSET     = '';
var WOODY_LOOKBACK_MONTHS = 12;
// Mixed pixel = the first two classes differ by less than this mean probability.
// PROPOSAL: fix it in the pre-registration.
var WOODY_MIXED_MARGIN    = 0.10;

// Canopy height as woody-structure covariate. Exported only if the map is older than
// T0_YEAR. '' = no band.
var CANOPY_HEIGHT_ASSET = 'users/nlang/ETH_GlobalCanopyHeight_2020_10m_v1';
var CANOPY_HEIGHT_YEAR  = 2020;

// ── SOIL ORGANIC CARBON (additional covariate, not in Table 11) ──
// Image in t/ha. '' = uses the 'SOC' variable of the GEE Imports, if there is one.
// The band keeps the name SOC_g_kg because the Python steps look for it.
var SOC_ASSET = '';

// ── DONOR-POOL EXCLUSIONS (STARR v1.0 §7.3.4.4, §7.3.4.8, Annex 1 A1.2.2) ──
// Leakage Monitoring Zone: risk-based polygon delineated under Section 10.4.7-10.4.9
// (mobility of displaced activities, land suitability, tenure, access...).
// It MUST be excluded from the donor pool. Upload it as an asset and set its id here.
var LMZ_ASSET = '';
// Provisional only: used when LMZ_ASSET is empty. STARR v1.0 replaced the fixed
// 5 km exclusion with the risk-based LMZ; a fixed distance does not replace it
// (A1.2.2), so the export prints a warning until LMZ_ASSET is set.
var CONTROL_EXCLUSION_KM = 5;
// Protected areas are masked from the donor pool (WDPA, polygons). 'current' changes
// every month: before locking the donor pool, set a dated version
// ('WCMC/WDPA/YYYYMM/polygons') so that the export can be reproduced.
var EXCLUDE_PROTECTED_AREAS = true;
var WDPA_ASSET = 'WCMC/WDPA/current/polygons';
// Other areas to mask (FeatureCollection asset ids, polygons), by category. The mining
// layers are global and incomplete: add local concessions. The other lists are
// project-specific; the console warns while they are empty.
var DONOR_EXCLUSION_ASSETS = {
  mining: [
    'projects/sat-io/open-datasets/global-mining/global_mining_polygons',
    'projects/sat-io/open-datasets/global-mining/global_mining_footprints'
  ],
  third_party_carbon:  [],
  non_carbon_planting: [],
  other:               []
};
// Categories checked by the project with no such area found in the donor search zone
// (keep the evidence for the PDD), e.g. ['third_party_carbon'].
var DONOR_EXCLUSION_NONE_FOUND = [];

var CLIP_TO_COUNTRY = true;

var WATER_OCCURRENCE_THRESHOLD = 60;

var ROAD_ASSET             = 'projects/sat-io/open-datasets/GRIP4/Africa';
var ROAD_DISTANCE_SEARCH_M = 50000;

var CLOUD_COVER_MAX = 10;
var MIN_VALID_YEARS = 4;

var EXPORT_CRS = 'EPSG:32736';

// Nodata value of the exported rasters. Step 01 drops a pixel if any band is nodata.
var NODATA = -9999;

var DIAGNOSTIC_SCALE_M = 1000;
// Scale of the exported audit table.
var AUDIT_SCALE_M = 100;
var MAP_PREVIEW = true;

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

// Landsat: only L8 on request (L9 disabled).
var USE_L9 = false;                    // false = only L8 | true = L8 + L9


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

function cleanGeom(geom) {
  return ee.Geometry(geom)
    .buffer(0,    ee.ErrorMargin(1))
    .dissolve(    ee.ErrorMargin(1))
    .buffer(0,    ee.ErrorMargin(1));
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

print('RUN_ID:', RUN_ID, '| Start date:', START_DATE, '| CRS:', EXPORT_CRS, '| Scale:', SCALE_M, 'm');
print('NDVI season:', NDVI_SEASON, '| stat:', NDVI_COMPOSITE_STAT, '| USE_L9:', USE_L9);
print('Donor export geometry type:', donorExportGeom.type());
print('Forest/eligible filters: applied in Python (Step 01) with Drive shapefiles.');


// ────────────────────────────────────────────────────────────
// 3. LANDSAT — QA MASKING AND NDVI (seasonal, selectable)
// ────────────────────────────────────────────────────────────

function maskL89_QA(img) {
  var qa  = img.select('QA_PIXEL');
  var msk = qa.bitwiseAnd(1 << 0).eq(0)
    .and(qa.bitwiseAnd(1 << 3).eq(0))
    .and(qa.bitwiseAnd(1 << 4).eq(0));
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

// Landsat collection. USE_L9=false → only L8 (request). true → L8 + L9.
function l89Collection(startDate, endDate, geom) {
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
for (var kYr = TREND_YEARS; kYr >= 1; kYr--) {
  ndviYears.push({ k: kYr, year: T0_YEAR - kYr, band: 'NDVI_' + (T0_YEAR - kYr),
                   window: preStartWindow(kYr) });
}

print('--- Landsat scenes (' + (USE_L9 ? 'L8+L9' : 'only L8')
      + ') per pre-start year [' + NDVI_SEASON + '] ---');
ndviYears.forEach(function (n) {
  print(n.band + ' [' + n.window.start + ' → ' + n.window.end + '):',
        l89Collection(n.window.start, n.window.end, rawDonorSearchGeom).size());
});
if (ndviYears[0].window.start < '2013-03-18') {
  gap('Landsat 8 starts on 2013-03-18: the first NDVI window (' + ndviYears[0].window.start +
      ' → ' + ndviYears[0].window.end + ') is incomplete. Five full pre-start years need Landsat 7.');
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
var socSource = SOC_ASSET !== '' ? ee.Image(SOC_ASSET)
              : (typeof SOC !== 'undefined' ? ee.Image(SOC) : null);
var soc = null;
if (socSource !== null) {
  socSource = socSource.select([0]);
  soc = socSource.updateMask(socSource.gt(0))
    .rename('SOC_g_kg').toFloat().clip(rawDonorSearchGeom);
} else {
  print('SOC not exported: set SOC_ASSET or import an image named SOC (not required by Table 11).');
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

var roads = ee.FeatureCollection(ROAD_ASSET)
  .filterBounds(rawDonorSearchGeom.buffer(ROAD_DISTANCE_SEARCH_M, ee.ErrorMargin(100)));

// The roads are NOT clipped before the distance: a road just outside the donor search
// zone is still the nearest road. Pixels → metres with the true pixel size, so the value
// is right at any scale (diagnostics included).
var distRoads = ee.Image(0).byte()
  .paint(roads, 1)
  .fastDistanceTransform(Math.ceil(ROAD_DISTANCE_SEARCH_M / SCALE_M))
  .sqrt()
  .multiply(ee.Image.pixelArea().sqrt())
  .min(ROAD_DISTANCE_SEARCH_M)
  .divide(1000)
  .rename('dist_roads_km').toFloat().clip(rawDonorSearchGeom);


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
} else {
  gap('TENURE_ASSET is empty: no tenure band. Table 11 requires the same Tenure Status, ' +
      'and Step 02 stops without it.');
}


// ────────────────────────────────────────────────────────────
// 5c. LAND USE, WOODY VEGETATION TYPE AND STRUCTURE (before the start date)
// ────────────────────────────────────────────────────────────

var woodyWindow = {
  start: isoDate(START_YMD[0], START_YMD[1] - WOODY_LOOKBACK_MONTHS, START_YMD[2]),
  end:   START_DATE
};
var woodyClass = null;
if (WOODY_SOURCE === 'dynamicworld') {
  if (woodyWindow.start < '2015-06-27') {
    gap('Dynamic World starts on 2015-06-27: the woody_class window (' + woodyWindow.start +
        ' → ' + woodyWindow.end + ') is not fully covered. Use a local map (WOODY_SOURCE = "asset").');
  }
  var dw = ee.ImageCollection('GOOGLE/DYNAMICWORLD/V1')
    .filterDate(woodyWindow.start, woodyWindow.end)
    .filterBounds(rawDonorSearchGeom)
    .select(['water', 'trees', 'grass', 'flooded_vegetation', 'crops',
             'shrub_and_scrub', 'built', 'bare', 'snow_and_ice'])
    .mean();
  var dwGroups = ee.Image.cat([
    dw.select('grass').add(dw.select('flooded_vegetation')).add(dw.select('bare')),
    dw.select('crops'),
    dw.select('shrub_and_scrub'),
    dw.select('trees'),
    dw.select('built').add(dw.select('water')).add(dw.select('snow_and_ice'))
  ]).rename(['herbaceous', 'cropland', 'shrub', 'tree', 'other']).toFloat().toArray();
  var dwSorted = dwGroups.arraySort();                          // ascending
  var dwMargin = dwSorted.arrayGet([4]).subtract(dwSorted.arrayGet([3]));
  var dwTop    = dwGroups.arrayArgmax().arrayGet([0]);          // 0-4, order above
  woodyClass = dwTop.add(1)
    .where(dwMargin.lt(WOODY_MIXED_MARGIN), 9)
    .updateMask(dwTop.neq(4));
} else if (WOODY_SOURCE === 'asset') {
  if (WOODY_CLASS_ASSET === '') throw new Error('WOODY_SOURCE = "asset" needs WOODY_CLASS_ASSET.');
  woodyClass = ee.Image(WOODY_CLASS_ASSET).select([0]);
} else if (WOODY_SOURCE !== 'none') {
  throw new Error("WOODY_SOURCE must be 'dynamicworld', 'asset' or 'none'.");
}
if (woodyClass !== null) {
  woodyClass = woodyClass.rename('woody_class').toFloat().clip(rawDonorSearchGeom);
}

var canopyHeight = null;
if (CANOPY_HEIGHT_ASSET !== '' && CANOPY_HEIGHT_YEAR < T0_YEAR) {
  var chm = ee.Image(CANOPY_HEIGHT_ASSET).select([0]);
  canopyHeight = chm.updateMask(chm.gte(0).and(chm.lte(100)))   // 101-255 = flags / nodata
    .reduceResolution({ reducer: ee.Reducer.mean(), bestEffort: true, maxPixels: 64 })
    .rename('canopy_height_m').toFloat().clip(rawDonorSearchGeom);
} else if (CANOPY_HEIGHT_ASSET !== '') {
  gap('The canopy-height map (' + CANOPY_HEIGHT_YEAR + ') is not older than T0_YEAR (' + T0_YEAR +
      '): no canopy_height_m band. Provide a map dated before the start date.');
}
if (woodyClass === null && canopyHeight === null) {
  gap('No woody vegetation band. NDVI alone is not accepted (§7.3.4.6, A1.3.4).');
}


// ────────────────────────────────────────────────────────────
// 6. ANNUAL NDVI STACK
// ────────────────────────────────────────────────────────────

// Most recent composite before the start date (same image as NDVI_<T0-1>).
var ndviT0 = annualNDVI(1).rename('NDVI_t0').toFloat();

var ndviAnnualStack = ee.Image.cat(ndviYears.map(function (n) {
  return annualNDVI(n.k).rename(n.band).toFloat();
}));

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


// ────────────────────────────────────────────────────────────
// 7. COVARIATE STACK + VALIDITY MASKS
//
// validCovMask requires:
//   - valid NDVI (at least MIN_VALID_YEARS cloud-free years)
//   - valid elevation, slope, precip, soil (WRB2, texture), ecoregion and, when
//     exported, tenure, woody_class, canopy height, SOC
//   - no nodata/null data
//
// Note: Step 01 keeps only pixels where EVERY band is valid, so a pixel with one
// missing NDVI year passes MIN_VALID_YEARS here and is dropped in Python.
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
  .addBands(distRoads)
  .addBands(ndviAnnualValidCount)
  .addBands(pixelAreaHa);
[soc, tenure, woodyClass, canopyHeight].forEach(function (img) {
  if (img !== null) covStackCore = covStackCore.addBands(img);
});
covStackCore = covStackCore.clip(rawDonorSearchGeom).toFloat();

// Continuous covariates (SMD in Step 02): used for the statistics below.
var CONTINUOUS_BANDS = ['NDVI_t0', 'NDVI_slope_5yr', 'elevation', 'slope_deg',
                        'precip_mm_yr', 'dist_roads_km'];
if (soc !== null)          CONTINUOUS_BANDS.push('SOC_g_kg');
if (canopyHeight !== null) CONTINUOUS_BANDS.push('canopy_height_m');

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
if (soc !== null)          VALIDITY_CHECKS.push({ name: 'SOC_g_kg',        mask: soc.mask() });
if (tenure !== null)       VALIDITY_CHECKS.push({ name: 'tenure',          mask: tenure.mask() });
if (woodyClass !== null)   VALIDITY_CHECKS.push({ name: 'woody_class',     mask: woodyClass.mask() });
if (canopyHeight !== null) VALIDITY_CHECKS.push({ name: 'canopy_height_m', mask: canopyHeight.mask() });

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
if (EXCLUDE_PROTECTED_AREAS) {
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

Export.table.toDrive({
  collection: donorPoolBoundaryFc,
  description: 'STARR_donor_pool_boundary_' + RUN_ID,
  folder: EXPORT_FOLDER,
  fileNamePrefix: 'donor_pool_boundary_' + RUN_ID,
  fileFormat: 'SHP'
});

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

Export.image.toDrive({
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
var LANDSAT_SOURCE = USE_L9 ? 'LANDSAT/LC08 + LC09 /C02/T1_L2' : 'LANDSAT/LC08/C02/T1_L2';
var NDVI_PROCESSING = NDVI_COMPOSITE_STAT + ' of the ' + NDVI_SEASON + ' window; scenes with ' +
  'CLOUD_COVER <= ' + CLOUD_COVER_MAX + '%; QA_PIXEL fill, cloud and shadow and saturated pixels masked';
function source(band, use, provider, dataset, period, resolution, processing, limits) {
  return { band: band, use: use, provider: provider, dataset: dataset, period: period,
           native_resolution: resolution, processing: processing, limitations: limits };
}
var sourceRows = ndviYears.map(function (n) {
  return source(n.band, 'equivalence test and pre-trend', 'USGS', LANDSAT_SOURCE,
    n.window.start + ' to ' + n.window.end + ' (end excluded)', '30 m', NDVI_PROCESSING,
    'General vegetation index: not evidence of woody condition on its own (A1.4.2)');
}).concat([
  source('NDVI_t0', 'continuous', 'USGS', LANDSAT_SOURCE,
    preStartWindow(1).start + ' to ' + preStartWindow(1).end + ' (end excluded)', '30 m',
    NDVI_PROCESSING, 'Same image as NDVI_' + (T0_YEAR - 1)),
  source('NDVI_slope_5yr', 'continuous', 'USGS', LANDSAT_SOURCE,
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
  source('dist_roads_km', 'continuous', 'GLOBIO / PBL', ROAD_ASSET, 'published 2018', 'vector',
    'Distance to the nearest road, capped at ' + (ROAD_DISTANCE_SEARCH_M / 1000) + ' km',
    'Local tracks are often missing'),
  source('permanent water mask', 'mask', 'EC JRC', 'JRC/GSW1_4/GlobalSurfaceWater', '1984-2021',
    '30 m', 'occurrence >= ' + WATER_OCCURRENCE_THRESHOLD + '%', 'None recorded')
]);
if (soc !== null) sourceRows.push(source('SOC_g_kg', 'continuous', 'to be completed',
  SOC_ASSET !== '' ? SOC_ASSET : 'SOC image of the GEE Imports: record its asset id',
  'to be completed', 'to be completed', 'Values <= 0 masked', 'Unit is t/ha despite the band name'));
if (tenure !== null) sourceRows.push(source('tenure', 'exact', 'to be completed', TENURE_ASSET,
  'to be completed', TENURE_IS_IMAGE ? 'raster' : 'vector', tenureLegend,
  'Pixels without tenure information are dropped'));
if (woodyClass !== null) sourceRows.push(WOODY_SOURCE === 'dynamicworld'
  ? source('woody_class', 'exact', 'Google / WRI', 'GOOGLE/DYNAMICWORLD/V1',
      woodyWindow.start + ' to ' + woodyWindow.end + ' (end excluded)', '10 m',
      'Mean class probability; 1 herbaceous or bare, 2 cropland, 3 shrub, 4 tree, 9 mixed (margin < ' +
      WOODY_MIXED_MARGIN + '); built-up, water and snow dropped',
      'Global map: report its local accuracy and support it with imagery or field data (§7.3.4.6)')
  : source('woody_class', 'exact', 'to be completed', WOODY_CLASS_ASSET, 'to be completed',
      'to be completed', 'Class codes of the source map', 'to be completed'));
if (canopyHeight !== null) sourceRows.push(source('canopy_height_m', 'continuous', 'to be checked',
  CANOPY_HEIGHT_ASSET, String(CANOPY_HEIGHT_YEAR), '10 m (default ETH map)', 'Mean over the 30 m pixel',
  'Modelled height, less reliable for low and sparse vegetation'));
EXCLUSIONS.forEach(function (e) {
  sourceRows.push(source('exclusion: ' + e.name, 'donor mask', 'see dataset', e.assets.join(' ; '),
    'version of the export date', 'vector', 'Painted on the 30 m grid',
    e.name === 'protected_areas' ? 'Commercial use needs written permission from UNEP-WCMC'
                                 : 'Check completeness locally'));
});

// (d) Run parameters and missing inputs, to keep with the pre-registration (A1.2.1).
var PARAMETERS = {
  RUN_ID: RUN_ID, PROJECT_ASSET: PROJECT_ASSET, START_DATE: START_DATE, T0_YEAR: T0_YEAR,
  TREND_YEARS: TREND_YEARS, MIN_VALID_YEARS: MIN_VALID_YEARS, NDVI_SEASON: NDVI_SEASON,
  NDVI_COMPOSITE_STAT: NDVI_COMPOSITE_STAT, USE_L9: USE_L9, CLOUD_COVER_MAX: CLOUD_COVER_MAX,
  COUNTRY_NAME: COUNTRY_NAME, CLIP_TO_COUNTRY: CLIP_TO_COUNTRY,
  ECOREGION_NAMES: ECOREGION_NAMES.join(', '),
  MAX_DISTANCE_FROM_PROJECT_KM: MAX_DISTANCE_FROM_PROJECT_KM,
  LMZ_ASSET: LMZ_ASSET !== '' ? LMZ_ASSET : 'missing, provisional ' + CONTROL_EXCLUSION_KM + ' km',
  TENURE_ASSET: TENURE_ASSET !== '' ? TENURE_ASSET : 'missing',
  WOODY_SOURCE: WOODY_SOURCE, WOODY_LOOKBACK_MONTHS: WOODY_LOOKBACK_MONTHS,
  WOODY_MIXED_MARGIN: WOODY_MIXED_MARGIN, CANOPY_HEIGHT_YEAR: CANOPY_HEIGHT_YEAR,
  DONOR_EXCLUSION_NONE_FOUND: DONOR_EXCLUSION_NONE_FOUND.join(', ') || 'none declared',
  EXCLUSION_MAP_LEGEND: exclusionLegend, EXPORT_CRS: EXPORT_CRS, SCALE_M: SCALE_M, NODATA: NODATA
};
var parameterRows = Object.keys(PARAMETERS).map(function (key) {
  return { type: 'parameter', name: key, value: String(PARAMETERS[key]) };
}).concat(GAPS.map(function (g, i) {
  return { type: 'missing input', name: String(i + 1), value: g };
}));

[
  { prefix: 'audit_areas_',        fc: areaTable,           cols: ['group', 'step', 'area_ha'] },
  { prefix: 'audit_balance_',      fc: balanceTable,
    cols: ['covariate', 'activity_mean', 'activity_sd', 'donor_mean_before', 'donor_sd_before',
           'donor_mean_after', 'donor_sd_after', 'smd_before_exclusions', 'smd_after_exclusions'] },
  { prefix: 'data_sources_',       fc: tableFc(sourceRows),
    cols: ['band', 'use', 'provider', 'dataset', 'period', 'native_resolution', 'processing',
           'limitations'] },
  { prefix: 'run_parameters_',     fc: tableFc(parameterRows), cols: ['type', 'name', 'value'] }
].forEach(function (t) {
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
    Map.addLayer(woodyClass, { min: 1, max: 9, palette: ['ffe08a', 'e08a00', 'a6c36f', '1b7837', '1b7837', '1b7837', '1b7837', '1b7837', 'bbbbbb'] }, 'Woody class', false);
  }
  Map.addLayer(permanentWaterMask.selfMask(), { palette: ['0000ff'] }, 'Permanent water', false);
  Map.addLayer(ndviAnnualValidCount.clip(rawDonorSearchGeom), {
    min: 0, max: TREND_YEARS, palette: ['red','orange','yellow','lime','green']
  }, 'NDVI valid years', true);
  Map.addLayer(validCovMask.selfMask(),    { palette: ['00aaff'] }, 'Valid covariates', false);
  Map.addLayer(projectValidMask.selfMask(), { palette: ['ff2200'] }, 'Project → export', true);
  Map.addLayer(donorValidMask.selfMask(),   { palette: ['00aa00'] }, 'Donor → export (pre Python filter)', false);
  Map.addLayer(ndviT0, { min: 0, max: 0.8, palette: ['brown','yellow','darkgreen'] }, 'NDVI T0', false);
  Map.addLayer(distRoads, { min: 0, max: 20, palette: ['red','yellow','blue'] }, 'Dist roads km', false);
}

// ============================================================
// END v10
// ============================================================

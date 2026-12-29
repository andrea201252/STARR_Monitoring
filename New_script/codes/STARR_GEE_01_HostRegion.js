// ============================================================
// GOLD STANDARD STARR – Track 1 SEMDB
// GEE SCRIPT 1 OF 2 — HOST REGION AND DONOR EXCLUSIONS (run once per project)
//
// Builds, ONCE, every geometry the covariate export needs and saves it as small assets:
//   STARR_host_region_<RUN_ID>   table, 3 features (property 'zone'):
//       'activity' = Activity Area (dissolved)
//       'search'   = Activity Area buffered by HOST_BUFFER_KM ∩ L3 ecoregion(s) ∩ country
//                    (§7.3.4.4 host region; Landsat composites are computed only here)
//       'donor'    = search \ (Activity Area ∪ Leakage Monitoring Zone)
//   STARR_exclusions_<RUN_ID>    image, byte, 30 m on the export grid, bit codes:
//       1 = Activity Area + LMZ, 2 = protected areas, 4 = mining, 8 = third-party carbon,
//       16 = non-carbon plantings, 32 = other, 64 = not eligible, 128 = forest at the start;
//       sums = overlaps, 0 = not excluded (§7.3.4.8, A1.2.2). Script 2 masks every bit.
// and on Drive:
//   donor_area_<RUN_ID>.shp      ONE feature: the donor area with every exclusion, forest, not
//                                eligible land and permanent water removed (needs ELIGIBLE_ASSET)
//   host_region_parameters_<RUN_ID>.csv
//
// Then set HOST_REGION_ASSET and EXCLUSION_ASSET in Covariate_Extraction.js (script 2): it
// reads these assets instead of rebuilding buffers, intersections and exclusion masks in
// every export task. The two scripts must share RUN_ID, EXPORT_CRS and SCALE_M.
//
// Cost: vector operations, one byte raster painted from polygons, and the donor polygon
// drawn from that raster. No Landsat.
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

var PROJECT_ASSET   = setting('PROJECT_ASSET', 'projects/giscentral-gee/assets/Idiofa_lobi/Final_PA_NoPlant_ForGEE');
var ECOREGION_NAMES = setting('ECOREGION_NAMES', ['Southern Congolian forest-savanna']);   // RESOLVE/ECOREGIONS/2017 ECO_NAME
var COUNTRY_NAME    = setting('COUNTRY_NAME', 'Democratic Republic of the Congo');      // FAO/GAUL_SIMPLIFIED_500m/2015 ADM0_NAME
var CLIP_TO_COUNTRY = setting('CLIP_TO_COUNTRY', true);

// Fixed host-region buffer around the Activity Area (Andrea, 2026-12-29: 100 km).
var HOST_BUFFER_KM  = setting('HOST_BUFFER_KM', 100);

var RUN_ID          = setting('RUN_ID', 'Idiofa_Lobi_2018_STARRv1_v11');
var ASSET_FOLDER    = setting('ASSET_FOLDER', 'projects/giscentral-gee/assets/Idiofa_lobi');
var EXPORT_FOLDER   = setting('EXPORT_FOLDER', 'Idiofa_Lobi_v11');                       // Drive folder
var EXPORT_CRS      = setting('EXPORT_CRS', 'EPSG:32734');                            // must match script 2
var SCALE_M         = setting('SCALE_M', 30);                                      // must match script 2

// Leakage Monitoring Zone (Sections 10.4.7-10.4.9). Empty: provisional fixed exclusion.
var LMZ_ASSET            = setting('LMZ_ASSET', '');
var CONTROL_EXCLUSION_KM = setting('CONTROL_EXCLUSION_KM', 5);

// Donor exclusions (§7.3.4.8). Use a dated WDPA version before locking the donor pool.
var EXCLUDE_PROTECTED_AREAS = setting('EXCLUDE_PROTECTED_AREAS', true);
var WDPA_ASSET = setting('WDPA_ASSET', 'WCMC/WDPA/current/polygons');
var DONOR_EXCLUSION_ASSETS = setting('DONOR_EXCLUSION_ASSETS', {
  mining: [
    'projects/sat-io/open-datasets/global-mining/global_mining_polygons',
    'projects/sat-io/open-datasets/global-mining/global_mining_footprints'
  ],
  third_party_carbon:  [],
  non_carbon_planting: [],
  other:               []
});
var DONOR_EXCLUSION_NONE_FOUND = setting('DONOR_EXCLUSION_NONE_FOUND', []);   // categories checked with none found, e.g. ['third_party_carbon']

// Eligibility: polygon tables uploaded as assets (id or list of ids).
//   ELIGIBLE_ASSET   keep the donor INSIDE it  (Eligible_FNF_fullBuffer)
//   FOREST_T0_ASSET  remove the donor INSIDE it (FNF18_fullBuffer); '' when ELIGIBLE_ASSET
//                    already leaves the forest out
var ELIGIBLE_ASSET  = setting('ELIGIBLE_ASSET', '');
var FOREST_T0_ASSET = setting('FOREST_T0_ASSET', '');

// Donor polygon. The exact donor area is the 30 m exclusion raster; one polygon with all its
// 30 m edges is too large for a single GEE feature, so it is drawn on coarser cells. A cell is
// kept only when ALL its 30 m pixels are valid: nothing excluded is ever inside the polygon.
var DONOR_POLYGON_SCALE_M = setting('DONOR_POLYGON_SCALE_M', 90);   // multiple of SCALE_M
var DONOR_MIN_PATCH_HA    = setting('DONOR_MIN_PATCH_HA', 5);       // smaller patches are dropped
var WATER_OCCURRENCE_THRESHOLD = 60;                                // must match script 2

// Vertex simplification of the saved polygons (m). Keeps every later clip cheap.
var SIMPLIFY_M = 30;


// ────────────────────────────────────────────────────────────
// 1. HELPERS
// ────────────────────────────────────────────────────────────

var GAPS = [];
function gap(msg) { GAPS.push(msg); }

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
    .buffer(0, ee.ErrorMargin(1))
    .dissolve(ee.ErrorMargin(1))
    .buffer(0, ee.ErrorMargin(1)));
}
function asList(ids) {
  return (Array.isArray(ids) ? ids : [ids]).filter(function (id) { return id; });
}
function safeIntersect(g1, g2) {
  return ee.Geometry(g1).intersection(ee.Geometry(g2), ee.ErrorMargin(100));
}
function paintMask(fcs) {
  return fcs.reduce(function (img, fc) { return img.paint(fc, 1); }, ee.Image(0).byte());
}
function tableFc(rows) {
  return ee.FeatureCollection(rows.map(function (r) { return ee.Feature(null, r); }));
}
function zoneFeature(zone, geom) {
  geom = polygonsOnly(ee.Geometry(geom).simplify(ee.ErrorMargin(SIMPLIFY_M)));
  return ee.Feature(geom, { zone: zone, runid: RUN_ID,
                            area_ha: geom.area(ee.ErrorMargin(10)).divide(10000) });
}


// ────────────────────────────────────────────────────────────
// 2. GEOMETRIES
// ────────────────────────────────────────────────────────────

var projectGeom = cleanGeom(ee.FeatureCollection(PROJECT_ASSET).geometry());

print('Ecoregions that intersect the Activity Area (compare with ECOREGION_NAMES):',
  ee.FeatureCollection('RESOLVE/ECOREGIONS/2017').filterBounds(projectGeom).aggregate_array('ECO_NAME'));
var hostGeom = cleanGeom(ee.FeatureCollection('RESOLVE/ECOREGIONS/2017')
  .filter(ee.Filter.inList('ECO_NAME', ECOREGION_NAMES)).geometry());
if (CLIP_TO_COUNTRY) {
  hostGeom = cleanGeom(safeIntersect(hostGeom, ee.FeatureCollection('FAO/GAUL_SIMPLIFIED_500m/2015/level0')
    .filter(ee.Filter.eq('ADM0_NAME', COUNTRY_NAME)).geometry()));
}
var bufferGeom = projectGeom.buffer(HOST_BUFFER_KM * 1000, ee.ErrorMargin(100));
var searchGeom = cleanGeom(safeIntersect(bufferGeom, hostGeom));

var exclusionGeom;
if (LMZ_ASSET !== '') {
  exclusionGeom = cleanGeom(projectGeom.union(ee.FeatureCollection(LMZ_ASSET).geometry(), ee.ErrorMargin(10)));
} else {
  exclusionGeom = cleanGeom(projectGeom.buffer(CONTROL_EXCLUSION_KM * 1000, ee.ErrorMargin(100)));
  gap('LMZ_ASSET is empty: provisional ' + CONTROL_EXCLUSION_KM + ' km exclusion around the Activity ' +
      'Area. Set the risk-based Leakage Monitoring Zone (Sections 10.4.7-10.4.9, A1.2.2).');
}
var donorGeom = cleanGeom(searchGeom.difference(exclusionGeom, ee.ErrorMargin(100)));

var hostRegionFc = ee.FeatureCollection([
  zoneFeature('activity', projectGeom),
  zoneFeature('search',   searchGeom),
  zoneFeature('donor',    donorGeom)
]);
print('Host region (ha):', hostRegionFc.aggregate_array('zone'), hostRegionFc.aggregate_array('area_ha'));


// ────────────────────────────────────────────────────────────
// 3. EXCLUSION RASTER (bit codes)
// ────────────────────────────────────────────────────────────

var EXCLUSIONS = [{ name: 'activity_area_and_LMZ', code: 1,
                    mask: paintMask([ee.FeatureCollection([ee.Feature(exclusionGeom)])]),
                    assets: [LMZ_ASSET || ('Activity Area + ' + CONTROL_EXCLUSION_KM + ' km')] }];
if (EXCLUDE_PROTECTED_AREAS) {
  EXCLUSIONS.push({ name: 'protected_areas', code: 2, assets: [WDPA_ASSET],
    mask: paintMask([ee.FeatureCollection(WDPA_ASSET).filterBounds(searchGeom)
      .filter(ee.Filter.neq('STATUS', 'Proposed'))]) });
  print('Protected areas known only as points, NOT masked (add their boundaries to "other"):',
    ee.FeatureCollection(WDPA_ASSET.replace('/polygons', '/points')).filterBounds(donorGeom)
      .aggregate_array('NAME'));
} else {
  gap('EXCLUDE_PROTECTED_AREAS = false: protected areas shall be excluded (§7.3.4.8).');
}
['mining', 'third_party_carbon', 'non_carbon_planting', 'other'].forEach(function (cat, i) {
  var assets = DONOR_EXCLUSION_ASSETS[cat] || [];
  if (assets.length > 0) {
    EXCLUSIONS.push({ name: cat, code: 4 << i, assets: assets,
      mask: paintMask(assets.map(function (a) { return ee.FeatureCollection(a).filterBounds(searchGeom); })) });
  } else if (cat !== 'other' && DONOR_EXCLUSION_NONE_FOUND.indexOf(cat) < 0) {
    gap('No layer for "' + cat + '" in DONOR_EXCLUSION_ASSETS (§7.3.4.8). If none was found in the ' +
        'host region, add it to DONOR_EXCLUSION_NONE_FOUND.');
  }
});
function paintAssets(ids) {
  return paintMask(ids.map(function (a) { return ee.FeatureCollection(a).filterBounds(searchGeom); }));
}
var ELIGIBLE_LIST = asList(ELIGIBLE_ASSET), FOREST_LIST = asList(FOREST_T0_ASSET);
if (ELIGIBLE_LIST.length > 0) {
  EXCLUSIONS.push({ name: 'not_eligible', code: 64, assets: ELIGIBLE_LIST,
                    mask: paintAssets(ELIGIBLE_LIST).not() });
} else {
  gap('ELIGIBLE_ASSET is empty: land that is not eligible cannot be removed, so the donor polygon ' +
      'is NOT exported. Upload Eligible_FNF_fullBuffer.shp as an asset and set its id.');
}
if (FOREST_LIST.length > 0) {
  EXCLUSIONS.push({ name: 'forest_at_start', code: 128, assets: FOREST_LIST, mask: paintAssets(FOREST_LIST) });
}
var exclusionCode = EXCLUSIONS.reduce(function (img, e) {
  return img.add(e.mask.multiply(e.code));
}, ee.Image(0)).rename('exclusion_code').toByte().clip(searchGeom);
var exclusionLegend = EXCLUSIONS.map(function (e) { return e.code + ' = ' + e.name; }).join(', ') +
  '; sums = overlaps, 0 = not excluded';
print('Exclusion legend:', exclusionLegend);


// ────────────────────────────────────────────────────────────
// 3b. DONOR AREA AS ONE POLYGON
// ────────────────────────────────────────────────────────────

var EXPORT_GRID = [SCALE_M, 0, 0, 0, -SCALE_M, 0];
var POLYGON_GRID = [DONOR_POLYGON_SCALE_M, 0, 0, 0, -DONOR_POLYGON_SCALE_M, 0];
if (DONOR_POLYGON_SCALE_M % SCALE_M !== 0) {
  throw new Error('DONOR_POLYGON_SCALE_M must be a multiple of SCALE_M (' + SCALE_M + ' m).');
}

var permanentWater = ee.Image('JRC/GSW1_4/GlobalSurfaceWater').select('occurrence').unmask(0)
  .gte(WATER_OCCURRENCE_THRESHOLD);
var insideSearch = paintMask([ee.FeatureCollection([ee.Feature(searchGeom)])]);
var donorMask = insideSearch.and(exclusionCode.unmask(0, false).eq(0)).and(permanentWater.not())
  .rename('donor').toByte().setDefaultProjection(EXPORT_CRS, EXPORT_GRID);

var donorCells = donorMask;
if (DONOR_POLYGON_SCALE_M > SCALE_M) {
  donorCells = donorMask.reduceResolution({ reducer: ee.Reducer.min(), bestEffort: false, maxPixels: 1024 })
    .reproject({ crs: EXPORT_CRS, crsTransform: POLYGON_GRID });
}
donorCells = donorCells.selfMask();
var minPatchCells = Math.ceil(DONOR_MIN_PATCH_HA * 10000 / Math.pow(DONOR_POLYGON_SCALE_M, 2));
if (minPatchCells > 1024) throw new Error('DONOR_MIN_PATCH_HA is too large for DONOR_POLYGON_SCALE_M.');
if (minPatchCells > 1) {
  donorCells = donorCells.updateMask(donorCells.connectedPixelCount(minPatchCells, false).gte(minPatchCells));
}
var donorPolygon = donorCells.rename('donor').reduceToVectors({
  geometry: searchGeom, crs: EXPORT_CRS, crsTransform: POLYGON_GRID,
  geometryType: 'polygon', eightConnected: false, labelProperty: 'donor',
  maxPixels: 1e13, tileScale: 4
}).geometry(ee.ErrorMargin(1));
var donorFc = ee.FeatureCollection([ee.Feature(donorPolygon, {
  zone: 'donor', runid: RUN_ID, cell_m: DONOR_POLYGON_SCALE_M, minpatchha: DONOR_MIN_PATCH_HA,
  area_ha: donorPolygon.area(ee.ErrorMargin(1)).divide(10000),
  exact_ha: ee.Number(donorMask.multiply(ee.Image.pixelArea()).divide(10000).reduceRegion({
    reducer: ee.Reducer.sum(), geometry: searchGeom, crs: EXPORT_CRS, crsTransform: EXPORT_GRID,
    maxPixels: 1e13, tileScale: 4 }).get('donor'))
})]);


// ────────────────────────────────────────────────────────────
// 4. EXPORTS
// ────────────────────────────────────────────────────────────

Export.table.toAsset({
  collection: hostRegionFc,
  description: 'STARR_host_region_asset_' + RUN_ID,
  assetId: ASSET_FOLDER + '/STARR_host_region_' + RUN_ID
});
Export.image.toAsset({
  image: exclusionCode.set({ legend: exclusionLegend, runid: RUN_ID }),
  description: 'STARR_exclusions_asset_' + RUN_ID,
  assetId: ASSET_FOLDER + '/STARR_exclusions_' + RUN_ID,
  region: searchGeom, crs: EXPORT_CRS, crsTransform: EXPORT_GRID, maxPixels: 1e13,
  pyramidingPolicy: { exclusion_code: 'mode' }
});
if (ELIGIBLE_LIST.length > 0) Export.table.toDrive({
  collection: donorFc,
  description: 'STARR_donor_area_shp_' + RUN_ID,
  folder: EXPORT_FOLDER, fileNamePrefix: 'donor_area_' + RUN_ID, fileFormat: 'SHP'
});
Export.table.toDrive({
  collection: tableFc([
    { name: 'PROJECT_ASSET', value: PROJECT_ASSET },
    { name: 'ECOREGION_NAMES', value: ECOREGION_NAMES.join(', ') },
    { name: 'COUNTRY_NAME', value: CLIP_TO_COUNTRY ? COUNTRY_NAME : 'not clipped' },
    { name: 'HOST_BUFFER_KM', value: String(HOST_BUFFER_KM) },
    { name: 'LMZ_ASSET', value: LMZ_ASSET || ('missing: ' + CONTROL_EXCLUSION_KM + ' km provisional') },
    { name: 'WDPA_ASSET', value: EXCLUDE_PROTECTED_AREAS ? WDPA_ASSET : 'not excluded' },
    { name: 'EXCLUSION_LEGEND', value: exclusionLegend },
    { name: 'EXCLUSION_ASSETS', value: EXCLUSIONS.map(function (e) {
        return e.name + ': ' + e.assets.join(' | '); }).join('; ') },
    { name: 'DONOR_POLYGON', value: ELIGIBLE_LIST.length > 0 ? DONOR_POLYGON_SCALE_M + ' m cells, all pixels valid, ' +
        'patches >= ' + DONOR_MIN_PATCH_HA + ' ha' : 'not exported: ELIGIBLE_ASSET missing' },
    { name: 'EXPORT_CRS', value: EXPORT_CRS }, { name: 'SCALE_M', value: String(SCALE_M) }
  ].concat(GAPS.map(function (g, i) { return { name: 'missing input ' + (i + 1), value: g }; }))),
  description: 'STARR_host_region_parameters_' + RUN_ID,
  folder: EXPORT_FOLDER, fileNamePrefix: 'host_region_parameters_' + RUN_ID,
  fileFormat: 'CSV', selectors: ['name', 'value']
});

print('Then, in Covariate_Extraction.js (script 2):');
print("  HOST_REGION_ASSET = '" + ASSET_FOLDER + '/STARR_host_region_' + RUN_ID + "'");
print("  EXCLUSION_ASSET   = '" + ASSET_FOLDER + '/STARR_exclusions_' + RUN_ID + "'");
print(GAPS.length === 0 ? 'No missing inputs.' : 'MISSING INPUTS:', GAPS);

Map.centerObject(projectGeom, 9);
Map.addLayer(ee.FeatureCollection([ee.Feature(searchGeom)]), { color: '00ffff' }, 'Search (buffer ∩ ecoregion ∩ country)', false);
Map.addLayer(ee.FeatureCollection([ee.Feature(projectGeom)]), { color: 'ff0000' }, 'Activity Area', true);

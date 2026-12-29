// ============================================================
// GOLD STANDARD STARR – Track 1 SEMDB
// GEE SCRIPT 1 — HOST REGION AND FINAL DONOR POOL (run once per project)
//
//   host region = Activity Area buffer ∩ Level-3 ecoregion(s) ∩ country          (§7.3.4.4)
//   donor pool  = host region minus every pixel classified as FOREST at T0 (value 1)
//
// Nothing else is removed here. The Activity Area, the Leakage Monitoring Zone, protected
// areas and the other exclusions are removed in the notebook / ArcGIS tool.
//
// OUTPUT
//   asset  STARR_donor_<RUN_ID>          image, 1 = donor, 30 m export grid (read by script 2)
//   asset  STARR_host_region_<RUN_ID>    one polygon feature: outline of the host region
//   Drive  donor_area_<RUN_ID>.shp       ONE feature, for maps and the PDD
// ============================================================

// Path of the settings script, e.g. 'users/<owner>/<repo>:STARR/00_Settings'
var SETTINGS_PATH = '';

if (SETTINGS_PATH === '') throw new Error('Set SETTINGS_PATH to the path of your 00_Settings script.');
var S = require(SETTINGS_PATH).settings;

// The shapefile is drawn on cells of this size: with 30 m edges one single feature would be too
// large for Earth Engine. A cell is kept only when ALL its 30 m pixels are donor, so no forest is
// ever inside the polygon. The exact donor pool is the 30 m asset.
var POLYGON_SCALE_M = 90;      // multiple of SCALE_M
var MIN_PATCH_HA    = 5;       // smaller patches are left out of the shapefile


// ── CHECKS ──
var LULC_LIST = (Array.isArray(S.LULC_T0_ASSET) ? S.LULC_T0_ASSET : [S.LULC_T0_ASSET])
  .filter(function (id) { return id; });
if (LULC_LIST.length === 0) {
  throw new Error('Set LULC_T0_ASSET in Settings: forest / non-forest or land-cover map at T0, 1 = forest.');
}
if (POLYGON_SCALE_M % S.SCALE_M !== 0) throw new Error('POLYGON_SCALE_M must be a multiple of SCALE_M.');
print('Project: ' + S.PROJECT_NAME + ' | run: ' + S.RUN_ID);


// ── HELPERS ──
// Intersections leave points and lines where two borders only touch. They have no area and a
// shapefile refuses them.
function polygonsOnly(geom) {
  var parts = ee.Geometry(geom).geometries().map(function (g) {
    g = ee.Geometry(g);
    return ee.Feature(g, { gtype: g.type() });
  });
  return ee.FeatureCollection(parts)
    .filter(ee.Filter.inList('gtype', ['Polygon', 'MultiPolygon']))
    .geometry(ee.ErrorMargin(1));
}
function intersect(a, b) {
  return polygonsOnly(ee.Geometry(a).intersection(ee.Geometry(b), ee.ErrorMargin(100)));
}


// ── 1. HOST REGION ──
var projectGeom = ee.FeatureCollection(S.PROJECT_ASSET).geometry(ee.ErrorMargin(1));
var ecoregions  = ee.FeatureCollection('RESOLVE/ECOREGIONS/2017');
print('Ecoregions under the Activity Area (compare with ECOREGION_NAMES):',
  ecoregions.filterBounds(projectGeom).aggregate_array('ECO_NAME'));

var ecoGeom = ecoregions.filter(ee.Filter.inList('ECO_NAME', S.ECOREGION_NAMES))
  .geometry(ee.ErrorMargin(100));
var countryGeom = ee.FeatureCollection('FAO/GAUL_SIMPLIFIED_500m/2015/level0')
  .filter(ee.Filter.eq('ADM0_NAME', S.COUNTRY_NAME)).geometry(ee.ErrorMargin(100));
var hostGeom = intersect(
  intersect(projectGeom.buffer(S.HOST_BUFFER_KM * 1000, ee.ErrorMargin(100)), ecoGeom), countryGeom);
hostGeom = polygonsOnly(hostGeom.simplify(ee.ErrorMargin(30)));

var hostFc = ee.FeatureCollection([ee.Feature(hostGeom, {
  zone: 'search', runid: S.RUN_ID, area_ha: hostGeom.area(ee.ErrorMargin(10)).divide(10000)
})]);
print('Host region (ha):', hostFc.aggregate_array('area_ha'));


// ── 2. FINAL DONOR POOL: HOST REGION MINUS FOREST AT T0 ──
var GRID         = [S.SCALE_M, 0, 0, 0, -S.SCALE_M, 0];
var POLYGON_GRID = [POLYGON_SCALE_M, 0, 0, 0, -POLYGON_SCALE_M, 0];

// Mosaic: the last image is on top, so the list is reversed to let the first one win.
var lulc = ee.ImageCollection(LULC_LIST.slice().reverse().map(function (id) {
  return ee.Image(id).select([0]).rename('lulc').toInt16();
})).mosaic();
var forest     = lulc.eq(1).unmask(0, false);
var insideHost = ee.Image(0).byte().paint(hostFc, 1);
var donor = insideHost.and(forest.not()).rename('donor').toByte()
  .setDefaultProjection(S.EXPORT_CRS, GRID);

// Land the map does not cover cannot be recognised as forest: check that this share is ~0.
// When 0 is a real class (e.g. grassland) a high share usually means that 0 was masked in the asset.
print('Host region NOT covered by LULC_T0_ASSET (share, must be ~0; if high, check whether class 0 is masked in the map):',
  lulc.mask().not().unmask(1, false).rename('uncovered').reduceRegion({
    reducer: ee.Reducer.mean(), geometry: hostGeom, scale: 1000, maxPixels: 1e9, bestEffort: true
  }).get('uncovered'));


// ── 3. DONOR AREA AS ONE POLYGON ──
var cells = donor;
if (POLYGON_SCALE_M > S.SCALE_M) {
  cells = donor.reduceResolution({ reducer: ee.Reducer.min(), bestEffort: false, maxPixels: 1024 })
    .reproject({ crs: S.EXPORT_CRS, crsTransform: POLYGON_GRID });
}
cells = cells.selfMask();
var minCells = Math.ceil(MIN_PATCH_HA * 10000 / Math.pow(POLYGON_SCALE_M, 2));
if (minCells > 1024) throw new Error('MIN_PATCH_HA is too large for POLYGON_SCALE_M.');
if (minCells > 1) cells = cells.updateMask(cells.connectedPixelCount(minCells, false).gte(minCells));

var donorGeom = cells.rename('donor').reduceToVectors({
  geometry: hostGeom, crs: S.EXPORT_CRS, crsTransform: POLYGON_GRID,
  geometryType: 'polygon', eightConnected: false, labelProperty: 'donor',
  maxPixels: 1e13, tileScale: 4
}).geometry(ee.ErrorMargin(1));
var donorFc = ee.FeatureCollection([ee.Feature(donorGeom, {
  zone: 'donor', runid: S.RUN_ID, t0: S.T0_YEAR, cell_m: POLYGON_SCALE_M,
  area_ha: donorGeom.area(ee.ErrorMargin(1)).divide(10000)
})]);


// ── 4. EXPORTS (Tasks tab → Run) ──
Export.image.toAsset({
  image: donor.selfMask().set({ runid: S.RUN_ID, lulc_t0: LULC_LIST.join(' ; '), lulc_t0_year: String(S.LULC_T0_YEAR) }),
  description: '1_STARR_donor_' + S.RUN_ID,
  assetId: S.DONOR_ASSET,
  region: hostGeom, crs: S.EXPORT_CRS, crsTransform: GRID, maxPixels: 1e13,
  pyramidingPolicy: { donor: 'mode' }
});
Export.table.toAsset({
  collection: hostFc,
  description: '2_STARR_host_region_' + S.RUN_ID,
  assetId: S.HOST_REGION_ASSET
});
Export.table.toDrive({
  collection: donorFc,
  description: '3_STARR_donor_area_shp_' + S.RUN_ID,
  folder: S.EXPORT_FOLDER, fileNamePrefix: 'donor_area_' + S.RUN_ID, fileFormat: 'SHP'
});
print('Run tasks 1 and 2, wait for both, then open script 2 (Covariate_Extraction). Task 3 is the shapefile.');


// ── MAP ──
Map.centerObject(projectGeom, 9);
Map.addLayer(hostFc, { color: '00ffff' }, 'Host region', false);
Map.addLayer(forest.selfMask().clip(hostGeom), { palette: ['006400'] }, 'Forest at T0 (value 1)', false);
Map.addLayer(donor.selfMask(), { palette: ['f4a300'] }, 'Final donor pool', false);
Map.addLayer(ee.FeatureCollection(S.PROJECT_ASSET), { color: 'ff0000' }, 'Activity Area', true);

# -*- coding: utf-8 -*-
"""
Help of the ArcGIS Pro toolbox: ONE place for the text of every field and step.

  PARAM_HELP   tooltip of each field (the "i" next to it): what it is for, what to load.
  STEP_HELP    line written in the messages when a step starts.
  TOOL_HELP    summary and usage of each tool (Tool Help page).

ArcGIS Pro reads the tooltips from the files STARR_SEMDB.<Tool>.pyt.xml next to the toolbox.
After changing a text or a field run:  python make_tool_help.py
"""

PARAM_HELP = {
    # ── identity and inputs ──
    "project_name": "Name of the project. It is written in every report. Free text.",
    "run_id_base": "Name of this run: the output folder takes it. Use the RUN_ID of the GEE Settings script, "
                   "without spaces or path. A run with the same name overwrites the previous one.",
    "project_raster": "Covariates of the Activity Area. Load covariates_project_<RUN_ID>.tif, exported by GEE "
                      "script 2 (Covariate_Extraction).",
    "donor_raster": "Covariates of the donor pool: the land where the reference pixels are searched (host region "
                    "minus forest at T0). Load covariates_donor_<RUN_ID>.tif, exported by GEE script 2, from a local "
                    "disk. If the export is split in several files, keep them together and choose any of them.",
    "output_folder": "Folder where the results are saved: the tool creates <Run ID> inside it, with one subfolder per "
                     "step. Prefer a short path on a local disk.",
    "donor_exclusions": "Land to REMOVE from the donor pool. Load a polygon layer, better if already dissolved; with "
                        "several layers the tool dissolves them into one. Include: Leakage Monitoring Zone "
                        "(required), protected areas, mining, other carbon projects, plantations, land that is not "
                        "eligible. Do not load layers of land to keep (non-forest, eligible). Activity Area pixels "
                        "are always removed. If a map layer has a selection, only the selected features are used.",
    "pa_eligible": "Eligible areas of the Activity Area, always required. Load the polygon layer of the land that can be "
                   "planted and credited: only the pixels INSIDE it are kept, then the Activity Area exclusions are "
                   "removed. The dissolved layer is saved in 01_extract as pa_eligible_dissolved.shp. Then check the "
                   "Activity Area (ha) field.",
    "pa_exclusions": "Land to REMOVE from the Activity Area. Load a polygon layer, better if already dissolved: "
                     "pre-existing woody vegetation, roads, settlements, water, areas not planted. Leave empty when "
                     "the Activity Area boundary is already net. Then check the Activity Area (ha) field.",
    "eligible_shapefile": "Optional, it works the other way round: the donor keeps ONLY the land inside this layer. "
                          "Load the land eligible as donor. Leave empty when the land "
                          "that is not eligible is already in the donor exclusions.",
    "donor_extent_km": "Largest distance of the donor pixels from the Activity Area. 'full' = the whole donor raster. A "
                       "smaller value is faster, but it may leave too few comparable pixels, and STARR (A1.2.2) asks to "
                       "justify a distance limit in the PDD. Keep 'full' for the final run.",
    # ── matching ──
    "activity_grid_step": "How many Activity Area pixels are analysis units. 1 = all. 3 = one pixel every 3 rows and 3 "
                          "columns (one in nine): neighbouring pixels repeat the same information, so the result changes "
                          "little and the biomass of far fewer pixels must be estimated. It is part of the "
                          "registered specification: choose it before seeing the results.",
    "k_neighbours": "How many reference pixels are matched to each Activity Area pixel. 1 = the most similar one. It is "
                    "part of the registered specification: do not change it after seeing the results.",
    "knn_query_candidates": "How many candidates, the closest in propensity score, are checked for each pixel. Raise it "
                            "(e.g. 300) if many pixels find no match; the run becomes slower.",
    "n_donor_sample": "Maximum number of donor pixels used in the matching, drawn at random by soil texture. 0 = all. "
                      "Lower it if the computer runs out of memory.",
    "matching_spec_json": "Optional. JSON file with the matching rules of the project (covariates, caliper, margins). "
                          "Leave empty to use the default rules.",
    "registered_spec_json": "Optional. The matching_specification.json frozen at registration. When loaded, the tool "
                            "stops if any rule differs. Load it at every run after the registration.",
    # ── reference area map ──
    "ra_bandwidth_m": "Drawing of the Reference Area: distance (m) used to group nearby matched pixels. Larger = "
                      "smoother and wider area. It changes the map, never the baseline, and it is not the block size of "
                      "the error (field of Step 05). Keep 500.",
    "ra_core_weight_pct": "Drawing of the Reference Area: share (%) of the matched pixels held by the main zones. The "
                          "others become small isolated zones. It changes the map, never the baseline.",
    # ── step 05 ──
    "run_step_05": "Tick to compute the baseline too: the biomass rasters are then required. Untick to stop after the "
                   "Reference Area lock (Step 04), e.g. at validation, when no monitoring data exist yet.",
    "t0_year": "Year of the activity start. It must be the T0_YEAR of the GEE Settings script.",
    "previous_monitoring_year": "Year of the first biomass raster. Leave empty at the first verification (= T0 year). At "
                                "the next ones write the year of the previous verification.",
    "monitoring_year": "Year of this verification: the year of the second biomass raster. No more than 5 years after "
                       "the previous one.",
    "min_monitoring_period_years": "Year after the start from which the baseline counts (Phase 2). STARR: 4. Before it "
                                   "the baseline is zero. Up to 9 only with the exception box ticked.",
    "phase1_exception": "Tick only in arid, semi-arid, high-latitude or high-elevation areas where trees grow slowly "
                        "(§7.3.7.3). Phase 2 may then start up to Year 9. The VVB must confirm it.",
    "project_area_ha": "Activity Area in hectares, NET of the Activity Area exclusions. The baseline per hectare is "
                       "multiplied by it. The messages show the net area of the pixels: compare the two.",
    "raster_units": "Unit of the biomass rasters. AGB_Mg_ha = aboveground biomass, converted to carbon by the tool. "
                    "tC_ha = already carbon.",
    "agb_control_t0": "Biomass of the donor pool at the first date (T0 or previous verification). It must cover the "
                      "reference pixels.",
    "agb_control_y": "Biomass of the donor pool in the monitoring year. Same model, unit and grid as the first date.",
    "agb_project_t0": "Biomass of the Activity Area at the first date. It is only compared with the reference: activity "
                      "removals come from the field plots.",
    "agb_project_y": "Biomass of the Activity Area in the monitoring year. Same model, unit and grid as the first date.",
    "root_to_shoot_ratio": "Belowground / aboveground biomass (R). It adds the roots: C = AGB × CF × (1 + R). Use the "
                           "value of the PDD. Write 0 if the raster already includes roots. Not used with tC_ha.",
    "biomass_to_carbon_fraction": "Share of carbon in dry biomass (CF). IPCC default 0.47. Not used with tC_ha.",
    "use_block_ci": "Keep it ticked: nearby pixels resemble each other, so the error is also computed by blocks and the "
                    "larger value is used. Unticking it makes the uncertainty look too small.",
    "block_size_m": "Side (m) of the blocks used for the error. Default 500. Use a larger value if biomass stays "
                    "similar over longer distances.",
    "carbon_model_rmse_tC_ha": "Error (RMSE, tC/ha) of the biomass model against independent data. Required unless the "
                               "next field is filled: without a model error Step 05 stops.",
    "carbon_model_prediction_se": "Error of the mean yearly change due to the biomass model (tC/ha/yr). Copy it from "
                                  "values_for_step05.json (STARR_Biomass_Monitoring notebook). When filled, it is used "
                                  "instead of the RMSE.",
    "carbon_model_bias_tC_ha": "Mean difference between model and independent data (tC/ha). Leave empty if the rasters "
                               "are already corrected, as those of the STARR_Biomass_Monitoring notebook.",
    "carbon_model_bias_se_tC_ha": "Standard error of the bias. The bias is corrected only when it differs from zero at "
                                  "95 %. Leave empty if the bias is empty.",
    "luc_map_overall_accuracy": "Overall accuracy of the land-cover map, from 0 to 1. STARR asks for more than 0.85 "
                                "(§15.10). Empty = the report asks for it.",
    "ra_cloud_cover_pct": "Cloud cover (%) of the images over the Reference Area. STARR asks for less than 20 "
                          "(§15.10). Empty = the report asks for it.",
    "diagnostic_run": "Tick only for tests, when some data are still missing (e.g. the model error). The outputs are "
                      "marked NON-COMPLIANT and cannot be used for crediting.",
    # ── tool 2 ──
    "run_folder": "Folder of a run already locked. It must hold 03_twin_test and 04_reference_area. The tool checks "
                  "that the Reference Area files have not changed.",
    "run_id": "Name written in the report. Use the name of the run folder.",
}

STEP_HELP = {
    "01": "Reads the covariates pixel by pixel and removes the exclusions. CHECK: pixels left, share removed, warnings.",
    "02": "Finds for each Activity Area pixel the most similar donor pixel. CHECK: SMD max below 0.10. If the match is "
          "not valid the run stops at Step 04.",
    "03": "Tests that the two areas had the same vegetation trend in the 5 years before the start. If it fails, revise "
          "the design; do not drop pixels.",
    "04": "Freezes the Reference Area for 10 years and signs its files. CHECK: reference_area_BOUNDARY on the map.",
    "05": "Computes the yearly carbon change of the reference pixels, its uncertainty (UNC_BSL) and the baseline "
          "removals. CHECK: compliance_issues must be empty.",
}

TOOL_HELP = {
    "STARRBaselineTool": {
        "summary": "Builds the Reference Area of a STARR Track 1 project and computes the unadjusted baseline. Step 01 "
                   "reads the covariates and removes the exclusions, Step 02 matches the pixels, Step 03 tests the "
                   "trends before the start, Step 04 locks the Reference Area, Step 05 computes the baseline.",
        "usage": ["Before: run the GEE scripts 1 and 2 and download the two covariate rasters.",
                  "Prepare one dissolved polygon layer of the donor exclusions (with the Leakage Monitoring Zone) and, "
                  "if needed, one of the Activity Area exclusions.",
                  "At validation untick 'Run Step 05'. At each verification use the tool 'Step 05 only' on the locked run.",
                  "Messages are also saved in STARR_run_*.log in the run folder."],
    },
    "STARRStep05Tool": {
        "summary": "Computes the baseline of a new verification on a Reference Area already locked, without repeating the "
                   "matching.",
        "usage": ["Choose the folder of the locked run and the biomass rasters of the previous and current verification.",
                  "Copy the model error from values_for_step05.json (STARR_Biomass_Monitoring notebook)."],
    },
}

# STARR Step 05 — Output variables (Unadjusted Baseline + UNC_BSL, STARR v1.0)

Reference for the fields written by **Step 05**
(`05_STARR_baseline_confidence_interval_UNCBSL.py`), aligned with the final
methodology **GS4GG PAA M400-20 STARR v1.0** (23/12/2026).

Step 05 computes the reference-area rate `ΔC_ref,y` (matching-weighted mean of the
per-pixel annualised carbon change of the locked Reference Area, A1.5.1), the
baseline uncertainty `UNC_BSL` (Eq. 5) and the baseline removals `BR_unadj`
(Eq. 3) and `BR_crediting` (§7.6.1). It does **not** compute AR, AE, leakage,
DAF or buffer: those belong to the PM (Eq. 15, 21, 6, 22).

Rules enforced (the run stops otherwise):
- negative `ΔC_ref,y` → 0 (§7.5.2, §7.7.4); `allow_negative_baseline=True` is refused;
- Phase 1 (Years 0–3) baseline = 0; Phase 2 from Year 4 (Table 12; exception up to Year 9, §7.3.7);
- carbon-model prediction error must be in the SE (STARR 36) unless `DIAGNOSTIC_RUN`;
- monitoring year inside the 10-year Baseline Validity Period of the Step 04 manifest;
- Step 04 file hashes must match (§15.7.3);
- §15.10 QA/QC: LUC map accuracy > 85 %, RA cloud cover < 20 % (when provided).

## Where the files are

Per single run (notebook §7):
```
<OUTPUT_ROOT>/05_baseline_CI_UNCBSL.../
├── baseline_CI90_UNCBSL_report.json   # full report (summary + pm_handoff_crediting + provenance)
├── baseline_CI90_UNCBSL_summary.csv   # one-row flat summary (all summary fields)
├── control_pixels.parquet/csv         # sampled reference pixels + ref_deltaC + matching weight
├── project_pixels.parquet/csv         # sampled Activity Area pixels + proj_deltaC
└── *.png                              # ΔC distribution + project-vs-reference plots
```
(The file names keep the historical `CI90` label; the content follows STARR v1.0.)

Multi-source × multi-period sweep (notebook §8):
```
<COMPARISON_DIR>/batch_AGB_comparison_<timestamp>/
├── comparison_master.csv / .json      # one row per (AGB source × period) — see section 9
└── <source>/<t0>_<y>/ci_summary.json  # full summary per run
```

Sign convention: values are **positive** when carbon **increases** (removal).
`tC` = tonnes of carbon; `tCO2e` = `tC × 44/12` (≈ 3.6667).

---

## 1. Identity, temporal rule, compliance

| Field | Unit | Meaning |
|---|---|---|
| `run_id`, `project_name`, `timestamp_utc` | – | Run identity. |
| `methodology`, `step` | – | `GS4GG PAA M400-20 STARR v1.0 — Track 1 SEMDB`, step name. |
| `t0_year` | year | Project start (T0). |
| `previous_monitoring_year` | year | Start of this monitoring period (T0 at the first verification). |
| `monitoring_year` | year | End of this monitoring period. |
| `monitoring_period_years` | years | `monitoring_year − previous_monitoring_year`. A warning is raised above 5 years (§15.2.1(d)). |
| `years_in_phase1` / `years_in_phase2` | years | Split of the period between Phase 1 (baseline 0) and Phase 2. `years_in_phase2` is `T` in Eq. 3. |
| `diagnostic_run` | bool | True = exploratory run; outputs are not for crediting. |
| `compliance_issues` | list | Items that make the run non-compliant (empty for a compliant run). |
| `documentation_required` | list | Evidence the VVB will need (report only). |

## 2. Sample sizes

| Field | Meaning |
|---|---|
| `n_control_matched_valid_rows` | Valid matched pairs (non-null ΔC of the reference pixel). |
| `n_control_unique_reference_pixels_represented` / `n_control_unique_valid_pixels` | Distinct reference pixels behind those pairs. |
| `sum_matching_weights` | Sum of the matching weights (`1/k` per pair, summed per reference pixel). |
| `n_control_effective_for_se` | Degrees of freedom + 1 used for the t value. |
| `n_project_matched_valid_rows`, `n_project_unique_pixels_represented` | Activity Area side. |

## 3. Reference-area rate and baseline removals — the core output

| Field | Unit | Meaning |
|---|---|---|
| `delta_C_ref_y_raw_tC_ha_yr` | tC/ha/yr | Matching-weighted mean ΔC of the reference pixels (A1.5.1), after any significant bias correction. Diagnostic when negative. |
| `delta_C_ref_y_tC_ha_yr` | tC/ha/yr | **Creditable rate** = `max(raw, 0)`. |
| `negative_rate_set_to_zero` | bool | True when the raw rate was negative. |
| `project_area_ha_used` | ha | Activity Area the rate is applied to. |
| `BC_unadj_y_tC_yr` | tC/yr | Eq. 1: `ΔC_ref,y × A` (0 when no Phase 2 year in the period). |
| `BR_unadj_tC` / `BR_unadj_tCO2e` | tC / tCO2e | Eq. 3: `ΔC_BSL × A × T_phase2 (× 44/12)`. |
| `UNC_BSL_applied` | – | UNC_BSL used in Eq. 5 (0 when the rate is 0). |
| `BR_unc_tCO2e` = `BR_crediting_tCO2e` | tCO2e | Eq. 5 / §7.6.1: `BR_unadj × (1 + UNC_BSL)`. **Value for the PM.** |
| `BR_unadj_raw_tCO2e` | tCO2e | Same as BR_unadj with the raw (possibly negative) rate. Diagnostic only. |
| `formulas` | – | Equations used. |
| `BL_unadj_*`, `unadjusted_baseline_*` | – | Legacy names kept for old notebooks; same values as above. `allow_negative_baseline` is always False. |

## 4. Uncertainty (UNC_BSL, Eq. 5)

`UNC_BSL = 0.654 × t(two-sided 95 %, df) × SE / mean`; fallback 0.10 when it cannot be computed.

| Field | Unit | Meaning |
|---|---|---|
| `mean_deltaC_control_tC_ha_yr` | tC/ha/yr | Weighted mean used as denominator. |
| `std_deltaC_control_weighted_tC_ha_yr` | tC/ha/yr | Weighted SD of the reference pixels. |
| `se_unit_level_tC_ha_yr` | tC/ha/yr | Weighted SE treating reference pixels as independent units. |
| `se_sampling_tC_ha_yr`, `se_sampling_source` | tC/ha/yr | Larger of unit-level and spatial-block (cluster-robust) SE when `use_conservative_block_ci`. |
| `se_model_prediction_tC_ha_yr`, `se_model_prediction_source`, `model_prediction_error_included` | tC/ha/yr | Carbon-model prediction error (STARR 36), from `rmse_tC_ha` (`√2·RMSE/(Δt·√n)`, n = spatial blocks, or units if fewer than 2 blocks) or `prediction_se_rate_tC_ha_yr`. |
| `se_total_tC_ha_yr` | tC/ha/yr | `√(SE_sampling² + SE_model²)`. |
| `t_df`, `t_two_sided_95`, `unc_bsl_factor` | – | df, t value and the 0.654 factor. |
| `unc_halfwidth_tC_ha_yr`, `unc_lower_tC_ha_yr`, `unc_upper_tC_ha_yr` | tC/ha/yr | `0.654 × t × SE` and the bounds around the mean. |
| `uncbsl_fraction` / `uncbsl_percent` / `uncbsl_status` | – / % | UNC_BSL and how it was obtained (`computed`, `fallback_0.10`, `not_applicable_rate_le_0`). |

## 5. Activity Area observed (diagnostic)

| Field | Unit | Meaning |
|---|---|---|
| `mean_deltaC_project_weighted_tC_ha_yr` | tC/ha/yr | Mean ΔC of the Activity Area pixels. |
| `project_observed_total_tC_yr` / `_tC_period` | tC | Activity Area change scaled to the area. Not AR_gross: AR comes from the activity inventory (PM). |
| `project_minus_unadjusted_baseline_tC_period` | tC | Diagnostic difference only. |

## 6. PM handoff (`pm_handoff_crediting` block)

| Field | Meaning |
|---|---|
| `project_area_ha`, `monitoring_period_years`, `years_in_phase2` | Echoed. |
| `delta_C_ref_y_tC_ha_yr`, `BR_unadj_tCO2e`, `UNC_BSL`, `UNC_BSL_status` | Baseline values. |
| `BR_crediting_tCO2e` | Baseline removals to subtract in Eq. 21. |
| `BE_tCO2e` | 0 (Eq. 4). |
| `DAF_provided` | DAF echoed if given (applied once, to net removals). |
| `equations` | Eq. 15, 21, 6, 22 and §11.1.4 (negative nAR carried over). |
| `removed_from_draft` | Items of the consultation draft no longer used (BR_gov, (1+DAF) on the baseline, 1.25 % floor, 10 % UNC_AR threshold). |
| `pm_actions_required` | What the PM still has to compute. |

Report-only blocks: `temporal_rule`, `baseline_validity_period`,
`reference_area_hash_check`, `carbon_model`, `carbon_model_bias_correction`,
`remote_sensing_qaqc`, `matching_specification_sha256`, `compliance_status`,
`compliance_notes`.

## 7. Units, conversion & carbon chemistry (AGB→C)

| Field | Meaning |
|---|---|
| `units` / `source_units` / `target_units` | Input raster units and target (`AGB_Mg_ha` → `tC_ha`). |
| `biomass_to_carbon_fraction` (CF) | Carbon fraction of biomass (≈ 0.47). |
| `root_to_shoot_ratio` (R) | BGB via root:shoot ratio. |
| `bgb_included`, `bgb_decision_note` | Whether BGB is included and the B6 note. |
| `tC_to_tCO2e_factor` | 44/12 ≈ 3.6667. |
| `pixel_area_ha` / `pixel_area_ha_constant` | Raster pixel area. |

## 8. Provenance / status (report only)

`purpose`, `reference_area_manifest_summary`, `reference_area_definition`,
`lock_status`, `area_source`, `area_is_full_project_area`,
`block_status` / `block_ci_status` / `block_coordinate_source`,
`se_effective_n_note`, `control_deltaC_distribution`,
`project_deltaC_distribution` — descriptive metadata for the audit trail.

---

## 9. Batch comparison CSV (`comparison_master.csv`, notebook §8)

One row per **(AGB source × period)**. Each source needs its carbon-model accuracy
in `CARBON_MODEL_BY_SOURCE`, otherwise Step 05 blocks (unless `DIAGNOSTIC_RUN`).

| Column | Unit | Meaning |
|---|---|---|
| `agb_source` | – | AGB dataset key (e.g. `GEDI_embedding`). |
| `t0_year`, `monitoring_year`, `period_years` | year(s) | Period tested. |
| `years_in_phase2` | years | Phase 2 years in the period (T of Eq. 3). |
| `mean_ctrl_raw_tC_ha_yr`, `delta_C_ref_raw_tC_ha_yr` | tC/ha/yr | Raw reference rate. |
| `delta_C_ref_tC_ha_yr` | tC/ha/yr | Creditable rate (≥ 0). |
| `BR_unadj_tCO2e_period` / `BR_unadj_tC_period` | tCO2e / tC | Eq. 3. |
| `BR_crediting_tCO2e_period` | tCO2e | Eq. 5 / §7.6.1. |
| `project_tC_period` / `project_tCO2e_period` | tC / tCO2e | Activity Area change (diagnostic). |
| `surplus_tC_period` / `surplus_tCO2e_period` | tC / tCO2e | Diagnostic difference; the table is sorted by it. |
| `uncbsl_percent` / `uncbsl_fraction`, `UNC_BSL_status` | % / – | UNC_BSL. |
| `unc_halfwidth_tC_ha_yr`, `se_total_tC_ha_yr`, `se_sampling_source` | tC/ha/yr | Uncertainty components. |
| `n_ctrl_rows`, `n_ctrl_eff_se`, `n_pa_unique` | count | Sample sizes. |
| `project_area_ha` | ha | Area used. |
| `negative_rate_set_to_zero` | bool | Raw rate was negative. |
| `compliance_issues` | text | Empty for a compliant run. |

---

## 10. Biomass (AGB) statistics — `biomass_statistics` block  *(new)*

Descriptive statistics of the **raw sampled stock** (biomass when
`source_units = AGB_Mg_ha`) for the **project (PA)** and the **donor/reference**
pixels, at **T0** and at the **monitoring year (Ty)**. Carbon is then
`value × CF × (1 + R)`; these are the pre-conversion biomass values.

In the JSON report under the top-level key `biomass_statistics`:

| Field | Meaning |
|---|---|
| `source_units` | Raster units of the sampled stock (e.g. `AGB_Mg_ha`). |
| `t0_year`, `monitoring_year` | The two epochs. |
| `project_t0`, `project_monitoring` | Stats of PA biomass at T0 and Ty. |
| `donor_t0`, `donor_monitoring` | Stats of donor/reference biomass at T0 and Ty. |
| `project_mean_change_t0_to_monitoring` | Mean PA biomass change T0→Ty (same units). |
| `donor_mean_change_t0_to_monitoring` | Mean donor biomass change T0→Ty. |

Each group is reported in **three units**, each with `n`, `mean`, `std`, `min`,
`p25`, `median`, `p75`, `max`, `sum`:

| Sub-key | Unit | From |
|---|---|---|
| `biomass` | source units (e.g. `AGB_Mg_ha`) | raw sampled stock |
| `carbon_tC_ha` | tC/ha | biomass × CF × (1+R) |
| `co2e_tCO2e_ha` | tCO2e/ha | carbon × 44/12 |

`*_mean_change_t0_to_monitoring` carries the T0→Ty mean change in all three units
(`biomass`, `carbon_tC_ha`, `co2e_tCO2e_ha`). `tC_to_tCO2e_factor` = 44/12.

### Flat columns in `baseline_CI90_UNCBSL_summary.csv`
For each group (`project_t0` / `project_monitoring` / `donor_t0` /
`donor_monitoring`): `agb_<group>_n`, and
`<u>_<group>_{mean,std,min,p25,median,p75,max,sum}` for `<u>` in `agb` (biomass),
`tc` (carbon), `tco2e` (CO2e); plus `{agb,tc,tco2e}_project_mean_change` and
`{agb,tc,tco2e}_donor_mean_change`, and `agb_source_units`, `tC_to_tCO2e_factor`.

`sum` is the sum over the sampled pixels of the per-hectare value (Mg/ha, tC/ha or
tCO2e/ha) — a diagnostic aggregate, NOT the total stock of the area (a total stock
would be `mean × area_ha`). All eight statistics (incl. `p25`, `p75`, `sum`) are
present for every unit both in the JSON block and in the CSV.

### Plot
`biomass_project_vs_donor.png` — overlaid histograms of project vs donor biomass
at T0 and the monitoring year (referenced in the report under
`outputs.fig_biomass_distribution`).

### Per-pixel biomass
The raw per-pixel biomass at both epochs is in the distribution files:
`*_control_deltaC_distribution.*` has `ref_stock_t0_raw`, `ref_stock_y_raw`;
`*_project_deltaC_distribution.*` has `proj_stock_t0_raw`, `proj_stock_y_raw`
(plus the derived `*_C_t0_tC_ha`, `*_C_y_tC_ha`, `*_deltaC_tC_ha_yr`).

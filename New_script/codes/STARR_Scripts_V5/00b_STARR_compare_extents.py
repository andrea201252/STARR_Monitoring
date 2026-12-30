# -*- coding: utf-8 -*-
"""
GS STARR Track 1 SEMDB — 00b_STARR_compare_extents.py
Multi-extent comparison runner.

Runs the Steps 01-04 pipeline for each extent in COMPARE_EXTENTS,
aggregates the metrics from the JSON produced by each step and generates:
  - comparison_summary.json   → all the metrics per extent
  - comparison_plots.png      → 4 comparison panels
  - recommendation.txt        → minimum sufficient extent

Usage
-----
  python 00b_STARR_compare_extents.py

Or from a notebook:
  import importlib.util, pathlib
  m = importlib.util.spec_from_file_location(
        "s00b", pathlib.Path("00b_STARR_compare_extents.py"))
  s00b = importlib.util.module_from_spec(m); m.loader.exec_module(s00b)
  results = s00b.run_comparison()

Sufficiency criteria (all must be satisfied)
─────────────────────────────────────────────────────────────
  n_donor / n_project ≥ 3     (STARR guideline)
  match_coverage_pct  ≥ 90%   (Step 02, share of Activity Area units matched;
                               project heuristic, not a STARR threshold)
  matching_valid      = True  (Step 02: SMD < 0.1, Table 11 exact/tolerances,
                               pre-activity NDVI equivalence TOST)
  twin_test_compliant = True  (Step 03: pre-registered slope-equivalence +
                               placebo tests, §7.3.4.10 / A1.3.5)
  smd_max             < 0.10  (Step 02)

STARR v1.0 does not allow trimming of pairs after the pre-trend test, so the
former "twin_pass_pct ≥ 30%" criterion no longer applies (Step 03 keeps the full
matched set).
"""

import os
import gc
import json
import importlib.util
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec

HERE = Path(__file__).resolve().parent


# ══════════════════════════════════════════════════════════════════════
# CONFIG
# ══════════════════════════════════════════════════════════════════════

# Extents to compare — "full" + numeric km
COMPARE_EXTENTS: list = ["full", 5, 10, 20, 30, 40, 50, 60]

# Base directory where to find the TIFs and where to write the results
BASE_DIR_CANDIDATES = []


# Sufficiency thresholds
THRESH_RATIO_3X       = 3.0
THRESH_MATCH_COV_PCT  = 90.0
THRESH_SMD_MAX        = 0.10

# Output folder structure — CONFIGURABLE FROM THE NOTEBOOK.
# Path: <base_dir> / OUTPUTS_DIRNAME / COMPARISON_DIRNAME
# Recommended way: os.environ["STARR_OUTPUTS_DIRNAME"] = "..." at the top of the
# notebook, BEFORE loading the modules (also applies to steps 01-05).
OUTPUTS_DIRNAME    = os.environ.get("STARR_OUTPUTS_DIRNAME", "STARR_outputs")
COMPARISON_DIRNAME = "comparison"

# ══════════════════════════════════════════════════════════════════════


def _is_notebook() -> bool:
    try:
        from IPython import get_ipython
        shell = get_ipython()
        return shell is not None and \
               shell.__class__.__name__ in ("ZMQInteractiveShell", "Shell")
    except ImportError:
        return False


if not _is_notebook():
    matplotlib.use("Agg", force=True)


def load_module(filename: str, name: str):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ── METRICS EXTRACTION ─────────────────────────────────────────────────

def _load_json(path: Path) -> dict:
    if path.exists():
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return {}


def extract_metrics(run_result: dict) -> dict:
    """
    Extracts aggregated metrics by reading the JSON of each step.
    Uses the paths in run_result["summary"] as a starting point.
    """
    s = run_result.get("summary", {})

    # Step 01 — extraction_report.json
    out01  = Path(s.get("out01", ""))
    rep01  = _load_json(out01 / "extraction_report.json") if out01.exists() else {}

    # Step 02 — matching_summary.json
    out02  = Path(s.get("out02", ""))
    rep02  = _load_json(out02 / "matching_summary.json") if out02.exists() else {}

    # Step 03 — twin_test_report.json
    out03  = Path(s.get("out03", ""))
    rep03  = _load_json(out03 / "twin_test_report.json") if out03.exists() else {}

    # Step 04 — reference_area_FINAL_manifest.json
    out04  = Path(s.get("out04", ""))
    rep04  = _load_json(out04 / "reference_area_FINAL_manifest.json") if out04.exists() else {}

    n_project   = int(rep01.get("project_n", s.get("project_n", 0)))
    n_donor     = int(rep01.get("donor_n",   s.get("donor_n",   0)))
    n_matched   = int(rep02.get("matched_n", s.get("matched_n", 0)))
    n_input     = int(rep03.get("input_pairs", max(n_matched, 1)))
    n_twin      = int(rep03.get("selected_pairs", s.get("twin_pass_n", 0)))
    smd_max     = float(rep02.get("SMD_max", s.get("smd_max") or 9.99))

    # A2: use the 3× ratio based on AREA (correct) if available,
    # with fallback to the count-based proxy.
    ratio_area  = rep01.get("ratio_donor_project_area")
    ratio_count = n_donor / max(n_project, 1)
    ratio       = float(ratio_area) if ratio_area is not None else ratio_count
    ratio_is_area = ratio_area is not None
    match_cov   = float(rep02.get("activity_units_retained_pct",
                                  n_matched / max(n_project, 1) * 100.0))
    twin_pct    = n_twin    / max(n_input,   1) * 100.0
    matching_valid = bool(rep02.get("matching_valid", False))
    veg = rep02.get("pre_activity_vegetation_test") or {}
    veg_diff, veg_margin = veg.get("diff"), veg.get("margin_applied")
    veg_ratio = (abs(float(veg_diff)) / float(veg_margin)
                 if veg_diff is not None and veg_margin else None)
    ref_ha      = float(rep04.get("reference_area_definition", {})
                        .get("total_ha", s.get("reference_area_ha", 0)))

    # Sufficiency criteria
    ok_ratio  = (rep01.get("meets_3x_guideline_area")
                 if rep01.get("meets_3x_guideline_area") is not None
                 else ratio >= THRESH_RATIO_3X)
    ok_ratio  = bool(ok_ratio)
    ok_match  = match_cov >= THRESH_MATCH_COV_PCT
    ok_smd    = smd_max   <  THRESH_SMD_MAX
    # B4: the twin must be compliant, not just "selected".
    twin_compliant = bool(rep03.get("twin_test_compliant",
                                    rep03.get("aggregate_twin_passed", False)))
    sufficient = ok_ratio and ok_match and matching_valid and ok_smd and twin_compliant

    return {
        "extent_km":           s.get("donor_extent_km", "?"),
        "run_id":              rep01.get("run_id", s.get("run_id", "")),
        "n_project":           n_project,
        "n_donor":             n_donor,
        "ratio_donor_project": round(ratio, 2),
        "ratio_is_area_based": ratio_is_area,
        "ratio_count_proxy":   round(ratio_count, 2),
        "n_matched":           n_matched,
        "match_coverage_pct":  round(match_cov, 2),
        "smd_max":             round(smd_max, 4),
        "smd_all_passed":      bool(rep02.get("SMD_all_passed", False)),
        "n_twin_passed":       n_twin,
        "twin_pass_pct":       round(twin_pct, 2),
        "twin_aggregate_ok":   bool(rep03.get("aggregate_twin_passed", False)),
        "twin_test_compliant": twin_compliant,
        "matching_valid":      matching_valid,
        "ndvi_diff_over_margin": veg_ratio,
        "ndvi_equivalent":     bool(veg.get("equivalent", False)),
        "reference_area_locked": bool(s.get("reference_area_locked", bool(rep04))),
        "reference_area_ha":   round(ref_ha, 2),
        "criteria": {
            "ratio_3x":        bool(ok_ratio),
            "match_cov_90pct": bool(ok_match),
            "matching_valid":  matching_valid,
            "twin_compliant":  twin_compliant,
            "smd_le_010":      bool(ok_smd),
            "ALL_SUFFICIENT":  bool(sufficient),
        },
        "output_dirs": {
            "01": str(s.get("out01", "")),
            "02": str(s.get("out02", "")),
            "03": str(s.get("out03", "")),
            "04": str(s.get("out04", "")),
        },
    }


# ── SUFFICIENCY CHECK ─────────────────────────────────────────────────

def find_minimum_sufficient_extent(metrics_list: list[dict]) -> dict | None:
    """
    Returns the first extent (in ascending order) that satisfies
    all 4 criteria. "full" is treated as +∞.
    """
    def sort_key(m):
        e = m["extent_km"]
        return float("inf") if e == "full" else float(e)

    sorted_m = sorted(metrics_list, key=sort_key)
    for m in sorted_m:
        if m["criteria"]["ALL_SUFFICIENT"]:
            return m
    return None


# ── PLOTS ─────────────────────────────────────────────────────────────

def _extent_label(e) -> str:
    return "FULL" if e == "full" else f"{e}km"


def _criterion_color(ok: bool) -> str:
    return "#2e7d32" if ok else "#c62828"


def plot_comparison(metrics_list: list[dict],
                    out_path: Path | None = None) -> plt.Figure:
    """
    4 comparison panels:
      A — n_donor + 3× ratio threshold
      B — match_coverage_pct + 90% threshold
      C — twin_pass_pct + 30% threshold
      D — smd_max + 0.10 threshold
    Plus a bottom row with the per-extent criteria heatmap.
    """
    labels   = [_extent_label(m["extent_km"]) for m in metrics_list]
    x        = np.arange(len(labels))
    bar_kw   = dict(width=0.55, edgecolor="white", zorder=3)

    fig = plt.figure(figsize=(max(16, len(labels) * 3.2), 14),
                     facecolor="white")
    gs  = GridSpec(2, 4, figure=fig, hspace=0.55, wspace=0.38,
                   height_ratios=[2.5, 1])

    # ── Panel A: n_donor ─────────────────────────────────────────────
    ax = fig.add_subplot(gs[0, 0])
    n_proj = metrics_list[0]["n_project"]
    vals   = [m["n_donor"] for m in metrics_list]
    colors = [_criterion_color(m["criteria"]["ratio_3x"]) for m in metrics_list]
    ax.bar(x, vals, color=colors, alpha=0.78, **bar_kw)
    ax.axhline(THRESH_RATIO_3X * n_proj, color="#f5a623", ls="--", lw=1.8,
               label=f"3× ({n_proj:,} px)")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
    ax.yaxis.set_major_formatter(
        plt.FuncFormatter(lambda v, _: f"{int(v):,}"))
    ax.set_title("A — Donor pool size\n(green = meets 3×)",
                 fontsize=9, fontweight="bold")
    ax.set_ylabel("n donor pixels", fontsize=8)
    ax.legend(fontsize=7); ax.grid(axis="y", alpha=0.35, zorder=0)
    for xi, v, r in zip(x, vals, [m["ratio_donor_project"] for m in metrics_list]):
        ax.text(xi, v, f"{r:.1f}×", ha="center", va="bottom",
                fontsize=7, fontweight="bold")

    # ── Panel B: match_coverage ───────────────────────────────────────
    ax = fig.add_subplot(gs[0, 1])
    vals   = [m["match_coverage_pct"] for m in metrics_list]
    colors = [_criterion_color(m["criteria"]["match_cov_90pct"])
              for m in metrics_list]
    ax.bar(x, vals, color=colors, alpha=0.78, **bar_kw)
    ax.axhline(THRESH_MATCH_COV_PCT, color="#f5a623", ls="--", lw=1.8,
               label=f"Threshold {THRESH_MATCH_COV_PCT:.0f}%")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylim(0, 105)
    ax.set_title("B — Match coverage %\n(green = ≥90%)",
                 fontsize=9, fontweight="bold")
    ax.set_ylabel("% project px matched", fontsize=8)
    ax.legend(fontsize=7); ax.grid(axis="y", alpha=0.35, zorder=0)
    for xi, v in zip(x, vals):
        ax.text(xi, v + 1, f"{v:.1f}%", ha="center", va="bottom", fontsize=7)

    # ── Panel C: pre-activity NDVI |diff| / equivalence margin ─────────
    ax = fig.add_subplot(gs[0, 2])
    vals   = [m.get("ndvi_diff_over_margin") or 0.0 for m in metrics_list]
    colors = [_criterion_color(m.get("ndvi_equivalent", False))
              for m in metrics_list]
    ax.bar(x, vals, color=colors, alpha=0.78, **bar_kw)
    ax.axhline(1.0, color="#f5a623", ls="--", lw=1.8, label="|diff| = margin")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
    ax.set_title("C — Pre-activity NDVI |diff| / margin\n(green = TOST equivalent)",
                 fontsize=9, fontweight="bold")
    ax.set_ylabel("|Activity − Reference| / margin", fontsize=8)
    ax.legend(fontsize=7); ax.grid(axis="y", alpha=0.35, zorder=0)
    for xi, v in zip(x, vals):
        ax.text(xi, v, f"{v:.2f}", ha="center", va="bottom", fontsize=7)

    # ── Panel D: smd_max ─────────────────────────────────────────────
    ax = fig.add_subplot(gs[0, 3])
    vals   = [m["smd_max"] for m in metrics_list]
    colors = [_criterion_color(m["criteria"]["smd_le_010"])
              for m in metrics_list]
    ax.bar(x, vals, color=colors, alpha=0.78, **bar_kw)
    ax.axhline(THRESH_SMD_MAX, color="#f5a623", ls="--", lw=1.8,
               label=f"Threshold {THRESH_SMD_MAX}")
    ax.set_xticks(x); ax.set_xticklabels(labels, fontsize=8)
    ax.set_title("D — SMD max\n(green = ≤0.10)",
                 fontsize=9, fontweight="bold")
    ax.set_ylabel("Max covariate SMD", fontsize=8)
    ax.legend(fontsize=7); ax.grid(axis="y", alpha=0.35, zorder=0)
    for xi, v in zip(x, vals):
        ax.text(xi, v, f"{v:.3f}", ha="center", va="bottom", fontsize=7)

    # ── Bottom row: criteria heatmap ──────────────────────────────────
    ax2 = fig.add_subplot(gs[1, :])
    criteria_keys = ["ratio_3x", "match_cov_90pct",
                     "matching_valid", "twin_compliant", "smd_le_010", "ALL_SUFFICIENT"]
    criteria_labels = [
        "Ratio ≥3×", "Match ≥90%", "Matching valid",
        "Pre-trend test", "SMD <0.10", "ALL OK ✓"
    ]
    n_ext  = len(metrics_list)
    n_crit = len(criteria_keys)
    heat   = np.zeros((n_crit, n_ext))
    for j, m in enumerate(metrics_list):
        for i, k in enumerate(criteria_keys):
            heat[i, j] = 1.0 if m["criteria"][k] else 0.0

    im = ax2.imshow(heat, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    ax2.set_xticks(range(n_ext)); ax2.set_xticklabels(labels, fontsize=9)
    ax2.set_yticks(range(n_crit)); ax2.set_yticklabels(criteria_labels, fontsize=9)
    for i in range(n_crit):
        for j in range(n_ext):
            ax2.text(j, i, "✓" if heat[i, j] else "✗",
                     ha="center", va="center", fontsize=12,
                     color="white" if heat[i, j] == 0 else "black",
                     fontweight="bold")
    ax2.set_title("Sufficiency criteria heatmap by extent",
                  fontsize=9, fontweight="bold")

    # Highlight the minimum sufficient extent
    min_suff = find_minimum_sufficient_extent(metrics_list)
    if min_suff:
        min_label = _extent_label(min_suff["extent_km"])
        if min_label in labels:
            j_min = labels.index(min_label)
            for i in range(n_crit):
                ax2.add_patch(
                    plt.Rectangle((j_min - 0.5, i - 0.5), 1, 1,
                                  fill=False, edgecolor="#0d47a1", lw=3))

    fig.suptitle(
        f"GS STARR — Donor Extent Comparison\n"
        f"Project: {metrics_list[0]['n_project']:,} px | "
        f"Thresholds: ratio≥{THRESH_RATIO_3X}× | match≥{THRESH_MATCH_COV_PCT}% | "
        f"matching valid + pre-trend test | SMD<{THRESH_SMD_MAX}",
        fontsize=10, fontweight="bold")

    plt.tight_layout()

    if out_path:
        fig.savefig(out_path, dpi=150, bbox_inches="tight", facecolor="white")
        print(f"  [00b] Plot saved: {out_path}")

    return fig


# ── MAIN ──────────────────────────────────────────────────────────────

def run_comparison(extents: list | None = None,
                   base_dirs: list | None = None,
                   output_dir: Path | str | None = None,
                   run_step_05: bool = False,
                   run_id_base: str | None = None,
                   donor_exclusions: str | list | None = None,
                   pa_exclusions: str | list | None = None,
                   eligible_shapefile: str | None = None,
                   outputs_dirname: str | None = None,
                   pa_eligible: str | list | None = None) -> dict:
    """
    Runs the Steps 01-04 pipeline for each extent and aggregates the results.

    Parameters
    ----------
    extents : list | None
        List of extents. Default = COMPARE_EXTENTS.
    base_dirs : list | None
        Base directory. Default = BASE_DIR_CANDIDATES.
    output_dir : path | None
        Where to save comparison_summary.json and comparison_plots.png.
        Default: base_dir / STARR_outputs / comparison.
    run_step_05 : bool
        If True also runs Step 05 (requires carbon-stock data).
    run_id_base : str | None
        Prefix of the GEE TIFs (e.g. "Idiofa_Lobi_2018_buf50km_...").
        None / "" = wildcard (finds all the TIFs in the folder).
    donor_exclusions, pa_exclusions : str | list | None
        Polygon shapefiles of the land to remove from the donor pool / the Activity Area.
    pa_eligible : str | list | None
        Eligible land of the Activity Area: only the pixels inside it are kept.
    eligible_shapefile : str | None
        Optional: the donor keeps only the land inside this layer.

    Returns
    -------
    dict {
        "metrics": [dict per each extent],
        "minimum_sufficient": dict | None,
        "recommendation": str,
        "output_dir": str,
    }
    """
    extents   = extents   or COMPARE_EXTENTS
    base_dirs = base_dirs or [Path(p) for p in BASE_DIR_CANDIDATES
                               if Path(p).exists()]

    if not base_dirs:
        raise FileNotFoundError(
            f"No directory found: {BASE_DIR_CANDIDATES}")

    out_dir = (Path(output_dir) if output_dir
               else Path(base_dirs[0]) / (outputs_dirname or OUTPUTS_DIRNAME) / COMPARISON_DIRNAME)
    out_dir.mkdir(parents=True, exist_ok=True)

    s00 = load_module("00_STARR_run_steps_01_to_05.py", "s00")

    print(f"\n{'═'*65}")
    print(f"00b — Donor Extent Comparison")
    print(f"Extents to test       : {extents}")
    print(f"Output                : {out_dir}")
    print(f"{'═'*65}\n")

    all_results   = {}
    metrics_list  = []
    t_total       = time.time()

    for ext in extents:
        lbl = _extent_label(ext)
        print(f"\n{'─'*65}")
        print(f"▶  Extent: {lbl}")
        print(f"{'─'*65}")
        t0 = time.time()

        try:
            result = s00.main(
                run_step_05        = run_step_05,
                donor_extent_km    = ext,
                run_id_base        = run_id_base  or "",
                base_dir           = str(base_dirs[0]),
                donor_exclusions   = donor_exclusions,
                pa_exclusions      = pa_exclusions,
                eligible_shapefile = eligible_shapefile,
                pa_eligible        = pa_eligible,
                outputs_dirname    = outputs_dirname,
            )
            m = extract_metrics(result)
            all_results[lbl] = result
            metrics_list.append(m)
            ok = m["criteria"]["ALL_SUFFICIENT"]
            print(f"  ✓ Completed in {time.time()-t0:.0f}s | "
                  f"sufficient={'YES' if ok else 'NO'} | "
                  f"ratio={m['ratio_donor_project']:.1f}× | "
                  f"match={m['match_coverage_pct']:.1f}% | "
                  f"matching_valid={m['matching_valid']} | "
                  f"pre_trend={m['twin_test_compliant']} | "
                  f"smd={m['smd_max']:.3f}")
        except Exception as exc:
            print(f"  ✗ ERROR extent={lbl}: {exc}")
            metrics_list.append({
                "extent_km": ext,
                "error": str(exc),
                "criteria": {k: False for k in
                             ["ratio_3x", "match_cov_90pct",
                              "matching_valid", "twin_compliant", "smd_le_010", "ALL_SUFFICIENT"]},
            })

        gc.collect()

    # ── Find the minimum sufficient extent ────────────────────────────
    min_suff = find_minimum_sufficient_extent(metrics_list)

    if min_suff:
        rec = (
            f"Minimum sufficient extent: {_extent_label(min_suff['extent_km'])}\n"
            f"  n_donor        = {min_suff['n_donor']:,} "
            f"({min_suff['ratio_donor_project']:.1f}× project)\n"
            f"  match_coverage = {min_suff['match_coverage_pct']:.1f}%\n"
            f"  matching_valid = {min_suff['matching_valid']}\n"
            f"  pre-trend test = {min_suff['twin_test_compliant']}\n"
            f"  smd_max        = {min_suff['smd_max']:.3f}\n"
            f"  reference_area = {min_suff['reference_area_ha']:.1f} ha"
        )
    else:
        rec = (
            "NO extent satisfies all criteria.\n"
            "Suggested actions:\n"
            "  1. Increase the maximum buffer (> 60 km)\n"
            "  2. Check the exclusion shapefiles and the forest map at T0\n"
            "  3. Check which Step 02/03 test fails (matching_summary.json, twin_test_report.json)\n"
            "  4. Check the NDVI coverage in the donor TIF\n"
            "  Note: pre-registered margins cannot be relaxed after outcomes are seen (A1.2.1);\n"
            "  if no design passes, Track 1 may be unsuitable (§7.3.4.10)"
        )

    print(f"\n{'═'*65}")
    print("RECOMMENDATION")
    print(rec)
    print(f"Total time: {time.time()-t_total:.0f}s")
    print(f"{'═'*65}")

    # ── Plot ─────────────────────────────────────────────────────────
    valid_m = [m for m in metrics_list if "error" not in m]
    fig = None
    if valid_m:
        fig = plot_comparison(
            valid_m, out_path=out_dir / "comparison_plots.png")

    # ── Saving ────────────────────────────────────────────────────────
    summary_out = {
        "timestamp_utc":       datetime.now(timezone.utc).isoformat(),
        "extents_tested":      extents,
        "metrics":             metrics_list,
        "minimum_sufficient":  min_suff,
        "recommendation":      rec,
        "thresholds": {
            "ratio_3x":           THRESH_RATIO_3X,
            "ratio_3x_note":      "applied on eligible donor area vs full PA area (Step01 meets_3x_guideline_area)",
            "match_coverage_pct": THRESH_MATCH_COV_PCT,
            "matching_valid":     "matching_valid must be True (Step02)",
            "twin_compliant":     "twin_test_compliant must be True (Step03)",
            "smd_max":            THRESH_SMD_MAX,
        },
        "output_dir": str(out_dir),
    }
    with open(out_dir / "comparison_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_out, f, indent=2)
    print(f"  JSON summary: {out_dir / 'comparison_summary.json'}")

    rec_path = out_dir / "recommendation.txt"
    rec_path.write_text(rec, encoding="utf-8")

    return {
        "metrics":             metrics_list,
        "minimum_sufficient":  min_suff,
        "recommendation":      rec,
        "output_dir":          str(out_dir),
        "fig":                 fig,
    }


if __name__ == "__main__":
    run_comparison()
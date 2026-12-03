#!/usr/bin/env python3
"""Build publication-ready thesis tables from frozen configurations and locked results."""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import polars as pl


ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = ROOT / "reports" / "thesis_tables"
LOCKED_DIR = ROOT / "reports" / "modeling" / "locked_2024_confirmatory"
PROTOCOL_PATH = ROOT / "config" / "locked_confirmatory_evaluation_protocol.json"
MATRIX_PATH = ROOT / "config" / "confirmatory_analysis_matrix.json"
FEATURE_PATH = ROOT / "config" / "model_feature_sets.json"
SELECTION_PATH = ROOT / "reports" / "modeling" / "confirmatory" / "model_family_comparison_2023.csv"


ANALYSIS_LABELS = {
    "ptb_prenatal": "PTB - prenatal",
    "ptb_extended": "PTB - extended pregnancy",
    "ptb_retrospective": "PTB - retrospective benchmark",
    "lbw_prenatal": "LBW - prenatal",
    "lbw_extended": "LBW - extended pregnancy",
    "lbw_retrospective": "LBW - retrospective benchmark",
    "lbw_term_prenatal_sensitivity": "Term-birth LBW - prenatal sensitivity",
}

FEATURE_LABELS = {
    "prenatal_baseline": "Prenatal",
    "extended_pregnancy": "Extended pregnancy",
    "retrospective_benchmark": "Retrospective benchmark",
}

MODEL_LABELS = {
    "logistic_l2": "Regularised logistic regression",
    "spline_logistic_sensitivity": "Spline logistic sensitivity",
    "histogram_gradient_boosting": "Histogram gradient boosting",
    "explainable_boosting_machine": "Explainable Boosting Machine",
    "prevalence_only": "Prevalence-only reference",
}


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def latex_escape(value: object) -> str:
    text = str(value)
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
    }
    for source, target in replacements.items():
        text = text.replace(source, target)
    return text


def interval_text(estimate: float, lower: float, upper: float, digits: int = 3) -> str:
    return f"{estimate:.{digits}f} ({lower:.{digits}f} to {upper:.{digits}f})"


def write_latex_table(
    path: Path,
    caption: str,
    label: str,
    columns: list[tuple[str, str]],
    rows: list[dict[str, object]],
    *,
    notes: str,
    resize: bool = True,
) -> None:
    alignment = "l" + "r" * (len(columns) - 1)
    lines = ["% Generated automatically; do not edit by hand.", r"\begin{table}[htbp]", r"\centering"]
    lines.append(f"\\caption{{{latex_escape(caption)}}}")
    lines.append(f"\\label{{{label}}}")
    if resize:
        lines.append(r"\resizebox{\textwidth}{!}{%")
    lines.append(f"\\begin{{tabular}}{{{alignment}}}")
    lines.append(r"\toprule")
    lines.append(" & ".join(latex_escape(header) for _, header in columns) + r" \\")
    lines.append(r"\midrule")
    for row in rows:
        lines.append(" & ".join(latex_escape(row[key]) for key, _ in columns) + r" \\")
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    if resize:
        lines.append("}")
    lines.append(r"\begin{minipage}{0.98\textwidth}")
    lines.append(r"\footnotesize\textit{Note:} " + latex_escape(notes))
    lines.append(r"\end{minipage}")
    lines.append(r"\end{table}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def add_labels(frame: pl.DataFrame) -> pl.DataFrame:
    return frame.with_columns(
        pl.col("analysis_id").replace_strict(ANALYSIS_LABELS).alias("analysis"),
        pl.col("feature_set").replace_strict(FEATURE_LABELS).alias("availability_set"),
        pl.col("model_family").replace_strict(MODEL_LABELS).alias("model"),
    )


def main() -> int:
    if OUTPUT_DIR.exists():
        raise FileExistsError(f"refusing to overwrite thesis-table release: {OUTPUT_DIR}")

    protocol = load_json(PROTOCOL_PATH)
    matrix = load_json(MATRIX_PATH)
    feature_config = load_json(FEATURE_PATH)
    run_manifest = load_json(LOCKED_DIR / "run_manifest.json")
    require(run_manifest["locked_result"] is True, "2024 run is not marked locked")
    require(run_manifest["post_test_refitting_performed"] is False, "post-test refitting flag is not false")
    require(matrix["frozen_before_2024"] is True, "analysis matrix is not marked frozen")

    overall = pl.read_csv(LOCKED_DIR / "overall_metrics.csv")
    intervals = pl.read_csv(LOCKED_DIR / "confidence_intervals.csv")
    differences = pl.read_csv(LOCKED_DIR / "paired_model_differences.csv")
    thresholds = pl.read_csv(LOCKED_DIR / "threshold_metrics.csv")
    selection = pl.read_csv(SELECTION_PATH)

    fitted = overall.filter(pl.col("model_family") != "prevalence_only")
    require(fitted.height == 21, "expected 21 fitted-model rows")
    require(overall.height == 28, "expected 28 rows including prevalence references")

    auc_ci = (
        intervals.filter(pl.col("metric") == "auroc")
        .select("analysis_id", "model_id", pl.col("lower").alias("auroc_ci_lower"), pl.col("upper").alias("auroc_ci_upper"))
    )
    brier_ci = (
        intervals.filter(pl.col("metric") == "brier_score")
        .select("analysis_id", "model_id", pl.col("lower").alias("brier_ci_lower"), pl.col("upper").alias("brier_ci_upper"))
    )
    performance = add_labels(fitted.join(auc_ci, on=["analysis_id", "model_id"]).join(brier_ci, on=["analysis_id", "model_id"]))
    require(performance.height == 21, "confidence-interval joins did not retain 21 fitted models")
    require(
        performance.filter((pl.col("auroc") < pl.col("auroc_ci_lower")) | (pl.col("auroc") > pl.col("auroc_ci_upper"))).is_empty(),
        "AUROC estimate lies outside its confidence interval",
    )
    require(
        performance.filter((pl.col("brier_score") < pl.col("brier_ci_lower")) | (pl.col("brier_score") > pl.col("brier_ci_upper"))).is_empty(),
        "Brier estimate lies outside its confidence interval",
    )

    primary_ids = {analysis["primary_model_id"] for analysis in protocol["analyses"]}
    primary = (
        performance.filter(pl.col("model_id").is_in(sorted(primary_ids)))
        .select(
            "analysis_id", "analysis", "outcome", "availability_set", "model_id", "model", "n", "events", "prevalence",
            "mean_predicted_risk", "auroc", "auroc_ci_lower", "auroc_ci_upper", "average_precision", "brier_score",
            "brier_ci_lower", "brier_ci_upper", "calibration_intercept", "calibration_slope",
        )
        .sort("analysis_id")
    )
    require(primary.height == 7, "expected seven primary-model rows")

    full_performance = performance.select(
        "analysis_id", "analysis", "outcome", "availability_set", "model_id", "model", "n", "events", "prevalence",
        "auroc", "auroc_ci_lower", "auroc_ci_upper", "average_precision", "brier_score", "brier_ci_lower", "brier_ci_upper",
        "log_loss", "calibration_intercept", "calibration_slope",
    ).sort("analysis_id", "model")

    family_long = differences.filter(pl.col("comparison") == "model_family_vs_logistic")
    family_auc = family_long.filter(pl.col("metric") == "auroc_difference_a_minus_b").select(
        "analysis_id", "model_a", "model_b", pl.col("estimate").alias("auroc_difference"),
        pl.col("lower").alias("auroc_difference_lower"), pl.col("upper").alias("auroc_difference_upper")
    )
    family_brier = family_long.filter(pl.col("metric") == "brier_difference_a_minus_b").select(
        "analysis_id", "model_a", "model_b", pl.col("estimate").alias("brier_difference"),
        pl.col("lower").alias("brier_difference_lower"), pl.col("upper").alias("brier_difference_upper")
    )
    model_lookup = performance.select("model_id", "model").unique().rename({"model_id": "model_a", "model": "model_a_label"})
    family_comparisons = (
        family_auc.join(family_brier, on=["analysis_id", "model_a", "model_b"])
        .join(model_lookup, on="model_a")
        .with_columns(pl.col("analysis_id").replace_strict(ANALYSIS_LABELS).alias("analysis"))
        .select(
            "analysis_id", "analysis", "model_a", "model_a_label", "model_b", "auroc_difference", "auroc_difference_lower",
            "auroc_difference_upper", "brier_difference", "brier_difference_lower", "brier_difference_upper",
        )
        .sort("analysis_id", "model_a_label")
    )
    require(family_comparisons.height == 14, "expected 14 model-family comparison rows")

    availability_long = differences.filter(pl.col("comparison") == "availability_set_primary_models")
    availability_auc = availability_long.filter(pl.col("metric") == "auroc_difference_a_minus_b").select(
        "analysis_id", "model_a", "model_b", pl.col("estimate").alias("auroc_difference"),
        pl.col("lower").alias("auroc_difference_lower"), pl.col("upper").alias("auroc_difference_upper")
    )
    availability_brier = availability_long.filter(pl.col("metric") == "brier_difference_a_minus_b").select(
        "analysis_id", "model_a", "model_b", pl.col("estimate").alias("brier_difference"),
        pl.col("lower").alias("brier_difference_lower"), pl.col("upper").alias("brier_difference_upper")
    )
    availability = availability_auc.join(availability_brier, on=["analysis_id", "model_a", "model_b"])
    availability = availability.with_columns(
        pl.when(pl.col("model_a").str.contains("extended"))
        .then(pl.lit("Extended pregnancy vs prenatal"))
        .when(pl.col("model_a").str.contains("retrospective") & pl.col("model_b").str.contains("prenatal"))
        .then(pl.lit("Retrospective vs prenatal"))
        .otherwise(pl.lit("Retrospective vs extended pregnancy"))
        .alias("comparison_label"),
        pl.when(pl.col("analysis_id").str.starts_with("ptb"))
        .then(pl.lit("PTB"))
        .otherwise(pl.lit("LBW"))
        .alias("outcome_label"),
    ).select(
        "outcome_label", "comparison_label", "model_a", "model_b", "auroc_difference", "auroc_difference_lower",
        "auroc_difference_upper", "brier_difference", "brier_difference_lower", "brier_difference_upper",
    ).sort("outcome_label", "comparison_label")
    require(availability.height == 6, "expected six availability comparison rows")

    threshold_table = (
        thresholds.with_columns(pl.col("analysis_id").replace_strict(ANALYSIS_LABELS).alias("analysis"))
        .select(
            "analysis_id", "analysis", "model_id", "threshold", "n", "true_positive", "false_positive", "true_negative",
            "false_negative", "selection_rate", "sensitivity", "false_negative_rate", "specificity",
            "positive_predictive_value", "negative_predictive_value", "f1_score",
        )
        .sort("analysis_id")
    )
    require(threshold_table.height == 7, "expected seven threshold rows")
    require(set(threshold_table["model_id"].to_list()) == primary_ids, "threshold rows do not use primary models")

    selection_primary = selection.filter(pl.col("model_id").is_in(sorted(primary_ids))).select(
        "analysis_id", "model_id", "auroc_2023", "average_precision_2023", "brier_score_2023", "log_loss_2023"
    )
    temporal = (
        primary.join(selection_primary, on=["analysis_id", "model_id"])
        .with_columns(
            (pl.col("auroc") - pl.col("auroc_2023")).alias("auroc_change_2024_minus_2023"),
            (pl.col("average_precision") - pl.col("average_precision_2023")).alias("average_precision_change_2024_minus_2023"),
            (pl.col("brier_score") - pl.col("brier_score_2023")).alias("brier_change_2024_minus_2023"),
            (pl.col("log_loss").fill_null(0) if "log_loss" in primary.columns else pl.lit(0)).alias("unused"),
        )
        .drop("unused")
        .select(
            "analysis_id", "analysis", "model_id", "auroc_2023", pl.col("auroc").alias("auroc_2024"),
            "auroc_change_2024_minus_2023", "average_precision_2023", pl.col("average_precision").alias("average_precision_2024"),
            "average_precision_change_2024_minus_2023", "brier_score_2023", pl.col("brier_score").alias("brier_score_2024"),
            "brier_change_2024_minus_2023", "calibration_intercept", "calibration_slope",
        )
        .sort("analysis_id")
    )
    require(temporal.height == 7, "expected seven temporal-stability rows")

    sensitivity_ids = [
        "ptb_prenatal__logistic_l2",
        "ptb_prenatal__spline_logistic_sensitivity",
        "lbw_prenatal__histogram_gradient_boosting",
        "lbw_term_prenatal_sensitivity__histogram_gradient_boosting",
    ]
    sensitivity = (
        full_performance.filter(pl.col("model_id").is_in(sensitivity_ids))
        .with_columns(
            pl.when(pl.col("model_id").str.contains("ptb_prenatal"))
            .then(pl.lit("PTB functional-form sensitivity"))
            .otherwise(pl.lit("LBW cohort-definition sensitivity"))
            .alias("sensitivity_group")
        )
        .select(
            "sensitivity_group", "analysis", "model", "n", "events", "prevalence", "auroc", "auroc_ci_lower",
            "auroc_ci_upper", "average_precision", "brier_score", "calibration_intercept", "calibration_slope",
        )
        .sort("sensitivity_group", "analysis", "model")
    )
    require(sensitivity.height == 4, "expected four sensitivity rows")

    analyses_rows = []
    for analysis in matrix["analyses"]:
        analyses_rows.append(
            {
                "analysis_id": analysis["analysis_id"],
                "analysis": ANALYSIS_LABELS[analysis["analysis_id"]],
                "outcome": analysis["outcome"].upper(),
                "cohort_filter": analysis["cohort_filter"],
                "availability_set": FEATURE_LABELS[analysis["feature_set"]],
                "role": analysis["role"],
                "model_families": "; ".join(MODEL_LABELS[family] for family in analysis["model_families"]),
                "primary_model": "Histogram gradient boosting",
            }
        )
    analysis_specification = pl.DataFrame(analyses_rows).sort("analysis_id")

    specs = matrix["model_specifications"]
    model_specification = pl.DataFrame(
        [
            {
                "model": "Regularised logistic regression",
                "role": "Transparent binary-outcome baseline",
                "candidate_specification": "L2 regularisation; C in {0.001, 0.01, 0.1, 1.0}",
                "selection_rule": specs["logistic_l2"]["selection_metric"],
                "interpretability": "Standardised coefficients; spline sensitivity for prenatal PTB",
            },
            {
                "model": "Spline logistic sensitivity",
                "role": "Tests nonlinear maternal-age and BMI terms in the prenatal PTB baseline",
                "candidate_specification": "Prespecified spline transformation with L2 logistic regression",
                "selection_rule": "Sensitivity analysis; not a separate primary model family",
                "interpretability": "Coefficient/function-scale comparison with the linear baseline",
            },
            {
                "model": "Histogram gradient boosting",
                "role": "Primary nonlinear model",
                "candidate_specification": "Learning rate {0.05, 0.10}; leaves {15, 31}; min leaf 500; L2=1; max iterations 1600",
                "selection_rule": specs["histogram_gradient_boosting"]["selection_metric"],
                "interpretability": "Post-freeze permutation importance and ALE; no causal interpretation",
            },
            {
                "model": "Explainable Boosting Machine",
                "role": "Interpretable nonlinear main-effects comparator",
                "candidate_specification": "Interactions=0; bins=256; outer bags=4; learning rate=0.03; rounds=5000; early stop=50; min leaf=500",
                "selection_rule": "Single prespecified model",
                "interpretability": "Term importance and visualisable feature functions",
            },
        ]
    )

    tables: dict[str, pl.DataFrame] = {
        "analysis_specification": analysis_specification,
        "model_specification": model_specification,
        "primary_performance_2024": primary,
        "full_model_performance_2024": full_performance,
        "model_family_differences_2024": family_comparisons,
        "availability_differences_2024": availability,
        "temporal_stability_2023_2024": temporal,
        "threshold_performance_2024": threshold_table,
        "sensitivity_analyses_2024": sensitivity,
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
    csv_paths: dict[str, Path] = {}
    for name, frame in tables.items():
        path = OUTPUT_DIR / f"{name}.csv"
        frame.write_csv(path)
        csv_paths[name] = path

    primary_latex_rows = [
        {
            "analysis": row["analysis"],
            "n": f"{row['n']:,}",
            "events": f"{row['events']:,}",
            "auroc_ci": interval_text(row["auroc"], row["auroc_ci_lower"], row["auroc_ci_upper"]),
            "ap": f"{row['average_precision']:.3f}",
            "brier": f"{row['brier_score']:.4f}",
            "calibration": f"{row['calibration_intercept']:.3f} / {row['calibration_slope']:.3f}",
        }
        for row in primary.to_dicts()
    ]
    write_latex_table(
        OUTPUT_DIR / "primary_performance_2024.tex",
        "Locked 2024 performance of the primary histogram-gradient-boosting models",
        "tab:primary-performance-2024",
        [("analysis", "Analysis"), ("n", "n"), ("events", "Events"), ("auroc_ci", "AUROC (95% CI)"), ("ap", "Average precision"), ("brier", "Brier score"), ("calibration", "Calibration intercept / slope")],
        primary_latex_rows,
        notes="Models were trained on 2022, selected/calibrated on 2023 and evaluated once on 2024. Retrospective benchmarks are not antenatal models.",
    )

    family_latex_rows = [
        {
            "analysis": row["analysis"],
            "model": row["model_a_label"],
            "auc": interval_text(row["auroc_difference"], row["auroc_difference_lower"], row["auroc_difference_upper"], 4),
            "brier": interval_text(row["brier_difference"], row["brier_difference_lower"], row["brier_difference_upper"], 5),
        }
        for row in family_comparisons.to_dicts()
    ]
    write_latex_table(
        OUTPUT_DIR / "model_family_differences_2024.tex",
        "Paired 2024 model-family differences relative to regularised logistic regression",
        "tab:model-family-differences-2024",
        [("analysis", "Analysis"), ("model", "Model A"), ("auc", "AUROC difference (95% CI)"), ("brier", "Brier difference (95% CI)")],
        family_latex_rows,
        notes="Differences are Model A minus logistic regression. Positive AUROC and negative Brier differences favour Model A.",
    )

    availability_latex_rows = [
        {
            "outcome": row["outcome_label"],
            "comparison": row["comparison_label"],
            "auc": interval_text(row["auroc_difference"], row["auroc_difference_lower"], row["auroc_difference_upper"], 4),
            "brier": interval_text(row["brier_difference"], row["brier_difference_lower"], row["brier_difference_upper"], 5),
        }
        for row in availability.to_dicts()
    ]
    write_latex_table(
        OUTPUT_DIR / "availability_differences_2024.tex",
        "Paired 2024 differences between predictor-availability sets",
        "tab:availability-differences-2024",
        [("outcome", "Outcome"), ("comparison", "Comparison"), ("auc", "AUROC difference (95% CI)"), ("brier", "Brier difference (95% CI)")],
        availability_latex_rows,
        notes="Comparisons use the primary HGB model for each availability set. Positive AUROC and negative Brier differences favour the later-information set. Retrospective results are benchmarks only.",
    )

    threshold_latex_rows = [
        {
            "analysis": row["analysis"],
            "threshold": f"{row['threshold']:.4f}",
            "selected": f"{100 * row['selection_rate']:.1f}",
            "sensitivity": f"{100 * row['sensitivity']:.1f}",
            "specificity": f"{100 * row['specificity']:.1f}",
            "ppv": f"{100 * row['positive_predictive_value']:.1f}",
            "fnr": f"{100 * row['false_negative_rate']:.1f}",
            "f1": f"{row['f1_score']:.3f}",
        }
        for row in threshold_table.to_dicts()
    ]
    write_latex_table(
        OUTPUT_DIR / "threshold_performance_2024.tex",
        "Locked 2024 performance at thresholds fixed in 2023",
        "tab:threshold-performance-2024",
        [("analysis", "Analysis"), ("threshold", "Threshold"), ("selected", "Selected (percent)"), ("sensitivity", "Sensitivity (percent)"), ("specificity", "Specificity (percent)"), ("ppv", "PPV (percent)"), ("fnr", "FNR (percent)"), ("f1", "F1")],
        threshold_latex_rows,
        notes="Each threshold was the higher empirical 90th percentile of calibrated 2023 primary-model risk and was applied unchanged to 2024.",
    )

    temporal_latex_rows = [
        {
            "analysis": row["analysis"],
            "auc23": f"{row['auroc_2023']:.3f}",
            "auc24": f"{row['auroc_2024']:.3f}",
            "auc_change": f"{row['auroc_change_2024_minus_2023']:+.4f}",
            "brier23": f"{row['brier_score_2023']:.4f}",
            "brier24": f"{row['brier_score_2024']:.4f}",
            "brier_change": f"{row['brier_change_2024_minus_2023']:+.5f}",
        }
        for row in temporal.to_dicts()
    ]
    write_latex_table(
        OUTPUT_DIR / "temporal_stability_2023_2024.tex",
        "Temporal stability of the primary models from 2023 to 2024",
        "tab:temporal-stability",
        [("analysis", "Analysis"), ("auc23", "AUROC 2023"), ("auc24", "AUROC 2024"), ("auc_change", "Change"), ("brier23", "Brier 2023"), ("brier24", "Brier 2024"), ("brier_change", "Change")],
        temporal_latex_rows,
        notes="2023 was the selection/calibration cohort; 2024 was the locked final test cohort. Change is 2024 minus 2023.",
    )

    sensitivity_latex_rows = [
        {
            "group": row["sensitivity_group"],
            "analysis": row["analysis"],
            "model": row["model"],
            "n": f"{row['n']:,}",
            "auroc": interval_text(row["auroc"], row["auroc_ci_lower"], row["auroc_ci_upper"]),
            "ap": f"{row['average_precision']:.3f}",
            "brier": f"{row['brier_score']:.4f}",
        }
        for row in sensitivity.to_dicts()
    ]
    write_latex_table(
        OUTPUT_DIR / "sensitivity_analyses_2024.tex",
        "Completed prespecified sensitivity analyses in the locked 2024 cohort",
        "tab:sensitivity-analyses-2024",
        [("group", "Sensitivity"), ("analysis", "Analysis"), ("model", "Model"), ("n", "n"), ("auroc", "AUROC (95% CI)"), ("ap", "Average precision"), ("brier", "Brier score")],
        sensitivity_latex_rows,
        notes="The spline analysis tests nonlinear functional form for prenatal PTB. The term-birth LBW analysis separates growth-related LBW from LBW associated with prematurity.",
    )

    model_latex_rows = [
        {key: row[key] for key in ("model", "role", "candidate_specification", "selection_rule")}
        for row in model_specification.to_dicts()
    ]
    write_latex_table(
        OUTPUT_DIR / "model_specification.tex",
        "Frozen model-family specification and analytical role",
        "tab:model-specification",
        [("model", "Model"), ("role", "Role"), ("candidate_specification", "Frozen candidate specification"), ("selection_rule", "Selection rule")],
        model_latex_rows,
        notes="All tuning and selection decisions were completed before the 2024 outcomes were examined.",
    )

    output_paths = sorted(OUTPUT_DIR.glob("*.csv")) + sorted(OUTPUT_DIR.glob("*.tex"))
    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "PASS",
        "reporting_only": True,
        "model_calibration_or_threshold_change_performed": False,
        "locked_test_year": 2024,
        "source_hashes": {
            str(path.relative_to(ROOT)): sha256(path)
            for path in [
                PROTOCOL_PATH,
                MATRIX_PATH,
                FEATURE_PATH,
                SELECTION_PATH,
                LOCKED_DIR / "overall_metrics.csv",
                LOCKED_DIR / "confidence_intervals.csv",
                LOCKED_DIR / "paired_model_differences.csv",
                LOCKED_DIR / "threshold_metrics.csv",
                LOCKED_DIR / "run_manifest.json",
            ]
        },
        "checks": {
            "locked_run_and_no_refit_flags_passed": True,
            "all_21_fitted_models_retained": True,
            "all_7_primary_models_identified_from_frozen_protocol": True,
            "confidence_interval_joins_and_bounds_passed": True,
            "threshold_rows_use_frozen_primary_models": True,
            "paired_model_family_comparison_count": family_comparisons.height,
            "paired_availability_comparison_count": availability.height,
            "temporal_stability_analysis_count": temporal.height,
            "completed_sensitivity_row_count": sensitivity.height,
        },
        "outputs": {
            str(path.relative_to(ROOT)): sha256(path)
            for path in output_paths
        },
    }
    manifest_path = OUTPUT_DIR / "thesis_tables_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(manifest_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

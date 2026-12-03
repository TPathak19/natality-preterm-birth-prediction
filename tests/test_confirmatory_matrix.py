import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def matrix() -> dict:
    return json.loads((ROOT / "config" / "confirmatory_analysis_matrix.json").read_text())


def test_confirmatory_matrix_covers_proposal_scope() -> None:
    cfg = matrix()
    analyses = {item["analysis_id"]: item for item in cfg["analyses"]}
    assert {
        "ptb_prenatal",
        "ptb_extended",
        "ptb_retrospective",
        "lbw_prenatal",
        "lbw_extended",
        "lbw_retrospective",
        "lbw_term_prenatal_sensitivity",
    } == set(analyses)
    assert cfg["locked_test_year"] == 2024
    assert cfg["frozen_before_2024"] is True


def test_main_analyses_include_proposal_model_families() -> None:
    for analysis in matrix()["analyses"]:
        families = set(analysis["model_families"])
        assert "logistic_l2" in families
        assert "histogram_gradient_boosting" in families
        if "term" not in analysis["analysis_id"]:
            assert "explainable_boosting_machine" in families


def test_retrospective_models_are_not_labelled_antenatal() -> None:
    for analysis in matrix()["analyses"]:
        if analysis["feature_set"] == "retrospective_benchmark":
            assert "not an antenatal model" in analysis["role"]

from src.analysis.descriptive_analysis import (
    cohort_flow_rows,
    cohort_summary_row,
    quality_control_row,
)


def sample_qa() -> dict:
    return {
        "year": 2024,
        "ptb_prevalence": 0.1,
        "lbw_prevalence": 0.08,
        "source_sha256": "source",
        "registry_sha256": "registry",
        "counts": {
            "total_records": 1000,
            "us_resident_records": 980,
            "singleton_us_resident_records": 900,
            "ptb_eligible_records": 890,
            "ptb_cases": 89,
            "lbw_eligible_records": 875,
            "lbw_cases": 70,
            "both_outcomes_valid": 865,
            "excluded_non_us_resident": 20,
            "excluded_multiple_birth": 80,
            "written_records": 900,
        },
    }


def test_cohort_flow_reconciles_each_outcome() -> None:
    rows = cohort_flow_rows(sample_qa())

    assert len(rows) == 8
    assert [row["included_n"] for row in rows[:4]] == [1000, 980, 900, 890]
    assert [row["excluded_from_previous_n"] for row in rows[:4]] == [None, 20, 80, 10]
    assert [row["included_n"] for row in rows[4:]] == [1000, 980, 900, 875]


def test_cohort_summary_keeps_ptb_and_lbw_denominators_separate() -> None:
    row = cohort_summary_row(sample_qa())

    assert row["ptb_eligible_records"] == 890
    assert row["lbw_eligible_records"] == 875
    assert row["ptb_prevalence"] == 0.1
    assert row["lbw_prevalence"] == 0.08


def test_quality_control_defaults_absent_mismatch_counts_to_zero() -> None:
    row = quality_control_row(sample_qa())

    assert row["written_records"] == 900
    assert row["short_records"] == 0
    assert row["birth_year_mismatch"] == 0
    assert row["ptb_recode_mismatch"] == 0
    assert row["birthweight_recode_mismatch"] == 0

from src.modeling.locked_confirmatory_evaluation import rows_to_frame


def test_rows_to_frame_handles_late_subgroup_suppression_reason() -> None:
    rows = [
        {"analysis_id": f"analysis_{i}", "suppression_reason": None}
        for i in range(101)
    ]
    rows.append(
        {
            "analysis_id": "analysis_suppressed",
            "suppression_reason": "Below frozen minimum cell-size rule",
        }
    )

    frame = rows_to_frame(rows)

    assert frame["suppression_reason"][-1] == "Below frozen minimum cell-size rule"

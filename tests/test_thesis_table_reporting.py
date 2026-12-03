from src.reporting.build_thesis_tables import interval_text, latex_escape


def test_interval_text_uses_fixed_precision_and_direction_words() -> None:
    assert interval_text(0.64851, 0.64745, 0.64957) == "0.649 (0.647 to 0.650)"


def test_latex_escape_handles_table_sensitive_characters() -> None:
    escaped = latex_escape("PTB_2024 & 95%")

    assert escaped == r"PTB\_2024 \& 95\%"

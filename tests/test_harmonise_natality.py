from src.data.harmonise_natality import (
    expected_birthweight_recode,
    interpregnancy,
    reporting_flag,
    transform_record,
    yes_no,
)


def test_binary_decoders_keep_unknown_missing() -> None:
    assert yes_no("Y") is True
    assert yes_no("N") is False
    assert yes_no("U") is None
    assert reporting_flag("1") is True
    assert reporting_flag("0") is False
    assert reporting_flag("") is None


def test_interpregnancy_status_is_not_collapsed() -> None:
    assert interpregnancy("024") == (24, "Previous pregnancy")
    assert interpregnancy("888") == (None, "No previous pregnancy")
    assert interpregnancy("999") == (None, "Unknown or not stated")
    assert interpregnancy("002") == (None, "Plural delivery / 0-3 months")


def test_birthweight_recode_boundaries() -> None:
    assert expected_birthweight_recode(499) == "01"
    assert expected_birthweight_recode(500) == "02"
    assert expected_birthweight_recode(2499) == "05"
    assert expected_birthweight_recode(2500) == "06"
    assert expected_birthweight_recode(8165) == "11"
    assert expected_birthweight_recode(None) is None


def test_outcomes_are_derived_from_detail_fields() -> None:
    raw = {
        "DOB_YY": "2022",
        "DOB_MM": "01",
        "MAGER": "30",
        "MAGER9": "5",
        "RESTATUS": "1",
        "MRACE6": "1",
        "MHISP_R": "0",
        "MRACEHISP": "1",
        "DMAR": "1",
        "MEDUC": "6",
        "F_MEDUC": "1",
        "LBO_REC": "2",
        "TBO_REC": "2",
        "ILP_R": "024",
        "PRECARE": "02",
        "PREVIS": "12",
        "WIC": "N",
        "F_WIC": "1",
        "CIG_REC": "N",
        "F_TOBACO": "1",
        "BMI": "24.5",
        "BMI_R": "2",
        "F_M_HT": "1",
        "WTGAIN": "30",
        "F_WTGAIN": "1",
        "RF_PDIAB": "N",
        "RF_GDIAB": "N",
        "RF_PHYPE": "N",
        "RF_GHYPE": "N",
        "RF_PPTERM": "N",
        "F_RF_PDIAB": "1",
        "F_RF_GDIAB": "1",
        "F_RF_PHYPER": "1",
        "F_RF_GHYPER": "1",
        "F_RF_PPB": "1",
        "LD_INDL": "N",
        "F_LD_INDL": "1",
        "ME_PRES": "1",
        "F_ME_PRES": "1",
        "RDMETH_REC": "1",
        "F_DMETH_REC": "1",
        "PAY_REC": "2",
        "F_PAY_REC": "1",
        "SEX": "F",
        "OEGest_Comb": "36",
        "DBWT": "2400",
    }
    row = transform_record(raw, row_number=1, expected_year=2022)
    assert row["ptb"] is True
    assert row["lbw"] is True
    assert row["interpregnancy_interval_months"] == 24
    assert row["prepregnancy_bmi"] == 24.5


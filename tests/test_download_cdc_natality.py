import hashlib

import pytest

from scripts.download_cdc_natality import build_downloads, parse_args, validate_download


def test_parse_args_selects_years_and_destination(tmp_path) -> None:
    args = parse_args(
        ["--year", "2022", "--year", "2023", "--destination", str(tmp_path)]
    )
    assert args.year == [2022, 2023]
    assert args.destination == tmp_path


def test_build_downloads_requires_frozen_registry_entry(tmp_path) -> None:
    with pytest.raises(ValueError, match="No frozen checksum"):
        build_downloads((2022,), tmp_path, {"files": {}})


def test_validate_download_accepts_matching_file(tmp_path) -> None:
    path = tmp_path / "guide.pdf"
    content = b"test public guide"
    path.write_bytes(content)
    expected = {
        "bytes": len(content),
        "sha256": hashlib.sha256(content).hexdigest(),
    }
    record = validate_download(path, "https://example.test/guide.pdf", expected)
    assert record["sha256"] == expected["sha256"]
    assert record["archive_members"] == []


def test_validate_download_rejects_checksum_mismatch(tmp_path) -> None:
    path = tmp_path / "guide.pdf"
    path.write_bytes(b"unexpected")
    expected = {"bytes": len(b"unexpected"), "sha256": "0" * 64}
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        validate_download(path, "https://example.test/guide.pdf", expected)

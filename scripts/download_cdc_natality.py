#!/usr/bin/env python3
"""Download and validate CDC/NCHS natality public-use files."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import ssl
import urllib.request
import zipfile
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import certifi


BASE_DATA = "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Datasets/DVS/natality"
BASE_DOCS = "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Dataset_Documentation/DVS/natality"
YEARS = (2022, 2023, 2024)
PARTS = 8
DEFAULT_DESTINATION = Path("data/raw/cdc_natality")
DEFAULT_CHECKSUMS = Path(__file__).resolve().parents[1] / "config" / "cdc_natality_checksums.json"
SSL_CONTEXT = ssl.create_default_context(cafile=certifi.where())


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--year",
        type=int,
        action="append",
        choices=YEARS,
        help="Year to download; repeat for multiple years (default: all years)",
    )
    parser.add_argument("--destination", type=Path, default=DEFAULT_DESTINATION)
    parser.add_argument("--checksums", type=Path, default=DEFAULT_CHECKSUMS)
    return parser.parse_args(argv)


def load_checksum_registry(path: Path) -> dict[str, Any]:
    registry = json.loads(path.read_text())
    if registry.get("version") != 1 or not isinstance(registry.get("files"), dict):
        raise ValueError(f"Unsupported checksum registry: {path}")
    return registry


def build_downloads(
    years: Sequence[int], destination: Path, registry: dict[str, Any]
) -> list[tuple[str, Path, dict[str, Any]]]:
    downloads = []
    for year in years:
        for url, name in (
            (f"{BASE_DATA}/Nat{year}us.zip", f"Nat{year}us.zip"),
            (f"{BASE_DOCS}/UserGuide{year}.pdf", f"UserGuide{year}.pdf"),
        ):
            expected = registry["files"].get(name)
            if expected is None:
                raise ValueError(f"No frozen checksum for {name}")
            if expected.get("url") != url:
                raise ValueError(f"Registry URL mismatch for {name}")
            downloads.append((url, destination / name, expected))
    return downloads


def remote_size(url: str) -> int:
    request = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(request, timeout=60, context=SSL_CONTEXT) as response:
        return int(response.headers["Content-Length"])


def download_range(url: str, path: Path, start: int, end: int) -> None:
    expected = end - start + 1
    if path.exists() and path.stat().st_size == expected:
        return
    request = urllib.request.Request(url, headers={"Range": f"bytes={start}-{end}"})
    with urllib.request.urlopen(request, timeout=180, context=SSL_CONTEXT) as response, path.open("wb") as stream:
        if response.status != 206:
            raise RuntimeError(f"Server ignored byte range for {url}")
        while block := response.read(1024 * 1024):
            stream.write(block)
    if path.stat().st_size != expected:
        raise RuntimeError(f"Incomplete part {path}: expected {expected} bytes")


def download_file(url: str, destination: Path, expected_bytes: int) -> None:
    size = remote_size(url)
    if size != expected_bytes:
        raise RuntimeError(f"Remote size mismatch for {url}: expected {expected_bytes}, got {size}")
    if destination.exists() and destination.stat().st_size == size:
        return
    part_dir = destination.with_suffix(destination.suffix + ".parts")
    part_dir.mkdir(parents=True, exist_ok=True)
    ranges = []
    for index in range(PARTS):
        start = index * size // PARTS
        end = ((index + 1) * size // PARTS) - 1
        ranges.append((url, part_dir / f"part-{index:02d}", start, end))
    with concurrent.futures.ThreadPoolExecutor(max_workers=PARTS) as pool:
        list(pool.map(lambda args: download_range(*args), ranges))
    temporary = destination.with_suffix(destination.suffix + ".assembling")
    with temporary.open("wb") as output:
        for _, part, _, _ in ranges:
            with part.open("rb") as source:
                while block := source.read(1024 * 1024):
                    output.write(block)
    if temporary.stat().st_size != size:
        raise RuntimeError(f"Assembled size mismatch for {destination}")
    temporary.replace(destination)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def validate_download(path: Path, url: str, expected: dict[str, Any]) -> dict[str, Any]:
    actual_bytes = path.stat().st_size
    actual_sha256 = sha256(path)
    if actual_bytes != expected["bytes"]:
        raise RuntimeError(
            f"File size mismatch for {path}: expected {expected['bytes']}, got {actual_bytes}"
        )
    if actual_sha256 != expected["sha256"]:
        raise RuntimeError(
            f"SHA-256 mismatch for {path}: expected {expected['sha256']}, got {actual_sha256}"
        )

    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as archive:
            bad_member = archive.testzip()
            members = archive.namelist()
        if bad_member:
            raise RuntimeError(f"Corrupt ZIP member in {path}: {bad_member}")
    else:
        members = []

    return {
        "name": path.name,
        "url": url,
        "bytes": actual_bytes,
        "sha256": actual_sha256,
        "archive_members": members,
    }


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    years = tuple(dict.fromkeys(args.year or YEARS))
    registry = load_checksum_registry(args.checksums)
    downloads = build_downloads(years, args.destination, registry)
    args.destination.mkdir(parents=True, exist_ok=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(downloads)) as pool:
        list(
            pool.map(
                lambda item: download_file(item[0], item[1], int(item[2]["bytes"])),
                downloads,
            )
        )

    manifest = {
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "CDC/NCHS Vital Statistics Online Data Portal",
        "checksum_registry_version": registry["version"],
        "files": [],
    }
    for url, path, expected in downloads:
        manifest["files"].append(validate_download(path, url, expected))
    (args.destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Download and validate CDC/NCHS natality public-use files."""

from __future__ import annotations

import concurrent.futures
import hashlib
import json
import ssl
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path


BASE_DATA = "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Datasets/DVS/natality"
BASE_DOCS = "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Dataset_Documentation/DVS/natality"
YEARS = (2022, 2023, 2024)
PARTS = 8
DEST = Path("data/raw/cdc_natality")
SSL_CONTEXT = ssl.create_default_context(cafile="/etc/ssl/cert.pem")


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


def download_file(url: str, destination: Path) -> None:
    size = remote_size(url)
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


def main() -> None:
    DEST.mkdir(parents=True, exist_ok=True)
    downloads = []
    for year in YEARS:
        downloads.append((f"{BASE_DATA}/Nat{year}us.zip", DEST / f"Nat{year}us.zip"))
        downloads.append((f"{BASE_DOCS}/UserGuide{year}.pdf", DEST / f"UserGuide{year}.pdf"))
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(downloads)) as pool:
        list(pool.map(lambda args: download_file(*args), downloads))

    manifest = {
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "CDC/NCHS Vital Statistics Online Data Portal",
        "files": [],
    }
    for url, path in downloads:
        if path.suffix == ".zip":
            with zipfile.ZipFile(path) as archive:
                bad_member = archive.testzip()
                members = archive.namelist()
            if bad_member:
                raise RuntimeError(f"Corrupt ZIP member in {path}: {bad_member}")
        else:
            members = []
        manifest["files"].append(
            {
                "name": path.name,
                "url": url,
                "bytes": path.stat().st_size,
                "sha256": sha256(path),
                "archive_members": members,
            }
        )
    (DEST / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()

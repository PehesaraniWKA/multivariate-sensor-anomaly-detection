#!/usr/bin/env python3
"""Download the official public MetroPT-3 CSV archive for local reproduction."""

from __future__ import annotations

import argparse
import hashlib
import io
import zipfile
from pathlib import Path
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]
OFFICIAL_URL = "https://archive.ics.uci.edu/static/public/791/metropt+3+dataset.zip"
EXPECTED_CSV = "MetroPT3(AirCompressor).csv"
EXPECTED_SHA256 = "db30ccb4ea402e3c8bf2c99db06e288d4f2a772f6928f9dbe26a920d69793e24"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output-dir",
        default=str(ROOT / "data" / "raw"),
    )
    args = parser.parse_args()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / EXPECTED_CSV
    if destination.is_file():
        actual = sha256(destination)
        print(f"Raw CSV already exists: {destination}")
        print(f"SHA-256: {actual}")
        if actual != EXPECTED_SHA256:
            raise RuntimeError(
                "Existing raw CSV checksum does not match the manifest; "
                "replace or restore the authorized original file."
            )
        return 0

    print(f"Downloading official UCI archive from {OFFICIAL_URL}")
    with urlopen(OFFICIAL_URL, timeout=60) as response:
        archive = response.read()
    with zipfile.ZipFile(io.BytesIO(archive)) as bundle:
        candidates = [
            name for name in bundle.namelist()
            if Path(name).name == EXPECTED_CSV
        ]
        if len(candidates) != 1:
            raise RuntimeError(
                "Official archive did not contain exactly one "
                f"{EXPECTED_CSV}; candidates={candidates}"
            )
        with bundle.open(candidates[0]) as source:
            destination.write_bytes(source.read())

    actual = sha256(destination)
    if actual != EXPECTED_SHA256:
        destination.unlink()
        raise RuntimeError(
            "Downloaded CSV checksum did not match the known manifest. "
            "The unverified file was removed."
        )
    print(f"Saved: {destination}")
    print(f"SHA-256: {actual}")
    print("Run scripts/verify_artifacts.py to compare the manifest.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

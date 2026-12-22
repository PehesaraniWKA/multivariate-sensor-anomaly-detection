#!/usr/bin/env python3
"""Verify required repository artifacts against ARTIFACT_MANIFEST.json."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest(root: Path) -> dict[str, Any]:
    path = root / "ARTIFACT_MANIFEST.json"
    if not path.is_file():
        raise FileNotFoundError(
            "ARTIFACT_MANIFEST.json is missing. A fresh checkout is incomplete "
            "or this audit artifact has not been regenerated."
        )
    return json.loads(path.read_text(encoding="utf-8"))


def verify_manifest(root: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    missing: list[dict[str, Any]] = []
    mismatched: list[dict[str, Any]] = []
    verified: list[dict[str, Any]] = []

    for entry in manifest["artifacts"]:
        path = (root / Path(str(entry["path"]))).resolve()
        if not path.is_relative_to(root.resolve()):
            mismatched.append({
                "path": entry["path"],
                "reason": "Artifact path escapes the repository.",
            })
            continue
        if not path.is_file():
            missing.append({
                "path": entry["path"],
                "required": entry["required"],
                "retrieval": entry["retrieval"],
            })
            continue
        actual = sha256(path)
        if entry.get("sha256") and actual != entry["sha256"]:
            mismatched.append({
                "path": entry["path"],
                "expected_sha256": entry["sha256"],
                "actual_sha256": actual,
            })
            continue
        verified.append({
            "path": entry["path"],
            "sha256": actual,
        })

    required_missing = [entry for entry in missing if entry["required"]]
    required_mismatch = [
        entry for entry in mismatched
        if any(
            artifact["path"] == entry["path"] and artifact["required"]
            for artifact in manifest["artifacts"]
        )
    ]
    return {
        "status": (
            "verified"
            if not required_missing and not required_mismatch
            else "failed"
        ),
        "verified_count": len(verified),
        "missing": missing,
        "mismatched": mismatched,
        "required_missing": required_missing,
        "required_mismatched": required_mismatch,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default=str(ROOT))
    parser.add_argument("--json", action="store_true", dest="as_json")
    args = parser.parse_args()

    root = Path(args.root).resolve()
    try:
        manifest = load_manifest(root)
        report = verify_manifest(root, manifest)
    except (OSError, json.JSONDecodeError, KeyError) as error:
        print(f"Artifact verification could not run: {error}", file=sys.stderr)
        return 2

    if args.as_json:
        print(json.dumps(report, indent=2))
    else:
        print(
            f"Artifact verification: {report['status']} "
            f"({report['verified_count']} verified)"
        )
        for entry in report["required_missing"]:
            print(
                f"Missing required artifact: {entry['path']}; "
                f"{entry['retrieval']}",
                file=sys.stderr,
            )
        for entry in report["required_mismatched"]:
            print(
                f"SHA-256 mismatch: {entry['path']}",
                file=sys.stderr,
            )
        for entry in report["missing"]:
            if not entry["required"]:
                print(
                    f"Optional artifact unavailable: {entry['path']}",
                    file=sys.stderr,
                )
    return 0 if report["status"] == "verified" else 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Batch-download ScanNet files for scene ids listed in a text file."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path
from typing import List

VALID_FILE_TYPES = [
    ".aggregation.json",
    ".sens",
    ".txt",
    "_vh_clean.ply",
    "_vh_clean_2.0.010000.segs.json",
    "_vh_clean_2.ply",
    "_vh_clean.segs.json",
    "_vh_clean.aggregation.json",
    "_vh_clean_2.labels.ply",
    "_2d-instance.zip",
    "_2d-instance-filt.zip",
    "_2d-label.zip",
    "_2d-label-filt.zip",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Download ScanNet data for all scene ids listed in a text file "
            "(one id per line)."
        )
    )
    parser.add_argument(
        "-o",
        "--out_dir",
        required=True,
        help="Output directory passed to download-scannetv2.py",
    )
    parser.add_argument(
        "--ids_file",
        default="../data/qa/scan_id.txt",
        help="Path to id list file (default: ../data/qa/scan_id.txt)",
    )
    parser.add_argument(
        "--type",
        dest="file_types",
        action="append",
        choices=VALID_FILE_TYPES,
        help=(
            "File type to download. Repeat this option for multiple types. "
            "If omitted, downloader default behavior is used."
        ),
    )
    parser.add_argument(
        "--skip_existing",
        action="store_true",
        help="Skip existing files when calling download-scannetv2.py",
    )
    parser.add_argument(
        "--v1",
        action="store_true",
        help="Pass --v1 to download-scannetv2.py",
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Print commands without executing them",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        help="Only process first N ids (0 means all)",
    )
    return parser.parse_args()


def load_ids(ids_file: Path) -> List[str]:
    if not ids_file.is_file():
        raise FileNotFoundError(f"ids file not found: {ids_file}")

    ids: List[str] = []
    with ids_file.open("r", encoding="utf-8") as f:
        for line in f:
            scene_id = line.strip()
            if not scene_id or scene_id.startswith("#"):
                continue
            ids.append(scene_id)

    # Keep order while removing duplicates.
    deduped_ids = list(dict.fromkeys(ids))
    return deduped_ids


def main() -> int:
    args = parse_args()
    script_dir = Path(__file__).resolve().parent
    downloader = script_dir / "download-scannetv2.py"
    ids_file = (script_dir / args.ids_file).resolve()

    if not downloader.is_file():
        print(f"ERROR: downloader not found: {downloader}")
        return 1

    try:
        scene_ids = load_ids(ids_file)
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        return 1

    if not scene_ids:
        print("No scene ids found in ids file.")
        return 0

    if args.limit > 0:
        scene_ids = scene_ids[: args.limit]

    print(f"Using ids file: {ids_file}")
    print(f"Total scene ids to process: {len(scene_ids)}")

    failures = 0
    for idx, scene_id in enumerate(scene_ids, start=1):
        requested_types = args.file_types if args.file_types else [None]

        for file_type in requested_types:
            cmd = [
                sys.executable,
                str(downloader),
                "-o",
                args.out_dir,
                "--id",
                scene_id,
            ]

            if args.v1:
                cmd.append("--v1")
            if args.skip_existing:
                cmd.append("--skip_existing")
            if file_type is not None:
                cmd.extend(["--type", file_type])

            type_label = file_type if file_type is not None else "<default>"
            print(f"[{idx}/{len(scene_ids)}] {scene_id} | type: {type_label}")
            print(" ".join(cmd))

            if args.dry_run:
                continue

            result = subprocess.run(cmd)
            if result.returncode != 0:
                failures += 1
                print(
                    "ERROR: scene "
                    f"{scene_id} (type {type_label}) failed with exit code {result.returncode}"
                )

    if failures:
        print(f"Finished with {failures} failures.")
        return 2

    print("All requested scene ids processed successfully.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

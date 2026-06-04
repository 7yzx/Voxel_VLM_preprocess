#!/usr/bin/env python3
"""Filter JSON samples by scene_name and save into data/scannet mirror paths."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable


def find_json_files(root: Path, subdirs: Iterable[str]) -> list[Path]:
    files: list[Path] = []
    for subdir in subdirs:
        src_dir = root / subdir
        if not src_dir.exists():
            print(f"[WARN] Source directory not found: {src_dir}")
            continue
        files.extend(sorted(src_dir.glob("*.json")))
    return files


def filter_records(input_path: Path, scene_name: str) -> list[dict]:
    with input_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError(f"Expected top-level list in {input_path}")

    filtered: list[dict] = []
    for item in data:
        if isinstance(item, dict) and item.get("scene_name") == scene_name:
            filtered.append(item)
    return filtered


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Filter records by scene_name from data/vsibench_train and "
            "data/vstibench_train, then write into data/scannet with mirrored paths."
        )
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path(__file__).resolve().parents[0],
        help="Path to VLM-3R root directory",
    )
    parser.add_argument(
        "--scene-name",
        default="scene0000_00",
        help="Scene name to keep",
    )
    args = parser.parse_args()

    subdirs = ("vsibench_train", "vstibench_train")
    src_root_dir = args.root / "data" / "vlm_3r_data"
    src_files = find_json_files(src_root_dir, subdirs)

    if not src_files:
        print("[INFO] No source JSON files found.")
        return

    output_root = args.root / "data" / "scannet"
    output_root.mkdir(parents=True, exist_ok=True)

    total_input = 0
    total_output = 0

    for src_file in src_files:
        subdir_name = src_file.parent.name
        dst_dir = output_root / subdir_name
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst_file = dst_dir / src_file.name

        filtered = filter_records(src_file, args.scene_name)

        with dst_file.open("w", encoding="utf-8") as f:
            json.dump(filtered, f, ensure_ascii=False, indent=2)
            f.write("\n")

        total_input += 1
        total_output += len(filtered)
        print(
            f"[OK] {src_file.relative_to(args.root)} -> "
            f"{dst_file.relative_to(args.root)} | kept: {len(filtered)}"
        )

    print(
        f"[DONE] Processed {total_input} files. "
        f"Total kept records with scene_name={args.scene_name}: {total_output}"
    )


if __name__ == "__main__":
    main()

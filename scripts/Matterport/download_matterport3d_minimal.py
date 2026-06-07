#!/usr/bin/env python3
"""Download only the minimal Matterport3D raw files needed by MP3D-EQA."""

import argparse
import gzip
import json
import os
import re
import shutil
import tempfile
import urllib.request
from pathlib import Path
from typing import Iterable, List, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_DIR = Path(__file__).resolve().parent
BASE_URL = "http://kaldir.vc.cit.tum.de/matterport/v1/scans"
DEFAULT_SCANS_FILE = SCRIPT_DIR / "mp_scans.txt"
REQUIRED_FILE_TYPES = [
    "region_segmentations",
    "undistorted_camera_parameters",
    "undistorted_color_images",
]
ALL_LIMIT = 999_999_999


def parse_csv_or_space(values: Iterable[str]) -> List[str]:
    parsed: List[str] = []
    for value in values:
        for item in value.split(","):
            item = item.strip()
            if item:
                parsed.append(item)
    return parsed


def load_json(path: Path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as f:
            return json.load(f)
    with path.open("r") as f:
        return json.load(f)


def annotation_path(eqa_root: Path, split: str) -> Optional[Path]:
    gz_path = eqa_root / split / f"{split}.json.gz"
    if gz_path.exists():
        return gz_path
    json_path = eqa_root / split / f"{split}.json"
    if json_path.exists():
        return json_path
    return None


def normalize_scene_id(value: str) -> str:
    scene_id = Path(value.strip()).stem
    if not re.fullmatch(r"[A-Za-z0-9]+", scene_id):
        raise ValueError(f"Invalid Matterport scene id: {value}")
    return scene_id


def scene_id_from_episode(value: str) -> str:
    return normalize_scene_id(value)


def load_episodes(eqa_root: Path, split: str) -> List[dict]:
    path = annotation_path(eqa_root, split)
    if path is None:
        raise FileNotFoundError(
            f"Missing MP3D-EQA {split} annotations: expected "
            f"{eqa_root / split / f'{split}.json.gz'} or {eqa_root / split / f'{split}.json'}"
        )
    data = load_json(path)
    if not isinstance(data, dict) or "episodes" not in data:
        raise ValueError(f"Unexpected MP3D-EQA annotation format: {path}")
    return data["episodes"]


def ordered_unique(values: Iterable[str]) -> List[str]:
    scene_ids: List[str] = []
    seen = set()
    for value in values:
        scene_id = normalize_scene_id(value)
        if scene_id not in seen:
            scene_ids.append(scene_id)
            seen.add(scene_id)
    return scene_ids


def ordered_unique_scene_ids(episodes: Iterable[dict]) -> List[str]:
    return ordered_unique(episode["scene_id"] for episode in episodes)


def load_scan_ids(path: Path) -> List[str]:
    if not path.exists():
        raise FileNotFoundError(f"Matterport scan list not found: {path}")
    lines = []
    with path.open("r") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                lines.append(line)
    return ordered_unique(lines)


def scan_dir(raw_root: Path, scene_id: str) -> Path:
    return raw_root / "v1" / "scans" / scene_id


def required_files(raw_root: Path, scene_id: str) -> List[Path]:
    root = scan_dir(raw_root, scene_id)
    return [root / f"{file_type}.zip" for file_type in REQUIRED_FILE_TYPES]


def missing_required_files(raw_root: Path, scene_id: str) -> List[Path]:
    return [path for path in required_files(raw_root, scene_id) if not path.exists()]


def download_file(url: str, out_file: Path, dry_run: bool) -> None:
    if out_file.exists():
        print(f"[skip] {out_file} already exists")
        return
    if dry_run:
        print(f"[dry-run] {url} -> {out_file}")
        return

    out_file.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=out_file.name + ".", suffix=".tmp", dir=str(out_file.parent))
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        print(f"[download] {url} -> {out_file}")
        urllib.request.urlretrieve(url, tmp_path)
        shutil.move(str(tmp_path), out_file)
    finally:
        if tmp_path.exists():
            tmp_path.unlink()


def choose_scene_ids(args: argparse.Namespace) -> List[str]:
    max_scenes = args.max_scenes
    if max_scenes is None:
        max_scenes = 2 if args.small else ALL_LIMIT

    if args.scene_id:
        return ordered_unique(parse_csv_or_space(args.scene_id))[:max_scenes]

    if args.scans_file:
        return load_scan_ids(args.scans_file)[:max_scenes]

    episodes: List[dict] = []
    for split in args.splits:
        episodes.extend(load_episodes(args.eqa_root, split))
    return ordered_unique_scene_ids(episodes)[:max_scenes]


def download_scene_minimal(args: argparse.Namespace, scene_id: str) -> None:
    missing = missing_required_files(args.matterport_root, scene_id)
    if not missing:
        print(f"OK: {scene_id} already has all required Matterport3D files")
        return

    print(f"\nScene: {scene_id}")
    for file_type in REQUIRED_FILE_TYPES:
        url = f"{BASE_URL}/{scene_id}/{file_type}.zip"
        out_file = scan_dir(args.matterport_root, scene_id) / f"{file_type}.zip"
        download_file(url, out_file, args.dry_run)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Download only raw Matterport3D zip files needed by MP3D-EQA. "
            "This script does not run preprocessing and does not write processed outputs."
        )
    )
    parser.add_argument("--small", action="store_true", help="Download only the first 2 scenes from the selected scene list.")
    parser.add_argument("--dry-run", action="store_true", help="Print downloads without writing files.")
    parser.add_argument("--matterport-root", type=Path, default=PROJECT_ROOT / "raw" / "Matterport")
    parser.add_argument("--scans-file", type=Path, default=DEFAULT_SCANS_FILE, help="Matterport scene id list. Defaults to scripts/Matterport/mp_scans.txt.")
    parser.add_argument("--eqa-root", type=Path, default=PROJECT_ROOT / "raw" / "eqa_mp3d_v1")
    parser.add_argument("--splits", nargs="+", default=["train", "val"], help="Space- or comma-separated EQA splits, used only when --scans-file is empty/disabled.")
    parser.add_argument("--scene-id", nargs="*", default=None, help="Optional explicit Matterport scene ids. Overrides --scans-file.")
    parser.add_argument("--max-scenes", type=int, default=None, help="Maximum number of scenes to download.")
    parser.add_argument(
        "--accept-matterport-tos",
        action="store_true",
        help="Confirm that you have Matterport3D access and have accepted its terms.",
    )
    args = parser.parse_args()
    args.splits = parse_csv_or_space(args.splits)

    scene_ids = choose_scene_ids(args)
    if not scene_ids:
        raise SystemExit("No Matterport scene ids selected.")

    print("Selected Matterport scenes: " + ", ".join(scene_ids))
    print("Required raw files: " + ", ".join(f"{file_type}.zip" for file_type in REQUIRED_FILE_TYPES))
    for scene_id in scene_ids:
        download_scene_minimal(args, scene_id)
    print("\nDone: Matterport3D raw download only")


if __name__ == "__main__":
    main()

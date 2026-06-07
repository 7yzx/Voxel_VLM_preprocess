#!/usr/bin/env python3
"""Matterport3D_EQA handoff pipeline.

This script is intentionally a readable driver: it checks the expected raw layout,
optionally installs lightweight dependencies, then calls the existing
prepare_matterport3d_eqa_sample.py processor and verifier.
"""

import argparse
import importlib.util
import subprocess
import sys
from pathlib import Path
from typing import Iterable, List, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ALL_LIMIT = 999_999_999


def run_command(command: Sequence[str], dry_run: bool) -> None:
    print("\n$ " + " ".join(str(part) for part in command))
    if dry_run:
        return
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)


def parse_csv_or_space(values: Iterable[str]) -> List[str]:
    parsed: List[str] = []
    for value in values:
        for item in value.split(","):
            item = item.strip()
            if item:
                parsed.append(item)
    return parsed


def existing_any(paths: Sequence[Path]) -> bool:
    return any(path.exists() for path in paths)


def check_any(label: str, paths: Sequence[Path]) -> bool:
    if existing_any(paths):
        found = next(path for path in paths if path.exists())
        print(f"OK: {label}: {found}")
        return True
    print(f"MISSING: {label}")
    for path in paths:
        print(f"  expected: {path}")
    return False


def check_imports() -> List[str]:
    required = [("numpy", "numpy"), ("plyfile", "plyfile"), ("imageio", "imageio"), ("cv2", "opencv-python")]
    return [pip_name for import_name, pip_name in required if importlib.util.find_spec(import_name) is None]


def install_deps(args: argparse.Namespace) -> None:
    run_command([sys.executable, "-m", "pip", "install", "numpy", "plyfile", "imageio", "opencv-python"], args.dry_run)


def check_environment(args: argparse.Namespace) -> None:
    print("\n[1/4] Check Python environment")
    if args.install_deps:
        install_deps(args)
        return
    missing = check_imports()
    if missing:
        print("Missing Python packages: " + ", ".join(missing))
        print("Install with:")
        print("  python -m pip install numpy plyfile imageio opencv-python")
        if args.dry_run:
            print("Dry-run mode: continue without installed dependencies")
            return
        raise SystemExit(1)
    print("OK: Python dependencies are available")


def check_raw_layout(args: argparse.Namespace) -> None:
    print("\n[2/4] Check raw data layout")
    args.raw_root.mkdir(parents=True, exist_ok=True)
    args.output_root.parent.mkdir(parents=True, exist_ok=True)

    train_ok = check_any(
        "MP3D-EQA train annotations",
        [args.eqa_root / "train" / "train.json.gz", args.eqa_root / "train" / "train.json"],
    )
    val_ok = check_any(
        "MP3D-EQA val annotations",
        [args.eqa_root / "val" / "val.json.gz", args.eqa_root / "val" / "val.json"],
    )

    print("\nMatterport3D raw scan files should be placed like this:")
    print(f"  {args.matterport_root}/v1/scans/{{scene_id}}/region_segmentations.zip")
    print(f"  {args.matterport_root}/v1/scans/{{scene_id}}/undistorted_camera_parameters.zip")
    print(f"  {args.matterport_root}/v1/scans/{{scene_id}}/undistorted_color_images.zip")
    print("The processor will check selected scenes and list missing scan files.")

    if not (train_ok and val_ok):
        print("\nMP3D-EQA annotations must be placed manually under raw/eqa_mp3d_v1.")
        print("No local downloader for these annotations is included in this repository.")
        raise SystemExit(1)


def build_process_command(args: argparse.Namespace) -> List[str]:
    max_scenes = args.max_scenes
    max_episodes = args.max_episodes_per_split
    if args.small:
        max_scenes = args.max_scenes if args.max_scenes is not None else 2
        max_episodes = args.max_episodes_per_split if args.max_episodes_per_split is not None else 12
    else:
        max_scenes = args.max_scenes if args.max_scenes is not None else ALL_LIMIT
        max_episodes = args.max_episodes_per_split if args.max_episodes_per_split is not None else ALL_LIMIT

    command = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "Matterport" / "prepare_matterport3d_eqa_sample.py"),
        "--eqa-root",
        str(args.eqa_root),
        "--raw-root",
        str(args.matterport_root),
        "--output-root",
        str(args.output_root),
        "--splits",
        *args.splits,
        "--max-scenes",
        str(max_scenes),
        "--max-episodes-per-split",
        str(max_episodes),
        "--voxel-size",
        str(args.voxel_size),
        "--sample-count",
        str(args.sample_count),
        "--top-k-images",
        str(args.top_k_images),
    ]
    if args.scene_id:
        command.extend(["--scene-id", *args.scene_id])
    if args.image_size:
        command.extend(["--image-size", args.image_size])
    if args.download_missing:
        command.append("--download-missing")
    if True:
        command.append("--accept-matterport-tos")
    return command


def run_preprocess(args: argparse.Namespace) -> None:
    print("\n[3/4] Run Matterport3D_EQA preprocessing")
    if args.download_missing and not args.accept_matterport_tos:
        print("--download-missing requires --accept-matterport-tos.")
        print("Matterport3D requires dataset access and terms acceptance.")
        raise SystemExit(1)
    run_command(build_process_command(args), args.dry_run)


def verify(args: argparse.Namespace) -> None:
    print("\n[4/4] Verify processed output")
    if args.skip_verify:
        print("Skip verification")
        return
    run_command(
        [sys.executable, str(PROJECT_ROOT / "scripts" / "verify_processed_layout.py"), "--root", str(args.output_root)],
        args.dry_run,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the Matterport3D_EQA raw-data check, preprocessing, and verification flow.")
    parser.add_argument("--small", action="store_true", help="Run a small smoke test instead of all available scenes/episodes.")
    parser.add_argument("--install-deps", action="store_true", help="Install lightweight preprocessing dependencies.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing them.")
    parser.add_argument("--skip-verify", action="store_true")
    parser.add_argument("--raw-root", type=Path, default=PROJECT_ROOT / "raw")
    parser.add_argument("--eqa-root", type=Path, default=PROJECT_ROOT / "raw" / "eqa_mp3d_v1")
    parser.add_argument("--matterport-root", type=Path, default=PROJECT_ROOT / "raw" / "Matterport")
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "processed" / "Matterport3D_EQA")
    parser.add_argument("--splits", nargs="+", default=["train", "val"], help="Space- or comma-separated splits.")
    parser.add_argument("--scene-id", nargs="*", default=None, help="Optional explicit Matterport scene ids.")
    parser.add_argument("--max-scenes", type=int, default=None)
    parser.add_argument("--max-episodes-per-split", type=int, default=None)
    parser.add_argument("--voxel-size", type=float, default=0.01)
    parser.add_argument("--sample-count", type=int, default=24)
    parser.add_argument("--top-k-images", type=int, default=2)
    parser.add_argument("--image-size", default=None, help="Optional WIDTHxHEIGHT, e.g. 640x512.")
    parser.add_argument("--download-missing", action="store_true", help="Download missing minimal Matterport files for selected scenes.")
    parser.add_argument("--accept-matterport-tos", action="store_true", help="Confirm Matterport3D access/TOS responsibility.")
    args = parser.parse_args()
    args.splits = parse_csv_or_space(args.splits)

    check_environment(args)
    check_raw_layout(args)
    run_preprocess(args)
    verify(args)
    print("\nDone: Matterport3D_EQA")


if __name__ == "__main__":
    main()

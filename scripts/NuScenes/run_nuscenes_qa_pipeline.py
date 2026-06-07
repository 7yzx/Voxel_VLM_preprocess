#!/usr/bin/env python3
"""NuScenes_QA handoff pipeline.

This script checks the expected raw layout, optionally downloads NuScenes-QA
annotations with gdown, then runs prepare_nuscenes_qa_sample.py per split and
verifies the result. It defaults to nuScenes trainval; mini is only an optional
smoke-test mode.
"""

import argparse
import importlib.util
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Iterable, List, Sequence

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ALL_LIMIT = 999_999_999
NUSCENES_QA_TRAIN_GDRIVE_ID = "1U9WQTwv5v-8zxDw9l6Gl5qcX2VdIqszk"
NUSCENES_QA_VAL_GDRIVE_ID = "1a_qWJzKA3R-QOY4lrWcBdEA8ck_yLl9p"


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


def check_imports() -> List[str]:
    required = [("numpy", "numpy")]
    return [pip_name for import_name, pip_name in required if importlib.util.find_spec(import_name) is None]


def install_deps(args: argparse.Namespace) -> None:
    packages = ["numpy"]
    if args.download_qa:
        packages.append("gdown")
    run_command([sys.executable, "-m", "pip", "install", *packages], args.dry_run)


def check_environment(args: argparse.Namespace) -> None:
    print("\n[1/5] Check Python environment")
    if args.install_deps:
        install_deps(args)
        return
    missing = check_imports()
    if missing:
        print("Missing Python packages: " + ", ".join(missing))
        print("Install with:")
        print("  python -m pip install numpy")
        raise SystemExit(1)
    if args.download_qa and shutil.which("gdown") is None and importlib.util.find_spec("gdown") is None:
        print("Missing gdown for --download-qa.")
        print("Install with:")
        print("  python -m pip install gdown")
        raise SystemExit(1)
    print("OK: Python dependencies are available")


def run_gdown(file_id: str, output_path: Path, args: argparse.Namespace) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    command = [sys.executable, "-m", "gdown", file_id, "-O", str(output_path)]
    run_command(command, args.dry_run)


def download_qa_annotations(args: argparse.Namespace) -> None:
    print("\n[2/5] Download NuScenes-QA annotations")
    if not args.download_qa:
        print("Skip QA download")
        return
    run_gdown(NUSCENES_QA_TRAIN_GDRIVE_ID, args.qa_root / "NuScenes_train_questions.json", args)
    run_gdown(NUSCENES_QA_VAL_GDRIVE_ID, args.qa_root / "NuScenes_val_questions.json", args)


def check_raw_layout(args: argparse.Namespace) -> None:
    print("\n[3/5] Check raw data layout")
    args.raw_root.mkdir(parents=True, exist_ok=True)
    args.output_root.parent.mkdir(parents=True, exist_ok=True)

    missing_qa = []
    for name in ["NuScenes_train_questions.json", "NuScenes_val_questions.json"]:
        path = args.qa_root / name
        if path.exists():
            print(f"OK: NuScenes-QA annotation: {path}")
        else:
            print(f"MISSING: {path}")
            missing_qa.append(path)

    print("\nnuScenes raw data should be placed like this:")
    print(f"  {args.nusc_root}/{args.version}/sample.json")
    print(f"  {args.nusc_root}/{args.version}/sample_data.json")
    print(f"  {args.nusc_root}/samples/CAM_FRONT/...")
    print(f"  {args.nusc_root}/samples/LIDAR_TOP/...")

    sample_json = args.nusc_root / args.version / "sample.json"
    if sample_json.exists():
        print(f"OK: nuScenes metadata: {sample_json}")
    elif args.download_mini and args.version == "v1.0-mini":
        print("nuScenes mini metadata is missing, but --download-mini is enabled.")
    elif args.dry_run:
        print(f"MISSING: {sample_json}")
        print("  Place nuScenes metadata/sensor files under raw/nuScenes, or set --nusc-root/--version.")
        if args.version == "v1.0-trainval":
            print("  Full trainval can be prepared with: bash scripts/NuScenes/nuscenes_download_full_v1.sh raw/nuScenes")
    else:
        print(f"MISSING: {sample_json}")
        print("  Place nuScenes metadata/sensor files under raw/nuScenes, or set --nusc-root/--version.")
        if args.version == "v1.0-trainval":
            print("  Full trainval can be prepared with: bash scripts/NuScenes/nuscenes_download_full_v1.sh raw/nuScenes")
        raise SystemExit(1)

    if missing_qa and not args.dry_run:
        print("\nNuScenes-QA annotations are required for QA data generation.")
        print("You can download them with:")
        print("  python scripts/NuScenes/run_nuscenes_qa_pipeline.py --download-qa --small")
        raise SystemExit(1)


def effective_limits(args: argparse.Namespace) -> tuple[int, int]:
    if args.small:
        max_samples = args.max_samples if args.max_samples is not None else 2
        max_questions = args.max_questions_per_sample if args.max_questions_per_sample is not None else 12
    else:
        max_samples = args.max_samples if args.max_samples is not None else ALL_LIMIT
        max_questions = args.max_questions_per_sample if args.max_questions_per_sample is not None else ALL_LIMIT
    return max_samples, max_questions


def build_process_command(args: argparse.Namespace, split: str) -> List[str]:
    max_samples, max_questions = effective_limits(args)
    command = [
        sys.executable,
        str(PROJECT_ROOT / "scripts" / "NuScenes" / "prepare_nuscenes_qa_sample.py"),
        "--nusc-root",
        str(args.nusc_root),
        "--qa-root",
        str(args.qa_root),
        "--output-root",
        str(args.output_root),
        "--version",
        args.version,
        "--split",
        split,
        "--max-samples",
        str(max_samples),
        "--max-questions-per-sample",
        str(max_questions),
        "--voxel-size",
        str(args.voxel_size),
    ]
    if args.sample_token:
        command.extend(["--sample-token", *args.sample_token])
    if args.download_mini:
        command.append("--download-mini")
    if args.allow_empty_qa:
        command.append("--allow-empty-qa")
    return command


def run_preprocess(args: argparse.Namespace) -> None:
    print("\n[4/5] Run NuScenes_QA preprocessing")
    for split in args.splits:
        print(f"\nSplit: {split}")
        run_command(build_process_command(args, split), args.dry_run)


def verify(args: argparse.Namespace) -> None:
    print("\n[5/5] Verify processed output")
    if args.skip_verify:
        print("Skip verification")
        return
    if args.allow_empty_qa:
        print("Skip verification because --allow-empty-qa may produce zero QA records.")
        return
    run_command(
        [sys.executable, str(PROJECT_ROOT / "scripts" / "verify_processed_layout.py"), "--root", str(args.output_root)],
        args.dry_run,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the NuScenes_QA raw-data download/check, preprocessing, and verification flow.")
    parser.add_argument("--small", action="store_true", help="Run a small smoke test instead of all available samples/questions.")
    parser.add_argument("--install-deps", action="store_true", help="Install lightweight preprocessing dependencies.")
    parser.add_argument("--download-qa", action="store_true", help="Download NuScenes-QA annotations with gdown.")
    parser.add_argument("--download-mini", action="store_true", help="Optional smoke-test helper: download nuScenes v1.0-mini when --version v1.0-mini is used.")
    parser.add_argument("--allow-empty-qa", action="store_true", help="Allow sensor-only processing when QA files do not overlap local samples.")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without executing them.")
    parser.add_argument("--skip-verify", action="store_true")
    parser.add_argument("--raw-root", type=Path, default=PROJECT_ROOT / "raw")
    parser.add_argument("--nusc-root", type=Path, default=PROJECT_ROOT / "raw" / "nuScenes")
    parser.add_argument("--qa-root", type=Path, default=PROJECT_ROOT / "raw" / "NuScenes_QA")
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "processed" / "NuScenes_QA")
    parser.add_argument("--version", default="v1.0-trainval")
    parser.add_argument("--splits", nargs="+", default=["train", "val"], help="Space- or comma-separated splits.")
    parser.add_argument("--sample-token", nargs="*", default=None, help="Optional explicit nuScenes sample tokens.")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--max-questions-per-sample", type=int, default=None)
    parser.add_argument("--voxel-size", type=float, default=0.01)
    args = parser.parse_args()
    args.splits = parse_csv_or_space(args.splits)

    check_environment(args)
    download_qa_annotations(args)
    check_raw_layout(args)
    run_preprocess(args)
    verify(args)
    print("\nDone: NuScenes_QA")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
import argparse
import json
from pathlib import Path
from typing import Iterable, List

REQUIRED_QA_FIELDS = [
    "sample_id",
    "dataset",
    "split",
    "scene_id",
    "question_id",
    "question",
    "answers",
    "voxel_path",
    "metadata_path",
]
EXPECTED_PLY_FIELDS = ["x", "y", "z", "red", "green", "blue", "label", "instance_id"]


def load_json(path: Path):
    with path.open("r") as f:
        return json.load(f)


def dataset_parent(root: Path) -> Path:
    return root.parent


def resolve_ref(root: Path, ref: str) -> Path:
    path = Path(ref)
    if path.is_absolute():
        return path
    parent_candidate = dataset_parent(root) / path
    if parent_candidate.exists() or path.parts[:1] == (root.name,):
        return parent_candidate
    return root / path


def read_ply_fields(path: Path) -> List[str]:
    fields = []
    with path.open("rb") as f:
        for raw_line in f:
            line = raw_line.decode("ascii", errors="ignore").strip()
            if line == "end_header":
                break
            parts = line.split()
            if len(parts) == 3 and parts[0] == "property":
                fields.append(parts[2])
    return fields


def iter_qa_files(root: Path) -> Iterable[Path]:
    qa_dir = root / "qa"
    if not qa_dir.exists():
        return []
    return sorted(qa_dir.glob("*_qa.json"))


def check_path_ref(errors: List[str], root: Path, record_id: str, field: str, value) -> None:
    if value in (None, ""):
        errors.append(f"{record_id}: missing value for {field}")
        return
    path = resolve_ref(root, value)
    if not path.exists():
        errors.append(f"{record_id}: {field} does not exist: {value} -> {path}")


def check_list_refs(errors: List[str], root: Path, record_id: str, field: str, values) -> None:
    if values is None:
        return
    if not isinstance(values, list):
        errors.append(f"{record_id}: {field} should be a list")
        return
    for value in values:
        if value in (None, ""):
            continue
        path = resolve_ref(root, value)
        if not path.exists():
            errors.append(f"{record_id}: {field} entry does not exist: {value} -> {path}")


def verify(root: Path) -> List[str]:
    errors: List[str] = []
    manifest_path = root / "manifest.json"
    if not manifest_path.exists():
        errors.append(f"manifest.json missing: {manifest_path}")
    else:
        try:
            load_json(manifest_path)
        except Exception as exc:
            errors.append(f"manifest.json is not valid JSON: {exc}")

    qa_files = list(iter_qa_files(root))
    if not qa_files:
        errors.append(f"No qa/*_qa.json files found under {root}")

    checked_ply = set()
    qa_record_count = 0
    for qa_file in qa_files:
        try:
            records = load_json(qa_file)
        except Exception as exc:
            errors.append(f"{qa_file}: invalid JSON: {exc}")
            continue
        if not isinstance(records, list):
            errors.append(f"{qa_file}: expected a list of QA records")
            continue
        for idx, record in enumerate(records):
            qa_record_count += 1
            record_id = f"{qa_file.name}[{idx}]"
            for field in REQUIRED_QA_FIELDS:
                if field not in record:
                    errors.append(f"{record_id}: missing field {field}")
            if "answers" in record and not isinstance(record["answers"], list):
                errors.append(f"{record_id}: answers should be a list")
            if "voxel_path" in record and record["voxel_path"]:
                voxel_path = resolve_ref(root, record["voxel_path"])
                if not voxel_path.exists():
                    errors.append(f"{record_id}: voxel_path does not exist: {record['voxel_path']} -> {voxel_path}")
                elif voxel_path not in checked_ply:
                    fields = read_ply_fields(voxel_path)
                    missing = [field for field in EXPECTED_PLY_FIELDS if field not in fields]
                    if missing:
                        errors.append(f"{voxel_path}: missing PLY fields {missing}; found {fields}")
                    checked_ply.add(voxel_path)
            if "metadata_path" in record:
                check_path_ref(errors, root, record_id, "metadata_path", record.get("metadata_path"))
            for field in ["image_paths", "pose_paths", "intrinsic_paths"]:
                if field in record:
                    check_list_refs(errors, root, record_id, field, record.get(field))

    if qa_record_count == 0:
        errors.append(f"No QA records found under {root}/qa")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify ScanQA-style processed dataset layout.")
    parser.add_argument("--root", type=Path, required=True, help="Dataset root under processed/, e.g. processed/NuScenes_QA")
    args = parser.parse_args()

    root = args.root.resolve()
    errors = verify(root)
    if errors:
        print(f"FAILED: {root}")
        for error in errors:
            print(f"- {error}")
        raise SystemExit(1)
    print(f"OK: {root}")


if __name__ == "__main__":
    main()

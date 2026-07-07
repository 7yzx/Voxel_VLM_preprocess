#!/usr/bin/env python3
import argparse
import json
import os
import shutil
import tarfile
import tempfile
import urllib.request
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parents[1]
CAMERA_CHANNELS = [
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
]
VOXEL_FIELDS = ["x", "y", "z", "red", "green", "blue", "label", "instance_id"]
MINI_URL = "https://www.nuscenes.org/data/v1.0-mini.tgz"


def apply_radial_log_mapping(coords: np.ndarray, r_max: float) -> np.ndarray:
    r = np.linalg.norm(coords, axis=1, keepdims=True)
    r_safe = np.where(r == 0, 1e-6, r)
    r_prime = np.log(1.0 + r)
    coords_log = (coords / r_safe) * r_prime
    r_prime_max = np.log(1.0 + r_max)
    return coords_log / r_prime_max


def is_metric_distance_question(question: str) -> bool:
    if not isinstance(question, str):
        return False
    q = question.lower()
    keywords = ["meter", "meters", " m ", "how far", "distance"]
    return any(kw in q for kw in keywords)


def load_json(path: Path):
    with path.open("r") as f:
        return json.load(f)


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def rel_path(path: Path, dataset_parent: Path) -> str:
    return str(path.relative_to(dataset_parent))


def meta_root(nusc_root: Path, version: str) -> Path:
    if nusc_root.name == version and (nusc_root / "sample.json").exists():
        return nusc_root
    return nusc_root / version


def download_nuscenes_mini(nusc_root: Path) -> None:
    nusc_root.mkdir(parents=True, exist_ok=True)
    archive_path = nusc_root / "v1.0-mini.tgz"
    if not archive_path.exists():
        fd, tmp_name = tempfile.mkstemp(prefix="v1.0-mini.", suffix=".tgz.tmp", dir=str(nusc_root))
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            print(f"[download] {MINI_URL} -> {archive_path}")
            urllib.request.urlretrieve(MINI_URL, tmp_path)
            shutil.move(str(tmp_path), archive_path)
        finally:
            if tmp_path.exists():
                tmp_path.unlink()
    else:
        print(f"[skip] {archive_path} already exists")

    print(f"[extract] {archive_path} -> {nusc_root}")
    with tarfile.open(archive_path, "r:gz") as tf:
        tf.extractall(nusc_root)


def ensure_meta_available(nusc_root: Path, version: str, download_mini: bool) -> Path:
    root = meta_root(nusc_root, version)
    if (root / "sample.json").exists():
        return root
    if download_mini:
        download_nuscenes_mini(nusc_root)
    root = meta_root(nusc_root, version)
    if not (root / "sample.json").exists():
        guidance = "Place nuScenes metadata/sensor files under raw/nuScenes or set --nusc-root/--version."
        if version == "v1.0-mini":
            guidance += " You can also re-run with --download-mini for a mini smoke test."
        raise FileNotFoundError(
            f"nuScenes {version} metadata not found under {nusc_root}. Expected {root}/sample.json. "
            f"{guidance}"
        )
    return root


def build_indexes(nusc_root: Path, version: str, download_mini: bool) -> dict:
    root = ensure_meta_available(nusc_root, version, download_mini)
    sample_records = load_json(root / "sample.json")
    sample_data_records = load_json(root / "sample_data.json")
    sample_ann_records = load_json(root / "sample_annotation.json")
    ego_pose_records = load_json(root / "ego_pose.json")
    calib_records = load_json(root / "calibrated_sensor.json")
    sensor_records = load_json(root / "sensor.json")
    category_records = load_json(root / "category.json")
    attribute_records = load_json(root / "attribute.json")
    instance_records = load_json(root / "instance.json")

    sample_data_by_sample = defaultdict(list)
    for rec in sample_data_records:
        sample_data_by_sample[rec["sample_token"]].append(rec)

    annotations_by_sample = defaultdict(list)
    for rec in sample_ann_records:
        annotations_by_sample[rec["sample_token"]].append(rec)

    return {
        "meta_root": root,
        "samples_by_token": {rec["token"]: rec for rec in sample_records},
        "sample_data_by_sample": sample_data_by_sample,
        "annotations_by_sample": annotations_by_sample,
        "ego_pose_by_token": {rec["token"]: rec for rec in ego_pose_records},
        "calib_by_token": {rec["token"]: rec for rec in calib_records},
        "sensors_by_token": {rec["token"]: rec for rec in sensor_records},
        "category_by_token": {rec["token"]: rec for rec in category_records},
        "attribute_by_token": {rec["token"]: rec for rec in attribute_records},
        "instance_by_token": {rec["token"]: rec for rec in instance_records},
    }


def load_questions(qa_root: Path, split: str) -> List[dict]:
    qa_path = qa_root / f"NuScenes_{split}_questions.json"
    data = load_json(qa_path)
    if isinstance(data, dict):
        if "questions" in data:
            return data["questions"]
        if "data" in data:
            return data["data"]
    if isinstance(data, list):
        return data
    raise ValueError(f"Unsupported NuScenes-QA format: {qa_path}")


def group_questions(questions: Iterable[dict]) -> Dict[str, List[dict]]:
    by_sample: Dict[str, List[dict]] = defaultdict(list)
    for item in questions:
        by_sample[item["sample_token"]].append(item)
    return by_sample


def sensor_channel(sample_data_rec: dict, indexes: dict) -> Tuple[str, str, dict]:
    calib = indexes["calib_by_token"][sample_data_rec["calibrated_sensor_token"]]
    sensor = indexes["sensors_by_token"][calib["sensor_token"]]
    return sensor["channel"], sensor["modality"], calib


def sensor_file_paths(sample_token: str, indexes: dict, nusc_root: Path) -> Dict[str, Path]:
    paths = {}
    for rec in indexes["sample_data_by_sample"][sample_token]:
        channel, modality, _ = sensor_channel(rec, indexes)
        if not rec["is_key_frame"]:
            continue
        if modality == "camera" and channel in CAMERA_CHANNELS:
            paths[channel] = nusc_root / rec["filename"]
        elif channel == "LIDAR_TOP":
            paths[channel] = nusc_root / rec["filename"]
    return paths


def missing_sensor_files(sample_token: str, indexes: dict, nusc_root: Path) -> List[Path]:
    paths = sensor_file_paths(sample_token, indexes, nusc_root)
    expected = CAMERA_CHANNELS + ["LIDAR_TOP"]
    missing = []
    for channel in expected:
        path = paths.get(channel)
        if path is None or not path.exists():
            missing.append(path if path is not None else nusc_root / f"<missing {channel} sample_data filename>")
    return missing


def choose_sample_tokens(
    questions: Sequence[dict], indexes: dict, nusc_root: Path, explicit_tokens: Optional[Sequence[str]], max_samples: int
) -> List[str]:
    if explicit_tokens:
        return list(explicit_tokens)[:max_samples]

    selected = []
    seen = set()
    for item in questions:
        token = item["sample_token"]
        if token in seen or token not in indexes["samples_by_token"]:
            continue
        seen.add(token)
        if missing_sensor_files(token, indexes, nusc_root):
            continue
        selected.append(token)
        if len(selected) >= max_samples:
            break
    if selected:
        return selected

    # Fallback: if NuScenes-QA annotations do not overlap available local blobs,
    # expose sensor-complete nuScenes samples so the raw pipeline can still be tested.
    for token in indexes["samples_by_token"]:
        if token in seen:
            continue
        seen.add(token)
        if missing_sensor_files(token, indexes, nusc_root):
            continue
        selected.append(token)
        if len(selected) >= max_samples:
            break
    return selected


def quaternion_to_rotation_matrix(q: Sequence[float]) -> np.ndarray:
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def read_lidar_points(bin_path: Path) -> np.ndarray:
    pts = np.fromfile(bin_path, dtype=np.float32)
    return pts.reshape(-1, 5)


def voxelize_points(points_xyz: np.ndarray, voxel_size: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    voxel_coords = np.floor(points_xyz / voxel_size).astype(np.int32)
    unique_coords, unique_idx, inverse = np.unique(voxel_coords, axis=0, return_index=True, return_inverse=True)
    counts = np.bincount(inverse)
    voxel_centers = np.zeros((unique_coords.shape[0], 3), dtype=np.float32)
    for idx in range(unique_coords.shape[0]):
        voxel_centers[idx] = points_xyz[inverse == idx].mean(axis=0)
    return unique_coords, voxel_centers, counts.astype(np.int32), unique_idx


def points_lidar_to_global(points_xyz: np.ndarray, ego_pose: dict, lidar_calib: dict) -> np.ndarray:
    lidar_rot = quaternion_to_rotation_matrix(lidar_calib["rotation"])
    ego_rot = quaternion_to_rotation_matrix(ego_pose["rotation"])
    pts = (lidar_rot @ points_xyz.T).T + np.asarray(lidar_calib["translation"], dtype=np.float64)
    pts = (ego_rot @ pts.T).T + np.asarray(ego_pose["translation"], dtype=np.float64)
    return pts.astype(np.float32)


def build_annotations(sample_token: str, indexes: dict) -> List[dict]:
    annotations = []
    for ann in indexes["annotations_by_sample"][sample_token]:
        inst = indexes["instance_by_token"].get(ann["instance_token"])
        category_name = None
        if inst is not None:
            category_name = indexes["category_by_token"][inst["category_token"]]["name"]
        attributes = [
            indexes["attribute_by_token"][tok]["name"]
            for tok in ann.get("attribute_tokens", [])
            if tok in indexes["attribute_by_token"]
        ]
        annotations.append(
            {
                "annotation_token": ann["token"],
                "instance_token": ann["instance_token"],
                "category_name": category_name,
                "translation": ann["translation"],
                "size_wlh": ann["size"],
                "rotation": ann["rotation"],
                "visibility_token": ann.get("visibility_token"),
                "num_lidar_pts": ann.get("num_lidar_pts"),
                "num_radar_pts": ann.get("num_radar_pts"),
                "attributes": attributes,
            }
        )
    return annotations


def category_id_mapping(indexes: dict) -> Dict[str, int]:
    names = sorted({rec["name"] for rec in indexes["category_by_token"].values()})
    return {name: idx + 1 for idx, name in enumerate(names)}


def assign_voxel_labels(global_voxel_centers: np.ndarray, annotations: List[dict], category_id_by_name: Dict[str, int]):
    labels = np.zeros(global_voxel_centers.shape[0], dtype=np.int32)
    instance_ids = np.zeros(global_voxel_centers.shape[0], dtype=np.int32)
    instance_numeric = {ann["instance_token"]: idx + 1 for idx, ann in enumerate(annotations)}

    for ann in annotations:
        if ann["category_name"] is None:
            continue
        center = np.asarray(ann["translation"], dtype=np.float32)
        size = np.asarray(ann["size_wlh"], dtype=np.float32)
        rot = quaternion_to_rotation_matrix(ann["rotation"]).astype(np.float32)
        local = (global_voxel_centers - center) @ rot
        half = size / 2.0
        inside = np.all(np.abs(local) <= half[None, :], axis=1)
        labels[inside] = category_id_by_name[ann["category_name"]]
        instance_ids[inside] = instance_numeric[ann["instance_token"]]

    return labels, instance_ids


def write_ascii_ply(ply_path: Path, voxel_rows: np.ndarray) -> None:
    ply_path.parent.mkdir(parents=True, exist_ok=True)
    with ply_path.open("w") as f:
        f.write("ply\n")
        f.write("format ascii 1.0\n")
        f.write(f"element vertex {voxel_rows.shape[0]}\n")
        f.write("property float x\n")
        f.write("property float y\n")
        f.write("property float z\n")
        f.write("property uchar red\n")
        f.write("property uchar green\n")
        f.write("property uchar blue\n")
        f.write("property int label\n")
        f.write("property int instance_id\n")
        f.write("end_header\n")
        for row in voxel_rows:
            f.write(
                f"{row[0]:.6f} {row[1]:.6f} {row[2]:.6f} "
                f"{int(row[3])} {int(row[4])} {int(row[5])} {int(row[6])} {int(row[7])}\n"
            )


def copy_images_and_camera_meta(
    sample_token: str, sample_data_records: Sequence[dict], indexes: dict, nusc_root: Path, output_root: Path, split: str
) -> Tuple[Dict[str, dict], List[Path], List[Path], List[Path]]:
    dataset_parent = output_root.parent
    color_dir = output_root / "color" / split / sample_token
    pose_dir = output_root / "pose" / split / sample_token
    intrinsic_dir = output_root / "intrinsic" / split / sample_token
    color_dir.mkdir(parents=True, exist_ok=True)
    pose_dir.mkdir(parents=True, exist_ok=True)
    intrinsic_dir.mkdir(parents=True, exist_ok=True)

    camera_meta = {}
    image_paths: List[Path] = []
    pose_paths: List[Path] = []
    intrinsic_paths: List[Path] = []
    for rec in sample_data_records:
        channel, modality, calib = sensor_channel(rec, indexes)
        if modality != "camera" or channel not in CAMERA_CHANNELS or not rec["is_key_frame"]:
            continue
        src = nusc_root / rec["filename"]
        dst = color_dir / f"{channel}.jpg"
        if not src.exists():
            raise FileNotFoundError(f"Missing nuScenes camera file: {src}")
        shutil.copy2(src, dst)
        ego_pose = indexes["ego_pose_by_token"][rec["ego_pose_token"]]
        pose_path = pose_dir / f"{channel}_ego_pose.json"
        intrinsic_path = intrinsic_dir / f"{channel}_intrinsic.json"
        pose_payload = {
            "channel": channel,
            "sample_data_token": rec["token"],
            "ego_pose_token": rec["ego_pose_token"],
            "translation": ego_pose["translation"],
            "rotation": ego_pose["rotation"],
        }
        intrinsic_payload = {
            "channel": channel,
            "sample_data_token": rec["token"],
            "calibrated_sensor_token": rec["calibrated_sensor_token"],
            "translation": calib["translation"],
            "rotation": calib["rotation"],
            "camera_intrinsic": calib["camera_intrinsic"],
        }
        write_json(pose_path, pose_payload)
        write_json(intrinsic_path, intrinsic_payload)
        image_paths.append(dst)
        pose_paths.append(pose_path)
        intrinsic_paths.append(intrinsic_path)
        camera_meta[channel] = {
            "image_path": rel_path(dst, dataset_parent),
            "pose_path": rel_path(pose_path, dataset_parent),
            "intrinsic_path": rel_path(intrinsic_path, dataset_parent),
            "source_path": str(src),
            "timestamp": rec["timestamp"],
            "width": rec["width"],
            "height": rec["height"],
            "ego_pose": {"translation": ego_pose["translation"], "rotation": ego_pose["rotation"]},
            "calibrated_sensor": {
                "translation": calib["translation"],
                "rotation": calib["rotation"],
                "camera_intrinsic": calib["camera_intrinsic"],
            },
        }
    return camera_meta, image_paths, pose_paths, intrinsic_paths


def build_lidar_voxel(
    sample_token: str,
    sample_data_records: Sequence[dict],
    annotations: List[dict],
    category_ids: Dict[str, int],
    indexes: dict,
    nusc_root: Path,
    output_root: Path,
    split: str,
    voxel_size: float,
) -> Tuple[dict, Path]:
    lidar_rec = None
    lidar_calib = None
    for rec in sample_data_records:
        channel, modality, calib = sensor_channel(rec, indexes)
        if channel == "LIDAR_TOP" and rec["is_key_frame"]:
            lidar_rec = rec
            lidar_calib = calib
            break
    if lidar_rec is None or lidar_calib is None:
        raise RuntimeError(f"No keyframe LIDAR_TOP record found for {sample_token}.")

    lidar_path = nusc_root / lidar_rec["filename"]
    if not lidar_path.exists():
        raise FileNotFoundError(f"Missing nuScenes LiDAR file: {lidar_path}")

    lidar_points = read_lidar_points(lidar_path)
    xyz = lidar_points[:, :3]
    intensity = lidar_points[:, 3]

    # Filter points beyond 50.0m to strictly keep coordinates within [-1.0, 1.0] after log-mapping
    r_dist = np.linalg.norm(xyz, axis=1)
    keep_mask = r_dist <= 50.0
    xyz = xyz[keep_mask]
    intensity = intensity[keep_mask]

    ego_pose = indexes["ego_pose_by_token"][lidar_rec["ego_pose_token"]]
    voxel_coords, voxel_centers, points_per_voxel, unique_idx = voxelize_points(xyz, voxel_size)
    global_voxel_centers = points_lidar_to_global(voxel_centers, ego_pose, lidar_calib)
    voxel_labels, voxel_instance_ids = assign_voxel_labels(global_voxel_centers, annotations, category_ids)
    
    # Apply radial log mapping using voxel_centers (local LiDAR coordinates in meters)
    voxel_coords_log_norm = apply_radial_log_mapping(voxel_centers, r_max=50.0)
    
    max_intensity = max(float(intensity[unique_idx].max()) if unique_idx.size else 0.0, 1.0)
    grayscale = np.clip((intensity[unique_idx] / max_intensity) * 255.0, 0, 255).astype(np.uint8)
    voxel_rows = np.column_stack(
        [voxel_coords_log_norm, grayscale, grayscale, grayscale, voxel_labels, voxel_instance_ids]
    )

    voxel_path = output_root / "point_cloud" / split / f"{sample_token}_lidar_top_voxel_{voxel_size:.2f}.ply"
    write_ascii_ply(voxel_path, voxel_rows)
    lidar_meta = {
        "source_lidar_path": str(lidar_path),
        "timestamp": lidar_rec["timestamp"],
        "point_count": int(xyz.shape[0]),
        "voxel_count": int(voxel_coords.shape[0]),
        "points_per_voxel_min": int(points_per_voxel.min()) if points_per_voxel.size else 0,
        "points_per_voxel_max": int(points_per_voxel.max()) if points_per_voxel.size else 0,
        "voxel_size": voxel_size,
        "voxel_path": rel_path(voxel_path, output_root.parent),
        "voxel_color_source": "lidar intensity mapped to grayscale",
        "voxel_label_source": "3D bbox containment against nuScenes sample_annotation",
        "voxel_instance_source": "instance_token mapped to per-sample integer ids",
        "ego_pose": {"translation": ego_pose["translation"], "rotation": ego_pose["rotation"]},
        "calibrated_sensor": {"translation": lidar_calib["translation"], "rotation": lidar_calib["rotation"]},
    }
    return lidar_meta, voxel_path


def build_qa_records(
    sample_token: str,
    sample_info: dict,
    sample_questions: Sequence[dict],
    split: str,
    voxel_path: Path,
    image_paths: Sequence[Path],
    pose_paths: Sequence[Path],
    intrinsic_paths: Sequence[Path],
    metadata_path: Path,
    output_root: Path,
) -> List[dict]:
    dataset_parent = output_root.parent
    records = []
    for idx, item in enumerate(sample_questions):
        if is_metric_distance_question(item.get("question", "")):
            continue
        answer = item.get("answer")
        question_id = item.get("question_id") or f"{split}-{sample_token}-q{idx:06d}"
        records.append(
            {
                "sample_id": f"nuscenes_{sample_token}_q{idx:06d}",
                "dataset": "NuScenes_QA",
                "split": split,
                "scene_id": sample_info["scene_token"],
                "sample_token": sample_token,
                "question_id": question_id,
                "question": item["question"],
                "answers": [] if answer is None else [answer],
                "answer": answer,
                "question_type": item.get("template_type"),
                "num_hop": item.get("num_hop"),
                "object_ids": [],
                "object_names": [],
                "voxel_path": rel_path(voxel_path, dataset_parent),
                "image_paths": [rel_path(path, dataset_parent) for path in image_paths],
                "pose_paths": [rel_path(path, dataset_parent) for path in pose_paths],
                "intrinsic_paths": [rel_path(path, dataset_parent) for path in intrinsic_paths],
                "metadata_path": rel_path(metadata_path, dataset_parent),
                "source": {"original_nuscenes_qa_record": item},
            }
        )
    return records


def load_existing_manifest(path: Path) -> dict:
    if path.exists():
        return load_json(path)
    return {
        "dataset": "NuScenes_QA",
        "source_dataset": "NuScenes-QA + nuScenes",
        "voxel_format": {
            "file_type": "ply",
            "vertex_fields": VOXEL_FIELDS,
            "x_y_z_semantics": "discrete voxel indices in LiDAR frame",
        },
        "splits": {},
    }


def print_missing_guidance(nusc_root: Path, missing_by_sample: Dict[str, List[Path]]) -> None:
    if not missing_by_sample:
        return
    print("\nMissing nuScenes raw sensor files:")
    for sample_token, paths in missing_by_sample.items():
        print(f"  {sample_token}:")
        for path in paths:
            print(f"    - {path}")
    print("\nExpected nuScenes raw layout:")
    print(f"  {nusc_root}/v1.0-trainval/sample.json")
    print(f"  {nusc_root}/samples/CAM_FRONT/...")
    print(f"  {nusc_root}/samples/LIDAR_TOP/...")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare NuScenes-QA + nuScenes samples into ScanQA-style processed outputs."
    )
    parser.add_argument("--nusc-root", type=Path, default=PROJECT_ROOT / "raw" / "nuScenes")
    parser.add_argument("--qa-root", type=Path, default=PROJECT_ROOT / "raw" / "NuScenes_QA")
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "processed" / "NuScenes_QA")
    parser.add_argument("--version", default="v1.0-trainval")
    parser.add_argument("--split", choices=["train", "val"], default="train")
    parser.add_argument("--sample-token", nargs="*", default=None)
    parser.add_argument("--max-samples", type=int, default=2)
    parser.add_argument("--max-questions-per-sample", type=int, default=12)
    parser.add_argument("--voxel-size", type=float, default=0.5)
    parser.add_argument("--download-mini", action="store_true")
    parser.add_argument("--allow-empty-qa", action="store_true", help="Process samples even if no matching NuScenes-QA questions exist.")
    args = parser.parse_args()

    indexes = build_indexes(args.nusc_root, args.version, args.download_mini)
    questions = load_questions(args.qa_root, args.split)
    qa_by_sample = group_questions(questions)
    sample_tokens = choose_sample_tokens(questions, indexes, args.nusc_root, args.sample_token, args.max_samples)
    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)

    missing_by_sample = {
        token: missing_sensor_files(token, indexes, args.nusc_root)
        for token in sample_tokens
        if missing_sensor_files(token, indexes, args.nusc_root)
    }
    if missing_by_sample:
        print_missing_guidance(args.nusc_root, missing_by_sample)

    category_ids = category_id_mapping(indexes)
    qa_records = []
    sample_summaries = []
    for sample_token in sample_tokens:
        if sample_token in missing_by_sample:
            continue
        sample_questions = qa_by_sample.get(sample_token, [])[: args.max_questions_per_sample]
        if not sample_questions and not args.allow_empty_qa:
            print(f"[skip] {sample_token}: no NuScenes-QA questions for split {args.split}")
            continue

        print(f"Processing nuScenes sample {sample_token} ({args.split}) ...")
        sample_info = indexes["samples_by_token"][sample_token]
        sample_data_records = indexes["sample_data_by_sample"][sample_token]
        annotations = build_annotations(sample_token, indexes)
        camera_meta, image_paths, pose_paths, intrinsic_paths = copy_images_and_camera_meta(
            sample_token, sample_data_records, indexes, args.nusc_root, output_root, args.split
        )
        lidar_meta, voxel_path = build_lidar_voxel(
            sample_token,
            sample_data_records,
            annotations,
            category_ids,
            indexes,
            args.nusc_root,
            output_root,
            args.split,
            args.voxel_size,
        )
        metadata_path = output_root / "metadata" / args.split / f"{sample_token}.json"
        metadata = {
            "dataset": "NuScenes_QA",
            "split": args.split,
            "sample_token": sample_token,
            "scene_token": sample_info["scene_token"],
            "timestamp": sample_info["timestamp"],
            "voxel_format": {
                "file_type": "ply",
                "vertex_fields": VOXEL_FIELDS,
                "x_y_z_semantics": "discrete voxel indices in LiDAR frame",
            },
            "images": camera_meta,
            "lidar": lidar_meta,
            "annotations_3d": annotations,
            "category_id_mapping": category_ids,
            "qa_examples": sample_questions,
        }
        write_json(metadata_path, metadata)
        sample_records = build_qa_records(
            sample_token,
            sample_info,
            sample_questions,
            args.split,
            voxel_path,
            image_paths,
            pose_paths,
            intrinsic_paths,
            metadata_path,
            output_root,
        )
        qa_records.extend(sample_records)
        sample_summaries.append(
            {
                "sample_token": sample_token,
                "scene_token": sample_info["scene_token"],
                "metadata_path": rel_path(metadata_path, output_root.parent),
                "voxel_path": rel_path(voxel_path, output_root.parent),
                "camera_count": len(camera_meta),
                "qa_count": len(sample_records),
                "annotation_count": len(annotations),
                "lidar_point_count": lidar_meta["point_count"],
                "voxel_count": lidar_meta["voxel_count"],
            }
        )

    write_json(output_root / "qa" / f"{args.split}_qa.json", qa_records)
    manifest_path = output_root / "manifest.json"
    manifest = load_existing_manifest(manifest_path)
    manifest.update(
        {
            "raw_nuscenes_root": str(args.nusc_root),
            "raw_qa_root": str(args.qa_root),
            "version": args.version,
            "output_root": str(output_root),
        }
    )
    manifest.setdefault("splits", {})[args.split] = {
        "selected_sample_tokens": sample_tokens,
        "processed_sample_count": len(sample_summaries),
        "qa_count": len(qa_records),
        "voxel_size": args.voxel_size,
        "missing_samples": {token: [str(path) for path in paths] for token, paths in missing_by_sample.items()},
        "samples": sample_summaries,
    }
    write_json(manifest_path, manifest)

    if not sample_summaries:
        raise SystemExit(
            "No nuScenes samples were processed. Provide nuScenes raw files under raw/nuScenes, set --nusc-root/--version, "
            "or pass --allow-empty-qa if only raw sensor pipeline testing is needed."
        )

    print(f"Wrote NuScenes_QA subset to {output_root}")
    print(json.dumps({"processed_sample_count": len(sample_summaries), "qa_count": len(qa_records)}, indent=2))


if __name__ == "__main__":
    main()

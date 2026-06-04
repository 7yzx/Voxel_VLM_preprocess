#!/usr/bin/env python3
import argparse
import json
import shutil
from collections import defaultdict
from pathlib import Path

import numpy as np


CAMERA_CHANNELS = [
    "CAM_FRONT",
    "CAM_FRONT_LEFT",
    "CAM_FRONT_RIGHT",
    "CAM_BACK",
    "CAM_BACK_LEFT",
    "CAM_BACK_RIGHT",
]


def load_json(path: Path):
    with path.open("r") as f:
        return json.load(f)


def build_indexes(nusc_root: Path):
    meta_root = nusc_root / "v1.0-mini"
    sample_records = load_json(meta_root / "sample.json")
    sample_data_records = load_json(meta_root / "sample_data.json")
    sample_ann_records = load_json(meta_root / "sample_annotation.json")
    ego_pose_records = load_json(meta_root / "ego_pose.json")
    calib_records = load_json(meta_root / "calibrated_sensor.json")
    sensor_records = load_json(meta_root / "sensor.json")
    category_records = load_json(meta_root / "category.json")
    attribute_records = load_json(meta_root / "attribute.json")

    samples_by_token = {rec["token"]: rec for rec in sample_records}
    ego_pose_by_token = {rec["token"]: rec for rec in ego_pose_records}
    calib_by_token = {rec["token"]: rec for rec in calib_records}
    sensors_by_token = {rec["token"]: rec for rec in sensor_records}
    category_by_token = {rec["token"]: rec for rec in category_records}
    attribute_by_token = {rec["token"]: rec for rec in attribute_records}

    sample_data_by_sample = defaultdict(list)
    for rec in sample_data_records:
        sample_data_by_sample[rec["sample_token"]].append(rec)

    annotations_by_sample = defaultdict(list)
    for rec in sample_ann_records:
        annotations_by_sample[rec["sample_token"]].append(rec)

    return {
        "samples_by_token": samples_by_token,
        "sample_data_by_sample": sample_data_by_sample,
        "annotations_by_sample": annotations_by_sample,
        "ego_pose_by_token": ego_pose_by_token,
        "calib_by_token": calib_by_token,
        "sensors_by_token": sensors_by_token,
        "category_by_token": category_by_token,
        "attribute_by_token": attribute_by_token,
    }


def group_questions(qa_path: Path, sample_tokens):
    qa_records = load_json(qa_path)["questions"]
    qa_by_sample = defaultdict(list)
    wanted = set(sample_tokens)
    for item in qa_records:
        token = item["sample_token"]
        if token in wanted:
            qa_by_sample[token].append(item)
    return qa_by_sample


def read_lidar_points(bin_path: Path):
    pts = np.fromfile(bin_path, dtype=np.float32)
    pts = pts.reshape(-1, 5)
    return pts


def voxelize_points(points_xyz, voxel_size):
    voxel_coords = np.floor(points_xyz / voxel_size).astype(np.int32)
    unique_coords, unique_idx, inverse = np.unique(
        voxel_coords, axis=0, return_index=True, return_inverse=True
    )
    counts = np.bincount(inverse)
    voxel_centers = np.zeros((unique_coords.shape[0], 3), dtype=np.float32)
    for idx in range(unique_coords.shape[0]):
        voxel_centers[idx] = points_xyz[inverse == idx].mean(axis=0)
    return unique_coords, voxel_centers, counts.astype(np.int32), unique_idx


def quaternion_to_rotation_matrix(q):
    w, x, y, z = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def points_lidar_to_global(points_xyz, ego_pose, lidar_calib):
    lidar_rot = quaternion_to_rotation_matrix(lidar_calib["rotation"])
    ego_rot = quaternion_to_rotation_matrix(ego_pose["rotation"])
    pts = (lidar_rot @ points_xyz.T).T + np.asarray(lidar_calib["translation"], dtype=np.float64)
    pts = (ego_rot @ pts.T).T + np.asarray(ego_pose["translation"], dtype=np.float64)
    return pts.astype(np.float32)


def assign_voxel_labels(global_voxel_centers, annotations, category_id_by_name):
    labels = np.zeros(global_voxel_centers.shape[0], dtype=np.int32)
    instance_ids = np.zeros(global_voxel_centers.shape[0], dtype=np.int32)
    instance_numeric = {
        ann["instance_token"]: idx + 1 for idx, ann in enumerate(annotations)
    }

    for ann in annotations:
        center = np.asarray(ann["translation"], dtype=np.float32)
        size = np.asarray(ann["size_wlh"], dtype=np.float32)
        rot = quaternion_to_rotation_matrix(ann["rotation"]).astype(np.float32)
        local = (global_voxel_centers - center) @ rot
        half = size / 2.0
        inside = np.all(np.abs(local) <= half[None, :], axis=1)
        labels[inside] = category_id_by_name[ann["category_name"]]
        instance_ids[inside] = instance_numeric[ann["instance_token"]]

    return labels, instance_ids


def write_ascii_ply(ply_path: Path, voxel_rows: np.ndarray):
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
                f"{row[0]:.0f} {row[1]:.0f} {row[2]:.0f} "
                f"{int(row[3])} {int(row[4])} {int(row[5])} "
                f"{int(row[6])} {int(row[7])}\n"
            )


def sensor_channel(sample_data_rec, calib_by_token, sensors_by_token):
    calib = calib_by_token[sample_data_rec["calibrated_sensor_token"]]
    sensor = sensors_by_token[calib["sensor_token"]]
    return sensor["channel"], sensor["modality"], calib


def copy_images(sample_token, sample_data_records, indexes, raw_root: Path, output_dir: Path):
    images_dir = output_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)

    camera_meta = {}
    for rec in sample_data_records:
        channel, modality, calib = sensor_channel(
            rec, indexes["calib_by_token"], indexes["sensors_by_token"]
        )
        if modality != "camera" or channel not in CAMERA_CHANNELS or not rec["is_key_frame"]:
            continue
        src = raw_root / rec["filename"]
        dst_name = f"{channel}.jpg"
        dst = images_dir / dst_name
        shutil.copy2(src, dst)
        ego_pose = indexes["ego_pose_by_token"][rec["ego_pose_token"]]
        camera_meta[channel] = {
            "image_path": str(dst.relative_to(output_dir.parent.parent)),
            "source_path": str(src),
            "timestamp": rec["timestamp"],
            "width": rec["width"],
            "height": rec["height"],
            "ego_pose": {
                "translation": ego_pose["translation"],
                "rotation": ego_pose["rotation"],
            },
            "calibrated_sensor": {
                "translation": calib["translation"],
                "rotation": calib["rotation"],
                "camera_intrinsic": calib["camera_intrinsic"],
            },
        }

    return camera_meta


def build_lidar_voxel(sample_data_records, indexes, raw_root: Path, output_dir: Path, voxel_size: float):
    lidar_rec = None
    lidar_calib = None
    lidar_channel = None
    for rec in sample_data_records:
        channel, modality, calib = sensor_channel(
            rec, indexes["calib_by_token"], indexes["sensors_by_token"]
        )
        if channel == "LIDAR_TOP" and rec["is_key_frame"]:
            lidar_rec = rec
            lidar_calib = calib
            lidar_channel = channel
            break

    if lidar_rec is None:
        raise RuntimeError("No keyframe LIDAR_TOP record found.")

    lidar_path = raw_root / lidar_rec["filename"]
    lidar_points = read_lidar_points(lidar_path)
    xyz = lidar_points[:, :3]
    intensity = lidar_points[:, 3]
    ring_index = lidar_points[:, 4].astype(np.int32)
    ego_pose = indexes["ego_pose_by_token"][lidar_rec["ego_pose_token"]]
    voxel_coords, voxel_centers, points_per_voxel, unique_idx = voxelize_points(xyz, voxel_size)
    global_voxel_centers = points_lidar_to_global(voxel_centers, ego_pose, lidar_calib)

    voxel_dir = output_dir / "voxel"
    voxel_dir.mkdir(parents=True, exist_ok=True)
    lidar_meta = {
        "source_lidar_path": str(lidar_path),
        "timestamp": lidar_rec["timestamp"],
        "point_count": int(xyz.shape[0]),
        "voxel_count": int(voxel_coords.shape[0]),
        "voxel_size": voxel_size,
        "ego_pose": {
            "translation": ego_pose["translation"],
            "rotation": ego_pose["rotation"],
        },
        "calibrated_sensor": {
            "translation": lidar_calib["translation"],
            "rotation": lidar_calib["rotation"],
        },
    }
    return (
        lidar_meta,
        voxel_coords,
        voxel_centers,
        global_voxel_centers,
        points_per_voxel,
        intensity[unique_idx],
        ring_index[unique_idx],
    )


def build_annotations(sample_token, indexes):
    annotations = []
    for ann in indexes["annotations_by_sample"][sample_token]:
        category_name = indexes["category_by_token"][ann["instance_token"]]["name"] if ann["instance_token"] in indexes["category_by_token"] else None
        # `instance_token` is not a category token in nuScenes; keep the original token and infer labels from attributes only when available.
        attributes = [
            indexes["attribute_by_token"][tok]["name"]
            for tok in ann["attribute_tokens"]
            if tok in indexes["attribute_by_token"]
        ]
        annotations.append(
            {
                "annotation_token": ann["token"],
                "instance_token": ann["instance_token"],
                "translation": ann["translation"],
                "size_wlh": ann["size"],
                "rotation": ann["rotation"],
                "visibility_token": ann["visibility_token"],
                "num_lidar_pts": ann["num_lidar_pts"],
                "num_radar_pts": ann["num_radar_pts"],
                "attributes": attributes,
                "category_name": category_name,
            }
        )
    return annotations


def build_annotations_fixed(sample_token, indexes):
    # nuScenes category is attached through instance.json, not directly on sample_annotation.
    meta_root = indexes["meta_root"]
    instance_by_token = {rec["token"]: rec for rec in load_json(meta_root / "instance.json")}
    annotations = []
    for ann in indexes["annotations_by_sample"][sample_token]:
        inst = instance_by_token[ann["instance_token"]]
        category_name = indexes["category_by_token"][inst["category_token"]]["name"]
        attributes = [
            indexes["attribute_by_token"][tok]["name"]
            for tok in ann["attribute_tokens"]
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
                "visibility_token": ann["visibility_token"],
                "num_lidar_pts": ann["num_lidar_pts"],
                "num_radar_pts": ann["num_radar_pts"],
                "attributes": attributes,
            }
        )
    return annotations


def category_id_mapping(indexes):
    names = sorted({rec["name"] for rec in indexes["category_by_token"].values()})
    return {name: idx + 1 for idx, name in enumerate(names)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nusc-root", default="raw/NuScens")
    parser.add_argument("--qa-root", default="raw/NuScens-QA")
    parser.add_argument("--output-root", default="processed_data/NuScenes-QA-mini-debug")
    parser.add_argument("--split", default="train", choices=["train", "val"])
    parser.add_argument("--voxel-size", type=float, default=0.5)
    parser.add_argument(
        "--sample-tokens",
        nargs="+",
        default=[
            "ca9a282c9e77460f8360f564131a8af5",
            "3950bd41f74548429c0f7700ff3d8269",
        ],
    )
    parser.add_argument("--max-questions", type=int, default=12)
    parser.add_argument("--clean", action="store_true")
    args = parser.parse_args()

    nusc_root = Path(args.nusc_root)
    qa_root = Path(args.qa_root)
    output_root = Path(args.output_root)
    if args.clean and output_root.exists():
        shutil.rmtree(output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    indexes = build_indexes(nusc_root)
    indexes["meta_root"] = nusc_root / "v1.0-mini"
    qa_file = qa_root / f"NuScenes_{args.split}_questions.json"
    qa_by_sample = group_questions(qa_file, args.sample_tokens)
    category_ids = category_id_mapping(indexes)

    manifest = {
        "dataset": "NuScenes-QA-mini-debug",
        "source_nuscenes_root": str(nusc_root),
        "source_qa_file": str(qa_file),
        "split": args.split,
        "voxel_size": args.voxel_size,
        "voxel_format": {
            "file_type": "ply",
            "vertex_fields": ["x", "y", "z", "red", "green", "blue", "label", "instance_id"],
            "x_y_z_semantics": "discrete voxel indices in lidar frame",
        },
        "samples": [],
    }

    for sample_token in args.sample_tokens:
        if sample_token not in indexes["samples_by_token"]:
            raise KeyError(f"sample_token not found in nuScenes mini: {sample_token}")

        sample_output = output_root / sample_token
        sample_output.mkdir(parents=True, exist_ok=True)

        sample_data_records = indexes["sample_data_by_sample"][sample_token]
        camera_meta = copy_images(sample_token, sample_data_records, indexes, nusc_root, sample_output)
        annotations = build_annotations_fixed(sample_token, indexes)
        (
            lidar_meta,
            voxel_coords,
            voxel_centers,
            global_voxel_centers,
            points_per_voxel,
            voxel_intensity,
            voxel_ring_index,
        ) = build_lidar_voxel(
            sample_data_records, indexes, nusc_root, sample_output, args.voxel_size
        )
        voxel_labels, voxel_instance_ids = assign_voxel_labels(
            global_voxel_centers, annotations, category_ids
        )
        grayscale = np.clip((voxel_intensity / max(voxel_intensity.max(), 1.0)) * 255.0, 0, 255).astype(
            np.uint8
        )
        voxel_rows = np.column_stack(
            [
                voxel_coords.astype(np.float32),
                grayscale,
                grayscale,
                grayscale,
                voxel_labels,
                voxel_instance_ids,
            ]
        )
        voxel_ply_path = sample_output / "voxel" / f"{sample_token}_lidar_top_voxel_{args.voxel_size:.2f}.ply"
        write_ascii_ply(voxel_ply_path, voxel_rows)
        lidar_meta["voxel_path"] = str(voxel_ply_path.relative_to(output_root))
        lidar_meta["voxel_color_source"] = "lidar intensity mapped to grayscale"
        lidar_meta["voxel_label_source"] = "3D bbox containment against nuScenes sample_annotation"
        lidar_meta["voxel_instance_source"] = "instance_token mapped to per-sample integer ids"

        sample_questions = qa_by_sample.get(sample_token, [])[: args.max_questions]

        sample_info = indexes["samples_by_token"][sample_token]
        metadata = {
            "sample_token": sample_token,
            "scene_token": sample_info["scene_token"],
            "timestamp": sample_info["timestamp"],
            "images": camera_meta,
            "lidar": lidar_meta,
            "annotations_3d": annotations,
            "qa_examples": sample_questions,
        }

        metadata_path = sample_output / "metadata.json"
        with metadata_path.open("w") as f:
            json.dump(metadata, f, indent=2)

        manifest["samples"].append(
            {
                "sample_token": sample_token,
                "metadata_path": str(metadata_path.relative_to(output_root)),
                "camera_count": len(camera_meta),
                "qa_count": len(sample_questions),
                "annotation_count": len(annotations),
                "lidar_point_count": lidar_meta["point_count"],
                "voxel_count": lidar_meta["voxel_count"],
                "voxel_path": lidar_meta["voxel_path"],
            }
        )

    manifest_path = output_root / "manifest.json"
    with manifest_path.open("w") as f:
        json.dump(manifest, f, indent=2)

    print(f"Wrote debug subset to {output_root}")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

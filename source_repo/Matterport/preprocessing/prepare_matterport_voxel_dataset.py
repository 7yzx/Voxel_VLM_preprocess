import argparse
import json
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import cv2
import imageio.v2 as imageio
import numpy as np
from plyfile import PlyData, PlyElement

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent.parent.parent
if str(THIS_DIR) not in sys.path:
    sys.path.append(str(THIS_DIR))

from SensorData import SensorData  # noqa: E402,F401


IGNORE_LABELS = {
    "",
    "delete",
    "remove",
    "unknown",
    "unlabeled",
    "void",
    "misc",
}


def apply_radial_log_mapping(coords: np.ndarray, r_max: float) -> np.ndarray:
    r = np.linalg.norm(coords, axis=1, keepdims=True)
    r_safe = np.where(r == 0, 1e-6, r)
    r_prime = np.log1p(r)
    coords_log = (coords / r_safe) * r_prime
    r_prime_max = np.log1p(r_max)
    return coords_log / r_prime_max



@dataclass
class SampledFrame:
    source_path: str
    source_index: int
    panorama_uuid: str
    camera_index: int
    yaw_index: int
    intrinsics: np.ndarray
    pose: np.ndarray


def normalize_label(label: str) -> str:
    return label.strip().lower().replace("_", " ")


def zip_member_prefix(zf: zipfile.ZipFile, suffix: str) -> str:
    for name in zf.namelist():
        if name.endswith(suffix):
            return name
    raise FileNotFoundError(f"Could not find member ending with {suffix} in zip file.")


def strip_known_suffix(name: str) -> Tuple[str, str]:
    known_suffixes = [".semseg.json", ".vsegs.json", ".fsegs.json", ".ply"]
    for suffix in known_suffixes:
        if name.endswith(suffix):
            return name[: -len(suffix)], suffix
    return name, Path(name).suffix


def voxelize_points(points_xyz: np.ndarray, voxel_size: float) -> Tuple[np.ndarray, np.ndarray]:
    voxel_coords = np.floor(points_xyz / voxel_size).astype(np.int32)
    unique_coords, unique_idx = np.unique(voxel_coords, axis=0, return_index=True)
    return unique_coords, unique_idx


def write_binary_ply(ply_path: Path, voxel_rows: np.ndarray) -> None:
    vertex = np.empty(
        voxel_rows.shape[0],
        dtype=[
            ("x", "f4"),
            ("y", "f4"),
            ("z", "f4"),
            ("red", "u1"),
            ("green", "u1"),
            ("blue", "u1"),
            ("label", "u4"),
            ("instance_id", "u4"),
        ],
    )
    vertex["x"] = voxel_rows[:, 0].astype(np.float32)
    vertex["y"] = voxel_rows[:, 1].astype(np.float32)
    vertex["z"] = voxel_rows[:, 2].astype(np.float32)
    vertex["red"] = np.clip(voxel_rows[:, 3], 0, 255).astype(np.uint8)
    vertex["green"] = np.clip(voxel_rows[:, 4], 0, 255).astype(np.uint8)
    vertex["blue"] = np.clip(voxel_rows[:, 5], 0, 255).astype(np.uint8)
    vertex["label"] = voxel_rows[:, 6].astype(np.uint32)
    vertex["instance_id"] = voxel_rows[:, 7].astype(np.uint32)
    ply = PlyData([PlyElement.describe(vertex, "vertex")], text=False)
    ply.write(str(ply_path))


def save_matrix(matrix: np.ndarray, path: Path) -> None:
    with path.open("w") as f:
        for row in matrix:
            f.write(" ".join(f"{float(v):.8f}" for v in row) + "\n")


def parse_scan_conf(conf_text: str) -> List[SampledFrame]:
    frames: List[SampledFrame] = []
    current_intrinsics: Optional[np.ndarray] = None
    source_idx = 0

    for raw_line in conf_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if parts[0] == "intrinsics_matrix":
            fx, _, cx, _, fy, cy, _, _, _ = map(float, parts[1:])
            current_intrinsics = np.array(
                [
                    [fx, 0.0, cx, 0.0],
                    [0.0, fy, cy, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ],
                dtype=np.float32,
            )
            continue
        if parts[0] != "scan":
            continue
        color_name = parts[2]
        matrix = np.asarray(list(map(float, parts[3:])), dtype=np.float32).reshape(4, 4)
        stem = Path(color_name).stem
        pano_uuid, camera_token, yaw_token = stem.rsplit("_", 2)
        camera_index = int(camera_token[1:])
        yaw_index = int(yaw_token)
        if current_intrinsics is None:
            raise ValueError(f"Missing intrinsics before scan line for {color_name}")
        frames.append(
            SampledFrame(
                source_path=color_name,
                source_index=source_idx,
                panorama_uuid=pano_uuid,
                camera_index=camera_index,
                yaw_index=yaw_index,
                intrinsics=current_intrinsics.copy(),
                pose=matrix,
            )
        )
        source_idx += 1
    return frames


def uniform_sample_indices(total_count: int, sample_count: int) -> np.ndarray:
    if total_count == 0:
        return np.array([], dtype=np.int32)
    if sample_count <= 0 or sample_count >= total_count:
        return np.arange(total_count, dtype=np.int32)
    return np.unique(np.linspace(0, total_count - 1, sample_count, dtype=np.int32))


def read_region_mesh(zip_path: Path, member_name: str) -> np.ndarray:
    with zipfile.ZipFile(zip_path) as zf:
        with zf.open(member_name) as fp:
            ply = PlyData.read(fp)
    vertex = ply["vertex"].data
    xyz = np.vstack([vertex["x"], vertex["y"], vertex["z"]]).T.astype(np.float32)
    rgb = np.vstack([vertex["red"], vertex["green"], vertex["blue"]]).T.astype(np.uint8)
    return np.hstack([xyz, rgb])


def build_voxel_rows(
    scan_dir: Path,
    voxel_size: float,
    label_name_to_id: Dict[str, int],
) -> Tuple[np.ndarray, Dict[str, int], Dict[str, int]]:
    region_zip = scan_dir / "region_segmentations.zip"
    voxel_blocks: List[np.ndarray] = []
    object_key_to_instance_id: Dict[str, int] = {}
    next_instance_id = 1
    stats = {
        "regions_seen": 0,
        "regions_used": 0,
        "vertices_seen": 0,
        "voxels_written": 0,
    }

    with zipfile.ZipFile(region_zip) as zf:
        region_members: Dict[str, Dict[str, str]] = {}
        for name in zf.namelist():
            stem, suffix = strip_known_suffix(Path(name).name)
            if suffix not in {".semseg.json", ".vsegs.json", ".ply"}:
                continue
            region_members.setdefault(stem, {})
            if suffix == ".semseg.json":
                region_members[stem]["semseg"] = name
            elif suffix == ".vsegs.json":
                region_members[stem]["vsegs"] = name
            elif suffix == ".ply":
                region_members[stem]["ply"] = name

        for region_stem in sorted(region_members.keys()):
            stats["regions_seen"] += 1
            members = region_members[region_stem]
            if "semseg" not in members or "vsegs" not in members or "ply" not in members:
                continue
            semseg = json.loads(zf.read(members["semseg"]))
            vsegs = json.loads(zf.read(members["vsegs"]))
            ply_member = members["ply"]

            vertex_seg_indices = np.asarray(vsegs["segIndices"], dtype=np.int32)
            max_seg_id = int(vertex_seg_indices.max()) if vertex_seg_indices.size else -1
            seg_label_lookup = np.zeros(max_seg_id + 1, dtype=np.int32)
            seg_instance_lookup = np.zeros(max_seg_id + 1, dtype=np.int32)

            has_valid_group = False
            for seg_group in semseg["segGroups"]:
                label_name = normalize_label(seg_group.get("label", ""))
                if label_name in IGNORE_LABELS:
                    continue
                if label_name not in label_name_to_id:
                    label_name_to_id[label_name] = len(label_name_to_id) + 1
                label_id = label_name_to_id[label_name]
                object_key = f"{region_stem}:{int(seg_group.get('objectId', seg_group.get('id', 0)))}"
                if object_key not in object_key_to_instance_id:
                    object_key_to_instance_id[object_key] = next_instance_id
                    next_instance_id += 1
                instance_id = object_key_to_instance_id[object_key]
                has_valid_group = True
                seg_ids = np.asarray(seg_group["segments"], dtype=np.int32)
                seg_ids = seg_ids[(seg_ids >= 0) & (seg_ids <= max_seg_id)]
                seg_label_lookup[seg_ids] = label_id
                seg_instance_lookup[seg_ids] = instance_id

            if not has_valid_group:
                continue

            vertex_label = seg_label_lookup[vertex_seg_indices]
            vertex_instance = seg_instance_lookup[vertex_seg_indices]
            mesh_points = read_region_mesh(region_zip, ply_member)
            stats["vertices_seen"] += int(mesh_points.shape[0])

            valid_mask = vertex_label > 0
            if not np.any(valid_mask):
                continue

            mesh_points = mesh_points[valid_mask]
            vertex_label = vertex_label[valid_mask]
            vertex_instance = vertex_instance[valid_mask]

            # Filter out points beyond R_max = 15.0m to strictly satisfy [-1.0, 1.0] bounds
            r_pts = np.linalg.norm(mesh_points[:, :3], axis=1)
            keep_pts = r_pts <= 15.0
            if not np.any(keep_pts):
                continue
            mesh_points = mesh_points[keep_pts]
            vertex_label = vertex_label[keep_pts]
            vertex_instance = vertex_instance[keep_pts]

            voxel_coords, keep_idx = voxelize_points(mesh_points[:, :3], voxel_size)
            voxel_centers = mesh_points[keep_idx, :3]
            voxel_rgb = mesh_points[keep_idx, 3:6].astype(np.uint8)
            voxel_label = vertex_label[keep_idx].astype(np.int32)
            voxel_instance = vertex_instance[keep_idx].astype(np.int32)
            # Stack grid coords (cols 0:3), physical centers (cols 3:6), rgb (cols 6:9), label (col 9), instance (col 10)
            voxel_blocks.append(np.column_stack([
                voxel_coords.astype(np.float32),
                voxel_centers.astype(np.float32),
                voxel_rgb.astype(np.float32),
                voxel_label.astype(np.float32),
                voxel_instance.astype(np.float32)
            ]))
            stats["regions_used"] += 1

    if not voxel_blocks:
        raise RuntimeError("No labeled voxels generated from region segmentations.")

    merged = np.vstack(voxel_blocks)
    # Deduplicate using the grid coordinates (columns 0:3)
    unique_coords, keep_idx = np.unique(merged[:, :3].astype(np.int32), axis=0, return_index=True)
    deduped = merged[keep_idx]

    # Extract physical voxel centers (columns 3:6) and apply log mapping
    physical_centers = deduped[:, 3:6]
    voxel_coords_log_norm = apply_radial_log_mapping(physical_centers, r_max=15.0)

    # Build final PLY columns: log_norm_x, log_norm_y, log_norm_z, r, g, b, label, instance_id
    final_rows = np.column_stack([
        voxel_coords_log_norm,
        deduped[:, 6:9],  # red, green, blue
        deduped[:, 9],    # label
        deduped[:, 10]    # instance_id
    ])

    order = np.lexsort((voxel_coords_log_norm[:, 2], voxel_coords_log_norm[:, 1], voxel_coords_log_norm[:, 0]))
    final_rows = final_rows[order]
    stats["voxels_written"] = int(final_rows.shape[0])
    return final_rows, stats, label_name_to_id


def export_sampled_color_frames(
    color_zip_path: Path,
    output_dir: Path,
    sampled_frames: Sequence[SampledFrame],
    image_size: Optional[Tuple[int, int]],
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(color_zip_path) as zf:
        names = zf.namelist()
        for frame in sampled_frames:
            member_name = next(
                name for name in names if name.endswith(f"/undistorted_color_images/{frame.source_path}")
            )
            img = imageio.imread(zf.read(member_name))
            if image_size is not None:
                img = cv2.resize(img, (image_size[1], image_size[0]), interpolation=cv2.INTER_NEAREST)
            imageio.imwrite(output_dir / f"{frame.source_index:06d}.jpg", img)


def load_sampling_metadata(scan_dir: Path) -> List[SampledFrame]:
    conf_zip = scan_dir / "undistorted_camera_parameters.zip"
    with zipfile.ZipFile(conf_zip) as zf:
        conf_name = zip_member_prefix(zf, ".conf")
        conf_text = zf.read(conf_name).decode("utf-8")
    return parse_scan_conf(conf_text)


def export_sampled_assets(
    scan_dir: Path,
    output_root: Path,
    split: str,
    scene_id: str,
    sample_count: int,
    image_size: Optional[Tuple[int, int]],
    export_pose: bool,
    export_intrinsic: bool,
) -> Dict[str, int]:
    frames = load_sampling_metadata(scan_dir)
    sampled_indices = uniform_sample_indices(len(frames), sample_count)
    sampled_frames = [frames[idx] for idx in sampled_indices]

    color_dir = output_root / "color" / split / scene_id
    pose_dir = output_root / "pose" / split / scene_id
    intrinsic_dir = output_root / "intrinsic" / split

    export_sampled_color_frames(scan_dir / "undistorted_color_images.zip", color_dir, sampled_frames, image_size)

    if export_pose:
        pose_dir.mkdir(parents=True, exist_ok=True)
        for frame in sampled_frames:
            save_matrix(frame.pose, pose_dir / f"{frame.source_index:06d}.txt")

    if export_intrinsic and sampled_frames:
        intrinsic_dir.mkdir(parents=True, exist_ok=True)
        save_matrix(sampled_frames[0].intrinsics, intrinsic_dir / f"intrinsic_color_{scene_id}.txt")

    manifest = [
        {
            "frame_index": frame.source_index,
            "panorama_uuid": frame.panorama_uuid,
            "camera_index": frame.camera_index,
            "yaw_index": frame.yaw_index,
            "color_path": str((color_dir / f"{frame.source_index:06d}.jpg").relative_to(output_root)),
        }
        for frame in sampled_frames
    ]
    metadata_dir = output_root / "metadata" / split
    metadata_dir.mkdir(parents=True, exist_ok=True)
    with (metadata_dir / f"{scene_id}_sampled_frames.json").open("w") as f:
        json.dump(manifest, f, indent=2)
    return {"sampled_frame_count": len(sampled_frames)}


def process_scan(
    scan_dir: Path,
    output_root: Path,
    split: str,
    voxel_size: float,
    sample_count: int,
    image_size: Optional[Tuple[int, int]],
    export_pose: bool,
    export_intrinsic: bool,
) -> Dict[str, object]:
    scene_id = scan_dir.name
    label_name_to_id: Dict[str, int] = {}
    voxel_rows, voxel_stats, label_name_to_id = build_voxel_rows(scan_dir, voxel_size, label_name_to_id)

    point_cloud_dir = output_root / "point_cloud" / split
    point_cloud_dir.mkdir(parents=True, exist_ok=True)
    voxel_path = point_cloud_dir / f"{scene_id}_voxel_{voxel_size:g}.ply"
    write_binary_ply(voxel_path, voxel_rows)

    sampling_stats = export_sampled_assets(
        scan_dir=scan_dir,
        output_root=output_root,
        split=split,
        scene_id=scene_id,
        sample_count=sample_count,
        image_size=image_size,
        export_pose=export_pose,
        export_intrinsic=export_intrinsic,
    )

    metadata_dir = output_root / "metadata" / split
    metadata_dir.mkdir(parents=True, exist_ok=True)
    with (metadata_dir / f"{scene_id}_label_map.json").open("w") as f:
        json.dump({"label_name_to_id": label_name_to_id, "voxel_size": voxel_size}, f, indent=2, sort_keys=True)

    result = {
        "scene_id": scene_id,
        "split": split,
        "voxel_path": str(voxel_path.relative_to(output_root)),
        "voxel_count": int(voxel_rows.shape[0]),
        "label_count": len(label_name_to_id),
    }
    result.update(voxel_stats)
    result.update(sampling_stats)
    return result


def discover_scan_dirs(raw_root: Path, scene_ids: Optional[Iterable[str]]) -> List[Path]:
    scans_root = raw_root / "v1" / "scans"
    if scene_ids:
        return [scans_root / scene_id for scene_id in scene_ids]
    return sorted(path for path in scans_root.iterdir() if path.is_dir())


def parse_image_size(value: Optional[str]) -> Optional[Tuple[int, int]]:
    if not value:
        return None
    width_str, height_str = value.lower().split("x")
    return int(height_str), int(width_str)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare Matterport scans into ScanQA-style voxel and sampled-frame outputs.")
    parser.add_argument("--raw-root", type=Path, default=REPO_ROOT / "raw" / "Matterport")
    parser.add_argument("--output-root", type=Path, default=REPO_ROOT / "processed_data" / "matterport")
    parser.add_argument("--split", default="train")
    parser.add_argument("--scene-id", action="append", dest="scene_ids")
    parser.add_argument("--voxel-size", type=float, default=0.1)
    parser.add_argument("--sample-count", type=int, default=24)
    parser.add_argument("--image-size", type=str, default=None, help="WIDTHxHEIGHT, e.g. 640x512")
    parser.add_argument("--export-pose", action="store_true")
    parser.add_argument("--export-intrinsic", action="store_true")
    args = parser.parse_args()

    image_size = parse_image_size(args.image_size)
    scan_dirs = discover_scan_dirs(args.raw_root, args.scene_ids)
    if not scan_dirs:
        raise FileNotFoundError("No Matterport scan directories found.")

    results = []
    for scan_dir in scan_dirs:
        if not scan_dir.exists():
            raise FileNotFoundError(f"Scan directory not found: {scan_dir}")
        print(f"Processing {scan_dir.name} ...")
        result = process_scan(
            scan_dir=scan_dir,
            output_root=args.output_root,
            split=args.split,
            voxel_size=args.voxel_size,
            sample_count=args.sample_count,
            image_size=image_size,
            export_pose=args.export_pose,
            export_intrinsic=args.export_intrinsic,
        )
        print(
            f"  voxel_count={result['voxel_count']} sampled_frame_count={result['sampled_frame_count']} label_count={result['label_count']}"
        )
        results.append(result)

    summary_path = args.output_root / "metadata" / args.split / "summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    with summary_path.open("w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()

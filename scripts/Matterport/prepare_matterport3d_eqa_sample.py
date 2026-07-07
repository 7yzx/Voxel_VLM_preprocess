#!/usr/bin/env python3
import argparse
import gzip
import json
import os
import shutil
import sys
import tempfile
import types
import urllib.request
import zipfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

THIS_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = THIS_DIR.parents[1]
MATTERPORT_PREPROCESS_DIR = PROJECT_ROOT / "source_repo" / "Matterport" / "preprocessing"
BASE_URL = "http://kaldir.vc.cit.tum.de/matterport/v1/scans"
REQUIRED_FILE_TYPES = [
    "region_segmentations",
    "undistorted_camera_parameters",
    "undistorted_color_images",
]
VOXEL_FIELDS = ["x", "y", "z", "red", "green", "blue", "label", "instance_id"]


def is_metric_distance_question(question: str) -> bool:
    if not isinstance(question, str):
        return False
    q = question.lower()
    keywords = ["meter", "meters", " m ", "how far", "distance"]
    if any(kw in q for kw in keywords):
        return True
    import re
    if re.search(r'\b\d+m\b', q):
        return True
    return False



def load_json(path: Path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as f:
            return json.load(f)
    with path.open("r") as f:
        return json.load(f)


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def rel_path(path: Optional[Path], dataset_parent: Path) -> Optional[str]:
    if path is None:
        return None
    return str(path.relative_to(dataset_parent))


def parse_image_size(value: Optional[str]) -> Optional[Tuple[int, int]]:
    if not value:
        return None
    width_str, height_str = value.lower().split("x")
    return int(height_str), int(width_str)


def scene_id_from_episode(scene_id: str) -> str:
    return Path(scene_id).stem


def habitat_to_matterport(position: List[float]) -> np.ndarray:
    pos = np.asarray(position, dtype=np.float32)
    return np.array([pos[0], -pos[2], pos[1]], dtype=np.float32)


def target_bbox(entry: dict) -> Optional[dict]:
    for bbox in entry.get("info", {}).get("bboxes", []):
        if bbox.get("target"):
            return bbox
    return None


def install_cv2_stub_if_needed() -> None:
    try:
        import cv2 as _cv2  # noqa: F401
    except ModuleNotFoundError:
        cv2_stub = types.ModuleType("cv2")
        cv2_stub.INTER_NEAREST = 0

        def _missing_resize(*_args, **_kwargs):
            raise RuntimeError("opencv-python is required when --image-size is used.")

        cv2_stub.resize = _missing_resize
        sys.modules["cv2"] = cv2_stub


def load_process_scan():
    if str(MATTERPORT_PREPROCESS_DIR) not in sys.path:
        sys.path.append(str(MATTERPORT_PREPROCESS_DIR))
    install_cv2_stub_if_needed()
    try:
        from prepare_matterport_voxel_dataset import process_scan
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "Matterport processing dependencies are missing. Install the dependency named in the error, "
            "then re-run. For image export this usually includes imageio and plyfile; opencv-python is "
            "only needed when --image-size is used."
        ) from exc
    return process_scan


def scan_dir(raw_root: Path, scene_id: str) -> Path:
    return raw_root / "v1" / "scans" / scene_id


def required_files(raw_root: Path, scene_id: str) -> List[Path]:
    root = scan_dir(raw_root, scene_id)
    return [root / f"{file_type}.zip" for file_type in REQUIRED_FILE_TYPES]


def missing_required_files(raw_root: Path, scene_id: str) -> List[Path]:
    return [path for path in required_files(raw_root, scene_id) if not path.exists()]


def download_file(url: str, out_file: Path) -> None:
    out_file.parent.mkdir(parents=True, exist_ok=True)
    if out_file.exists():
        print(f"[skip] {out_file} already exists")
        return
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


def download_scene_minimal(raw_root: Path, scene_id: str, accept_tos: bool) -> None:
    if not accept_tos:
        raise RuntimeError(
            "Matterport3D requires accepting its terms of use. Re-run with "
            "--download-missing --accept-matterport-tos only if you have accepted them."
        )
    for file_type in REQUIRED_FILE_TYPES:
        url = f"{BASE_URL}/{scene_id}/{file_type}.zip"
        out_file = scan_dir(raw_root, scene_id) / f"{file_type}.zip"
        download_file(url, out_file)


def load_episodes(eqa_root: Path, split: str) -> List[dict]:
    path = eqa_root / split / f"{split}.json.gz"
    if not path.exists():
        alt = eqa_root / split / f"{split}.json"
        path = alt if alt.exists() else path
    data = load_json(path)
    return data["episodes"]


def ordered_unique_scene_ids(episodes: Iterable[dict]) -> List[str]:
    scene_ids: List[str] = []
    seen = set()
    for episode in episodes:
        scene_id = scene_id_from_episode(episode["scene_id"])
        if scene_id not in seen:
            scene_ids.append(scene_id)
            seen.add(scene_id)
    return scene_ids


def choose_scene_ids(raw_root: Path, episodes: Sequence[dict], max_scenes: int) -> List[str]:
    candidates = ordered_unique_scene_ids(episodes)
    available = [scene_id for scene_id in candidates if not missing_required_files(raw_root, scene_id)]
    if available:
        return available[:max_scenes]
    return candidates[:max_scenes]


def first_n_episodes_for_scenes(episodes: Sequence[dict], scene_ids: set[str], limit: int) -> List[dict]:
    selected = []
    for episode in episodes:
        if scene_id_from_episode(episode["scene_id"]) not in scene_ids:
            continue
        selected.append(episode)
        if limit > 0 and len(selected) >= limit:
            break
    return selected


def parse_scan_conf(conf_text: str) -> List[dict]:
    frames = []
    current_intrinsics = None
    source_index = 0
    for raw_line in conf_text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parts = line.split()
        if parts[0] == "intrinsics_matrix":
            fx, _, cx, _, fy, cy, _, _, _ = map(float, parts[1:])
            current_intrinsics = np.array(
                [[fx, 0.0, cx, 0.0], [0.0, fy, cy, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
                dtype=np.float32,
            )
            continue
        if parts[0] != "scan":
            continue
        color_name = parts[2]
        pose = np.asarray(list(map(float, parts[3:])), dtype=np.float32).reshape(4, 4)
        frames.append(
            {
                "source_index": source_index,
                "source_path": color_name,
                "intrinsics": current_intrinsics.copy() if current_intrinsics is not None else None,
                "pose": pose,
                "translation": pose[:3, 3].astype(np.float32),
            }
        )
        source_index += 1
    return frames


def load_scan_frames(raw_root: Path, scene_id: str) -> List[dict]:
    conf_zip = scan_dir(raw_root, scene_id) / "undistorted_camera_parameters.zip"
    with zipfile.ZipFile(conf_zip) as zf:
        conf_name = next(name for name in zf.namelist() if name.endswith(".conf"))
        conf_text = zf.read(conf_name).decode("utf-8")
    return parse_scan_conf(conf_text)


def rank_relevant_frames(scene_frames: List[dict], goal: Optional[dict], top_k: int) -> List[dict]:
    if not scene_frames:
        return []
    if goal is None:
        return scene_frames[:top_k] if top_k > 0 else scene_frames
    goal_points = [habitat_to_matterport(goal["position"])]
    for view_point in goal.get("view_points", []):
        goal_points.append(habitat_to_matterport(view_point["position"]))
    ranked = sorted(
        scene_frames,
        key=lambda frame: min(float(np.linalg.norm(frame["translation"] - point)) for point in goal_points),
    )
    return ranked[:top_k] if top_k > 0 else ranked


def export_ranked_frames(
    raw_root: Path,
    scene_id: str,
    frames: List[dict],
    output_dir: Path,
    image_size: Optional[Tuple[int, int]],
) -> List[Path]:
    if not frames:
        return []
    try:
        import imageio.v2 as imageio
    except ModuleNotFoundError as exc:
        raise RuntimeError("imageio is required to export Matterport color frames.") from exc
    cv2 = None
    if image_size is not None:
        try:
            import cv2
        except ModuleNotFoundError as exc:
            raise RuntimeError("opencv-python is required when --image-size is used.") from exc

    output_dir.mkdir(parents=True, exist_ok=True)
    color_zip = scan_dir(raw_root, scene_id) / "undistorted_color_images.zip"
    exported_paths = []
    with zipfile.ZipFile(color_zip) as zf:
        names = zf.namelist()
        for rank, frame in enumerate(frames):
            member_name = next(
                name for name in names if name.endswith(f"/undistorted_color_images/{frame['source_path']}")
            )
            image = imageio.imread(zf.read(member_name))
            if image_size is not None:
                image = cv2.resize(image, (image_size[1], image_size[0]), interpolation=cv2.INTER_NEAREST)
            out_path = output_dir / f"{frame['source_index']:06d}_rank{rank:02d}.jpg"
            imageio.imwrite(out_path, image)
            exported_paths.append(out_path)
    return exported_paths


def find_voxel_path(output_root: Path, split: str, scene_id: str) -> Optional[Path]:
    matches = sorted((output_root / "point_cloud" / split).glob(f"{scene_id}_voxel_*.ply"))
    return matches[0] if matches else None


def collect_scene_assets(raw_root: Path, output_root: Path, split: str, scene_id: str) -> dict:
    metadata_dir = output_root / "metadata" / split
    intrinsic_dir = output_root / "intrinsic" / split
    pose_dir = output_root / "pose" / split / scene_id
    color_dir = output_root / "color" / split / scene_id
    return {
        "scene_id": scene_id,
        "voxel_path": find_voxel_path(output_root, split, scene_id),
        "color_paths": sorted(color_dir.glob("*.jpg")),
        "pose_paths": sorted(pose_dir.glob("*.txt")),
        "intrinsic_paths": sorted(intrinsic_dir.glob(f"*{scene_id}.txt")),
        "sampled_frames_path": metadata_dir / f"{scene_id}_sampled_frames.json",
        "label_map_path": metadata_dir / f"{scene_id}_label_map.json",
        "scene_metadata_path": metadata_dir / f"{scene_id}.json",
        "scan_frames": load_scan_frames(raw_root, scene_id),
    }


def write_scene_metadata(output_root: Path, split: str, result: dict) -> Path:
    scene_id = result["scene_id"]
    metadata_dir = output_root / "metadata" / split
    metadata_path = metadata_dir / f"{scene_id}.json"
    payload = {
        "dataset": "Matterport3D_EQA",
        "scene_id": scene_id,
        "split": split,
        "voxel_format": {
            "file_type": "ply",
            "vertex_fields": VOXEL_FIELDS,
            "x_y_z_semantics": "discrete voxel indices from Matterport region mesh coordinates",
        },
        "processing_result": result,
        "sampled_frames_path": str((metadata_dir / f"{scene_id}_sampled_frames.json").relative_to(output_root.parent)),
        "label_map_path": str((metadata_dir / f"{scene_id}_label_map.json").relative_to(output_root.parent)),
    }
    write_json(metadata_path, payload)
    return metadata_path


def question_object_fields(episode: dict) -> Tuple[List[int], List[str]]:
    goal = episode.get("goals", [{}])[0] if episode.get("goals") else {}
    object_id = goal.get("object_id")
    object_name = goal.get("object_name") or goal.get("object_category")
    return ([] if object_id is None else [object_id], [] if object_name is None else [object_name])


def build_qa_record(
    episode: dict,
    split: str,
    assets: dict,
    raw_root: Path,
    output_root: Path,
    image_size: Optional[Tuple[int, int]],
    top_k_images: int,
) -> dict:
    dataset_parent = output_root.parent
    scene_id = assets["scene_id"]
    question = episode["question"]
    goal = episode["goals"][0] if episode.get("goals") else None
    ranked_frames = rank_relevant_frames(assets["scan_frames"], goal, top_k_images)
    relevant_images = export_ranked_frames(
        raw_root=raw_root,
        scene_id=scene_id,
        frames=ranked_frames,
        output_dir=output_root / "color" / split / scene_id / f"ep_{episode['episode_id']}",
        image_size=image_size,
    )
    if not relevant_images:
        relevant_images = assets["color_paths"][:top_k_images] if top_k_images > 0 else assets["color_paths"]

    ranked_pose_paths = []
    for frame in ranked_frames:
        pose_path = output_root / "pose" / split / scene_id / f"{frame['source_index']:06d}.txt"
        if pose_path.exists():
            ranked_pose_paths.append(pose_path)
    if not ranked_pose_paths:
        ranked_pose_paths = assets["pose_paths"][:top_k_images] if top_k_images > 0 else assets["pose_paths"]

    object_ids, object_names = question_object_fields(episode)
    answer = question.get("answer_text")
    bbox = target_bbox(episode)
    return {
        "sample_id": f"mp3d_{scene_id}_ep{episode['episode_id']}",
        "dataset": "Matterport3D_EQA",
        "source_dataset": "eqa_mp3d_v1",
        "split": split,
        "episode_id": episode["episode_id"],
        "scene_id": scene_id,
        "scene_asset_id": episode["scene_id"],
        "question_id": f"{split}-{scene_id}-ep{episode['episode_id']}",
        "question": question["question_text"],
        "answers": [] if answer is None else [answer],
        "answer": answer,
        "question_type": question.get("question_type"),
        "object_ids": object_ids,
        "object_names": object_names,
        "voxel_path": rel_path(assets["voxel_path"], dataset_parent),
        "image_paths": [rel_path(path, dataset_parent) for path in relevant_images],
        "pose_paths": [rel_path(path, dataset_parent) for path in ranked_pose_paths],
        "intrinsic_paths": [rel_path(path, dataset_parent) for path in assets["intrinsic_paths"]],
        "metadata_path": rel_path(assets["scene_metadata_path"], dataset_parent),
        "sampled_frames_path": rel_path(assets["sampled_frames_path"], dataset_parent)
        if assets["sampled_frames_path"].exists()
        else None,
        "label_map_path": rel_path(assets["label_map_path"], dataset_parent)
        if assets["label_map_path"].exists()
        else None,
        "start_position": episode.get("start_position"),
        "start_rotation": episode.get("start_rotation"),
        "start_room": episode.get("start_room"),
        "goal": goal,
        "goal_matterport_position": habitat_to_matterport(goal["position"]).tolist() if goal is not None else None,
        "relevant_frame_indices": [frame["source_index"] for frame in ranked_frames],
        "relevant_frame_source_paths": [frame["source_path"] for frame in ranked_frames],
        "target_bbox": bbox,
        "source": {
            "question_meta": episode.get("info", {}).get("question_meta", []),
            "question_answers_entropy": episode.get("info", {}).get("question_answers_entropy"),
            "raw_scene_id": episode.get("scene_id"),
        },
    }


def parse_splits(values: Sequence[str]) -> List[str]:
    splits: List[str] = []
    for value in values:
        for item in value.split(","):
            item = item.strip()
            if item:
                splits.append(item)
    return splits


def print_missing_guidance(raw_root: Path, missing_by_scene: Dict[str, List[Path]]) -> None:
    if not missing_by_scene:
        return
    print("\nMissing Matterport3D raw files:")
    for scene_id, paths in missing_by_scene.items():
        print(f"  {scene_id}:")
        for path in paths:
            print(f"    - {path}")
    scene_ids = " ".join(missing_by_scene.keys())
    print("\nTo download only the required small-sample file types after accepting Matterport3D terms:")
    print(
        "  python scripts/Matterport/prepare_matterport3d_eqa_sample.py "
        f"--raw-root {raw_root} --scene-id {scene_ids} "
        "--download-missing --accept-matterport-tos"
    )
    print("Required file types: " + ", ".join(f"{name}.zip" for name in REQUIRED_FILE_TYPES))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare a small Matterport3D + MP3D-EQA subset into ScanQA-style processed outputs."
    )
    parser.add_argument("--eqa-root", type=Path, default=PROJECT_ROOT / "raw" / "eqa_mp3d_v1")
    parser.add_argument("--raw-root", type=Path, default=PROJECT_ROOT / "raw" / "Matterport")
    parser.add_argument("--output-root", type=Path, default=PROJECT_ROOT / "processed" / "Matterport3D_EQA")
    parser.add_argument("--splits", nargs="+", default=["train", "val"], help="Splits to process, e.g. train val")
    parser.add_argument("--scene-id", nargs="*", default=None, help="Optional explicit Matterport scene ids.")
    parser.add_argument("--max-scenes", type=int, default=2)
    parser.add_argument("--max-episodes-per-split", type=int, default=12)
    parser.add_argument("--voxel-size", type=float, default=0.1)
    parser.add_argument("--sample-count", type=int, default=24)
    parser.add_argument("--top-k-images", type=int, default=2)
    parser.add_argument("--image-size", default=None, help="WIDTHxHEIGHT, e.g. 640x512. Omit to keep original size.")
    parser.add_argument("--download-missing", action="store_true")
    parser.add_argument("--accept-matterport-tos", action="store_true")
    args = parser.parse_args()

    splits = parse_splits(args.splits)
    image_size = parse_image_size(args.image_size)
    output_root = args.output_root
    output_root.mkdir(parents=True, exist_ok=True)

    episodes_by_split = {split: load_episodes(args.eqa_root, split) for split in splits}
    selected_by_split: Dict[str, List[str]] = {}
    for split, episodes in episodes_by_split.items():
        if args.scene_id:
            selected_by_split[split] = args.scene_id[: args.max_scenes]
        else:
            selected_by_split[split] = choose_scene_ids(args.raw_root, episodes, args.max_scenes)

    selected_scenes = sorted({scene_id for ids in selected_by_split.values() for scene_id in ids})
    missing_by_scene = {
        scene_id: missing_required_files(args.raw_root, scene_id)
        for scene_id in selected_scenes
        if missing_required_files(args.raw_root, scene_id)
    }

    if missing_by_scene and args.download_missing:
        for scene_id in list(missing_by_scene.keys()):
            download_scene_minimal(args.raw_root, scene_id, args.accept_matterport_tos)
        missing_by_scene = {
            scene_id: missing_required_files(args.raw_root, scene_id)
            for scene_id in selected_scenes
            if missing_required_files(args.raw_root, scene_id)
        }

    if missing_by_scene:
        print_missing_guidance(args.raw_root, missing_by_scene)

    processed_results = []
    qa_counts: Dict[str, int] = {}
    process_scan = load_process_scan() if any(scene_id not in missing_by_scene for scene_id in selected_scenes) else None

    for split in splits:
        qa_records = []
        split_scene_ids = [scene_id for scene_id in selected_by_split[split] if scene_id not in missing_by_scene]
        for scene_id in split_scene_ids:
            print(f"Processing Matterport scene {scene_id} ({split}) ...")
            result = process_scan(
                scan_dir=scan_dir(args.raw_root, scene_id),
                output_root=output_root,
                split=split,
                voxel_size=args.voxel_size,
                sample_count=args.sample_count,
                image_size=image_size,
                export_pose=True,
                export_intrinsic=True,
            )
            write_scene_metadata(output_root, split, result)
            processed_results.append(result)

        scene_filter = set(split_scene_ids)
        selected_episodes = first_n_episodes_for_scenes(episodes_by_split[split], scene_filter, args.max_episodes_per_split)
        for episode in selected_episodes:
            question_text = episode.get("question", {}).get("question_text", "")
            if is_metric_distance_question(question_text):
                continue
            scene_id = scene_id_from_episode(episode["scene_id"])
            assets = collect_scene_assets(args.raw_root, output_root, split, scene_id)
            if assets["voxel_path"] is None:
                continue
            qa_records.append(build_qa_record(episode, split, assets, args.raw_root, output_root, image_size, args.top_k_images))

        write_json(output_root / "qa" / f"{split}_qa.json", qa_records)
        qa_counts[split] = len(qa_records)

    manifest = {
        "dataset": "Matterport3D_EQA",
        "source_dataset": "eqa_mp3d_v1 + Matterport3D",
        "raw_root": str(args.raw_root),
        "eqa_root": str(args.eqa_root),
        "output_root": str(output_root),
        "splits": splits,
        "selected_scenes": selected_by_split,
        "missing_scenes": {scene_id: [str(path) for path in paths] for scene_id, paths in missing_by_scene.items()},
        "voxel_size": args.voxel_size,
        "voxel_format": {
            "file_type": "ply",
            "vertex_fields": VOXEL_FIELDS,
            "x_y_z_semantics": "discrete voxel indices from Matterport region mesh coordinates",
        },
        "processed_results": processed_results,
        "qa_counts": qa_counts,
    }
    write_json(output_root / "manifest.json", manifest)

    if not processed_results:
        raise SystemExit(
            "No Matterport scenes were processed. Provide the missing raw files listed above, or use "
            "--download-missing after accepting the Matterport3D terms."
        )

    print(f"Wrote Matterport3D_EQA subset to {output_root}")
    print(json.dumps({"processed_scene_count": len(processed_results), "qa_counts": qa_counts}, indent=2))


if __name__ == "__main__":
    main()

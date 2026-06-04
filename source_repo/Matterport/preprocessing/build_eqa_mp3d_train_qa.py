import argparse
import gzip
import json
import zipfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import cv2
import imageio.v2 as imageio
import numpy as np


THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent.parent.parent


def load_json(path: Path):
    if path.suffix == ".gz":
        with gzip.open(path, "rt") as f:
            return json.load(f)
    with path.open() as f:
        return json.load(f)


def scene_id_from_episode(scene_id: str) -> str:
    return Path(scene_id).stem


def rel_str(path: Path, root: Path) -> str:
    return str(path.relative_to(root))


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
    scan_dir = raw_root / "v1" / "scans" / scene_id
    conf_zip = scan_dir / "undistorted_camera_parameters.zip"
    with zipfile.ZipFile(conf_zip) as zf:
        conf_name = next(name for name in zf.namelist() if name.endswith(".conf"))
        conf_text = zf.read(conf_name).decode("utf-8")
    return parse_scan_conf(conf_text)


def habitat_to_matterport(position: List[float]) -> np.ndarray:
    pos = np.asarray(position, dtype=np.float32)
    return np.array([pos[0], -pos[2], pos[1]], dtype=np.float32)


def rank_relevant_frames(scene_frames: List[dict], goal: Optional[dict], top_k: int) -> List[dict]:
    if not scene_frames:
        return []
    if goal is None:
        return scene_frames[:top_k] if top_k > 0 else scene_frames

    candidates = []
    goal_points = [habitat_to_matterport(goal["position"])]
    for view_point in goal.get("view_points", []):
        goal_points.append(habitat_to_matterport(view_point["position"]))

    for frame in scene_frames:
        best_distance = min(float(np.linalg.norm(frame["translation"] - point)) for point in goal_points)
        candidates.append((best_distance, frame))

    candidates.sort(key=lambda item: item[0])
    ranked = [frame for _, frame in candidates]
    if top_k > 0:
        return ranked[:top_k]
    return ranked


def export_ranked_frames(
    raw_root: Path,
    scene_id: str,
    frames: List[dict],
    output_dir: Path,
    image_size: Optional[tuple[int, int]],
) -> List[Path]:
    if not frames:
        return []
    output_dir.mkdir(parents=True, exist_ok=True)
    color_zip = raw_root / "v1" / "scans" / scene_id / "undistorted_color_images.zip"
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


def collect_processed_scene_assets(processed_root: Path, split: str) -> Dict[str, Dict[str, object]]:
    point_cloud_dir = processed_root / "point_cloud" / split
    intrinsic_dir = processed_root / "intrinsic" / split
    metadata_dir = processed_root / "metadata" / split

    assets: Dict[str, Dict[str, object]] = {}

    for voxel_path in sorted(point_cloud_dir.glob("*_voxel_*.ply")):
        scene_id = voxel_path.name.split("_voxel_")[0]
        sampled_manifest = metadata_dir / f"{scene_id}_sampled_frames.json"
        label_map = metadata_dir / f"{scene_id}_label_map.json"
        intrinsic_files = sorted(intrinsic_dir.glob(f"intrinsic_*_{scene_id}.txt"))
        assets[scene_id] = {
            "voxel_path": voxel_path,
            "intrinsic_paths": intrinsic_files,
            "sampled_frames_path": sampled_manifest if sampled_manifest.exists() else None,
            "label_map_path": label_map if label_map.exists() else None,
        }
    return assets


def target_bbox(entry: dict) -> Optional[dict]:
    for bbox in entry.get("info", {}).get("bboxes", []):
        if bbox.get("target"):
            return bbox
    return None


def to_training_sample(
    episode: dict,
    scene_assets: dict,
    split: str,
    dataset_root: Path,
    raw_root: Path,
    relevant_output_root: Path,
    image_size: Optional[tuple[int, int]],
    relevant_top_k: int,
) -> dict:
    scene_id = scene_id_from_episode(episode["scene_id"])
    question = episode["question"]
    goal = episode["goals"][0] if episode.get("goals") else None
    bbox = target_bbox(episode)
    ranked_frames = rank_relevant_frames(scene_assets["scan_frames"], goal, relevant_top_k)
    relevant_images = export_ranked_frames(
        raw_root=raw_root,
        scene_id=scene_id,
        frames=ranked_frames,
        output_dir=relevant_output_root / split / scene_id / f"ep_{episode['episode_id']}",
        image_size=image_size,
    )

    sample = {
        "sample_id": f"mp3d_{scene_id}_ep{episode['episode_id']}",
        "dataset": "eqa_mp3d_v1",
        "split": split,
        "episode_id": episode["episode_id"],
        "scene_id": scene_id,
        "scene_asset_id": episode["scene_id"],
        "question": question["question_text"],
        "answer": question["answer_text"],
        "question_type": question.get("question_type"),
        "voxel_path": rel_str(scene_assets["voxel_path"], dataset_root),
        "image_paths": [rel_str(path, dataset_root) for path in relevant_images],
        "intrinsic_paths": [rel_str(path, dataset_root) for path in scene_assets["intrinsic_paths"]],
        "sampled_frames_path": (
            rel_str(scene_assets["sampled_frames_path"], dataset_root)
            if scene_assets["sampled_frames_path"] is not None
            else None
        ),
        "label_map_path": (
            rel_str(scene_assets["label_map_path"], dataset_root)
            if scene_assets["label_map_path"] is not None
            else None
        ),
        "start_position": episode.get("start_position"),
        "start_rotation": episode.get("start_rotation"),
        "start_room": episode.get("start_room"),
        "goal": goal,
        "goal_matterport_position": habitat_to_matterport(goal["position"]).tolist() if goal is not None else None,
        "relevant_frame_indices": [frame["source_index"] for frame in ranked_frames],
        "relevant_frame_source_paths": [frame["source_path"] for frame in ranked_frames],
        "target_bbox": bbox,
        "question_meta": episode.get("info", {}).get("question_meta", []),
        "question_answers_entropy": episode.get("info", {}).get("question_answers_entropy"),
    }
    return sample


def build_samples(
    episodes: Iterable[dict],
    scene_assets_by_id: Dict[str, Dict[str, object]],
    split: str,
    dataset_root: Path,
    raw_root: Path,
    relevant_output_root: Path,
    image_size: Optional[tuple[int, int]],
    relevant_top_k: int,
) -> List[dict]:
    samples = []
    for episode in episodes:
        scene_id = scene_id_from_episode(episode["scene_id"])
        assets = scene_assets_by_id.get(scene_id)
        if not assets:
            continue
        if not assets["scan_frames"] or not assets["voxel_path"]:
            continue
        samples.append(
            to_training_sample(
                episode,
                assets,
                split,
                dataset_root,
                raw_root,
                relevant_output_root,
                image_size,
                relevant_top_k,
            )
        )
    return samples


def write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build trainable QA annotations by joining EQA-MP3D episodes with processed Matterport assets.")
    parser.add_argument("--eqa-train", type=Path, default=REPO_ROOT / "raw" / "eqa_mp3d_v1" / "train" / "train.json")
    parser.add_argument("--eqa-val", type=Path, default=REPO_ROOT / "raw" / "eqa_mp3d_v1" / "val" / "val.json.gz")
    parser.add_argument("--raw-root", type=Path, default=REPO_ROOT / "raw" / "Matterport")
    parser.add_argument("--processed-root", type=Path, default=REPO_ROOT / "processed_data" / "matterport")
    parser.add_argument("--output-dir", type=Path, default=REPO_ROOT / "processed_data" / "matterport" / "qa")
    parser.add_argument("--relevant-image-dir", type=Path, default=REPO_ROOT / "processed_data" / "matterport" / "color_eqa")
    parser.add_argument("--split", default="train")
    parser.add_argument("--scene-id", action="append", dest="scene_ids")
    parser.add_argument("--top-k-images", type=int, default=2)
    parser.add_argument("--image-size", type=str, default="640x512")
    args = parser.parse_args()

    dataset_root = REPO_ROOT
    scene_filter = set(args.scene_ids) if args.scene_ids else None
    processed_assets = collect_processed_scene_assets(args.processed_root, args.split)
    if scene_filter is not None:
        processed_assets = {k: v for k, v in processed_assets.items() if k in scene_filter}

    if not processed_assets:
        raise RuntimeError("No processed Matterport scenes found to join with QA.")

    width_str, height_str = args.image_size.lower().split("x")
    image_size = (int(height_str), int(width_str))
    for scene_id in processed_assets:
        processed_assets[scene_id]["scan_frames"] = load_scan_frames(args.raw_root, scene_id)

    train_data = load_json(args.eqa_train)
    val_data = load_json(args.eqa_val)

    train_episodes = train_data["episodes"]
    val_episodes = val_data["episodes"]
    if scene_filter is not None:
        train_episodes = [ep for ep in train_episodes if scene_id_from_episode(ep["scene_id"]) in scene_filter]
        val_episodes = [ep for ep in val_episodes if scene_id_from_episode(ep["scene_id"]) in scene_filter]

    train_samples = build_samples(
        train_episodes,
        processed_assets,
        "train",
        dataset_root,
        args.raw_root,
        args.relevant_image_dir,
        image_size,
        args.top_k_images,
    )
    val_samples = build_samples(
        val_episodes,
        processed_assets,
        "val",
        dataset_root,
        args.raw_root,
        args.relevant_image_dir,
        image_size,
        args.top_k_images,
    )

    manifest = {
        "dataset": "eqa_mp3d_v1",
        "processed_root": rel_str(args.processed_root, dataset_root),
        "available_scenes": sorted(processed_assets.keys()),
        "train_sample_count": len(train_samples),
        "val_sample_count": len(val_samples),
        "top_k_images": args.top_k_images,
        "relevant_image_dir": rel_str(args.relevant_image_dir, dataset_root),
        "image_ranking": "minimum euclidean distance between all undistorted camera positions and transformed goal/view_points",
    }

    write_json(args.output_dir / "train_qa.json", train_samples)
    write_json(args.output_dir / "val_qa.json", val_samples)
    write_json(args.output_dir / "manifest.json", manifest)

    print(f"Built train samples: {len(train_samples)}")
    print(f"Built val samples: {len(val_samples)}")
    print(f"Output dir: {args.output_dir}")


if __name__ == "__main__":
    main()

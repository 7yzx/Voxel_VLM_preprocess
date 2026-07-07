#!/usr/bin/env python3
import sys
import numpy as np
from pathlib import Path

# Add paths to sys.path
THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parent
sys.path.append(str(REPO_ROOT / "scripts" / "NuScenes"))
sys.path.append(str(REPO_ROOT / "scripts" / "Matterport"))
sys.path.append(str(REPO_ROOT / "source_repo" / "Matterport" / "preprocessing"))

def test_nuscenes_helpers():
    print("Testing NuScenes helpers...")
    from prepare_nuscenes_qa_sample import apply_radial_log_mapping, is_metric_distance_question
    
    # 1. Test is_metric_distance_question
    assert is_metric_distance_question("How many meters is the car on the left?") == True
    assert is_metric_distance_question("What is the distance to the pedestrian?") == True
    assert is_metric_distance_question("What color is the car?") == False
    assert is_metric_distance_question(None) == False
    print("  is_metric_distance_question: PASS")
    
    # 2. Test apply_radial_log_mapping
    coords = np.array([
        [0.0, 0.0, 0.0],
        [10.0, 0.0, 0.0],
        [0.0, 30.0, 40.0],  # norm = 50.0
        [-30.0, -40.0, 0.0], # norm = 50.0
        [60.0, 80.0, 0.0],   # norm = 100.0 (beyond r_max=50)
    ])
    
    r_max = 50.0
    mapped = apply_radial_log_mapping(coords, r_max)
    
    # Check shape
    assert mapped.shape == coords.shape
    
    # Check that origin maps to origin
    assert np.allclose(mapped[0], 0.0)
    
    # Check that points at r_max map to norm = 1.0
    norm_50_1 = np.linalg.norm(mapped[2])
    norm_50_2 = np.linalg.norm(mapped[3])
    assert np.allclose(norm_50_1, 1.0), f"Expected norm 1.0, got {norm_50_1}"
    assert np.allclose(norm_50_2, 1.0), f"Expected norm 1.0, got {norm_50_2}"
    
    # Check that directions are preserved
    dir_orig = coords[2] / np.linalg.norm(coords[2])
    dir_mapped = mapped[2] / np.linalg.norm(mapped[2])
    assert np.allclose(dir_orig, dir_mapped)
    
    # Check that point beyond r_max maps to norm > 1.0 (will be filtered out by build_lidar_voxel)
    norm_100 = np.linalg.norm(mapped[4])
    assert norm_100 > 1.0
    
    print("  apply_radial_log_mapping: PASS")

def test_matterport_helpers():
    print("Testing Matterport helpers...")
    from prepare_matterport_voxel_dataset import apply_radial_log_mapping
    from prepare_matterport3d_eqa_sample import is_metric_distance_question
    
    # 1. Test is_metric_distance_question
    assert is_metric_distance_question("what is the distance in meters?") == True
    assert is_metric_distance_question("which is the red chair?") == False
    assert is_metric_distance_question(123) == False
    print("  is_metric_distance_question: PASS")
    
    # 2. Test apply_radial_log_mapping
    coords = np.array([
        [0.0, 0.0, 0.0],
        [9.0, 12.0, 0.0],  # norm = 15.0
        [-9.0, 0.0, -12.0], # norm = 15.0
    ])
    
    r_max = 15.0
    mapped = apply_radial_log_mapping(coords, r_max)
    
    assert mapped.shape == coords.shape
    assert np.allclose(mapped[0], 0.0)
    
    # Check norm at r_max is exactly 1.0
    assert np.allclose(np.linalg.norm(mapped[1]), 1.0)
    assert np.allclose(np.linalg.norm(mapped[2]), 1.0)
    
    # Check direction is preserved
    dir_orig = coords[1] / np.linalg.norm(coords[1])
    dir_mapped = mapped[1] / np.linalg.norm(mapped[1])
    assert np.allclose(dir_orig, dir_mapped)
    
    print("  apply_radial_log_mapping: PASS")

if __name__ == "__main__":
    test_nuscenes_helpers()
    test_matterport_helpers()
    print("\nAll unit tests passed successfully!")

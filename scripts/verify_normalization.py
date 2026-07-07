#!/usr/bin/env python3
import glob
import numpy as np
from pathlib import Path
from plyfile import PlyData

def check_ply_bounds(filepath):
    print(f"Checking file: {filepath}")
    with open(filepath, 'rb') as f:
        plydata = PlyData.read(f)
    vertex_data = plydata['vertex'].data
    x, y, z = vertex_data['x'], vertex_data['y'], vertex_data['z']
    
    if len(x) == 0:
        print("  Empty point cloud, skipping...")
        return
        
    min_x, max_x = x.min(), x.max()
    min_y, max_y = y.min(), y.max()
    min_z, max_z = z.min(), z.max()
    
    min_val = min(min_x, min_y, min_z)
    max_val = max(max_x, max_y, max_z)
    
    print(f"  X bounds: [{min_x:.6f}, {max_x:.6f}]")
    print(f"  Y bounds: [{min_y:.6f}, {max_y:.6f}]")
    print(f"  Z bounds: [{min_z:.6f}, {max_z:.6f}]")
    print(f"  Overall range: [{min_val:.6f}, {max_val:.6f}]")
    
    # Assert coordinates strictly fall within [-1.0, 1.0]
    assert -1.0 <= min_val <= 1.0, f"Error: min coordinate out of bounds: {min_val}"
    assert -1.0 <= max_val <= 1.0, f"Error: max coordinate out of bounds: {max_val}"
    print("  Validation: PASS")

if __name__ == "__main__":
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parent
    processed_dir = repo_root / "processed"
    
    print(f"Looking for PLY files under: {processed_dir}")
    ply_files = glob.glob(str(processed_dir / "**" / "*.ply"), recursive=True)
    
    if not ply_files:
        print("No PLY files found to validate!")
    else:
        print(f"Found {len(ply_files)} PLY files to validate.")
        for f in sorted(ply_files):
            check_ply_bounds(f)
        print("\nAll PLY files successfully validated and within [-1.0, 1.0] range!")

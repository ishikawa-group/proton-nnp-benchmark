#!/usr/bin/env python3
"""Merge AIMD trajectories from XDATCAR files into extxyz."""
from pathlib import Path
from typing import Optional

from ase.io import read, write

# Paths
AIMD_DIR = Path("2_aimd_tasks")
OUTPUT_FILE = "2_aimd_merged.extxyz"

def _extract_temperature(task_dir: Path) -> Optional[int]:
    name = task_dir.name
    if "K" not in name:
        return None
    try:
        temp_str = name.split("_")[-1].replace("K", "")
        return int(temp_str)
    except Exception:
        return None

def main():
    """Merge all XDATCAR files into single extxyz file."""
    aimd_dirs = sorted(AIMD_DIR.glob("task_*"))
    
    if not aimd_dirs:
        print(f"Error: No AIMD task directories found in {AIMD_DIR}")
        return
    
    print(f"Found {len(aimd_dirs)} AIMD task directories")
    print("=" * 60)
    
    all_structures = []
    
    for aimd_dir in aimd_dirs:
        xdatcar = aimd_dir / "XDATCAR"
        
        if not xdatcar.exists():
            print(f"⚠ {aimd_dir.name}: XDATCAR not found, skipping")
            continue
        
        try:
            structures = read(xdatcar, index=":")
            temperature = _extract_temperature(aimd_dir)
            for i, atoms in enumerate(structures):
                atoms.info["source"] = str(xdatcar)
                atoms.info["frame"] = i
                if temperature is not None:
                    atoms.info["temperature"] = temperature
            all_structures.extend(structures)
            print(f"✓ {aimd_dir.name}: {len(structures)} frames")
        except Exception as e:
            print(f"✗ {aimd_dir.name}: Error reading XDATCAR - {e}")
    
    print("=" * 60)
    
    if not all_structures:
        print("Error: No structures loaded")
        return
    
    # Save merged trajectory
    print(f"Total structures: {len(all_structures)}")
    write(OUTPUT_FILE, all_structures)
    print(f"Saved to: {OUTPUT_FILE}")
    
    # Print statistics
    print("\nStatistics:")
    print(f"  Average atoms per structure: {len(all_structures[0])}")
    print(f"  Total frames: {len(all_structures)}")
    print(f"  File size: {Path(OUTPUT_FILE).stat().st_size / 1024 / 1024:.1f} MB")

if __name__ == "__main__":
    main()

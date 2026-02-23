#!/usr/bin/env python3
import argparse
import json
import re
from pathlib import Path

TOTEN_RE = re.compile(r"free\s+energy\s+TOTEN\s*=\s*([-\d.]+)\s+eV")


def parse_toten(outcar: Path) -> float:
    text = outcar.read_text(errors="ignore")
    matches = TOTEN_RE.findall(text)
    if not matches:
        raise ValueError(f"TOTEN not found in {outcar}")
    return float(matches[-1])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks-dir", default="tasks")
    parser.add_argument("--output", default="e0s.json")
    args = parser.parse_args()

    tasks_dir = Path(args.tasks_dir)
    if not tasks_dir.is_dir():
        raise SystemExit(f"Tasks directory not found: {tasks_dir}")

    e0s = {}
    for d in sorted(tasks_dir.glob("atom_*_*")):
        element = d.name.split("_")[-1]
        outcar = d / "OUTCAR"
        if not outcar.exists():
            raise SystemExit(f"Missing OUTCAR: {outcar}")
        e0s[element] = parse_toten(outcar)

    ordered = {k: e0s[k] for k in ["Ba", "Zr", "Y", "O", "H"] if k in e0s}
    out = Path(args.output)
    out.write_text(json.dumps(ordered, indent=2) + "\n")

    print(f"Saved E0s to {out}")
    for k, v in ordered.items():
        print(f"{k}: {v:.10f} eV")


if __name__ == "__main__":
    main()


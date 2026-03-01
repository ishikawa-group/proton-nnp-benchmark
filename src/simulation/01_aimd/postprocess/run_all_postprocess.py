#!/usr/bin/env python3
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


SCRIPTS = [
    "process_msd.py",
    "process_diffusion.py",
    "process_rdf.py",
    "process_vacf.py",
    "process_ea.py",
]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run all VASPKIT postprocess scripts")
    parser.add_argument("results_root", nargs="?", default="results")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    this_dir = Path(__file__).resolve().parent
    results_root = Path(args.results_root).expanduser().resolve()

    cmd_extra = [str(results_root)]
    if args.overwrite:
        cmd_extra.append("--overwrite")

    failed = 0
    for script in SCRIPTS:
        cmd = [sys.executable, "-u", str(this_dir / script), *cmd_extra]
        print(f"[RUN ] {' '.join(cmd)}", flush=True)
        rc = subprocess.run(cmd, check=False).returncode
        if rc != 0:
            failed += 1
            print(f"[FAIL] {script} rc={rc}", flush=True)
        else:
            print(f"[OK  ] {script}", flush=True)

    if failed:
        print(f"[DONE] completed with failures: {failed}")
        return 1

    print("[DONE] all postprocess scripts finished")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

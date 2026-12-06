"""Write the input directory (engine input + run.sh) of every MD run.

    python src/04_md/01_prepare_md.py                      # all run sets
    python src/04_md/01_prepare_md.py --set production     # 72 production runs
    python src/04_md/01_prepare_md.py --list               # print the run table only

Each run.sh starts GPUMD (${GPUMD:-gpumd}) or LAMMPS (${LMP_MACE}, ${LMP_SEVENNET},
${LMP_NEP}; default lmp); submit them with a job scheduler or run them directly.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "00_common"))  # parameters and shared code

import argparse
from dataclasses import asdict

from md_jobs import jobs, prepare


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", nargs="*", help="production nve timestep alt_arrangement engine training_seeds")
    ap.add_argument("--list", action="store_true", help="print the runs without writing anything")
    args = ap.parse_args(argv)
    selected = [j for j in jobs() if not args.set or j.set in args.set]
    if args.list:
        print("\t".join([*asdict(selected[0]), "directory"]))
        for j in selected:
            print("\t".join(str(v) for v in asdict(j).values()) + f"\t{j.directory}")
        print(f"# {len(selected)} runs")
        return
    for j in selected:
        prepare(j)
    print(f"prepared {len(selected)} run directories under runs/04_md/")


if __name__ == "__main__":
    main()

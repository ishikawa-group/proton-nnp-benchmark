#!/bin/bash
set -euo pipefail

WORK_DIR="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark/src/model/03_mace/isolated"
TASKS_DIR="$WORK_DIR/tasks_zr_conv"
REPORT="$WORK_DIR/zr_convergence_report.txt"
THRESH_EV="${THRESH_EV:-0.002}"

if [ ! -d "$TASKS_DIR" ]; then
  echo "Error: tasks directory not found: $TASKS_DIR"
  exit 1
fi

n=$(find "$TASKS_DIR" -maxdepth 2 -name OUTCAR | wc -l | tr -d ' ')
if [ "$n" -lt 3 ]; then
  echo "Error: expected 3 OUTCAR files, found $n"
  exit 1
fi

python3 - "$TASKS_DIR" "$THRESH_EV" "$REPORT" <<'PY'
import re
import sys
from pathlib import Path

tasks_dir = Path(sys.argv[1])
threshold = float(sys.argv[2])
report = Path(sys.argv[3])

toten_re = re.compile(r"free\s+energy\s+TOTEN\s*=\s*([-\d.]+)\s+eV")
items = []
for d in sorted(tasks_dir.glob("zr_*_*A")):
    cell = int(d.name.split("_")[-1].replace("A", ""))
    outcar = d / "OUTCAR"
    txt = outcar.read_text(errors="ignore")
    m = toten_re.findall(txt)
    if not m:
        raise SystemExit(f"TOTEN not found: {outcar}")
    items.append((cell, float(m[-1])))

lines = []
lines.append(f"Threshold: {threshold:.6f} eV ({threshold*1000:.2f} meV)")
lines.append("Cell [A]   E0(Zr) [eV]")
for c, e in items:
    lines.append(f"{c:>7}   {e:>12.8f}")
lines.append("")
lines.append("Adjacent deltas:")
ok = True
for (c1, e1), (c2, e2) in zip(items[:-1], items[1:]):
    de = abs(e2 - e1)
    passed = de <= threshold
    ok = ok and passed
    lines.append(f"{c1:>2}A -> {c2:>2}A: {de*1000:8.4f} meV   {'YES' if passed else 'NO'}")
lines.append("")
lines.append(f"Overall: {'PASS' if ok else 'FAIL'}")

report.write_text("\n".join(lines) + "\n")
print("\n".join(lines))
PY

echo "Saved: $REPORT"


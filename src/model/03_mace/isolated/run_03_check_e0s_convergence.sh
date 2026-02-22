#!/bin/bash
set -euo pipefail

WORK_DIR="/gs/fs/tga-ishikawalab/yang/proton-nnp-benchmark/src/model/03_mace/isolated"
TASKS_20="$WORK_DIR/tasks_20A"
TASKS_25="$WORK_DIR/tasks_25A"
E0S_20="$WORK_DIR/e0s_20A.json"
E0S_25="$WORK_DIR/e0s_25A.json"
REPORT="$WORK_DIR/e0s_convergence_report.txt"
THRESH_EV="${THRESH_EV:-0.002}"

for d in "$TASKS_20" "$TASKS_25"; do
  if [ ! -d "$d" ]; then
    echo "Error: missing directory: $d"
    echo "Prepare and run both 20A and 25A isolated tasks first."
    exit 1
  fi
  n=$(find "$d" -maxdepth 2 -name OUTCAR | wc -l | tr -d ' ')
  if [ "$n" -lt 5 ]; then
    echo "Error: $d has only $n OUTCAR files (need 5)."
    exit 1
  fi
done

python3 "$WORK_DIR/extract_e0s.py" --tasks-dir "$TASKS_20" --output "$E0S_20"
python3 "$WORK_DIR/extract_e0s.py" --tasks-dir "$TASKS_25" --output "$E0S_25"

python3 - "$E0S_20" "$E0S_25" "$THRESH_EV" "$REPORT" <<'PY'
import json
import sys
from pathlib import Path

f20, f25, thr, report = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4]
d20 = json.loads(Path(f20).read_text())
d25 = json.loads(Path(f25).read_text())
elements = ["Ba", "Zr", "Y", "O", "H"]
lines = []
lines.append(f"Threshold: {thr:.6f} eV ({thr*1000:.2f} meV)")
lines.append("Element   E0(20A) [eV]   E0(25A) [eV]   |delta| [meV]   pass")
ok = True
for e in elements:
    de = abs(d25[e] - d20[e])
    passed = de <= thr
    ok = ok and passed
    lines.append(f"{e:>3}   {d20[e]:>13.8f}   {d25[e]:>13.8f}   {de*1000:>11.4f}   {'YES' if passed else 'NO'}")
lines.append("")
lines.append(f"Overall: {'PASS' if ok else 'FAIL'}")
Path(report).write_text("\n".join(lines) + "\n")
print("\n".join(lines))
PY

echo "Saved:"
echo "  $E0S_20"
echo "  $E0S_25"
echo "  $REPORT"


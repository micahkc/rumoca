#!/usr/bin/env bash
# Simulate a scene model and keep its Render system's outputs as a pose trace.
#   harness/trace.sh RumocaScenes.G1Exercise T_END [DT]   ->  out/traces/G1Exercise.csv
cd "$(dirname "$0")/.." && . harness/env.sh
model="$1"; name="${model##*.}"; mkdir -p out/traces
capped "$RUMOCA" sim modelica/RumocaScenes.mo --model "$model" --source-root "$RUMOCA_SRC/modelica" \
  --source-root "$RUMOCA_SRC/modelica/packs" --source-root "$(dirname "$MSL")" \
  --solver rk-like --t-end "$2" --dt "${3:-0.005}" -o "out/traces/$name.csv" 2>&1 | sed 's/\x1b\[[0-9;]*m//g' | grep -v '^\s*$' | tail -20
# Keep the contract's columns only: time and the Render system's outputs.
python3 - "out/traces/$name.csv" <<'PY'
import csv, re, sys
path = sys.argv[1]
with open(path, newline="") as source:
    rows = csv.reader(source)
    header = next(rows)
    keep = [i for i, name in enumerate(header) if name == "time" or re.match(r"^render\.(id|meshId|pose|nLinks|linkPose)\[", name)]
    kept = [[header[i] for i in keep]] + [[row[i] for i in keep] for row in rows]
with open(path, "w", newline="") as target:
    csv.writer(target).writerows(kept)
print(f"{path}: {len(kept) - 1} rows, {len(keep)} columns")
PY

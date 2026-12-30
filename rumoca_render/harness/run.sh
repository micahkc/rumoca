#!/usr/bin/env bash
# Phase 0 end to end: build the host, compile the kernel, check it against the
# CPU reference, and measure throughput against the hand-written baseline.
set -euo pipefail
cd "$(dirname "$0")/.." && . harness/env.sh
roots=(--source-root "$RUMOCA_SRC/modelica/Rumoca" --source-root "$MSL")
mkdir -p out

echo "== host";    cargo build --release 2>&1 | tail -1
echo "== target";  targets/make-wgsl-pixel.sh
echo "== kernel";  capped "$RUMOCA" compile modelica/RumocaRender.mo --model RumocaRender.FramePixel \
                     "${roots[@]}" --target "$WGSL_PIXEL" -o out/kernel 2>&1 | grep -E "wrote|rror" || true
echo "== reference (CPU, binary64)"
capped "$RUMOCA" sim modelica/RumocaRender.mo --model RumocaRender.ReferenceFrame "${roots[@]}" \
  --t-end 0.25 --dt 0.25 -o out/reference.csv 2>&1 | grep -E "complete|rror" || true
echo "== parity";  python3 harness/parity.py
echo "== throughput (frame_ms)"
{
  printf "%-10s %-8s %12s %12s\n" size checks generated baseline
  for size in 1920x1080 3840x2160; do
    for checks in none bounds all; do
      row="$size $checks"
      for kernel in out/kernel/RumocaRender_FramePixel.wgsl harness/baseline_framepixel.wgsl; do
        ms=$(RUMOCA_RENDER_CHECKS=$checks target/release/rumoca-render --kernel "$kernel" --scene out/scene.json \
               --size "$size" --frames 200 2>/dev/null | python3 -c "import json,sys; print(json.load(sys.stdin)['frame_ms'])")
        row="$row $ms"
      done
      printf "%-10s %-8s %12.3f %12.3f\n" $row
    done
  done
} | tee out/throughput.txt
echo "== language probes"; harness/probe.sh | tee out/probes.txt | awk '{print $2}' | sort | uniq -c

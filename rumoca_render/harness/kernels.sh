#!/usr/bin/env bash
# Compile kernel models to out/kernels/<Model>.wgsl with the wgsl-pixel target.
#   harness/kernels.sh RumocaRender.Camera RumocaRender.MeshVertex ...
# A kernel is rebuilt only when the Modelica sources or the target are newer.
cd "$(dirname "$0")/.." && . harness/env.sh
mkdir -p out/kernels
status=0
for model in "$@"; do
  file="out/kernels/${model//./_}.wgsl"
  if [ -f "$file" ] && [ -z "$(find modelica targets/wgsl-pixel -newer "$file" -type f | head -1)" ]; then continue; fi
  # A kernel's package is the file of that name; other packages may use RumocaRender's functions.
  package="${model%%.*}"; extra=()
  if [ "$package" != RumocaRender ]; then extra=(--source-root modelica/RumocaRender.mo); fi
  log=$(capped "$RUMOCA" compile "modelica/$package.mo" --model "$model" --source-root "$RUMOCA_SRC/modelica/Rumoca" \
        --source-root "$MSL" "${extra[@]}" --target "$WGSL_PIXEL" -o "out/kernels/.build/$model" 2>&1)
  built="out/kernels/.build/$model/${model//./_}.wgsl"
  if [ -f "$built" ]; then mv "$built" "$file"; echo "kernel $model: $(wc -c <"$file") bytes"
  else echo "kernel $model FAILED"; echo "$log" | sed 's/\x1b\[[0-9;]*m//g' | grep -v '^\s*$' | head -25; status=1; fi
done
exit $status

#!/usr/bin/env bash
# Compile every model in modelica/Probes.mo with the wgsl-function target and report which lower.
cd "$(dirname "$0")/.." && . harness/env.sh
for m in $(grep -oE "^  model [A-Za-z_0-9]+" modelica/Probes.mo | awk '{print $2}'); do
  rm -rf out/probes/$m
  r=$(capped "$RUMOCA" compile modelica/Probes.mo --model Probes.$m --source-root "$MSL" --target "$WGSL_PIXEL" -o out/probes/$m 2>&1)
  f=out/probes/$m/Probes_$m.wgsl
  if [ -f "$f" ]; then printf "%-14s OK   %6s bytes\n" $m $(wc -c <"$f")
  else printf "%-14s FAIL %s\n" $m "$(echo "$r" | sed 's/\x1b\[[0-9;]*m//g' | tr -s ' \n│' ' ' | grep -oE "(unsupported-feature|error|\[E[A-Z0-9]+\])[^.]{0,170}" | head -1)"; fi
done

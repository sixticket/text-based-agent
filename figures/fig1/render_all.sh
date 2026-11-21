#!/bin/zsh
# final renders, sequential on the Metal GPU
B=/Applications/Blender.app/Contents/MacOS/Blender
cd "$(dirname "$0")"
for s in reactor rankine hydro; do
  echo "== $s $(date +%T)"
  $B -b --factory-startup -P blender/$s.py -- lines 2>&1 | grep -E "Error|Traceback|Saved" | grep -v blend1
done
echo "== done $(date +%T)"

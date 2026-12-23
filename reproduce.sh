#!/bin/sh
set -eu
cd "$(dirname "$0")"
out=${1:-results/replay}
if [ -e "$out" ]; then
    echo "Choose a fresh output path: $out" >&2
    exit 1
fi
export PYTORCH_ENABLE_MPS_FALLBACK=0
python -m unittest -v
python study.py --out "$out"
python control.py "$out"
python cadence.py "$out"
python profile_cpu.py --out "$out/profile"
python analyze.py "$out"
python plot.py "$out"
python audit.py "$out"

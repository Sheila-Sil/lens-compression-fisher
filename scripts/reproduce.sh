#!/usr/bin/env bash
# Reproduce every table and figure.
#
#   scripts/reproduce.sh          full run (~1.5 h on a 4-core CPU, most of it training)
#   QUICK=1 scripts/reproduce.sh  smoke test (a few minutes): fewer stamps, steps and realisations
#
# Outputs: data/ (training set, models), results/ (JSON), tables/ (Markdown), figures/ (PNG).
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ "${QUICK:-0}" == "1" ]]; then
  ROOT=quick
  TRAIN=(--n-train 600 --steps-scale 0.02)
  SWEEP=(--n-real 256 --n-boot 50)
else
  ROOT=.
  TRAIN=()
  SWEEP=()
fi

python -m lenscomp train   --data "$ROOT/data" --models "$ROOT/data/models" "${TRAIN[@]}"
python -m lenscomp sweep   --models "$ROOT/data/models" --out "$ROOT/results" "${SWEEP[@]}"
python -m lenscomp analyse --results "$ROOT/results" --out "$ROOT/tables"
python -m lenscomp figures --results "$ROOT/results" --models "$ROOT/data/models" --out "$ROOT/figures"
python -m pytest -q tests

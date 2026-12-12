#!/usr/bin/env bash
# Reproduce every table and figure.
#
#   scripts/reproduce.sh          full run (a few hours on a 4-core CPU; see README for the breakdown)
#   QUICK=1 scripts/reproduce.sh  smoke test (a few minutes): fewer stamps, steps and realisations
#
# Outputs: data/ (training set, models), results/ and results_population/ (JSON),
# tables/ (Markdown), figures/ (PNG).
set -euo pipefail
cd "$(dirname "$0")/.."

if [[ "${QUICK:-0}" == "1" ]]; then
  ROOT=quick
  TRAIN=(--n-train 600 --steps-scale 0.02)
  SWEEP=(--n-real 256 --n-boot 50)
  QSEEDS=(--seeds 1,2 --n-real 256 --n-boot 50)
  POP=(--n-lenses 4 --n-real 128 --n-boot 30)
else
  ROOT=.
  TRAIN=()
  SWEEP=()
  QSEEDS=()
  POP=()
fi

python -m lenscomp train   --data "$ROOT/data" --models "$ROOT/data/models" "${TRAIN[@]}"
python -m lenscomp sweep   --models "$ROOT/data/models" --out "$ROOT/results" "${SWEEP[@]}"
python -m lenscomp check-quantize --out "$ROOT/results/quantize_seeds" "${QSEEDS[@]}"
python -m lenscomp analyse --results "$ROOT/results" --quantize-seeds "$ROOT/results/quantize_seeds" --out "$ROOT/tables"
python -m lenscomp population --models "$ROOT/data/models" --out "$ROOT/results_population" "${POP[@]}"
python -m lenscomp population-summary --results "$ROOT/results_population" --out "$ROOT/tables"
python -m lenscomp figures --results "$ROOT/results" --models "$ROOT/data/models" --population "$ROOT/results_population" --out "$ROOT/figures"
python -m pytest -q tests

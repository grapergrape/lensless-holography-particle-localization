#!/usr/bin/env bash
# The full experiment: 2 training noise levels x 3 windows x 5 seeds = 30 runs,
# each training all four architectures together (about 20 h per run on an RTX 2080 Ti),
# followed by the cross-noise evaluation of every checkpoint on the validation split.
#
#   scripts/run_experiment.sh <dataset-dir> <output-dir>
#
# Finished runs are skipped, so the script can be restarted.
set -euo pipefail
DATASET=${1:?dataset directory}
OUTPUT=${2:?output directory}
SEEDS=(42 314 2718 101 202)
WINDOWS=(none particle_wide particle_narrow)
LEVELS=(clean max8bit)
declare -A RUN_ID=([none]=V3-400-RAW [particle_wide]=V5-400-PC-WIDE [particle_narrow]=V5-400-PC-NARROW)

for level in "${LEVELS[@]}"; do
  for seed in "${SEEDS[@]}"; do
    for window in "${WINDOWS[@]}"; do
      if [ -f "$OUTPUT/runs/$level/raw_hf_lite/${RUN_ID[$window]}/seed_$seed/metrics.json" ]; then
        echo "skip $level $window seed $seed (finished)"
        continue
      fi
      python3 -m hololoc.train --dataset "$DATASET" --output-root "$OUTPUT/runs/$level" \
        --window "$window" --noise-level "$level" --seed "$seed" --evaluate-test
    done
  done
done

for level in "${LEVELS[@]}"; do
  python3 -m hololoc.evaluate --runs-root "$OUTPUT/runs/$level" --dataset "$DATASET" \
    --output "$OUTPUT/analysis/noise_eval_$level"
done

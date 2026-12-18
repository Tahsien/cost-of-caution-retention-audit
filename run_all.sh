#!/usr/bin/env bash
# Regenerates every table and figure in the paper (about 3 minutes on 2 CPU cores).
set -euo pipefail
cd "$(dirname "$0")/src"
python3 run_main.py      # sequential experiment, 6 regimes x 10 seeds
python3 report_main.py   # Tables II and III -> results/main_summary.json
python3 run_sweep.py     # audit pool x propensity sweep -> results/sweep.json
python3 run_calib.py     # bound calibration, 2,000 replicates -> results/calib.json
python3 figs.py          # figures -> figures/, break-even kappa -> results/kstar.json
rm -f main_runs.pkl

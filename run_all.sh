#!/usr/bin/env bash
# Linux/WSL equivalent of run_all.bat. Resumable. Usage: bash run_all.sh [quick]
set -o pipefail
cd "$(dirname "$0")"; export PYTHONUNBUFFERED=1
Q=""; [ "$1" = "quick" ] && Q="--quick"
P=.venv/bin/python; mkdir -p logs; LOG="logs/run_${1:-full}_$(date +%Y%m%d_%H%M%S).log"
run() { echo -e "\n### $*" | tee -a "$LOG"; "$P" "$@" 2>&1 | tee -a "$LOG" || echo "!! failed: $*" | tee -a "$LOG"; }
run check_env.py --no-bench
run toy_superposition.py $Q;  run analyze_exp1.py $Q
run exp2_tail.py $Q;  run exp2_tail.py --control $Q;  run fig_tail.py $Q
run exp3_assoc_memory.py $Q
run exp4_robustness.py $Q;  run summarize_exp4.py $Q
run exp4_robustness.py --muon-momentum 0.9 $Q;  run summarize_exp4.py --tag exp4_mom0.9 $Q
echo "Done. Log: $LOG"

#!/usr/bin/env bash
# Mechanism replication + AdamW-then-Muon schedule (CPU is fine). Resumable: rerun to continue.
# Survives logout:  nohup bash run_mech_rep.sh > mech_rep.log 2>&1 &
cd "$(dirname "$0")"
PY=python3; [ -x .venv/bin/python ] && PY=.venv/bin/python
export PYTHONUNBUFFERED=1
echo "===== $(date +%T) mechanism replication start"
"$PY" mech_rep.py run
echo "===== $(date +%T) DONE. Send back results/mech_rep/REPORT.md"

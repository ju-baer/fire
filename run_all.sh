#!/usr/bin/env bash
# Reproduces every pilot result (CPU only, ~10 min on 1 core). Needs numpy + scipy.
set -e; cd "$(dirname "$0")"; mkdir -p results
for e in exp0_gate exp1_identifiability exp2_interventions exp2b_longtail exp3_learners; do
  echo "##### $e"; python3 experiments/$e.py
done 2>&1 | tee results/pilot_log.txt

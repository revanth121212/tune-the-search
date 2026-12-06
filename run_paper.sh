#!/bin/bash
# Experiments for the paper. CPU only, low priority. Started while the control run (distill.py, TEACHER=0) trains.
#  1. now:            distilled vs base, teacher vs base on openings 20-49 (adds 60 games to the earlier 40 each)
#  2. after control:  control vs base, distilled vs control on openings 0-49 (100 games each)
#  3. measurements:   analyze.py metrics + probes with all four brains -> out/paper_*.json, out/paper_matches.jsonl
cd "$(dirname "$0")/match"
run() { nice -n 15 node match.js "$@" > "${@: -1}.log" 2>&1; }

run ../bigbrain_distill ../bigbrain 1000 20 34 p_db_1.json & run ../bigbrain_distill ../bigbrain 1000 35 49 p_db_2.json &
wait
run ../bigbrain_res ../bigbrain 1000 20 34 p_tb_1.json & run ../bigbrain_res ../bigbrain 1000 35 49 p_tb_2.json &
wait

while pgrep -f "distill.py train" >/dev/null; do sleep 60; done
[ -f ../bigbrain_control/brain.json ] || { echo "control export missing" > ../out/paper_status.txt; exit 1; }

run ../bigbrain_control ../bigbrain 1000 0 16 p_cb_1.json & run ../bigbrain_control ../bigbrain 1000 17 33 p_cb_2.json &
run ../bigbrain_control ../bigbrain 1000 34 49 p_cb_3.json &
run ../bigbrain_distill ../bigbrain_control 1000 0 16 p_dc_1.json & run ../bigbrain_distill ../bigbrain_control 1000 17 33 p_dc_2.json &
run ../bigbrain_distill ../bigbrain_control 1000 34 49 p_dc_3.json &
wait

{
  node summarize.js "distilled vs base" d_1.json d_2.json p_db_1.json p_db_2.json
  node summarize.js "teacher vs base" m1.json m2.json p_tb_1.json p_tb_2.json
  node summarize.js "control vs base" p_cb_1.json p_cb_2.json p_cb_3.json
  node summarize.js "distilled vs control" p_dc_1.json p_dc_2.json p_dc_3.json
  node summarize.js "two-brain bigPlies=2 vs base" h2_1.json h2_2.json
  node summarize.js "two-brain bigPlies=all vs base" h99_1.json h99_2.json
} > ../out/paper_matches.jsonl

cd .. && .venv/bin/python analyze.py metrics > out/paper_metrics.log 2>&1 && .venv/bin/python -u analyze.py probes > out/probes_final.log 2>&1
echo "done $(date)" > out/paper_status.txt

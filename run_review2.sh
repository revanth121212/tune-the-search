#!/bin/bash
# After the RUN=2 repeats finish: checkpoint-vs-base matches (offline-vs-Elo scatter) and the repeat check.
cd "$(dirname "$0")"
while pgrep -f "distill.py train" >/dev/null; do sleep 120; done
J=match/rv/jobs2.txt; : > $J
for tag in control2 distill2; do
  for s in 40000 80000 120000 139793; do
    for lo in 0 25; do echo "node match2.js ../bigbrain_${tag}_s${s} ../bigbrain $lo $((lo+24)) rv/ck_${tag}_s${s}_$lo.json" >> $J; done
  done
done
for lo in 0 25 50 75; do echo "node match2.js ../bigbrain_distill2 ../bigbrain_control2 $lo $((lo+24)) rv/rep_distill2-control2_$lo.json" >> $J; done
while pgrep -f "run_review.sh" >/dev/null; do sleep 120; done   # let the main queue finish first
JOBS=rv/jobs2.txt WORKERS=7 ./run_review.sh
THREADS=4 .venv/bin/python -u analyze2.py offline > out/review_offline.log 2>&1
echo "done $(date)" > out/review2_status.txt

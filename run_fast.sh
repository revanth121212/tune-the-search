#!/bin/bash
# Faster finish of the review experiments (replaces run_review.sh + run_review2.sh queues).
# Phase A (while the two RUN=2 trainings resume): fast policy/value games, then the missing
#   control-base games, blend sweep and teacher-base, with 3 match workers.
# Phase B (after training): repeat match + checkpoint matches with 7 workers, then offline analysis.
cd "$(dirname "$0")"
J=match/rv/jobs_fast.txt; : > $J
for kind in policy value; do
  for p in "distill bigbrain_control distilled-control" "res bigbrain_control teacher-control" "distill bigbrain distilled-base" \
           "control bigbrain control-base" "res bigbrain teacher-base" "distill bigbrain_res distilled-teacher"; do
    set -- $p
    for lo in 0 25 50 75; do
      echo "MODE_A=$kind MODE_B=$kind node match2.js ../bigbrain_$1 ../$2 $lo $((lo+24)) rv/${kind}_$3_$lo.json" >> $J
    done
  done
done
cat match/rv/resume_control-base.txt >> $J
for w in 0.5 0.9; do for lo in 0 25; do
  echo "A_OPTS='{\"netWeight\":$w}' node match2.js ../bigbrain_res ../bigbrain $lo $((lo+24)) rv/blend${w}_teacher-base_$lo.json" >> $J
done; done
for lo in 0 25 50 75; do echo "node match2.js ../bigbrain_res ../bigbrain $lo $((lo+24)) rv/rr_teacher-base_$lo.json" >> $J; done
JOBS=rv/jobs_fast.txt WORKERS=3 ./run_review.sh

while pgrep -f "distill.py train" >/dev/null; do sleep 60; done
J2=match/rv/jobs_fast2.txt; : > $J2
for lo in 0 25 50 75; do echo "node match2.js ../bigbrain_distill2 ../bigbrain_control2 $lo $((lo+24)) rv/rep_distill2-control2_$lo.json" >> $J2; done
for tag in control2 distill2; do
  for s in 40000 80000 139793; do
    for lo in 0 25; do echo "node match2.js ../bigbrain_${tag}_s${s} ../bigbrain $lo $((lo+24)) rv/ck_${tag}_s${s}_$lo.json" >> $J2; done
  done
done
JOBS=rv/jobs_fast2.txt WORKERS=7 ./run_review.sh
THREADS=4 nice -n 15 .venv/bin/python -u analyze2.py offline > out/review_offline2.log 2>&1
echo "done $(date)" > out/fast_status.txt

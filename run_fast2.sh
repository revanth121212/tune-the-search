#!/bin/bash
# Low-load finish (user: "make use of 4-6 cores"). Everything niced.
cd "$(dirname "$0")"
P=.venv/bin/python
restart_after_save() {  # $1 pid  $2 log  $3 TEACHER  $4 threads
  n=$(grep -c EVAL $2); while [ "$(grep -c EVAL $2)" -eq "$n" ]; do sleep 5; done; sleep 40
  kill $1; sleep 3
  echo "restart with $4 threads $(date)" >> $2
  RUN=2 TEACHER=$3 STEPS=139793 THREADS=$4 nice -n 15 caffeinate -ims $P -u distill.py train >> $2 2>&1 &
}
# control -> 1 thread now (total: 1 + 2 training + 3 match workers = 6)
restart_after_save 33886 out/run2_teacher0.log 0 1
sleep 120
# when control finishes, give distilled 3 threads (3 + 3 workers = 6)
while ps eww -A -o command= | grep -q "[T]EACHER=0.*distill.py train"; do sleep 60; done
D=$(for p in $(pgrep -f "Python -u distill.py train"); do ps eww -o command= -p $p | grep -q TEACHER=1 && echo $p; done | head -1)
[ -n "$D" ] && restart_after_save $D out/run2_teacher1.log 1 3
sleep 120
# phase A match queue (already running) and training must both finish
while pgrep -f "jobs_fast.txt" >/dev/null || pgrep -f "rv/(value|policy|blend|rr_)" >/dev/null || pgrep -f "Python -u distill.py train" >/dev/null; do sleep 60; done
J2=match/rv/jobs_fast2.txt; : > $J2
for lo in 0 25 50 75; do echo "node match2.js ../bigbrain_distill2 ../bigbrain_control2 $lo $((lo+24)) rv/rep_distill2-control2_$lo.json" >> $J2; done
for tag in control2 distill2; do for s in 40000 80000 139793; do for lo in 0 25; do
  echo "node match2.js ../bigbrain_${tag}_s${s} ../bigbrain $lo $((lo+24)) rv/ck_${tag}_s${s}_$lo.json" >> $J2
done; done; done
JOBS=rv/jobs_fast2.txt WORKERS=5 ./run_review.sh
THREADS=3 nice -n 15 $P -u analyze2.py offline > out/review_offline2.log 2>&1
echo "done $(date)" > out/fast_status.txt

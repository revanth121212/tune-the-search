#!/bin/bash
# Review 3: (1) leaf-weight sweep for Base vs Base@0.5; (2) direct matches with both sides at the best weight.
cd "$(dirname "$0")"
J=match/rv/jobs_sweep.txt; : > $J
for w in 0.4 0.3 0.6; do for lo in 0 25; do
  echo "A_OPTS='{\"netWeight\":$w}' B_OPTS='{\"netWeight\":0.5}' node match2.js ../bigbrain ../bigbrain $lo $((lo+24)) rv/sweep${w}_base-base05_$lo.json" >> $J
done; done
JOBS=rv/jobs_sweep.txt WORKERS=3 ./run_review.sh
W=$(.venv/bin/python -c "
import ratings as R,glob
best,bw=0.0,'0.5'
for w in ['0.3','0.4','0.6']:
    r=R.pentanomial(sorted(glob.glob(f'match/rv/sweep{w}_base-base05_*.json'))); print(w,r['elo'],r['ci_lo'],r['ci_hi'],file=open('out/sweep.txt','a'))
    if r['elo']>best: best,bw=r['elo'],w
print(bw)")
echo "best weight $W $(date)" >> out/sweep.txt
J2=match/rv/jobs_direct.txt; : > $J2
O="A_OPTS='{\"netWeight\":$W}' B_OPTS='{\"netWeight\":$W}'"
for lo in 0 25 50 75; do echo "$O node match2.js ../bigbrain_distill ../bigbrain_control $lo $((lo+24)) rv/direct_w${W}_distilled-control_$lo.json" >> $J2; done
for m in control distill res; do for lo in 0 25; do echo "$O node match2.js ../bigbrain_$m ../bigbrain $lo $((lo+24)) rv/direct_w${W}_${m}-base_$lo.json" >> $J2; done; done
JOBS=rv/jobs_direct.txt WORKERS=3 ./run_review.sh
echo "done $(date)" > out/tune_status.txt

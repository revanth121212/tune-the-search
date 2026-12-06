#!/bin/bash
# Revised-protocol matches (fixed 1000 nodes/move). Each line of match/rv/jobs.txt is one 50-game chunk.
# Skips chunks already complete, so it can be restarted safely. Low priority; 4 parallel workers.
cd "$(dirname "$0")/match"
grep -v "^$" "${JOBS:-rv/jobs.txt}" | while read -r line; do
  out=$(echo "$line" | awk '{print $NF}')
  lo=$(echo "$line" | awk '{print $(NF-2)}'); hi=$(echo "$line" | awk '{print $(NF-1)}')
  need=$(( (hi - lo + 1) * 2 ))
  have=$( [ -f "$out" ] && node -e "console.log(require('./$out').length)" || echo 0 )
  [ "$have" -ge "$need" ] || echo "$line"
done | tr '\n' '\0' | xargs -0 -P "$(( ${WORKERS:-4} > 3 ? 3 : ${WORKERS:-4} ))" -n 1 nice -n 15 bash -c
echo "done $(date)" > "../out/review_status_$(basename "${JOBS:-rv/jobs.txt}" .txt).txt"

#!/bin/bash
# start the early queue once the two running teacher-base chunks finish (keeps total ~5 cores)
cd "$(dirname "$0")"
while pgrep -f "rr_teacher-base_(25|50)" >/dev/null; do sleep 30; done
JOBS=rv/jobs_early.txt WORKERS=2 ./run_review.sh

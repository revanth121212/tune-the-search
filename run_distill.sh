#!/bin/bash
# After the two-brain matches: distill for 8 h, then the distilled fast brain vs the current brain, 40 games.
cd "$(dirname "$0")"
while pgrep -f "run_hybrid.sh|run_bigger.sh" >/dev/null; do sleep 60; done
HOURS=8 .venv/bin/python -u distill.py train > out/distill_train.log 2>&1 || { echo "distill failed" > out/distill_summary.txt; exit 1; }
cd match
nice -n 15 node match.js ../bigbrain_distill ../bigbrain 1000 0 9 d_1.json > d_1.log 2>&1 &
nice -n 15 node match.js ../bigbrain_distill ../bigbrain 1000 10 19 d_2.json > d_2.log 2>&1 &
wait
node -e '
const r = [...require("./d_1.json"), ...require("./d_2.json")];
const w = r.filter(x => x.a > 0).length, l = r.filter(x => x.a < 0).length, d = r.length - w - l;
const s = (w + d / 2) / r.length, elo = s > 0 && s < 1 ? Math.round(-400 * Math.log10(1 / s - 1)) : "beyond 400";
console.log(`distilled fast brain vs current: ${w} wins, ${d} draws, ${l} losses of ${r.length} -> ${(s * 100).toFixed(1)}%, about ${elo} Elo`);
' > ../out/distill_summary.txt
cat ../out/distill_summary.txt

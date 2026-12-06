#!/bin/bash
# Queued after the current Stockfish-label + training run. CPU only, low priority.
cd "$(dirname "$0")"
while pgrep -f "LABEL_TAG=_b" >/dev/null; do sleep 60; done
echo "start $(date)" > out/bigger_status.txt
HOURS=10 .venv/bin/python -u resbrain.py train > out/res_train.log 2>&1 || { echo "train failed" >> out/bigger_status.txt; exit 1; }
.venv/bin/python -u resbrain.py style-train > out/res_style.log 2>&1
echo "match $(date)" >> out/bigger_status.txt
cd match
nice -n 15 node match.js ../bigbrain_res ../bigbrain 1000 0 9 m1.json > m1.log 2>&1 &
nice -n 15 node match.js ../bigbrain_res ../bigbrain 1000 10 19 m2.json > m2.log 2>&1 &
wait
node -e '
const r = [...require("./m1.json"), ...require("./m2.json")];
const w = r.filter(x => x.a > 0).length, l = r.filter(x => x.a < 0).length, d = r.length - w - l;
const s = (w + d / 2) / r.length, elo = s > 0 && s < 1 ? Math.round(-400 * Math.log10(1 / s - 1)) : (s >= 1 ? "+400 or more" : "-400 or less");
console.log(`bigger brain vs current brain: ${w} wins, ${d} draws, ${l} losses of ${r.length} games -> score ${(s * 100).toFixed(1)}%, about ${elo} Elo`);
' > ../out/match_summary.txt
cd ..; echo "done $(date)" >> out/bigger_status.txt; cat out/match_summary.txt

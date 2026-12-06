#!/bin/bash
# Two-brain versions vs the current brain, 40 games each, 1 s per move. Starts after run_bigger.sh.
cd "$(dirname "$0")"
while pgrep -f "run_bigger.sh" >/dev/null; do sleep 30; done
cd match
for P in 2 99; do
  A_LEAF=../bigbrain A_BIGPLIES=$P nice -n 15 node match.js ../bigbrain_res ../bigbrain 1000 0 9 h${P}_1.json > h${P}_1.log 2>&1 &
  A_LEAF=../bigbrain A_BIGPLIES=$P nice -n 15 node match.js ../bigbrain_res ../bigbrain 1000 10 19 h${P}_2.json > h${P}_2.log 2>&1 &
done
wait
for P in 2 99; do node -e '
const P = process.argv[1], r = [...require(`./h${P}_1.json`), ...require(`./h${P}_2.json`)];
const w = r.filter(x => x.a > 0).length, l = r.filter(x => x.a < 0).length, d = r.length - w - l;
const s = (w + d / 2) / r.length, elo = s > 0 && s < 1 ? Math.round(-400 * Math.log10(1 / s - 1)) : "beyond 400";
const what = P === "99" ? "bigger brain chooses moves everywhere, fast brain judges" : `bigger brain chooses the first ${P} moves deep, fast brain does the rest`;
console.log(`two-brain (${what}) vs current: ${w} wins, ${d} draws, ${l} losses of ${r.length} -> ${(s * 100).toFixed(1)}%, about ${elo} Elo`);
' $P; done > ../out/hybrid_summary.txt
cat ../out/hybrid_summary.txt

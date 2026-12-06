#!/bin/bash
# After the distillation match: rate the current and distilled brains against Stockfish at fixed strengths.
cd "$(dirname "$0")"
while pgrep -f "run_distill.sh" >/dev/null; do sleep 60; done
cd match
for B in bigbrain bigbrain_distill; do
  [ -f ../$B/brain.json ] || continue
  for ELO in 1400 1700 2000; do nice -n 15 node sfmatch.js ../$B $ELO 1000 0 9 r_${B}_$ELO.json > r_${B}_$ELO.log 2>&1 & done
  wait
done
node -e '
const fs = require("fs"), out = [];
for (const B of ["bigbrain", "bigbrain_distill"]) {
  const pts = [];
  for (const E of [1400, 1700, 2000]) {
    const f = `r_${B}_${E}.json`; if (!fs.existsSync(f)) continue;
    const r = JSON.parse(fs.readFileSync(f)), w = r.filter(x => x.a > 0).length, l = r.filter(x => x.a < 0).length, d = r.length - w - l;
    const s = (w + d / 2) / r.length, perf = s > 0 && s < 1 ? Math.round(E - 400 * Math.log10(1 / s - 1)) : null;
    out.push(`${B} vs Stockfish ${E}: ${w}W ${d}D ${l}L (${(s * 100).toFixed(0)}%)` + (perf ? ` -> plays like ~${perf}` : ""));
    if (perf) pts.push(perf);
  }
  if (pts.length) out.push(`${B}: estimated rating ~${Math.round(pts.reduce((a, b) => a + b) / pts.length)}`);
}
console.log(out.join("\n"));
' > ../out/rating_summary.txt
cat ../out/rating_summary.txt

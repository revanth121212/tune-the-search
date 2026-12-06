// Summarise match files: W/D/L for side A, score, Elo difference with a 95% interval, likelihood of superiority.
// usage: node summarize.js "label" a.json b.json ...
const [label, ...files] = process.argv.slice(2);
const r = files.flatMap((f) => require(require('path').resolve(f)));
const n = r.length, w = r.filter((x) => x.a > 0).length, l = r.filter((x) => x.a < 0).length, d = n - w - l;
const s = (w + d / 2) / n;
const sd = Math.sqrt((w * (1 - s) ** 2 + d * (0.5 - s) ** 2 + l * (0 - s) ** 2) / n) / Math.sqrt(n);
const elo = (p) => (p <= 0 ? -Infinity : p >= 1 ? Infinity : -400 * Math.log10(1 / p - 1));
const erf = (x) => { const t = 1 / (1 + 0.3275911 * Math.abs(x)); const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x); return x >= 0 ? y : -y; };
const los = w + l ? 0.5 * (1 + erf((w - l) / Math.sqrt(2 * (w + l)))) : 0.5;
const out = { label, games: n, wins: w, draws: d, losses: l, score: +s.toFixed(4), elo: Math.round(elo(s)),
  elo_lo: Math.round(elo(s - 1.96 * sd)), elo_hi: Math.round(elo(s + 1.96 * sd)), los: +los.toFixed(4) };
console.log(JSON.stringify(out));

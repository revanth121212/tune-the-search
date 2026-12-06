// Head-to-head runner for the revised paper (match.js is kept unchanged for the original results).
// usage: node match2.js <dirA> <dirB> <firstOpening> <lastOpening> <out.json>
// env:
//   OPENINGS  json file: array of UCI move lists (default ../data/openings.json)
//   NODES     node budget per move (default 1000; fixed-node search removes speed and machine-load effects)
//   MODE_A / MODE_B  "search" (default) | "policy" (play the policy's top move, no search)
//                    | "value" (1-ply: pick the move whose resulting position the value head likes best)
//   A_OPTS / B_OPTS  JSON merged into the engine options, e.g. {"netWeight":0.9}
// Every opening is played twice with colours swapped; results are written after each game.
const M = require('../mlp.js'), E = require('../engine.js'), fs = require('fs');
const { Chess } = require('./node_modules/chess.js');
const [dirA, dirB, lo, hi, out] = process.argv.slice(2);
const OPEN = JSON.parse(fs.readFileSync(process.env.OPENINGS || '../data/openings.json'));
const NODES = +(process.env.NODES || 1000);
function load(dir) {
  const meta = JSON.parse(fs.readFileSync(dir + '/brain.json'));
  let b64 = ''; for (const f of meta.files) b64 += fs.readFileSync(dir + '/' + f, 'utf8');
  return M.fromBrain(meta, M.decodeF16(b64));
}
const side = (dir, mode, opts) => ({ net: load(dir), mode: mode || 'search', opts: JSON.parse(opts || '{}') });
const A = side(dirA, process.env.MODE_A, process.env.A_OPTS), B = side(dirB, process.env.MODE_B, process.env.B_OPTS);
const VAL = { p: 1, n: 3, b: 3, r: 5, q: 9, k: 0 };
const material = (g) => { let s = 0; for (const r of g.board()) for (const p of r) if (p) s += (p.color === 'w' ? 1 : -1) * VAL[p.type]; return s; };
const sqIdx = (s) => (s.charCodeAt(0) - 97) + (s.charCodeAt(1) - 49) * 8;
const bits = new Uint8Array(M.BYTES);

function choose(P, g) {
  if (P.mode === 'search') return E.think(M, P.net, Chess, g.fen(), { nodes: NODES, ms: 1e9, ...P.opts });
  const moves = g.moves({ verbose: true }), black = g.turn() === 'b';
  if (P.mode === 'policy') {
    const code = (m) => { let f = sqIdx(m.from), t = sqIdx(m.to); if (black) { f ^= 56; t ^= 56; } return f * 64 + t; };
    bits.fill(0); M.encodeFen(g.fen(), bits, 0);
    const best = M.rankMoves(P.net, bits, moves.map(code))[0][0];
    return moves.find((m) => code(m) === best);
  }
  // value: score each move by the value head from the opponent's view (lower is better for us)
  let best = null, bestScore = Infinity;
  for (const m of moves) {
    g.move({ from: m.from, to: m.to, promotion: m.promotion });
    let s;
    if (g.in_checkmate()) s = -9; else if (g.in_draw()) s = 0;
    else { bits.fill(0); M.encodeFen(g.fen(), bits, 0); M.forward(P.net, bits, 0, 0); s = P.net.pv[2] - P.net.pv[0]; }
    g.undo();
    if (s < bestScore) { bestScore = s; best = m; }
  }
  return best;
}

const results = [];
for (let o = +lo; o <= +hi; o++) for (const aWhite of [true, false]) {
  const g = new Chess();
  for (const u of OPEN[o]) g.move({ from: u.slice(0, 2), to: u.slice(2, 4), promotion: u[4] });
  let plies = 0;
  while (!g.game_over() && plies < 200) {
    const P = (g.turn() === 'w') === aWhite ? A : B;
    const r = choose(P, g);
    g.move({ from: r.from, to: r.to, promotion: r.promotion }); plies++;
  }
  let w, how;
  if (g.in_checkmate()) { w = g.turn() === 'w' ? -1 : 1; how = 'mate'; }
  else if (g.in_stalemate()) { w = 0; how = 'stalemate'; }
  else if (g.insufficient_material()) { w = 0; how = 'insufficient'; }
  else if (g.in_threefold_repetition()) { w = 0; how = 'repetition'; }
  else if (g.in_draw()) { w = 0; how = 'fifty-move'; }
  else { const m = material(g); w = m >= 3 ? 1 : m <= -3 ? -1 : 0; how = w ? 'adjudicated-win' : 'adjudicated-draw'; }
  results.push({ opening: o, aWhite, a: aWhite ? w : -w, plies, how });
  fs.writeFileSync(out, JSON.stringify(results));
}

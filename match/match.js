// Head-to-head: brain A vs brain B, same think time per move, each opening played with both colours.
// usage: node match.js <dirA> <dirB> <ms> <firstOpening> <lastOpening> <out.json>
const M = require('../mlp.js'), E = require('../engine.js'), fs = require('fs');
const { Chess } = require('./node_modules/chess.js');
const [dirA, dirB, ms, lo, hi, out] = process.argv.slice(2);
function load(dir) {
  const meta = JSON.parse(fs.readFileSync(dir + '/brain.json'));
  let b64 = ''; for (const f of meta.files) b64 += fs.readFileSync(dir + '/' + f, 'utf8');
  return M.fromBrain(meta, M.decodeF16(b64));
}
const OPENINGS = [
  'e4 e5 Nf3 Nc6 Bb5', 'e4 e5 Nf3 Nc6 Bc4', 'e4 c5 Nf3 d6 d4', 'e4 c5 Nf3 Nc6 d4', 'e4 e6 d4 d5 Nc3',
  'e4 c6 d4 d5 e5', 'd4 d5 c4 e6 Nc3', 'd4 d5 c4 c6 Nf3', 'd4 Nf6 c4 g6 Nc3', 'd4 Nf6 c4 e6 Nf3',
  'c4 e5 Nc3 Nf6 Nf3', 'Nf3 d5 g3 Nf6 Bg2', 'e4 d5 exd5 Qxd5 Nc3', 'e4 Nf6 e5 Nd5 d4', 'd4 f5 g3 Nf6 Bg2',
  'e4 e5 f4 exf4 Nf3', 'd4 d5 Bf4 Nf6 e3', 'e4 g6 d4 Bg7 Nc3', 'c4 c5 Nc3 Nc6 g3', 'e4 e5 Nf3 Nf6 Nxe5',
  // 20-49: added for the paper so each pairing can play 100 games (all checked legal)
  'e4 e5 Nf3 Nc6 d4', 'e4 e5 Nc3 Nf6 f4', 'e4 c5 Nc3 Nc6 g3', 'e4 c5 c3 Nf6 e5', 'e4 c5 Nf3 e6 d4',
  'e4 e6 d4 d5 Nd2', 'e4 e6 d4 d5 e5', 'e4 c6 d4 d5 Nc3', 'e4 d6 d4 Nf6 Nc3', 'e4 e5 Bc4 Nf6 d3',
  'e4 e5 Nf3 d6 d4', 'e4 c5 Nf3 g6 d4', 'e4 Nc6 d4 d5 Nc3', 'd4 d5 c4 dxc4 e4', 'd4 d5 c4 e6 Nf3',
  'd4 Nf6 c4 c5 d5', 'd4 Nf6 c4 e6 Nc3', 'd4 Nf6 Nf3 g6 Bf4', 'd4 Nf6 c4 g6 g3', 'd4 e6 c4 b6 Nc3',
  'd4 d5 Nf3 Nf6 c4', 'd4 Nf6 Bg5 Ne4 Bf4', 'c4 Nf6 Nc3 e6 e4', 'c4 e6 Nf3 d5 g3', 'Nf3 Nf6 c4 g6 Nc3',
  'Nf3 c5 c4 Nc6 Nc3', 'g3 d5 Bg2 Nf6 Nf3', 'b3 e5 Bb2 Nc6 e3', 'f4 d5 Nf3 Nf6 e3', 'e4 b6 d4 Bb7 Nc3',
];
const VAL = { p: 1, n: 3, b: 3, r: 5, q: 9, k: 0 };
const material = (g) => { let s = 0; for (const r of g.board()) for (const p of r) if (p) s += (p.color === 'w' ? 1 : -1) * VAL[p.type]; return s; };
const A = load(dirA), B = load(dirB), results = [];
// Optional two-brain mode for side A: A_LEAF = folder of the fast brain, A_BIGPLIES = how deep A itself chooses moves.
const aOpts = process.env.A_LEAF ? { leafModel: load(process.env.A_LEAF), bigPlies: +(process.env.A_BIGPLIES || 99) } : {};
for (let o = +lo; o <= +hi; o++) for (const aWhite of [true, false]) {
  const g = new Chess(); for (const san of OPENINGS[o % OPENINGS.length].split(' ')) g.move(san);
  let plies = 0;
  while (!g.game_over() && plies < 200) {
    const white = g.turn() === 'w', net = white === aWhite ? A : B;
    const r = E.think(M, net, Chess, g.fen(), { ms: +ms, ...(net === A ? aOpts : {}) });
    g.move({ from: r.from, to: r.to, promotion: r.promotion }); plies++;
  }
  let w; // +1 white wins, 0 draw, -1 black wins
  if (g.in_checkmate()) w = g.turn() === 'w' ? -1 : 1;
  else if (g.game_over()) w = 0;
  else { const m = material(g); w = m >= 3 ? 1 : m <= -3 ? -1 : 0; } // long game: decide on material
  const a = aWhite ? w : -w;
  results.push({ opening: o, aWhite, a, plies, how: g.in_checkmate() ? 'mate' : g.game_over() ? 'draw' : 'material' });
  fs.writeFileSync(out, JSON.stringify(results));
  console.log(`opening ${o} A as ${aWhite ? 'white' : 'black'}: ${a > 0 ? 'A wins' : a < 0 ? 'B wins' : 'draw'} (${plies} plies, ${results.at(-1).how})`);
}

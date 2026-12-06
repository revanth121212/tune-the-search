// Rating test: a brain vs Stockfish set to a fixed playing strength (UCI_LimitStrength / UCI_Elo).
// usage: node sfmatch.js <brainDir> <elo> <ms> <firstOpening> <lastOpening> <out.json>
const M = require('../mlp.js'), E = require('../engine.js'), fs = require('fs'), { spawn } = require('child_process');
const { Chess } = require('./node_modules/chess.js');
const [dir, elo, ms, lo, hi, out] = process.argv.slice(2);
const meta = JSON.parse(fs.readFileSync(dir + '/brain.json')); let b64 = ''; for (const f of meta.files) b64 += fs.readFileSync(dir + '/' + f, 'utf8');
const net = M.fromBrain(meta, M.decodeF16(b64));
const OPENINGS = ['e4 e5 Nf3 Nc6 Bb5', 'e4 e5 Nf3 Nc6 Bc4', 'e4 c5 Nf3 d6 d4', 'e4 c5 Nf3 Nc6 d4', 'e4 e6 d4 d5 Nc3',
  'e4 c6 d4 d5 e5', 'd4 d5 c4 e6 Nc3', 'd4 d5 c4 c6 Nf3', 'd4 Nf6 c4 g6 Nc3', 'd4 Nf6 c4 e6 Nf3'];
const sf = spawn('stockfish'); let buf = '', waiter = null;
sf.stdout.on('data', (d) => { buf += d; let i; while ((i = buf.indexOf('\n')) >= 0) { const line = buf.slice(0, i); buf = buf.slice(i + 1); if (waiter && waiter.test(line)) { const w = waiter; waiter = null; w.done(line); } } });
const send = (s) => sf.stdin.write(s + '\n');
const wait = (re) => new Promise((done) => { waiter = { test: (l) => re.test(l), done }; });
(async () => {
  send('uci'); await wait(/^uciok/);
  send('setoption name Threads value 1'); send('setoption name UCI_LimitStrength value true'); send(`setoption name UCI_Elo value ${elo}`);
  send('isready'); await wait(/^readyok/);
  const results = [];
  for (let o = +lo; o <= +hi; o++) for (const brainWhite of [true, false]) {
    const g = new Chess(); for (const san of OPENINGS[o].split(' ')) g.move(san);
    send('ucinewgame'); let plies = 0;
    while (!g.game_over() && plies < 200) {
      if ((g.turn() === 'w') === brainWhite) { const r = E.think(M, net, Chess, g.fen(), { ms: +ms }); g.move({ from: r.from, to: r.to, promotion: r.promotion }); }
      else { send(`position fen ${g.fen()}`); send(`go movetime ${ms}`); const line = await wait(/^bestmove/); const u = line.split(' ')[1]; if (!g.move({ from: u.slice(0, 2), to: u.slice(2, 4), promotion: u[4] })) console.log("ILLEGAL sf", u); }
      plies++;
    }
    let w = 0; if (g.in_checkmate()) w = g.turn() === 'w' ? -1 : 1;
    else if (!g.game_over()) { let m = 0; const V = { p: 1, n: 3, b: 3, r: 5, q: 9, k: 0 }; for (const row of g.board()) for (const p of row) if (p) m += (p.color === 'w' ? 1 : -1) * V[p.type]; w = m >= 3 ? 1 : m <= -3 ? -1 : 0; }
    const a = brainWhite ? w : -w; results.push({ o, brainWhite, a, plies }); fs.writeFileSync(out, JSON.stringify(results));
    console.log(`Stockfish ${elo}, opening ${o}, brain ${brainWhite ? 'white' : 'black'}: ${a > 0 ? 'brain wins' : a < 0 ? 'Stockfish wins' : 'draw'} (${plies} plies)`);
  }
  send('quit');
})();

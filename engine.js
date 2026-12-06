// ChessEngine: alpha-beta search guided by the network.
//  - Iterative deepening within a time budget (deeper each pass, keeps the last finished answer).
//  - The network's move ranking orders and prunes moves (instinct); captures and early checks are always searched.
//  - A transposition table remembers positions already analysed.
//  - End positions: the network's win/draw/loss judgment blended with a quiescence search that
//    plays out every capture sequence, so it never stops counting in the middle of a trade.
// Works in the Web Worker (globals Chess, ChessMLP) and in Node (pass them in).
(function (root) {
  "use strict";
  const VAL = { p: 1, n: 3, b: 3, r: 5, q: 9, k: 0 };
  const MATE = 100;
  const sqIdx = (s) => (s.charCodeAt(0) - 97) + (s.charCodeAt(1) - 49) * 8;

  function think(M, model, Chess, fen, opts = {}) {
    const t0 = Date.now(), deadline = t0 + (opts.ms || 2000), maxDepth = opts.maxDepth || 10;
    const W = opts.netWeight == null ? 0.7 : opts.netWeight;
    const WIDTH = opts.width || [99, 10, 8, 6, 5, 4, 4, 4, 4, 4]; // every root move; instinct prunes deeper
    const POLICY_PLIES = opts.policyPlies == null ? 99 : opts.policyPlies;
    // Fixed-node mode (for experiments): stop after this many nodes instead of after opts.ms,
    // so results do not depend on machine load or on how fast each network is.
    const NODE_LIMIT = opts.nodes || 0;
    // Two-brain mode: `model` chooses the moves worth exploring in the first BIG_PLIES moves,
    // a faster `leafModel` does the rest, including judging every final position.
    const fast = opts.leafModel || model, BIG_PLIES = opts.bigPlies == null ? 99 : opts.bigPlies;
    const g = new Chess(fen), bits = new Uint8Array(M.BYTES), tt = new Map(), history = new Map();
    let nodes = 0, evals = 0, stop = false;

    const key = () => { const f = g.fen(); return f.slice(0, f.lastIndexOf(" ", f.lastIndexOf(" ") - 1)); };
    const encode = () => { bits.fill(0); return M.encodeFen(g.fen(), bits, 0); };
    const material = () => {
      let s = 0; const me = g.turn();
      for (const row of g.board()) for (const p of row) if (p) s += p.color === me ? VAL[p.type] : -VAL[p.type];
      return s;
    };
    const play = (m) => g.move({ from: m.from, to: m.to, promotion: m.promotion });

    // Captures only, scored by material, until the position is quiet.
    function qsearch(alpha, beta, depth) {
      nodes++;
      const stand = material();
      if (stand >= beta) return stand;
      if (stand > alpha) alpha = stand;
      if (depth === 0) return alpha;
      const caps = g.moves({ verbose: true }).filter((m) => m.captured)
        .sort((a, b) => VAL[b.captured] - VAL[a.captured] || VAL[a.piece] - VAL[b.piece]);
      for (const m of caps) {
        play(m); const s = -qsearch(-beta, -alpha, depth - 1); g.undo();
        if (s >= beta) return s;
        if (s > alpha) alpha = s;
      }
      return alpha;
    }

    function leaf() {
      evals++;
      encode();
      M.forward(fast, bits, 0, 0);
      const v = fast.pv[2] - fast.pv[0];
      return W * v + (1 - W) * Math.tanh(qsearch(-99, 99, 6) / 6);
    }

    function search(depth, ply, alpha, beta) {
      if (NODE_LIMIT ? nodes >= NODE_LIMIT : (nodes & 63) === 0 && Date.now() > deadline) stop = true;
      if (stop) return 0;
      nodes++;
      const moves = g.moves({ verbose: true });
      if (!moves.length) return g.in_check() ? -MATE + ply : 0;
      if (ply > 0 && (g.insufficient_material() || g.in_threefold_repetition())) return 0;
      if (depth === 0) return leaf();
      const k = key(), hit = tt.get(k);
      if (hit && hit.depth >= depth && ply > 0) {
        if (hit.flag === 0) return hit.score;
        if (hit.flag === 1 && hit.score >= beta) return hit.score;
        if (hit.flag === 2 && hit.score <= alpha) return hit.score;
      }
      const black = g.turn() === "b";
      const codes = moves.map((m) => { let f = sqIdx(m.from), t = sqIdx(m.to); if (black) { f ^= 56; t ^= 56; } return f * 64 + t; });
      let prob;
      if (ply < POLICY_PLIES) {
        // The network's instinct ranks the moves near the root.
        encode(); evals++;
        prob = new Map(M.rankMoves(ply < BIG_PLIES ? model : fast, bits, codes).map((r) => [r[0], r[2]]));
      } else {
        // Deeper down, classic ordering saves a network call: moves that recently caused cut-offs come first.
        prob = new Map(codes.map((c) => [c, Math.min(0.99, (history.get(c) || 0) / 1e4)]));
      }
      const best = hit && hit.move;
      const width = WIDTH[Math.min(ply, WIDTH.length - 1)];
      const items = moves.map((m, i) => ({ m, code: codes[i], p: prob.get(codes[i]) || 0, cap: m.captured ? VAL[m.captured] : 0, chk: m.san.indexOf("+") >= 0 }));
      items.sort((a, b) => b.p - a.p);
      const chosen = items.filter((o, i) => i < width || o.cap > 0 || o.code === best || (o.chk && ply < 4));
      chosen.sort((a, b) => (b.code === best) - (a.code === best) || (b.p + (b.cap >= 3 ? 0.3 : 0)) - (a.p + (a.cap >= 3 ? 0.3 : 0)));
      const a0 = alpha;
      let bestScore = -Infinity, bestCode = chosen[0].code;
      for (const o of chosen) {
        play(o.m);
        const s = -search(depth - 1, ply + 1, -beta, -alpha);
        g.undo();
        if (stop) return 0;
        if (s > bestScore) { bestScore = s; bestCode = o.code; }
        if (s > alpha) alpha = s;
        if (alpha >= beta) { if (!o.cap) history.set(o.code, (history.get(o.code) || 0) + depth * depth); break; }
      }
      tt.set(k, { depth, score: bestScore, flag: bestScore <= a0 ? 2 : bestScore >= beta ? 1 : 0, move: bestCode });
      return bestScore;
    }

    const rootMoves = g.moves({ verbose: true });
    if (!rootMoves.length) return null;
    const rootBlack = g.turn() === "b";
    const codeOf = (m) => { let f = sqIdx(m.from), t = sqIdx(m.to); if (rootBlack) { f ^= 56; t ^= 56; } return f * 64 + t; };
    // Fallback before any depth finishes: the network's favourite move.
    encode();
    const ranked = M.rankMoves(model, bits, rootMoves.map(codeOf));
    let result = { code: ranked[0][0], score: 0, depth: 0 };
    for (let d = 1; d <= maxDepth; d++) {
      const s = search(d, 0, -Infinity, Infinity);
      if (stop) break;
      const e = tt.get(key());
      if (e) result = { code: e.move, score: s, depth: d };
      if (Math.abs(s) > MATE - 50) break; // forced mate found
    }
    // Principal variation: follow the remembered best moves.
    const pv = []; let made = 0;
    for (let i = 0; i < result.depth; i++) {
      const e = tt.get(key()); if (!e || e.move == null) break;
      const black = g.turn() === "b";
      const m = g.moves({ verbose: true }).find((mm) => { let f = sqIdx(mm.from), t = sqIdx(mm.to); if (black) { f ^= 56; t ^= 56; } return f * 64 + t === e.move; });
      if (!m) break;
      pv.push(m.san); play(m); made++;
    }
    for (let i = 0; i < made; i++) g.undo();
    const mv = rootMoves.find((m) => codeOf(m) === result.code) || rootMoves[0];
    return { from: mv.from, to: mv.to, promotion: mv.promotion, san: mv.san, score: result.score, depth: result.depth, nodes, evals, ms: Date.now() - t0, pv };
  }

  const api = { think, MATE };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.ChessEngine = api;
})(typeof globalThis !== "undefined" ? globalThis : this);

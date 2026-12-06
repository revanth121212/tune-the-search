// ChessMLP v3: a multilayer perceptron that reads a chess position and
//   (1) scores every move (4,096 from->to pairs; only pseudo-legal moves compete in the softmax),
//   (2) judges who is winning (loss / draw / win for the side to move).
// Inputs (909 on/off features, always from the side to move's point of view, board flipped for Black):
//   0-767   pieces: 12 types x 64 squares (own pawn..king, then the opponent's)
//   768-831 squares the side to move attacks      832-895 squares the opponent attacks
//   896-899 castling rights (own K, own Q, their K, their Q)   900-907 en passant file   908 in check
// Plain JavaScript on the CPU; works in a Web Worker, the page, and Node (for testing).
(function (root) {
  "use strict";
  const IN = 909, NB = 114, BYTES = 117, NMOVES = 4096, VW = 1.0;
  const PL = "pnbrqk";
  const KN = [[1, 2], [2, 1], [2, -1], [1, -2], [-1, -2], [-2, -1], [-2, 1], [-1, 2]];
  const KG = [[1, 0], [1, 1], [0, 1], [-1, 1], [-1, 0], [-1, -1], [0, -1], [1, -1]];
  const DIAG = [[1, 1], [1, -1], [-1, 1], [-1, -1]], ORTH = [[1, 0], [-1, 0], [0, 1], [0, -1]], QUEEN = DIAG.concat(ORTH);

  function rng(seed) {
    let s = seed >>> 0;
    const r = () => { s = (Math.imul(s, 1664525) + 1013904223) >>> 0; return s / 4294967296; };
    const g = () => { let u = 0; while (!u) u = r(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * r()); };
    return { r, g };
  }

  // ---------- features ----------
  // arr: 64 piece letters ("" = empty) with a1 = 0. Marks every square attacked by one side.
  function attacks(arr, white, out) {
    out.fill(0);
    for (let sq = 0; sq < 64; sq++) {
      const ch = arr[sq]; if (!ch || (ch < "a") !== white) continue;
      const t = ch.toLowerCase(), f = sq & 7, r = sq >> 3;
      if (t === "p") {
        const rr = r + (white ? 1 : -1);
        if (rr >= 0 && rr < 8) { if (f > 0) out[rr * 8 + f - 1] = 1; if (f < 7) out[rr * 8 + f + 1] = 1; }
      } else if (t === "n" || t === "k") {
        for (const [df, dr] of t === "n" ? KN : KG) { const ff = f + df, rr = r + dr; if (ff >= 0 && ff < 8 && rr >= 0 && rr < 8) out[rr * 8 + ff] = 1; }
      } else {
        for (const [df, dr] of t === "b" ? DIAG : t === "r" ? ORTH : QUEEN) {
          let ff = f + df, rr = r + dr;
          while (ff >= 0 && ff < 8 && rr >= 0 && rr < 8) { out[rr * 8 + ff] = 1; if (arr[rr * 8 + ff]) break; ff += df; rr += dr; }
        }
      }
    }
  }

  const ARR = new Array(64), ATK_OWN = new Uint8Array(64), ATK_OPP = new Uint8Array(64);
  // Writes the 909 feature bits for a position into out[off .. off+114). `out` must be zeroed there.
  function encodeParts(place, side, castling, ep, out, off) {
    const black = side === "b";
    ARR.fill("");
    let rank = 7, file = 0;
    for (let i = 0; i < place.length; i++) {
      const ch = place[i];
      if (ch === "/") { rank--; file = 0; } else if (ch >= "1" && ch <= "8") file += ch.charCodeAt(0) - 48; else { ARR[rank * 8 + file] = ch; file++; }
    }
    const set = (f) => { out[off + (f >> 3)] |= 1 << (f & 7); };
    let ownKing = -1;
    for (let sq = 0; sq < 64; sq++) {
      const ch = ARR[sq]; if (!ch) continue;
      const own = (ch < "a") !== black, s = black ? sq ^ 56 : sq;
      set((PL.indexOf(ch.toLowerCase()) + (own ? 0 : 6)) * 64 + s);
      if (own && (ch === "K" || ch === "k")) ownKing = sq;
    }
    attacks(ARR, !black, ATK_OWN);
    attacks(ARR, black, ATK_OPP);
    for (let sq = 0; sq < 64; sq++) {
      const s = black ? sq ^ 56 : sq;
      if (ATK_OWN[sq]) set(768 + s);
      if (ATK_OPP[sq]) set(832 + s);
    }
    const has = (c) => castling.indexOf(c) >= 0;
    if (has(black ? "k" : "K")) set(896);
    if (has(black ? "q" : "Q")) set(897);
    if (has(black ? "K" : "k")) set(898);
    if (has(black ? "Q" : "q")) set(899);
    if (ep && ep !== "-") set(900 + (ep.charCodeAt(0) - 97));
    if (ownKing >= 0 && ATK_OPP[ownKing]) set(908);
    return black;
  }
  function encodeFen(fen, out, off) {
    const [place, side, castling = "-", ep = "-"] = fen.split(" ");
    return encodeParts(place, side, castling, ep, out, off || 0);
  }

  // Pseudo-legal moves (as from*64+to codes) for the side to move, read back from the feature bits.
  // The side to move always plays "up the board" because Black's positions are flipped.
  const OWN = new Int8Array(64), OPP = new Int8Array(64);
  function pseudoMoves(buf, off, out) {
    OWN.fill(-1); OPP.fill(-1);
    for (let k = 0; k < 96; k++) {
      let b = buf[off + k];
      while (b) { const low = b & -b, f = k * 8 + (31 - Math.clz32(low)); b ^= low; if (f < 384) OWN[f & 63] = f >> 6; else OPP[f & 63] = (f >> 6) - 6; }
    }
    const bit = (f) => buf[off + (f >> 3)] & (1 << (f & 7));
    let ep = -1; for (let i = 0; i < 8; i++) if (bit(900 + i)) ep = i;
    let n = 0;
    const empty = (t) => OWN[t] < 0 && OPP[t] < 0;
    for (let sq = 0; sq < 64; sq++) {
      const p = OWN[sq]; if (p < 0) continue;
      const f = sq & 7, r = sq >> 3;
      if (p === 0) {
        if (r < 7 && empty(sq + 8)) { out[n++] = sq * 64 + sq + 8; if (r === 1 && empty(sq + 16)) out[n++] = sq * 64 + sq + 16; }
        if (r < 7) for (const df of [-1, 1]) {
          const ff = f + df; if (ff < 0 || ff > 7) continue;
          const t = sq + 8 + df;
          if (OPP[t] >= 0 || (ep === ff && r === 4)) out[n++] = sq * 64 + t;
        }
      } else if (p === 1 || p === 5) {
        for (const [df, dr] of p === 1 ? KN : KG) { const ff = f + df, rr = r + dr; if (ff >= 0 && ff < 8 && rr >= 0 && rr < 8 && OWN[rr * 8 + ff] < 0) out[n++] = sq * 64 + rr * 8 + ff; }
      } else {
        for (const [df, dr] of p === 2 ? DIAG : p === 3 ? ORTH : QUEEN) {
          let ff = f + df, rr = r + dr;
          while (ff >= 0 && ff < 8 && rr >= 0 && rr < 8) { const t = rr * 8 + ff; if (OWN[t] >= 0) break; out[n++] = sq * 64 + t; if (OPP[t] >= 0) break; ff += df; rr += dr; }
        }
      }
    }
    if (OWN[4] === 5) {
      if (bit(896) && empty(5) && empty(6)) out[n++] = 4 * 64 + 6;
      if (bit(897) && empty(1) && empty(2) && empty(3)) out[n++] = 4 * 64 + 2;
    }
    return n;
  }

  // ---------- network ----------
  function create(cfg) {
    const { H1, H2 } = cfg, { g, r } = rng(cfg.seed || 12345);
    const init = (n, std) => { const a = new Float32Array(n); for (let i = 0; i < n; i++) a[i] = g() * std; return a; };
    const m = {
      H1, H2, rand: r, t: 0,
      W1: init(IN * H1, Math.sqrt(2 / 60)), b1: new Float32Array(H1),       // W1[f*H1 + j]
      W2: init(H1 * H2, Math.sqrt(2 / H1)), b2: new Float32Array(H2),       // W2[i*H2 + k]
      Wp: init(NMOVES * H2, Math.sqrt(1 / H2) * 0.5), bp: new Float32Array(NMOVES), // Wp[code*H2 + k]: one row per move
      Wv: init(H2 * 3, Math.sqrt(1 / H2) * 0.5), bv: new Float32Array(3),   // who is winning: loss / draw / win
    };
    m.dense = ["W1", "b1", "W2", "b2", "Wv", "bv"];
    m.params = m.dense.concat(["Wp", "bp"]);
    for (const p of m.params) {
      m["g" + p] = new Float32Array(m[p].length);
      m["m" + p] = new Float32Array(m[p].length);
      m["v" + p] = new Float32Array(m[p].length);
    }
    m.nParams = m.params.reduce((s, p) => s + m[p].length, 0);
    m.touched = new Uint8Array(NMOVES); m.touchedList = [];
    m.idx = new Int32Array(160); m.h1 = new Float32Array(H1); m.h2 = new Float32Array(H2);
    m.d1 = new Float32Array(H1); m.d2 = new Float32Array(H2);
    m.codes = new Int32Array(320); m.logits = new Float32Array(320); m.probs = new Float32Array(320);
    m.pv = new Float32Array(3); m.dv = new Float32Array(3);
    return m;
  }

  function features(bytes, off, idx) {
    let n = 0;
    for (let k = 0; k < NB; k++) {
      let b = bytes[off + k];
      while (b) { const low = b & -b; idx[n++] = k * 8 + (31 - Math.clz32(low)); b ^= low; }
    }
    return n;
  }

  // A deeper, play-only network trained elsewhere (bigbrain.py), from its exported weights.
  function fromBrain(meta, floats) {
    const L = meta.layers, m = { deep: true, layers: [], H1: L[1], H2: L[L.length - 1], nParams: meta.params, step: meta.step };
    let o = 0;
    const take = (n) => { const a = floats.subarray(o, o + n); o += n; return a; };
    // Residual layers (bigger brain): output = relu(input + W·input + b).
    const res = new Set(meta.residual || []);
    for (let i = 0; i < L.length - 1; i++) m.layers.push({ W: take(L[i] * L[i + 1]), b: take(L[i + 1]), n: L[i + 1], skip: res.has(i) });
    m.Wp = take(NMOVES * m.H2); m.bp = take(NMOVES); m.Wv = take(m.H2 * 3); m.bv = take(3);
    if (o !== floats.length) throw new Error(`Brain weights size mismatch: used ${o} of ${floats.length}`);
    m.acts = m.layers.map((l) => new Float32Array(l.n));
    m.h2 = m.acts[m.acts.length - 1]; m.h1 = m.acts[0];
    m.idx = new Int32Array(160); m.codes = new Int32Array(320); m.logits = new Float32Array(320); m.probs = new Float32Array(320);
    m.pv = new Float32Array(3);
    return m;
  }

  // Runs the network. If nc > 0, scores the moves in m.codes[0..nc) into m.probs.
  function forward(m, bytes, off, nc) {
    const { H2, Wp, bp, Wv, bv, idx, h2, pv, codes, logits, probs } = m;
    const n = features(bytes, off, idx);
    if (m.deep) {
      const first = m.layers[0], a0 = m.acts[0];
      a0.set(first.b);
      for (let a = 0; a < n; a++) { const base = idx[a] * first.n; for (let j = 0; j < first.n; j++) a0[j] += first.W[base + j]; }
      for (let j = 0; j < first.n; j++) if (a0[j] < 0) a0[j] = 0;
      for (let l = 1; l < m.layers.length; l++) {
        const { W, b, n: out, skip } = m.layers[l], prev = m.acts[l - 1], cur = m.acts[l];
        cur.set(b);
        if (skip) for (let k = 0; k < out; k++) cur[k] += prev[k];
        for (let i = 0; i < prev.length; i++) { const v = prev[i]; if (!v) continue; const base = i * out; for (let k = 0; k < out; k++) cur[k] += v * W[base + k]; }
        for (let k = 0; k < out; k++) if (cur[k] < 0) cur[k] = 0;
      }
    } else {
      const { H1, W1, b1, W2, b2, h1 } = m;
      h1.set(b1);
      for (let a = 0; a < n; a++) { const base = idx[a] * H1; for (let j = 0; j < H1; j++) h1[j] += W1[base + j]; }
      for (let j = 0; j < H1; j++) if (h1[j] < 0) h1[j] = 0;
      h2.set(b2);
      for (let i = 0; i < H1; i++) { const v = h1[i]; if (!v) continue; const base = i * H2; for (let k = 0; k < H2; k++) h2[k] += v * W2[base + k]; }
      for (let k = 0; k < H2; k++) if (h2[k] < 0) h2[k] = 0;
    }
    let z0 = bv[0], z1 = bv[1], z2 = bv[2];
    for (let k = 0; k < H2; k++) { const v = h2[k]; if (!v) continue; z0 += v * Wv[k * 3]; z1 += v * Wv[k * 3 + 1]; z2 += v * Wv[k * 3 + 2]; }
    const mz = Math.max(z0, z1, z2), e0 = Math.exp(z0 - mz), e1 = Math.exp(z1 - mz), e2 = Math.exp(z2 - mz), es = e0 + e1 + e2;
    pv[0] = e0 / es; pv[1] = e1 / es; pv[2] = e2 / es;
    if (nc > 0) {
      let mx = -Infinity;
      for (let i = 0; i < nc; i++) {
        const c = codes[i], base = c * H2; let s = bp[c];
        for (let k = 0; k < H2; k++) s += h2[k] * Wp[base + k];
        logits[i] = s; if (s > mx) mx = s;
      }
      let z = 0;
      for (let i = 0; i < nc; i++) { const e = Math.exp(logits[i] - mx); probs[i] = e; z += e; }
      for (let i = 0; i < nc; i++) probs[i] /= z;
    }
    return n;
  }

  const moveOf = (buf, off) => buf[off + 114] | (buf[off + 115] << 8);
  function candidates(m, buf, off, target) {
    let nc = pseudoMoves(buf, off, m.codes), ti = -1;
    for (let i = 0; i < nc; i++) if (m.codes[i] === target) { ti = i; break; }
    if (ti < 0) { m.codes[nc] = target; ti = nc++; }
    return [nc, ti];
  }

  // One step of learning on `batch` examples. `data` is a Uint8Array of `count` examples, or a function returning [buffer, offset].
  function trainBatch(m, data, count, batch, lr) {
    const { H1, H2, W2, Wp, Wv, idx, h1, h2, d1, d2, pv, dv, codes, probs, touched, touchedList } = m;
    for (const p of m.dense) m["g" + p].fill(0);
    const { gW1, gb1, gW2, gb2, gWv, gbv, gWp, gbp } = m;
    for (const c of touchedList) { touched[c] = 0; gbp[c] = 0; gWp.fill(0, c * H2, c * H2 + H2); }
    touchedList.length = 0;
    const pick = typeof data === "function" ? data : () => [data, Math.floor(m.rand() * count) * BYTES];
    let loss = 0;
    for (let b = 0; b < batch; b++) {
      const [buf, off] = pick();
      const target = moveOf(buf, off), r = buf[off + 116];
      const [nc, ti] = candidates(m, buf, off, target);
      const n = forward(m, buf, off, nc);
      loss -= Math.log(probs[ti] + 1e-9) + VW * Math.log(pv[r] + 1e-9);
      d2.fill(0);
      for (let i = 0; i < nc; i++) {
        const c = codes[i], gq = probs[i] - (i === ti ? 1 : 0), base = c * H2;
        gbp[c] += gq;
        if (!touched[c]) { touched[c] = 1; touchedList.push(c); }
        for (let k = 0; k < H2; k++) { gWp[base + k] += gq * h2[k]; d2[k] += gq * Wp[base + k]; }
      }
      for (let c = 0; c < 3; c++) { dv[c] = VW * (pv[c] - (c === r ? 1 : 0)); gbv[c] += dv[c]; }
      for (let k = 0; k < H2; k++) {
        const v = h2[k];
        if (!v) { d2[k] = 0; continue; }
        d2[k] += Wv[k * 3] * dv[0] + Wv[k * 3 + 1] * dv[1] + Wv[k * 3 + 2] * dv[2];
        gWv[k * 3] += v * dv[0]; gWv[k * 3 + 1] += v * dv[1]; gWv[k * 3 + 2] += v * dv[2];
      }
      for (let k = 0; k < H2; k++) gb2[k] += d2[k];
      for (let i = 0; i < H1; i++) {
        const v = h1[i];
        if (!v) { d1[i] = 0; continue; }
        const base = i * H2; let s = 0;
        for (let k = 0; k < H2; k++) { gW2[base + k] += v * d2[k]; s += W2[base + k] * d2[k]; }
        d1[i] = s;
      }
      for (let j = 0; j < H1; j++) gb1[j] += d1[j];
      for (let a = 0; a < n; a++) { const base = idx[a] * H1; for (let j = 0; j < H1; j++) gW1[base + j] += d1[j]; }
    }
    m.t++;
    const b1 = 0.9, b2 = 0.999, c1 = 1 - Math.pow(b1, m.t), c2 = 1 - Math.pow(b2, m.t), inv = 1 / batch;
    const adam = (P, G, M, V, from, to) => {
      for (let i = from; i < to; i++) {
        const gg = G[i] * inv;
        M[i] = b1 * M[i] + (1 - b1) * gg;
        V[i] = b2 * V[i] + (1 - b2) * gg * gg;
        P[i] -= lr * (M[i] / c1) / (Math.sqrt(V[i] / c2) + 1e-8);
      }
    };
    for (const p of m.dense) adam(m[p], m["g" + p], m["m" + p], m["v" + p], 0, m[p].length);
    for (const c of touchedList) {
      adam(m.Wp, gWp, m.mWp, m.vWp, c * H2, c * H2 + H2);
      adam(m.bp, gbp, m.mbp, m.vbp, c, c + 1);
    }
    return loss / batch;
  }

  function argmax(a, n) { let k = 0; for (let i = 1; i < n; i++) if (a[i] > a[k]) k = i; return k; }

  // Loss and accuracy on held-out examples.
  function evaluate(m, data, count) {
    let loss = 0, vloss = 0, ok = 0, vOk = 0;
    for (let e = 0; e < count; e++) {
      const off = e * BYTES, target = moveOf(data, off), r = data[off + 116];
      const [nc, ti] = candidates(m, data, off, target);
      forward(m, data, off, nc);
      loss -= Math.log(m.probs[ti] + 1e-9);
      vloss -= Math.log(m.pv[r] + 1e-9);
      if (argmax(m.probs, nc) === ti) ok++;
      if (argmax(m.pv, 3) === r) vOk++;
    }
    return { loss: loss / count, valueLoss: vloss / count, moveAcc: ok / count, valueAcc: vOk / count };
  }

  // Rank the given legal moves (codes in side-to-move orientation): [[code, logit, prob], ...] best first.
  function rankMoves(m, bits, pairs) {
    const nc = Math.min(pairs.length, m.codes.length);
    for (let i = 0; i < nc; i++) m.codes[i] = pairs[i];
    forward(m, bits, 0, nc);
    const out = [];
    for (let i = 0; i < nc; i++) out.push([m.codes[i], m.logits[i], m.probs[i]]);
    return out.sort((a, b) => b[1] - a[1]);
  }

  // base64 float16 text -> Float32Array
  let F16 = null;
  function decodeF16(b64) {
    if (!F16) {
      F16 = new Float32Array(65536);
      for (let h = 0; h < 65536; h++) {
        const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, f = h & 1023;
        F16[h] = e === 0 ? s * f * 5.960464477539063e-8 : e === 31 ? (f ? NaN : s * Infinity) : s * (1 + f / 1024) * Math.pow(2, e - 15);
      }
    }
    const bin = typeof atob === "function" ? atob(b64) : Buffer.from(b64, "base64").toString("binary");
    const out = new Float32Array(bin.length >> 1);
    for (let i = 0; i < out.length; i++) out[i] = F16[bin.charCodeAt(2 * i) | (bin.charCodeAt(2 * i + 1) << 8)];
    return out;
  }

  // "<board> <side> <castling> <ep> <uci> <W|D|L>" lines (older 3- and 4-field lines also accepted) -> examples.
  function parseText(text) {
    const lines = text.split("\n").filter((l) => l.length > 10);
    const out = new Uint8Array(lines.length * BYTES);
    const sq = (s) => (s.charCodeAt(0) - 97) + (s.charCodeAt(1) - 49) * 8;
    lines.forEach((line, e) => {
      const t = line.split(" "), off = e * BYTES;
      let place, side, castling = "-", ep = "-", mv, res;
      if (t.length >= 6) [place, side, castling, ep, mv, res] = t; else [place, side, mv, res] = t;
      const black = encodeParts(place, side, castling, ep, out, off);
      let fs = sq(mv.slice(0, 2)), ts = sq(mv.slice(2, 4));
      if (black) { fs ^= 56; ts ^= 56; }
      const code = fs * 64 + ts;
      out[off + 114] = code & 255; out[off + 115] = code >> 8;
      out[off + 116] = res === "W" ? 2 : res === "L" ? 0 : 1;
    });
    return out;
  }

  const api = { create, fromBrain, decodeF16, forward, trainBatch, evaluate, rankMoves, features, parseText, encodeFen, pseudoMoves, BYTES, IN, NB, NMOVES };
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else root.ChessMLP = api;
})(typeof globalThis !== "undefined" ? globalThis : this);

"""The big brain: a larger chess network trained locally with PyTorch on the CPU, then played in the browser.

  .venv/bin/python bigbrain.py build            # games -> ~20M positions in data/big/ (uses 4 processes)
  .venv/bin/python bigbrain.py check FILE.txt   # compare our features with the browser's mlp.js output
  .venv/bin/python bigbrain.py train            # train (resumes from out/big_ckpt.pt), 4 CPU threads
  .venv/bin/python bigbrain.py export           # write weights for the browser to bigbrain/

Features are identical to mlp.js: 909 bits from the side to move's view (pieces, attacked squares,
castling, en passant, check). Each stored row is 117 bytes: 114 feature bytes, move code (2 bytes,
from*64+to, flipped for Black), result for the side to move (0 loss, 1 draw, 2 win).
"""
import base64
import io
import json
import math
import os
import random
import re
import sys
import time
import zipfile
from datetime import datetime
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).parent
BIG = ROOT / "data" / "big"
OUT = ROOT / "out"
EXPORT = ROOT / "bigbrain"
IN, NB, BYTES = 909, 114, 117
LAYERS = [2048, 2048, 1024]

# ---------------------------------------------------------------- features (mirror of mlp.js)
PL = "pnbrqk"
KN = [(1, 2), (2, 1), (2, -1), (1, -2), (-1, -2), (-2, -1), (-2, 1), (-1, 2)]
KG = [(1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1)]
DIAG = [(1, 1), (1, -1), (-1, 1), (-1, -1)]
ORTH = [(1, 0), (-1, 0), (0, 1), (0, -1)]
QUEEN = DIAG + ORTH


def attacks(arr, white):
    out = bytearray(64)
    for sq in range(64):
        ch = arr[sq]
        if not ch or ch.isupper() != white:
            continue
        t, f, r = ch.lower(), sq & 7, sq >> 3
        if t == "p":
            rr = r + (1 if white else -1)
            if 0 <= rr < 8:
                if f > 0:
                    out[rr * 8 + f - 1] = 1
                if f < 7:
                    out[rr * 8 + f + 1] = 1
        elif t in "nk":
            for df, dr in (KN if t == "n" else KG):
                ff, rr = f + df, r + dr
                if 0 <= ff < 8 and 0 <= rr < 8:
                    out[rr * 8 + ff] = 1
        else:
            for df, dr in (DIAG if t == "b" else ORTH if t == "r" else QUEEN):
                ff, rr = f + df, r + dr
                while 0 <= ff < 8 and 0 <= rr < 8:
                    out[rr * 8 + ff] = 1
                    if arr[rr * 8 + ff]:
                        break
                    ff += df
                    rr += dr
    return out


def encode_parts(place, side, castling, ep):
    """Return (114 feature bytes, black?) exactly like encodeParts in mlp.js."""
    black = side == "b"
    arr = [""] * 64
    rank, file = 7, 0
    for ch in place:
        if ch == "/":
            rank -= 1
            file = 0
        elif ch.isdigit():
            file += int(ch)
        else:
            arr[rank * 8 + file] = ch
            file += 1
    bits = np.zeros(912, np.uint8)
    own_king = -1
    for sq in range(64):
        ch = arr[sq]
        if not ch:
            continue
        own = ch.isupper() != black
        s = sq ^ 56 if black else sq
        bits[(PL.index(ch.lower()) + (0 if own else 6)) * 64 + s] = 1
        if own and ch in "Kk":
            own_king = sq
    a_own, a_opp = attacks(arr, not black), attacks(arr, black)
    for sq in range(64):
        s = sq ^ 56 if black else sq
        if a_own[sq]:
            bits[768 + s] = 1
        if a_opp[sq]:
            bits[832 + s] = 1
    if ("k" if black else "K") in castling:
        bits[896] = 1
    if ("q" if black else "Q") in castling:
        bits[897] = 1
    if ("K" if black else "k") in castling:
        bits[898] = 1
    if ("Q" if black else "q") in castling:
        bits[899] = 1
    if ep and ep != "-":
        bits[900 + ord(ep[0]) - 97] = 1
    if own_king >= 0 and a_opp[own_king]:
        bits[908] = 1
    return np.packbits(bits, bitorder="little"), black


def sq_idx(s):
    return ord(s[0]) - 97 + (ord(s[1]) - 49) * 8


def row_for(fen4, uci, res):
    place, side, castling, ep = fen4.split(" ")
    feats, black = encode_parts(place, side, castling, ep)
    f, t = sq_idx(uci[:2]), sq_idx(uci[2:4])
    if black:
        f ^= 56
        t ^= 56
    code = f * 64 + t
    return feats.tobytes() + bytes([code & 255, code >> 8, res])


# ---------------------------------------------------------------- build
def pgn_games(stream):
    headers, moves = {}, []
    for line in stream:
        if line.startswith("["):
            if moves:
                yield headers, " ".join(moves)
                headers, moves = {}, []
            m = re.match(r'\[(\w+) "(.*)"\]', line)
            if m:
                headers[m.group(1)] = m.group(2)
        elif line.strip():
            moves.append(line.strip())
    if moves:
        yield headers, " ".join(moves)


def zip_games(path):
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            if name.lower().endswith(".pgn"):
                with z.open(name) as fh:
                    yield from pgn_games(io.TextIOWrapper(fh, encoding="latin-1", errors="ignore"))


def build_one(job):
    """Turn one source (a month of elite games, or all champion files) into a shard."""
    import chess
    name, paths, keep, min_base = job
    os.nice(10)
    rnd = random.Random(sum(map(ord, name)))
    rows, seen, games = [], set(), 0
    for path in paths:
        if not zipfile.is_zipfile(path):
            continue
        for h, mt in zip_games(path):
            if min_base:
                try:
                    if int(h.get("TimeControl", "0+0").split("+")[0]) < min_base:
                        continue
                except ValueError:
                    continue
            mt = re.sub(r"\{[^}]*\}|\([^)]*\)|\$\d+", " ", mt)
            mt = re.sub(r"\b\d+\.+", " ", mt)
            if name == "champions":
                k = hash(re.sub(r"\s+", " ", mt))
                if k in seen:
                    continue
                seen.add(k)
            result = h.get("Result", "*")
            board = chess.Board()
            games += 1
            for san in mt.split():
                if san in ("1-0", "0-1", "1/2-1/2", "*"):
                    break
                try:
                    move = board.parse_san(san)
                except ValueError:
                    break
                if rnd.random() < keep:
                    white = board.turn == chess.WHITE
                    res = {"1-0": 2 if white else 0, "0-1": 0 if white else 2}.get(result, 1)
                    fen4 = board.fen(en_passant="fen").rsplit(" ", 2)[0]
                    rows.append(row_for(fen4, move.uci(), res))
                board.push(move)
    arr = np.frombuffer(b"".join(rows), np.uint8).reshape(-1, BYTES)
    np.save(BIG / f"shard_{name}.npy", arr)
    return name, games, len(arr)


def build():
    BIG.mkdir(parents=True, exist_ok=True)
    jobs = [("champions", sorted((ROOT / "data" / "champions").glob("*.zip")), 0.5, 0)]
    for p in sorted((ROOT / "data" / "elite").glob("lichess_elite_2020-*.zip")):
        jobs.append((p.stem.replace("lichess_elite_", "elite_"), [p], 0.08, 180))
    t0 = time.time()
    with Pool(4) as pool:
        for name, games, n in pool.imap_unordered(build_one, jobs):
            print(f"{name:>16}: {games:>9,} games -> {n:>11,} positions   ({(time.time() - t0) / 60:.1f} min)", flush=True)


def check(path):
    """Print our encoding of the first lines of a browser data file as hex, for comparison with mlp.js."""
    for line in open(path).read().split("\n")[:5]:
        t = line.split(" ")
        if len(t) < 6:
            continue
        res = {"W": 2, "L": 0}.get(t[5], 1)
        print(row_for(" ".join(t[:4]), t[4], res).hex())


# ---------------------------------------------------------------- Stockfish teacher labels
SF_NODES = 5000


def label_one(job):
    """Sample positions from one source and have Stockfish judge each (win/draw/loss for the side to move)."""
    import chess
    import chess.engine
    name, paths, keep, min_base, target = job
    os.nice(15)
    eng = chess.engine.SimpleEngine.popen_uci("stockfish")
    eng.configure({"Threads": 1, "Hash": 32})
    rnd = random.Random(sum(map(ord, name)) + 7 + int(os.environ.get("LABEL_SEED", "0")))
    rows, games = [], 0
    for path in paths:
        if not zipfile.is_zipfile(path):
            continue
        for h, mt in zip_games(path):
            if len(rows) >= target:
                break
            if min_base:
                try:
                    if int(h.get("TimeControl", "0+0").split("+")[0]) < min_base:
                        continue
                except ValueError:
                    continue
            mt = re.sub(r"\{[^}]*\}|\([^)]*\)|\$\d+", " ", mt)
            mt = re.sub(r"\b\d+\.+", " ", mt)
            result, board = h.get("Result", "*"), chess.Board()
            games += 1
            for san in mt.split():
                if san in ("1-0", "0-1", "1/2-1/2", "*"):
                    break
                try:
                    move = board.parse_san(san)
                except ValueError:
                    break
                if rnd.random() < keep:
                    white = board.turn == chess.WHITE
                    res = {"1-0": 2 if white else 0, "0-1": 0 if white else 2}.get(result, 1)
                    info = eng.analyse(board, chess.engine.Limit(nodes=SF_NODES))
                    wdl = info["score"].pov(board.turn).wdl(model="sf", ply=board.ply())
                    w, d, l = wdl.wins, wdl.draws, wdl.losses  # per mille
                    fen4 = board.fen(en_passant="fen").rsplit(" ", 2)[0]
                    rows.append(row_for(fen4, move.uci(), res) + bytes([round(w * 255 / 1000), round(d * 255 / 1000), round(l * 255 / 1000)]))
                board.push(move)
    eng.quit()
    arr = np.frombuffer(b"".join(rows), np.uint8).reshape(-1, BYTES + 3)
    np.save(BIG / f"sf_{name}{os.environ.get('LABEL_TAG', '')}.npy", arr)
    return name, games, len(arr)


def label():
    jobs = [("champions", sorted((ROOT / "data" / "champions").glob("*.zip")), 0.1, 0, 200_000)]
    for p in sorted((ROOT / "data" / "elite").glob("lichess_elite_2020-*.zip")):
        jobs.append((p.stem.replace("lichess_elite_", "elite_"), [p], 0.02, 180, 115_000))
    t0 = time.time()
    with Pool(int(os.environ.get("PROCS", "3"))) as pool:
        for name, games, n in pool.imap_unordered(label_one, jobs):
            print(f"{name:>16}: {games:>8,} games -> {n:>9,} Stockfish-judged positions   ({(time.time() - t0) / 60:.1f} min)", flush=True)


# ---------------------------------------------------------------- train
def load_shards(pattern="shard_*.npy"):
    files = sorted(BIG.glob(pattern))
    if not files:
        raise SystemExit("No shards in data/big. Run: bigbrain.py build")
    return [np.load(f, mmap_mode="r") for f in files], [f.stem for f in files]


def make_model():
    import torch.nn as nn

    class BigBrain(nn.Module):
        def __init__(self):
            super().__init__()
            dims = [IN] + LAYERS
            self.hidden = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
            self.policy = nn.Linear(LAYERS[-1], 4096)
            self.value = nn.Linear(LAYERS[-1], 3)

        def forward(self, x):
            for layer in self.hidden:
                x = layer(x).relu()
            return self.policy(x), self.value(x)

    return BigBrain()


def train():
    import torch
    import torch.nn.functional as F

    os.nice(15)
    torch.set_num_threads(int(os.environ.get("THREADS", "4")))
    OUT.mkdir(exist_ok=True)
    shards, names = load_shards()
    sizes = np.array([len(s) for s in shards])
    total = int(sizes.sum())
    split = (sizes * 0.99).astype(np.int64)  # the last 1% of every shard is held out for validation
    weights = split / split.sum()
    print(f"{total:,} positions in {len(shards)} shards: " + ", ".join(f"{n.replace('shard_', '')} {s:,}" for n, s in zip(names, sizes)), flush=True)

    def batch(n, val=False):
        rows = []
        if val:
            per = max(1, n // len(shards))
            for s, a, b in zip(shards, split, sizes):
                rows.append(s[np.sort(np.random.randint(a, b, per))])
        else:
            counts = np.random.multinomial(n, weights)
            for s, c, a in zip(shards, counts, split):
                if c:
                    rows.append(s[np.sort(np.random.randint(0, a, c))])
        r = np.concatenate(rows)
        x = np.unpackbits(r[:, :NB], axis=1, bitorder="little")[:, :IN].astype(np.float32)
        code = r[:, 114].astype(np.int64) | (r[:, 115].astype(np.int64) << 8)
        return torch.from_numpy(x), torch.from_numpy(code), torch.from_numpy(r[:, 116].astype(np.int64))

    model = make_model()
    nparams = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    BATCH, STEPS, WARM = int(os.environ.get("BATCH", "512")), int(os.environ.get("STEPS", "80000")), 1000
    step = 0
    ck = OUT / "big_ckpt.pt"
    if ck.exists():
        state = torch.load(ck)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        step = state["step"]
        print(f"Resuming at step {step}", flush=True)
    print(f"BigBrain {IN} -> {' -> '.join(map(str, LAYERS))} -> 4096 moves + 3 results: {nparams / 1e6:.1f}M parameters, "
          f"batch {BATCH}, {torch.get_num_threads()} CPU threads, steps {step} -> {STEPS}", flush=True)

    def lr_at(s):
        if s < WARM:
            return 1e-3 * (s + 1) / WARM
        return 1e-4 + 0.5 * (1e-3 - 1e-4) * (1 + math.cos(math.pi * min(1.0, (s - WARM) / max(1, STEPS - WARM))))

    t0, ema = time.time(), None
    while step < STEPS:
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        x, y, r = batch(BATCH)
        logits, value = model(x)
        loss = F.cross_entropy(logits, y) + F.cross_entropy(value, r)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        ema = loss.item() if ema is None else 0.98 * ema + 0.02 * loss.item()
        if step % 100 == 0:
            print(f"step {step:>6}  loss {ema:.3f}  {(time.time() - t0) / 100:.2f}s/step", flush=True)
            t0 = time.time()
        if step % 1000 == 0 or step == STEPS:
            model.eval()
            with torch.no_grad():
                x, y, r = batch(8192, val=True)
                logits, value = model(x)
                rec = {"step": step, "loss": round(ema, 4),
                       "policy_loss": round(F.cross_entropy(logits, y).item(), 4),
                       "policy_acc": round((logits.argmax(1) == y).float().mean().item(), 4),
                       "value_loss": round(F.cross_entropy(value, r).item(), 4),
                       "value_acc": round((value.argmax(1) == r).float().mean().item(), 4),
                       "lr": lr_at(step), "time": datetime.now().isoformat(timespec="seconds")}
            model.train()
            with open(OUT / "big_log.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            print("EVAL " + json.dumps(rec), flush=True)
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step}, ck)
        if step % 5000 == 0 or step == STEPS:
            export(model, step)
    print("Done.", flush=True)


def train2():
    """Continue from the big brain's checkpoint with smarter targets:
    - value: Stockfish's win/draw/loss judgment (85%) blended with the game result (15%)
    - policy: learn only the moves of the side that went on to win or draw."""
    import torch
    import torch.nn.functional as F

    os.nice(15)
    torch.set_num_threads(int(os.environ.get("THREADS", "4")))
    games, _ = load_shards("shard_*.npy")
    sf, sf_names = load_shards("sf_*.npy")
    print(f"Stockfish-judged positions: {sum(len(s) for s in sf):,} ({', '.join(sf_names)})", flush=True)

    def sampler(shards):
        sizes = np.array([len(s) for s in shards]); split = (sizes * 0.98).astype(np.int64)
        def draw(n, val=False):
            if val:
                per = max(1, n // len(shards))
                return np.concatenate([s[np.sort(np.random.randint(a, b, per))] for s, a, b in zip(shards, split, sizes)])
            counts = np.random.multinomial(n, split / split.sum())
            return np.concatenate([s[np.sort(np.random.randint(0, a, c))] for s, c, a in zip(shards, counts, split) if c])
        return draw
    draw_games, draw_sf = sampler(games), sampler(sf)

    def tensors(r):
        x = torch.from_numpy(np.unpackbits(r[:, :NB], axis=1, bitorder="little")[:, :IN].astype(np.float32))
        code = torch.from_numpy(r[:, 114].astype(np.int64) | (r[:, 115].astype(np.int64) << 8))
        res = torch.from_numpy(r[:, 116].astype(np.int64))
        return x, code, res

    def sf_target(r, res):
        wdl = torch.from_numpy(r[:, 117:120].astype(np.float32))           # stored as win, draw, loss
        t = torch.stack([wdl[:, 2], wdl[:, 1], wdl[:, 0]], 1)              # our order: loss, draw, win
        t = t / t.sum(1, keepdim=True).clamp_min(1e-6)
        return 0.85 * t + 0.15 * F.one_hot(res, 3).float()

    model = make_model()
    src = OUT / ("big2_ckpt.pt" if (OUT / "big2_ckpt.pt").exists() else "big_ckpt.pt")
    state = torch.load(src)
    model.load_state_dict(state["model"])
    step = state.get("step2", 0) if src.name == "big2_ckpt.pt" else 0
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    if src.name == "big2_ckpt.pt":
        opt.load_state_dict(state["opt"])
    STEPS, HALF = int(os.environ.get("STEPS2", "30000")), int(os.environ.get("BATCH", "512")) // 2
    print(f"Continuing from {src.name} (big-brain step {state['step']}), smarter training step {step} -> {STEPS}", flush=True)
    lr_at = lambda s: 3e-5 + 0.5 * (3e-4 - 3e-5) * (1 + math.cos(math.pi * min(1.0, s / STEPS)))

    t0, ema = time.time(), None
    while step < STEPS:
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        rg, rs = draw_games(HALF), draw_sf(HALF)
        xg, cg, resg = tensors(rg)
        xs, cs, ress = tensors(rs)
        x = torch.cat([xg, xs]); code = torch.cat([cg, cs]); res = torch.cat([resg, ress])
        logits, value = model(x)
        keep = (res != 0).float()                                          # winners' and drawers' moves only
        pol = (F.cross_entropy(logits, code, reduction="none") * keep).sum() / keep.sum().clamp_min(1)
        v_sf = -(sf_target(rs, ress) * F.log_softmax(value[HALF:], 1)).sum(1).mean()
        v_game = F.cross_entropy(value[:HALF], resg)
        loss = pol + v_sf + 0.25 * v_game
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        step += 1
        ema = loss.item() if ema is None else 0.98 * ema + 0.02 * loss.item()
        if step % 100 == 0:
            print(f"step {step:>6}  loss {ema:.3f}  {(time.time() - t0) / 100:.2f}s/step", flush=True)
            t0 = time.time()
        if step % 1000 == 0 or step == STEPS:
            model.eval()
            with torch.no_grad():
                rv = draw_sf(8192, val=True)
                xv, cv, resv = tensors(rv)
                lv, vv = model(xv)
                p = vv.softmax(1); t = sf_target(rv, resv)
                exp_net, exp_sf = p[:, 2] - p[:, 0], t[:, 2] - t[:, 0]
                rec = {"step2": step, "loss": round(ema, 4),
                       "policy_acc": round((lv.argmax(1) == cv).float().mean().item(), 4),
                       "judgment_error": round((exp_net - exp_sf).abs().mean().item(), 4),          # 0 = agrees with Stockfish
                       "judgment_sign_agree": round(((exp_net > 0) == (exp_sf > 0)).float().mean().item(), 4),
                       "time": datetime.now().isoformat(timespec="seconds")}
            model.train()
            with open(OUT / "big2_log.jsonl", "a") as f:
                f.write(json.dumps(rec) + "\n")
            print("EVAL " + json.dumps(rec), flush=True)
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": state["step"], "step2": step}, OUT / "big2_ckpt.pt")
        if step % 5000 == 0 or step == STEPS:
            export(model, f"{state['step']}+{step}")
    print("Done.", flush=True)


# ---------------------------------------------------------------- player styles
STYLES = {"carlsen": ("Carlsen.zip", "Carlsen"), "nakamura": ("Nakamura.zip", "Nakamura"), "gukesh": ("Gukesh.zip", "Gukesh")}


def style_build(name):
    """Positions where the given player was to move, with the move they actually played."""
    import chess
    zname, who = STYLES[name]
    rows, games = [], 0
    for h, mt in zip_games(ROOT / "data" / "styles" / zname):
        color = chess.WHITE if who in h.get("White", "") else chess.BLACK if who in h.get("Black", "") else None
        if color is None:
            continue
        mt = re.sub(r"\{[^}]*\}|\([^)]*\)|\$\d+", " ", mt)
        mt = re.sub(r"\b\d+\.+", " ", mt)
        result, board = h.get("Result", "*"), chess.Board()
        games += 1
        for san in mt.split():
            if san in ("1-0", "0-1", "1/2-1/2", "*"):
                break
            try:
                move = board.parse_san(san)
            except ValueError:
                break
            if board.turn == color:
                res = {"1-0": 2 if color else 0, "0-1": 0 if color else 2}.get(result, 1)
                rows.append(row_for(board.fen(en_passant="fen").rsplit(" ", 2)[0], move.uci(), res))
            board.push(move)
    arr = np.frombuffer(b"".join(rows), np.uint8).reshape(-1, BYTES).copy()
    np.random.default_rng(1).shuffle(arr)
    np.save(BIG / f"style_{name}.npy", arr)
    print(f"{name}: {games:,} games -> {len(arr):,} positions where {who} was to move", flush=True)


def style_train(name):
    """Keep the smart brain's body and judgment; retrain only its move-choice layer on one player's moves."""
    import torch
    import torch.nn.functional as F

    os.nice(15)
    torch.set_num_threads(int(os.environ.get("THREADS", "4")))
    data = np.load(BIG / f"style_{name}.npy")
    n_val = max(2000, len(data) // 20)
    val, tr = data[:n_val], data[n_val:]
    model = make_model()
    src = OUT / ("big2_ckpt.pt" if (OUT / "big2_ckpt.pt").exists() else "big_ckpt.pt")
    model.load_state_dict(torch.load(src)["model"])
    model.eval()

    def body(r):
        x = torch.from_numpy(np.unpackbits(r[:, :NB], axis=1, bitorder="little")[:, :IN].astype(np.float32))
        with torch.no_grad():
            for layer in model.hidden:
                x = layer(x).relu()
        y = torch.from_numpy(r[:, 114].astype(np.int64) | (r[:, 115].astype(np.int64) << 8))
        return x, y

    head = torch.nn.Linear(LAYERS[-1], 4096)
    head.load_state_dict(model.policy.state_dict())
    xv, yv = body(val)

    def match(h):
        with torch.no_grad():
            return (h(xv).argmax(1) == yv).float().mean().item()

    base = match(model.policy)
    opt = torch.optim.AdamW(head.parameters(), lr=3e-4, weight_decay=1e-4)
    best, best_state, bad = match(head), {k: v.clone() for k, v in head.state_dict().items()}, 0
    steps = int(os.environ.get("STYLE_STEPS", "4000"))
    for step in range(1, steps + 1):
        r = tr[np.random.randint(0, len(tr), 256)]
        x, y = body(r)
        loss = F.cross_entropy(head(x), y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if step % 250 == 0:
            acc = match(head)
            print(f"{name} step {step}: matches {name}'s move {acc:.1%} (general brain: {base:.1%})", flush=True)
            if acc > best:
                best, best_state, bad = acc, {k: v.clone() for k, v in head.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 4:
                    break  # stop before it starts memorising
    head.load_state_dict(best_state)
    EXPORT.mkdir(exist_ok=True)
    blob = np.concatenate([head.weight.detach().numpy().astype(np.float16).ravel(), head.bias.detach().numpy().astype(np.float16)]).tobytes()
    (EXPORT / f"style_{name}.txt").write_text(base64.b64encode(blob).decode())
    meta_path = EXPORT / "styles.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    meta[name] = {"file": f"style_{name}.txt", "positions": int(len(data)), "base_match": round(base, 4), "style_match": round(best, 4)}
    meta_path.write_text(json.dumps(meta, indent=1))
    print(f"{name}: exported style head. Matches {name}'s actual move {best:.1%} vs {base:.1%} for the general brain", flush=True)


# ---------------------------------------------------------------- export for the browser
def export(model=None, step=None):
    import torch

    if model is None:
        state = torch.load(OUT / "big_ckpt.pt")
        model = make_model()
        model.load_state_dict(state["model"])
        step = state["step"]
    EXPORT.mkdir(exist_ok=True)
    parts, order = [], []
    with torch.no_grad():
        for i, layer in enumerate(model.hidden):
            parts += [layer.weight.t().contiguous(), layer.bias]          # W[in][out], as mlp.js expects
            order += [f"W{i + 1}", f"b{i + 1}"]
        parts += [model.policy.weight.contiguous(), model.policy.bias]  # Wp[code][H]
        parts += [model.value.weight.t().contiguous(), model.value.bias]  # Wv[H][3]
        order += ["Wp", "bp", "Wv", "bv"]
    shapes = [list(p.shape) for p in parts]
    blob = np.concatenate([p.detach().numpy().astype(np.float16).ravel() for p in parts]).tobytes()
    b64 = base64.b64encode(blob).decode()
    size = 12_000_000
    files = []
    for old in EXPORT.glob("weights_*.txt"):
        old.unlink()
    for i in range(0, len(b64), size):
        name = f"weights_{i // size + 1}.txt"
        (EXPORT / name).write_text(b64[i:i + size])
        files.append(name)
    meta = {"layers": [IN] + LAYERS, "order": order, "shapes": shapes, "dtype": "float16", "files": files,
            "step": step, "params": int(sum(p.numel() for p in parts)), "exported": datetime.now().isoformat(timespec="seconds")}
    (EXPORT / "brain.json").write_text(json.dumps(meta, indent=1))
    print(f"Exported step {step}: {meta['params'] / 1e6:.1f}M parameters in {len(files)} files", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "build":
        build()
    elif cmd == "check":
        check(sys.argv[2])
    elif cmd == "train":
        train()
    elif cmd == "label":
        label()
    elif cmd == "train2":
        train2()
    elif cmd == "style-build":
        for n in sys.argv[2:] or STYLES:
            style_build(n)
    elif cmd == "style-train":
        for n in sys.argv[2:] or STYLES:
            style_train(n)
    elif cmd == "export":
        export()
    else:
        print(__doc__)

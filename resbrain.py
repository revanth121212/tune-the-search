"""Bigger chess brain with residual connections (about 25M parameters), trained on the CPU.

    909 inputs -> 2048 -> [2048 residual] x4 -> 1024 -> move choice (4096) + judgment (W/D/L)

A residual layer computes relu(x + W x + b): its output is its input plus a learned correction,
so a deep stack starts as "pass the input through" and each layer only has to learn what to add.
Those weights start at zero, which keeps deep training stable without normalisation layers.

Reuses the data and encoding from bigbrain.py. Commands:
    resbrain.py train          grow from the current brain, then train for HOURS (default 10) of CPU time; resumable
    resbrain.py style-train    Magnus / Hikaru / Gukesh move-choice layers on top of this brain
    resbrain.py export         write bigbrain_res/ for the browser
"""
import base64
import json
import math
import os
import sys
import time
from datetime import datetime

import numpy as np

import bigbrain as bb

LAYERS = [2048, 2048, 2048, 2048, 2048, 1024]
# Layer 1 is the current brain's own 2048->2048 layer (no skip); layers 2-4 are new residual layers.
RESIDUAL = [2, 3, 4]
# Grown from the current brain: its layers go to these positions, so at step 0 both play identically.
GROW_FROM = {0: 0, 1: 1, 5: 2}
EXPORT = bb.ROOT / "bigbrain_res"
CKPT = bb.OUT / "res_ckpt.pt"
LOG = bb.OUT / "res_log.jsonl"


def make_model():
    import torch
    import torch.nn as nn

    class ResBrain(nn.Module):
        def __init__(self):
            super().__init__()
            dims = [bb.IN] + LAYERS
            self.hidden = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))
            for i in RESIDUAL:
                nn.init.zeros_(self.hidden[i].weight)
                nn.init.zeros_(self.hidden[i].bias)
            self.policy = nn.Linear(LAYERS[-1], 4096)
            self.value = nn.Linear(LAYERS[-1], 3)

        def body(self, x):
            for i, layer in enumerate(self.hidden):
                x = (x + layer(x)).relu() if i in RESIDUAL else layer(x).relu()
            return x

        def forward(self, x):
            h = self.body(x)
            return self.policy(h), self.value(h)

    torch.manual_seed(1)
    return ResBrain()


PEAK = 4e-4  # lower than from scratch: most of the brain is already trained


def grow(model):
    """Copy the current (smaller) brain into the bigger one. New residual layers are zero, i.e. pass-through."""
    import torch
    src = bb.OUT / ("big2_ckpt.pt" if (bb.OUT / "big2_ckpt.pt").exists() else "big_ckpt.pt")
    old = torch.load(src)["model"]
    with torch.no_grad():
        for new_i, old_i in GROW_FROM.items():
            model.hidden[new_i].weight.copy_(old[f"hidden.{old_i}.weight"]); model.hidden[new_i].bias.copy_(old[f"hidden.{old_i}.bias"])
        for head in ("policy", "value"):
            getattr(model, head).weight.copy_(old[f"{head}.weight"]); getattr(model, head).bias.copy_(old[f"{head}.bias"])
    print(f"Grown from {src.name}: starts out playing exactly like the current brain", flush=True)
    return src


def tensors(r):
    import torch
    x = torch.from_numpy(np.unpackbits(r[:, :bb.NB], axis=1, bitorder="little")[:, :bb.IN].astype(np.float32))
    code = torch.from_numpy(r[:, 114].astype(np.int64) | (r[:, 115].astype(np.int64) << 8))
    res = torch.from_numpy(r[:, 116].astype(np.int64))
    return x, code, res


def sf_target(r, res):
    import torch
    import torch.nn.functional as F
    wdl = torch.from_numpy(r[:, 117:120].astype(np.float32))
    t = torch.stack([wdl[:, 2], wdl[:, 1], wdl[:, 0]], 1)
    t = t / t.sum(1, keepdim=True).clamp_min(1e-6)
    return 0.85 * t + 0.15 * F.one_hot(res, 3).float()


def sampler(shards):
    """Same split as bigbrain.train2: the last 2% of every shard is held out for checking."""
    sizes = np.array([len(s) for s in shards]); split = (sizes * 0.98).astype(np.int64)

    def draw(n, val=False):
        if val:
            per = max(1, n // len(shards))
            return np.concatenate([s[np.sort(np.random.randint(a, b, per))] for s, a, b in zip(shards, split, sizes)])
        counts = np.random.multinomial(n, split / split.sum())
        return np.concatenate([s[np.sort(np.random.randint(0, a, c))] for s, c, a in zip(shards, counts, split) if c])
    return draw


def train():
    import torch
    import torch.nn.functional as F

    os.nice(15)
    torch.set_num_threads(int(os.environ.get("THREADS", "4")))
    games, _ = bb.load_shards("shard_*.npy")
    sf, sf_names = bb.load_shards("sf_*.npy")
    print(f"Games: {sum(len(s) for s in games):,} positions; Stockfish-judged: {sum(len(s) for s in sf):,} ({len(sf_names)} files)", flush=True)
    draw_games, draw_sf = sampler(games), sampler(sf)
    np.random.seed(int(time.time()))

    model = make_model()
    n_params = sum(p.numel() for p in model.parameters())
    if not CKPT.exists():
        grow(model)
    opt = torch.optim.AdamW(model.parameters(), lr=PEAK, weight_decay=1e-4)
    step, STEPS = 0, None
    if CKPT.exists():
        state = torch.load(CKPT)
        model.load_state_dict(state["model"]); opt.load_state_dict(state["opt"])
        step, STEPS = state["step"], state["steps"]
        print(f"Resuming at step {step} of {STEPS}", flush=True)
    HALF = int(os.environ.get("BATCH", "512")) // 2
    budget = float(os.environ.get("HOURS", "10")) * 3600
    print(f"{n_params / 1e6:.1f}M parameters, layers {[bb.IN] + LAYERS}, residual at {RESIDUAL}", flush=True)

    def lr_at(s):
        if s < 1000:
            return PEAK * (s + 1) / 1000
        return 1e-5 + 0.5 * (PEAK - 1e-5) * (1 + math.cos(math.pi * min(1.0, s / STEPS)))

    def one_step():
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
        return loss.item()

    t0, ema = time.time(), None
    if STEPS is None:
        # Fit the whole learning-rate schedule into the time budget: time some steps first.
        for g in opt.param_groups:
            g["lr"] = 1e-6
        for _ in range(3):
            one_step()
        t1 = time.time()
        for _ in range(20):
            one_step()
        per = (time.time() - t1) / 20
        STEPS = int(budget / (per * 1.04))  # ~4% for checks and saves
        print(f"{per:.3f}s per step -> {STEPS:,} steps ({STEPS * HALF * 2 / 1e6:.0f}M positions seen) in {budget / 3600:.1f} h", flush=True)
        t0 = time.time()

    while step < STEPS:
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        l = one_step()
        step += 1
        ema = l if ema is None else 0.98 * ema + 0.02 * l
        if step % 100 == 0:
            print(f"step {step:>7}/{STEPS}  loss {ema:.3f}  {(time.time() - t0) / 100:.2f}s/step", flush=True)
            t0 = time.time()
        if step % 2000 == 0 or step == STEPS:
            model.eval()
            with torch.no_grad():
                rv = draw_sf(8192, val=True)
                xv, cv, resv = tensors(rv)
                lv, vv = model(xv)
                p = vv.softmax(1); t = sf_target(rv, resv)
                exp_net, exp_sf = p[:, 2] - p[:, 0], t[:, 2] - t[:, 0]
                rec = {"step": step, "of": STEPS, "loss": round(ema, 4), "lr": lr_at(step),
                       "policy_acc": round((lv.argmax(1) == cv).float().mean().item(), 4),
                       "judgment_error": round((exp_net - exp_sf).abs().mean().item(), 4),
                       "judgment_sign_agree": round(((exp_net > 0) == (exp_sf > 0)).float().mean().item(), 4),
                       "time": datetime.now().isoformat(timespec="seconds")}
            model.train()
            with open(LOG, "a") as f:
                f.write(json.dumps(rec) + "\n")
            print("EVAL " + json.dumps(rec), flush=True)
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "steps": STEPS}, CKPT)
        if step % 20000 == 0 or step == STEPS:
            export(model, step)
    print("Done.", flush=True)


def export(model=None, step=None, out=EXPORT):
    import torch
    if model is None:
        state = torch.load(CKPT)
        model = make_model(); model.load_state_dict(state["model"]); step = state["step"]
    out.mkdir(exist_ok=True)
    parts, order = [], []
    with torch.no_grad():
        for i, layer in enumerate(model.hidden):
            parts += [layer.weight.t().contiguous(), layer.bias]
            order += [f"W{i + 1}", f"b{i + 1}"]
        parts += [model.policy.weight.contiguous(), model.policy.bias, model.value.weight.t().contiguous(), model.value.bias]
        order += ["Wp", "bp", "Wv", "bv"]
    blob = np.concatenate([p.detach().numpy().astype(np.float16).ravel() for p in parts]).tobytes()
    b64 = base64.b64encode(blob).decode()
    size = 12_000_000
    for old in out.glob("weights_*.txt"):
        old.unlink()
    files = []
    for i in range(0, len(b64), size):
        files.append(f"weights_{i // size + 1}.txt")
        (out / files[-1]).write_text(b64[i:i + size])
    meta = {"layers": [bb.IN] + LAYERS, "residual": RESIDUAL, "order": order, "shapes": [list(p.shape) for p in parts],
            "dtype": "float16", "files": files, "step": f"res {step}", "params": int(sum(p.numel() for p in parts)),
            "exported": datetime.now().isoformat(timespec="seconds")}
    (out / "brain.json").write_text(json.dumps(meta, indent=1))
    print(f"Exported step {step}: {meta['params'] / 1e6:.1f}M parameters in {len(files)} files -> {out}", flush=True)


def style_train(name):
    """Same as bigbrain.style_train, on top of this brain."""
    import torch
    import torch.nn.functional as F

    os.nice(15)
    torch.set_num_threads(int(os.environ.get("THREADS", "4")))
    data = np.load(bb.BIG / f"style_{name}.npy")
    n_val = max(2000, len(data) // 20)
    val, tr = data[:n_val], data[n_val:]
    model = make_model(); model.load_state_dict(torch.load(CKPT)["model"]); model.eval()

    def body(r):
        x = torch.from_numpy(np.unpackbits(r[:, :bb.NB], axis=1, bitorder="little")[:, :bb.IN].astype(np.float32))
        with torch.no_grad():
            x = model.body(x)
        return x, torch.from_numpy(r[:, 114].astype(np.int64) | (r[:, 115].astype(np.int64) << 8))

    head = torch.nn.Linear(LAYERS[-1], 4096); head.load_state_dict(model.policy.state_dict())
    xv, yv = body(val)
    match = lambda h: (h(xv).argmax(1) == yv).float().mean().item()
    with torch.no_grad():
        base = match(model.policy)
        best = match(head)
    best_state, bad = {k: v.clone() for k, v in head.state_dict().items()}, 0
    opt = torch.optim.AdamW(head.parameters(), lr=3e-4, weight_decay=1e-4)
    for step in range(1, int(os.environ.get("STYLE_STEPS", "4000")) + 1):
        x, y = body(tr[np.random.randint(0, len(tr), 256)])
        loss = F.cross_entropy(head(x), y)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        if step % 250 == 0:
            with torch.no_grad():
                acc = match(head)
            print(f"{name} step {step}: matches {name}'s move {acc:.1%} (general brain: {base:.1%})", flush=True)
            if acc > best:
                best, best_state, bad = acc, {k: v.clone() for k, v in head.state_dict().items()}, 0
            else:
                bad += 1
                if bad >= 4:
                    break
    head.load_state_dict(best_state)
    EXPORT.mkdir(exist_ok=True)
    blob = np.concatenate([head.weight.detach().numpy().astype(np.float16).ravel(), head.bias.detach().numpy().astype(np.float16)]).tobytes()
    (EXPORT / f"style_{name}.txt").write_text(base64.b64encode(blob).decode())
    mp = EXPORT / "styles.json"
    meta = json.loads(mp.read_text()) if mp.exists() else {}
    meta[name] = {"file": f"style_{name}.txt", "positions": int(len(data)), "base_match": round(base, 4), "style_match": round(best, 4)}
    mp.write_text(json.dumps(meta, indent=1))
    print(f"{name}: matches {name}'s actual move {best:.1%} vs {base:.1%} for the general brain", flush=True)


def parity(out_dir):
    """Export a randomly initialised brain (non-zero skips) plus its outputs, to check mlp.js matches exactly."""
    import torch
    model = make_model()
    with torch.no_grad():
        for i in RESIDUAL:
            torch.nn.init.normal_(model.hidden[i].weight, std=0.02); torch.nn.init.normal_(model.hidden[i].bias, std=0.02)
    out = bb.Path(out_dir); export(model, 0, out)
    rows = np.ascontiguousarray(np.load(bb.BIG / "sf_champions.npy", mmap_mode="r")[:50, :117])
    x, _, _ = tensors(rows)
    # Round the weights as the browser sees them (float16) before computing reference outputs.
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(p.half().float())
        lp, v = model(x)
    (out / "rows.bin").write_bytes(rows.tobytes())
    (out / "ref.json").write_text(json.dumps({"value": v.softmax(1).tolist(), "top": lp.argmax(1).tolist()}))
    print("parity files written", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "train":
        train()
    elif cmd == "style-train":
        for n in sys.argv[2:] or bb.STYLES:
            style_train(n)
    elif cmd == "export":
        export()
    elif cmd == "check-grow":
        import torch
        src = OUT_SRC = grow(m := make_model())
        old = bb.make_model(); old.load_state_dict(torch.load(src)["model"])
        rows = np.ascontiguousarray(np.load(bb.BIG / "sf_champions.npy", mmap_mode="r")[-2000:, :117])
        x, code, _ = tensors(rows)
        with torch.no_grad():
            (pa, va), (pb, vb) = m(x), old(x)
        print(f"{sum(p.numel() for p in m.parameters()) / 1e6:.1f}M vs {sum(p.numel() for p in old.parameters()) / 1e6:.1f}M params; "
              f"max output difference {max((pa - pb).abs().max().item(), (va - vb).abs().max().item()):.2e}; "
              f"move match {(pa.argmax(1) == code).float().mean().item():.1%} vs {(pb.argmax(1) == code).float().mean().item():.1%}")
    elif cmd == "parity":
        parity(sys.argv[2])
    else:
        print(__doc__)

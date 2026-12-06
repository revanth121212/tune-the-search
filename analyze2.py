"""Revised measurements (answering the review). CPU only, low priority, read-only on checkpoints.

    analyze2.py offline  -> out/review_offline.json
        every model on the CLEAN held-out set (Jan 2021, never trained on) and on a sample of its own TRAINING rows,
        split by source (game rows / Stockfish rows), all policy metrics on the same subset (winners' and drawers'
        moves), plus overconfidence (mean top-1 probability vs top-1 accuracy) and value calibration.
    analyze2.py probes   -> out/review_probes.json
        linear probes on the clean set for every model AND a randomly initialised network of the same shape,
        with bootstrap 95% intervals on the test AUC.
"""
import json
import os
import sys

import numpy as np

import analyze as A
import bigbrain as bb
import resbrain as rb

OUT = bb.OUT
CLEAN = bb.ROOT / "data" / "clean" / "sf_clean2021.npy"
MODELS = [("base", "big2_ckpt.pt", "fast"), ("control", "control_ckpt.pt", "fast"), ("distilled", "distill_ckpt.pt", "fast"),
          ("teacher", "res_ckpt.pt", "res"), ("control2", "control2_ckpt.pt", "fast"), ("distill2", "distill2_ckpt.pt", "fast")]


def load_models(include_random=False):
    import torch
    found = {}
    for name, f, kind in MODELS:
        p = OUT / f
        if not p.exists():
            continue
        st = torch.load(p)
        if st.get("steps") and st.get("step") != st.get("steps"):
            continue  # still training
        m = (bb.make_model if kind == "fast" else rb.make_model)(); m.load_state_dict(st["model"]); m.eval(); found[name] = m
    if include_random:
        torch.manual_seed(0); m = bb.make_model(); m.eval(); found["random"] = m
    return found


def train_sample(n, seed=0):
    """n/2 rows from the training region (first 98%) of the game shards and n/2 from the Stockfish shards."""
    rng = np.random.default_rng(seed); out = {}
    for kind, pat in [("game", "shard_*.npy"), ("sf", "sf_*.npy")]:
        sh, _ = bb.load_shards(pat); per = n // 2 // len(sh)
        out[kind] = np.concatenate([s[np.sort(rng.choice(int(len(s) * 0.98), per, replace=False))] for s in sh])
    return out


def evaluate(m, r, has_sf):
    import torch
    import torch.nn.functional as F
    x, code, res = rb.tensors(r)
    with torch.no_grad():
        lp, lv = [], []
        for i in range(0, len(r), 4096):
            a, b = m(x[i:i + 4096]); lp.append(a); lv.append(b)
    logits, value = torch.cat(lp), torch.cat(lv)
    keep = res != 0  # winners' and drawers' moves: the subset the policy is trained on
    pl = logits[keep].log_softmax(1); c = code[keep]
    top1p = pl.max(1).values.exp()
    out = {"n": int(keep.sum()),
           "policy_top1": round((pl.argmax(1) == c).float().mean().item(), 4),
           "policy_top5": round((pl.topk(5, 1).indices == c[:, None]).any(1).float().mean().item(), 4),
           "policy_nll": round(F.nll_loss(pl, c).item(), 4),
           "mean_top1_prob": round(top1p.mean().item(), 4),
           "policy_entropy": round(-(pl.exp() * pl).sum(1).mean().item(), 4),
           "value_ce_vs_result": round(F.cross_entropy(value, res).item(), 4)}
    out["overconfidence"] = round(out["mean_top1_prob"] - out["policy_top1"], 4)
    p = value.softmax(1)
    # value calibration against the actual game result, in expected-score bins
    e_pred = (p[:, 2] + 0.5 * p[:, 1]).numpy(); e_true = (res.float() / 2).numpy()
    bins = np.clip((e_pred * 10).astype(int), 0, 9)
    out["value_calibration"] = [[round(float(e_pred[bins == b].mean()), 3), round(float(e_true[bins == b].mean()), 3), int((bins == b).sum())]
                                for b in range(10) if (bins == b).sum() >= 50]
    out["value_ece"] = round(float(sum(abs(e_pred[bins == b].mean() - e_true[bins == b].mean()) * (bins == b).mean()
                                       for b in range(10) if (bins == b).sum())), 4)
    if has_sf:
        t = rb.sf_target(r, res); es = t[:, 2] - t[:, 0]; en = p[:, 2] - p[:, 0]
        out["value_mae_vs_stockfish"] = round((en - es).abs().mean().item(), 4)
        out["value_sign_agree"] = round(((en > 0) == (es > 0)).float().mean().item(), 4)
    return out


def offline():
    import torch
    os.nice(15); torch.set_num_threads(int(os.environ.get("THREADS", "2")))
    clean = np.load(CLEAN); tr = train_sample(int(os.environ.get("N_TRAIN", "40000")))
    games, sf = bb.load_shards("shard_*.npy")[0], bb.load_shards("sf_*.npy")[0]
    n_games, n_sf = sum(len(s) for s in games), sum(len(s) for s in sf)
    res = {"clean_positions": len(clean),
           "data_mix": {"game_rows": n_games, "stockfish_rows": n_sf, "batch": 512, "per_batch": "256 game + 256 Stockfish rows",
                        "epochs_per_140k_steps_game": round(140_000 * 256 / (n_games * 0.98), 2),
                        "epochs_per_140k_steps_stockfish": round(140_000 * 256 / (n_sf * 0.98), 2)},
           "models": {}}
    for name, m in load_models().items():
        res["models"][name] = {"clean": evaluate(m, clean, True), "train_game": evaluate(m, tr["game"], False),
                               "train_sf": evaluate(m, tr["sf"], True)}
        print(name, json.dumps({k: {kk: v[kk] for kk in ("policy_top1", "policy_nll", "overconfidence")} for k, v in res["models"][name].items()}), flush=True)
    (OUT / "review_offline.json").write_text(json.dumps(res, indent=1))


def probes():
    import torch
    os.nice(15); torch.set_num_threads(int(os.environ.get("THREADS", "2")))
    r = np.load(CLEAN)[: int(os.environ.get("N_PROBE", "24000"))]
    n = len(r); train_n = int(n * 0.75)
    x, _, res = rb.tensors(r); t = rb.sf_target(r, res); bits = x.numpy()
    C = A.concepts(bits, (t[:, 2] - t[:, 0]).numpy())
    rng = np.random.default_rng(0); B = [rng.integers(0, n - train_n, n - train_n) for _ in range(200)]

    def probe_ci(feats, y):
        import torch as T
        X = T.from_numpy(np.ascontiguousarray(feats, dtype=np.float32)); Y = T.from_numpy(y.astype(np.float32))
        mu, sd = X[:train_n].mean(0), X[:train_n].std(0).clamp_min(0.05); X = (X - mu) / sd
        w = T.zeros(X.shape[1], requires_grad=True); b0 = T.zeros(1, requires_grad=True)
        opt = T.optim.LBFGS([w, b0], max_iter=500, line_search_fn="strong_wolfe")
        pw = (train_n - Y[:train_n].sum()) / Y[:train_n].sum().clamp_min(1)

        def closure():
            opt.zero_grad()
            loss = T.nn.functional.binary_cross_entropy_with_logits(X[:train_n] @ w + b0, Y[:train_n], pos_weight=pw) + 1e-5 * (w * w).sum()
            loss.backward(); return loss
        opt.step(closure)
        with T.no_grad():
            z = (X[train_n:] @ w + b0).numpy()
        yt = y[train_n:]; boots = [A.auc(z[i], yt[i]) for i in B]
        return {"auc": round(A.auc(z, yt), 4), "ci_lo": round(float(np.percentile(boots, 2.5)), 4), "ci_hi": round(float(np.percentile(boots, 97.5)), 4)}

    out = {"positions": n, "train": train_n, "base_rates": {k: round(float(v.mean()), 4) for k, v in C.items()},
           "input": {k: probe_ci(bits, y) for k, y in C.items()}, "models": {}}
    print("input", {k: v["auc"] for k, v in out["input"].items()}, flush=True)
    with torch.no_grad():
        nets = {k: [a.numpy() for a in A.layers_of(m, x)] for k, m in load_models(include_random=True).items()}
    for name, layers in nets.items():
        out["models"][name] = []
        for li, Act in enumerate(layers):
            row = {"layer": li + 1, "width": Act.shape[1], "dead_fraction": round(float((Act.max(0) == 0).mean()), 4)}
            for k, y in C.items():
                row[k] = probe_ci(Act, y)
            out["models"][name].append(row)
            print(name, li + 1, {k: row[k]["auc"] for k in C}, flush=True)
            (OUT / "review_probes.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"offline": offline, "probes": probes}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: print(__doc__))()

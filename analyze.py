"""Measurements for the paper. CPU only, low priority, read-only on the checkpoints.

    analyze.py metrics   -> out/paper_metrics.json  (every brain on the SAME held-out positions)
    analyze.py probes    -> out/paper_probes.json   (what each layer 'knows': linear probes + best single neuron)

Held-out positions: the last 2% of every Stockfish-labelled shard (never trained on by any brain).
"""
import json
import os
import sys

import numpy as np

import bigbrain as bb
import resbrain as rb

OUT = bb.OUT
N_EVAL = int(os.environ.get("N_EVAL", "40000"))


def brains():
    import torch
    found = {}
    for name, path, maker in [("base", OUT / "big2_ckpt.pt", bb.make_model),
                              ("control", OUT / "control_ckpt.pt", bb.make_model),
                              ("distilled", OUT / "distill_ckpt.pt", bb.make_model),
                              ("teacher", OUT / "res_ckpt.pt", rb.make_model)]:
        if path.exists():
            st = torch.load(path)
            if name == "control" and st.get("step") != st.get("steps"):
                print(f"skipping control: still training (step {st.get('step')} of {st.get('steps')})")
                continue
            m = maker(); m.load_state_dict(st["model"]); m.eval(); found[name] = m
    return found


def held_out(n, seed=0):
    """n rows spread over the held-out 2% of every Stockfish shard (fixed seed, no repeats)."""
    sf, _ = bb.load_shards("sf_*.npy")
    rng = np.random.default_rng(seed)
    per = n // len(sf); rows = []
    for s in sf:
        a, b = int(len(s) * 0.98), len(s)
        rows.append(s[np.sort(rng.choice(np.arange(a, b), min(per, b - a), replace=False))])
    return np.concatenate(rows)


def layers_of(model, x):
    """Activations after every hidden layer (ReLU outputs)."""
    acts, h = [], x
    res = set(rb.RESIDUAL) if len(model.hidden) == len(rb.LAYERS) else set()
    for i, layer in enumerate(model.hidden):
        h = (h + layer(h)).relu() if i in res else layer(h).relu()
        acts.append(h)
    return acts


# ---------------------------------------------------------------- concepts computed from the board itself
VALUES = np.array([1, 3, 3, 5, 9, 0], np.float32)  # p n b r q k


def concepts(bits, sf_exp):
    own = bits[:, :384].reshape(-1, 6, 64); opp = bits[:, 384:768].reshape(-1, 6, 64)
    a_own, a_opp = bits[:, 768:832], bits[:, 832:896]
    own_nk, opp_nk = own[:, :5].max(1), opp[:, :5].max(1)                  # any non-king piece on the square
    own_val = (own[:, :5] * VALUES[:5, None]).max(1)
    hang_own = own_nk * a_opp * (1 - a_own)                                 # attacked and not defended
    hang_opp = opp_nk * a_own * (1 - a_opp)
    material = (own * VALUES[None, :, None]).sum((1, 2)) - (opp * VALUES[None, :, None]).sum((1, 2))
    return {
        # nonlinear in the input (an AND over three bits on the same square): the interesting ones
        "own_piece_hanging": hang_own.max(1) > 0,
        "opp_piece_hanging": hang_opp.max(1) > 0,
        "own_major_hanging": (hang_own * (own_val >= 5)).max(1) > 0,
        # linear in the input: sanity check
        "material_ahead": material > 0,
        # Stockfish's verdict, never shown as an input
        "stockfish_says_winning": sf_exp > 0.2,
        "stockfish_says_losing": sf_exp < -0.2,
    }


def auc(score, y):
    """Area under the ROC curve via ranks (0.5 = chance, 1 = perfect)."""
    order = np.argsort(score, kind="stable"); ranks = np.empty(len(score)); ranks[order] = np.arange(1, len(score) + 1)
    pos = y.sum(); neg = len(y) - pos
    return float((ranks[y].sum() - pos * (pos + 1) / 2) / max(1, pos * neg))


def probe(feats, y, train_n):
    """Linear (logistic) probe: train on the first train_n rows, report AUC and balanced accuracy on the rest."""
    import torch
    X = torch.from_numpy(np.ascontiguousarray(feats, dtype=np.float32)); Y = torch.from_numpy(y.astype(np.float32))
    mu, sd = X[:train_n].mean(0), X[:train_n].std(0).clamp_min(0.05)
    X = (X - mu) / sd
    w = torch.zeros(X.shape[1], requires_grad=True); b = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([w, b], max_iter=500, line_search_fn="strong_wolfe")
    pw = (train_n - Y[:train_n].sum()) / Y[:train_n].sum().clamp_min(1)  # balance the classes

    def closure():
        opt.zero_grad()
        z = X[:train_n] @ w + b
        loss = torch.nn.functional.binary_cross_entropy_with_logits(z, Y[:train_n], pos_weight=pw) + 1e-5 * (w * w).sum()
        loss.backward(); return loss
    opt.step(closure)
    with torch.no_grad():
        z = (X[train_n:] @ w + b).numpy()
    yt = y[train_n:]
    pred = z > 0
    bal = 0.5 * ((pred & yt).sum() / max(1, yt.sum()) + (~pred & ~yt).sum() / max(1, (~yt).sum()))
    return {"auc": round(auc(z, yt), 4), "balanced_acc": round(float(bal), 4)}


def best_neuron(feats, y):
    """The single neuron that best separates the concept (AUC, either direction) and its index."""
    best = (0.5, -1)
    for j in range(feats.shape[1]):
        col = feats[:, j]
        if col.max() == col.min():
            continue
        a = auc(col, y); a = max(a, 1 - a)
        if a > best[0]:
            best = (a, j)
    return {"auc": round(best[0], 4), "neuron": best[1]}


# ---------------------------------------------------------------- commands
def metrics():
    import torch
    import torch.nn.functional as F
    os.nice(15); torch.set_num_threads(int(os.environ.get("THREADS", "2")))
    r = held_out(N_EVAL)
    x, code, res = rb.tensors(r); t = rb.sf_target(r, res)
    exp_sf = t[:, 2] - t[:, 0]
    out, outs = {"positions": len(r)}, {}
    with torch.no_grad():
        for name, m in brains().items():
            lp, lv = [], []
            for i in range(0, len(r), 4096):
                a, b = m(x[i:i + 4096]); lp.append(a); lv.append(b)
            logits, value = torch.cat(lp), torch.cat(lv)
            p = value.softmax(1); e = p[:, 2] - p[:, 0]
            keep = res != 0
            outs[name] = logits.log_softmax(1)
            out[name] = {
                "params": sum(q.numel() for q in m.parameters()),
                "policy_top1_all": round((logits.argmax(1) == code).float().mean().item(), 4),
                "policy_top1_winners": round((logits.argmax(1) == code)[keep].float().mean().item(), 4),
                "policy_top5_all": round((logits.topk(5, 1).indices == code[:, None]).any(1).float().mean().item(), 4),
                "policy_nll_winners": round(F.cross_entropy(logits[keep], code[keep]).item(), 4),
                "value_mae_vs_stockfish": round((e - exp_sf).abs().mean().item(), 4),
                "value_sign_agree": round(((e > 0) == (exp_sf > 0)).float().mean().item(), 4),
                "value_ce_vs_target": round(-(t * value.log_softmax(1)).sum(1).mean().item(), 4),
            }
            print(name, out[name], flush=True)
        if "teacher" in outs:
            tp = outs["teacher"]
            for name, lp in outs.items():
                if name == "teacher":
                    continue
                out[name]["top1_agree_with_teacher"] = round((lp.argmax(1) == tp.argmax(1)).float().mean().item(), 4)
                out[name]["kl_teacher_to_model"] = round((tp.exp() * (tp - lp)).sum(1).mean().item(), 4)
    (OUT / "paper_metrics.json").write_text(json.dumps(out, indent=1))


def probes():
    import torch
    os.nice(15); torch.set_num_threads(int(os.environ.get("THREADS", "2")))
    n = int(os.environ.get("N_PROBE", "24000")); train_n = int(n * 0.75)
    r = held_out(n, seed=1)
    x, _, res = rb.tensors(r); t = rb.sf_target(r, res)
    bits = x.numpy()
    C = concepts(bits, (t[:, 2] - t[:, 0]).numpy())
    out = {"positions": len(r), "train": train_n,
           "base_rates": {k: round(float(v.mean()), 4) for k, v in C.items()}, "input": {}, "models": {}}
    for k, y in C.items():
        out["input"][k] = probe(bits, y, train_n)
    print("input", out["input"], flush=True)
    with torch.no_grad():
        acts = {name: [a.numpy() for a in layers_of(m, x)] for name, m in brains().items()}
    for name, layers in acts.items():
        out["models"][name] = []
        for li, A in enumerate(layers):
            row = {"layer": li + 1, "width": A.shape[1], "dead_fraction": round(float((A.max(0) == 0).mean()), 4)}
            for k, y in C.items():
                row[k] = probe(A, y, train_n)
                row[k]["best_single_neuron"] = best_neuron(A[train_n:], y[train_n:])
            out["models"][name].append(row)
            print(name, row, flush=True)
            (OUT / "paper_probes.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    {"metrics": metrics, "probes": probes}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: print(__doc__))()

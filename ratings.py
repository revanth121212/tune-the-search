"""Match statistics for the revised paper.

    ratings.py <config.json>   -> prints and writes out/review_ratings.json (or config["out"])

config: {"pairings": {"label": {"a": "distilled", "b": "control", "files": ["match/x_1.json", ...]}, ...},
         "joint": ["label", ...],  "anchor": "base",  "equivalence": {"label": ..., "margin": 35}}

Pentanomial statistics: every opening is played twice with colours swapped, so the two games are one correlated
pair. The pair's total score (0, .5, 1, 1.5, 2) is the unit of sampling (Fishtest practice). The joint rating is a
Bradley-Terry fit of all games in the chosen pairings, with intervals from bootstrapping opening pairs.
"""
import json
import math
import os
import sys
from collections import Counter, defaultdict

import numpy as np

elo = lambda s: -400 * math.log10(1 / s - 1) if 0 < s < 1 else (math.inf if s >= 1 else -math.inf)


def load_games(files):
    return [g for f in files for g in json.load(open(f))]


def pair_scores(games):
    """Opening -> [score of A in game 1, game 2]; only complete pairs."""
    by = defaultdict(list)
    for g in games:
        by[g["opening"]].append((g["a"] + 1) / 2)
    return np.array([v for v in by.values() if len(v) == 2])


def pentanomial(files, alpha_two_sided=0.05):
    games = load_games(files); P = pair_scores(games); p = P.sum(1)
    n = len(p); s = p.mean() / 2; sd = p.std(ddof=1) / 2 / math.sqrt(n)
    z = {0.05: 1.959964, 0.10: 1.644854}[alpha_two_sided]
    w = sum(g["a"] > 0 for g in games); l = sum(g["a"] < 0 for g in games); d = len(games) - w - l
    return {"games": len(games), "pairs": n, "wins": w, "draws": d, "losses": l, "score": round(s, 4),
            "elo": round(elo(s), 1), "ci_lo": round(elo(s - z * sd), 1), "ci_hi": round(elo(s + z * sd), 1),
            "los": round(0.5 * (1 + math.erf((s - 0.5) / (sd * math.sqrt(2)))), 4) if sd > 0 else None,
            "penta": [int(c) for c in np.histogram(p, bins=[-0.25, 0.25, 0.75, 1.25, 1.75, 2.25])[0]],
            "how": dict(Counter(g["how"] for g in games))}


def fit(edges, models, anchor):
    """Bradley-Terry on game scores (draw = 0.5), ratings in Elo, anchor fixed at 0. edges: (i, j, score_of_i)."""
    k = len(models); r = np.zeros(k); idx = {m: i for i, m in enumerate(models)}
    I = np.array([idx[a] for a, _, _ in edges]); J = np.array([idx[b] for _, b, _ in edges])
    S = np.array([s for _, _, s in edges]); c = math.log(10) / 400
    free = [i for i in range(k) if i != idx[anchor]]
    for _ in range(100):  # Newton steps on the log-likelihood
        e = 1 / (1 + np.exp(-c * (r[I] - r[J])))
        g = np.zeros(k); np.add.at(g, I, c * (S - e)); np.add.at(g, J, -c * (S - e))
        h = np.zeros((k, k)); w = c * c * e * (1 - e)
        np.add.at(h, (I, I), -w); np.add.at(h, (J, J), -w); np.add.at(h, (I, J), w); np.add.at(h, (J, I), w)
        h[free, free] -= 1e-9  # tiny ridge keeps the Hessian invertible when a resample is lopsided
        step = np.clip(np.linalg.solve(h[np.ix_(free, free)], -g[free]), -100, 100); r[free] += step  # damped Newton
        if np.abs(step).max() < 1e-6:
            break
    return r


def joint(cfg, labels, anchor, boot=1000, seed=0):
    rng = np.random.default_rng(seed)
    blocks = [(cfg["pairings"][l]["a"], cfg["pairings"][l]["b"], pair_scores(load_games(cfg["pairings"][l]["files"])))
              for l in labels]
    models = sorted({m for a, b, _ in blocks for m in (a, b)}, key=lambda m: (m != anchor, m))

    def edges(samples):
        return [(a, b, s) for (a, b, _), Q in zip(blocks, samples) for row in Q for s in row]
    point = fit(edges([P for _, _, P in blocks]), models, anchor)
    reps = np.array([fit(edges([P[rng.integers(0, len(P), len(P))] for _, _, P in blocks]), models, anchor)
                     for _ in range(boot)])
    return {m: {"elo": round(float(point[i]), 1), "ci_lo": round(float(np.percentile(reps[:, i], 2.5)), 1),
                "ci_hi": round(float(np.percentile(reps[:, i], 97.5)), 1)} for i, m in enumerate(models)}


if __name__ == "__main__":
    cfg = json.load(open(sys.argv[1]))
    have = {l: pc for l, pc in cfg["pairings"].items() if all(os.path.exists(f) for f in pc["files"])}
    out = {"pairings": {l: {"a": pc["a"], "b": pc["b"], **pentanomial(pc["files"])} for l, pc in have.items()}}
    if cfg.get("joint") and all(l in have for l in cfg["joint"]):
        out["joint"] = joint(cfg, cfg["joint"], cfg.get("anchor", "base"))
    eq = cfg.get("equivalence")
    if eq and eq["label"] in have:
        r = pentanomial(have[eq["label"]]["files"], alpha_two_sided=0.10)
        out["equivalence"] = {"label": eq["label"], "margin": eq["margin"], "ci90_lo": r["ci_lo"], "ci90_hi": r["ci_hi"],
                              "equivalent": bool(-eq["margin"] < r["ci_lo"] and r["ci_hi"] < eq["margin"])}
    json.dump(out, open(cfg.get("out", "out/review_ratings.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))

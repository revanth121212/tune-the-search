"""Revised paper (answers the review): tables, figures and numbers from the review experiments, then compile.

    .venv/bin/python make_paper2.py

Reads out/review_ratings.json (fixed-node games), out/old_ratings.json + out/paper_matches.jsonl (original 1 s games),
out/review_offline.json (clean Jan-2021 set + training samples), out/review_probes.json, out/paper_speed.json and the
training logs of both runs. Writes paper/generated/*.tex and paper/figs/*.pdf. The v1 paper is kept in paper/v1/.
"""
import json
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np

ROOT = Path(__file__).parent
OUT, P = ROOT / "out", ROOT / "paper"
GEN, FIG = P / "generated", P / "figs"
GEN.mkdir(parents=True, exist_ok=True); FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.family": "serif", "font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 200, "savefig.bbox": "tight", "axes.unicode_minus": True, "legend.fontsize": 7.5})
COL = {"base": "#7f7f7f", "control": "#1f77b4", "distilled": "#d62728", "teacher": "#2ca02c", "random": "#bbbbbb",
       "control2": "#1f77b4", "distill2": "#d62728"}
NAME = {"base": "Base", "control": "Control", "distilled": "Distilled", "teacher": "Teacher", "random": "Random init.",
        "control2": "Control (run 2)", "distill2": "Distilled (run 2)"}
MODELS = ["base", "control", "distilled", "teacher"]
J = lambda f: json.loads((OUT / f).read_text())
JL = lambda f: [json.loads(l) for l in (OUT / f).read_text().splitlines() if l.strip()]

subprocess.run([str(ROOT / ".venv/bin/python"), "ratings.py", "out/review_cfg_full.json"], cwd=ROOT, capture_output=True, check=True)
RR, OLD, OFF, PRB, SPEED = J("review_ratings_full.json"), J("old_ratings.json"), J("review_offline.json"), J("review_probes.json"), J("paper_speed.json")
OLDM = {m["label"]: m for m in JL("paper_matches.jsonl")}


def s(v, d=0):
    """Signed number with a real minus sign (text mode)."""
    if v is None:
        return "--"
    t = f"{abs(v):.{d}f}"
    if float(t) == 0:
        return "0"
    return ("$+$" if v > 0 else "$-$") + t


f3 = lambda v: f"{v:.3f}"
pc = lambda v: f"{100 * v:.1f}"
ci = lambda lo, hi: f"[{s(lo)}, {s(hi)}]"
nums = {}

# ------------------------------------------------------------------ matches (fixed nodes)
PAIRS = [("distilled-control", "Distilled vs.\\ Control"), ("teacher-control", "Teacher vs.\\ Control"),
         ("distilled-base", "Distilled vs.\\ Base"), ("control-base", "Control vs.\\ Base"), ("teacher-base", "Teacher vs.\\ Base"),
         ("rep:distilled2-control2", "Distilled vs.\\ Control, run 2")]
rows = []
for k, lab in PAIRS:
    m = RR["pairings"][k]; key = k.replace("-", "").replace("rep:", "rep")
    for f in ["games", "pairs", "wins", "draws", "losses"]:
        nums[f"{key}-{f}"] = str(m[f])
    nums[f"{key}-elo"] = s(m["elo"]); nums[f"{key}-ci"] = ci(m["ci_lo"], m["ci_hi"]); nums[f"{key}-los"] = pc(m["los"])
    h = m["how"]
    draws = f"{h.get('repetition', 0)}/{h.get('stalemate', 0) + h.get('insufficient', 0)}/{h.get('adjudicated-draw', 0) + h.get('fifty-move', 0)}"
    rows.append(f"{lab} & {m['games']} & {m['wins']}/{m['draws']}/{m['losses']} & {'/'.join(map(str, m['penta']))} & "
                f"{s(m['elo'], 1)} & {ci(m['ci_lo'], m['ci_hi'])} & {pc(m['los'])} & {draws} \\\\")
EQ = RR["equivalence"]
nums["eq-lo"] = s(EQ["ci90_lo"], 1); nums["eq-hi"] = s(EQ["ci90_hi"], 1)
(GEN / "tab_matches.tex").write_text(r"""\begin{table*}[t]
\centering\small
\setlength\tabcolsep{4pt}
\caption{Head-to-head matches at a fixed 1{,}000 nodes per move from level openings of an unseen month (each opening
played twice with colours swapped). W/D/L from the first-named engine's side. Pentanomial: number of opening pairs in
which the first engine scored 0, \textonehalf, 1, 1\textonehalf, 2. $\Delta$Elo and its 95\% interval are computed on
pair scores (pentanomial variance). Draws by type: repetition / stalemate or insufficient material / adjudicated.
The last row replays the main pairing with the second training runs (different data order).}
\label{tab:matches}
\begin{tabular}{lrccrcrc}
\toprule
Pairing & Games & W/D/L & Pentanomial & $\Delta$Elo & 95\% CI & LOS (\%) & Draw types \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
""")
JT = RR["joint"]
for mname, r in JT.items():
    nums[f"joint-{mname}"] = s(r["elo"]); nums[f"joint-{mname}-ci"] = ci(r["ci_lo"], r["ci_hi"])

# ------------------------------------------------------------------ original 1 s matches (appendix)
OLDP = [("distilled vs base", "Distilled vs.\\ Base"), ("control vs base", "Control vs.\\ Base"),
        ("distilled vs control", "Distilled vs.\\ Control"), ("teacher vs base", "Teacher vs.\\ Base"),
        ("distilled vs teacher", "Distilled vs.\\ Teacher")]
rows = []
for k, lab in OLDP:
    m = OLD["pairings"][k]
    rows.append(f"{lab} & {m['games']} & {m['wins']}/{m['draws']}/{m['losses']} & {'/'.join(map(str, m['penta']))} & "
                f"{s(m['elo'], 1)} & {ci(m['ci_lo'], m['ci_hi'])} \\\\")
    nums[f"old-{k.replace(' ', '')}-elo"] = s(m["elo"]); nums[f"old-{k.replace(' ', '')}-ci"] = ci(m["ci_lo"], m["ci_hi"])
for k, lab in [("two-brain bigPlies=2 vs base", "Two-brain, plies 0--1, vs.\\ Base"),
               ("two-brain bigPlies=all vs base", "Two-brain, all plies, vs.\\ Base")]:
    m = OLDM.get(k)
    if m:
        rows.append(f"{lab} & {m['games']} & {m['wins']}/{m['draws']}/{m['losses']} & -- & {s(m['elo'], 1)} & "
                    f"{ci(m['elo_lo'], m['elo_hi'])}$^\\dagger$ \\\\")
for mname, r in OLD["joint"].items():
    nums[f"oldjoint-{mname}"] = s(r["elo"]); nums[f"oldjoint-{mname}-ci"] = ci(r["ci_lo"], r["ci_hi"])
(GEN / "tab_oldmatches.tex").write_text(r"""\begin{table}[h]
\centering\footnotesize
\caption{Original matches at 1\,s per move (wall clock), 50 five-move openings $\times$ 2 colours, re-scored with
pentanomial intervals. $^\dagger$Two-brain rows: 20 openings, per-game normal approximation.}
\label{tab:oldmatches}
\setlength\tabcolsep{2.5pt}
\begin{tabular}{lrccrc}
\toprule
Pairing & G & W/D/L & Penta. & $\Delta$Elo & 95\% CI \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")

# ------------------------------------------------------------------ offline on the clean set
OFFM = MODELS + ["control2", "distill2"]
C = {m: OFF["models"][m]["clean"] for m in OFFM}
rows = []
for m in OFFM:
    c = C[m]
    rows.append(("\\midrule\n" if m == "control2" else "") + " & ".join([NAME[m], "24.9M" if m == "teacher" else "12.4M", pc(c["policy_top1"]), pc(c["policy_top5"]),
                            f3(c["policy_nll"]), pc(c["mean_top1_prob"]), s(100 * c["overconfidence"], 1),
                            f3(c["value_ce_vs_result"]), f3(c["value_ece"]), f3(c["value_mae_vs_stockfish"]), pc(c["value_sign_agree"])]) + r" \\")
    for k in ["policy_top1", "policy_top5", "mean_top1_prob", "value_sign_agree"]:
        nums[f"{m}-{k}"] = pc(c[k])
    for k in ["policy_nll", "value_ece", "value_mae_vs_stockfish", "value_ce_vs_result"]:
        nums[f"{m}-{k}"] = f3(c[k])
    nums[f"{m}-overconf"] = s(100 * c["overconfidence"], 1)
    for part in ["train_game", "train_sf"]:
        if m not in OFF["models"]: continue
        t = OFF["models"][m][part]
        nums[f"{m}-{part}-top1"] = pc(t["policy_top1"]); nums[f"{m}-{part}-nll"] = f3(t["policy_nll"])
nums["clean-n"] = f"{OFF['clean_positions']:,}".replace(",", "{,}")
nums["clean-policy-n"] = f"{C['base']['n']:,}".replace(",", "{,}")
DM = OFF["data_mix"]
nums["epochs-game"] = f"{DM['epochs_per_140k_steps_game']:.1f}"; nums["epochs-sf"] = f"{DM['epochs_per_140k_steps_stockfish']:.0f}"
(GEN / "tab_offline.tex").write_text(r"""\begin{table*}[t]
\centering\small
\caption{Offline evaluation on %s Stockfish-labelled positions from January 2021 games, a month that contributed no
training data. All policy columns use the same %s positions (moves by the eventual winner or drawer, the subset the
policy is trained on). Conf.: mean probability of the network's top move; Over.: Conf.\ minus top-1 accuracy, in
points. CE: cross-entropy of the value head against the game result. ECE: expected calibration error of the value head against the game result (10 bins). MAE: mean absolute
difference between $P(\text{win})-P(\text{loss})$ and Stockfish's. Sign: agreement with Stockfish on who is better.}
\label{tab:offline}
\setlength\tabcolsep{4pt}
\begin{tabular}{lrrrrrrrrrr}
\toprule
Model & Params & Top-1 (\%%) & Top-5 (\%%) & NLL $\downarrow$ & Conf.\ (\%%) & Over.\ & CE $\downarrow$ & ECE $\downarrow$ & MAE $\downarrow$ & Sign (\%%) \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table*}
""" % (nums["clean-n"], nums["clean-policy-n"], "\n".join(rows)))

rows = []
for m in MODELS:
    o = OFF["models"][m]
    rows.append(" & ".join([NAME[m]] + [f"{pc(o[p]['policy_top1'])} / {f3(o[p]['policy_nll'])}" for p in ["train_sf", "train_game", "clean"]]) + r" \\")
(GEN / "tab_trainclean.tex").write_text(r"""\begin{table}[t]
\centering\footnotesize
\caption{Top-1 accuracy (\%%) / policy NLL on rows the models trained on versus the clean set. In the 140k-step runs each
Stockfish-labelled row was seen about %s times and each game row about %s times.}
\label{tab:trainclean}
\setlength\tabcolsep{4pt}
\begin{tabular}{lccc}
\toprule
Model & Train: SF rows & Train: game rows & Clean \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
""" % (nums["epochs-sf"], nums["epochs-game"], "\n".join(rows)))

# ------------------------------------------------------------------ second runs (stopped early): step-matched comparison
def log(f):
    return {r["step"]: r for r in JL(f)}


runs = {"control": log("control_log.jsonl"), "distilled": log("distill_log.jsonl"),
        "control2": log("control2_log.jsonl"), "distilled2": log("distill2_log.jsonl")}
common = sorted(set(runs["control"]) & set(runs["distilled"]) & set(runs["control2"]) & set(runs["distilled2"]))
late = [k for k in common if k >= common[-1] - 20000]
gap = lambda a, b, f: float(np.mean([runs[a][k][f] - runs[b][k][f] for k in late]))
nums["seed-window"] = f"{late[0] // 1000}k--{late[-1] // 1000}k"
nums["seed-gap1-acc"] = s(100 * gap("distilled", "control", "policy_acc"), 1)
nums["seed-gap2-acc"] = s(100 * gap("distilled2", "control2", "policy_acc"), 1)
nums["seed-gap1-mae"] = s(gap("distilled", "control", "judgment_error"), 3)
nums["seed-gap2-mae"] = s(gap("distilled2", "control2", "judgment_error"), 3)
nums["control2-step"] = f"{max(runs['control2']) // 1000}k"; nums["distilled2-step"] = f"{max(runs['distilled2']) // 1000}k"

# ------------------------------------------------------------------ ablations, blend sweep, pooled replication, checkpoints
import importlib.util
_sp = importlib.util.spec_from_file_location("ratings", ROOT / "ratings.py"); RT = importlib.util.module_from_spec(_sp); _sp.loader.exec_module(RT)
PR = RR["pairings"]
ABL = [("distilled-control", "Distilled vs.\\ Control"), ("teacher-control", "Teacher vs.\\ Control"),
       ("distilled-base", "Distilled vs.\\ Base"), ("control-base", "Control vs.\\ Base"),
       ("teacher-base", "Teacher vs.\\ Base"), ("distilled-teacher", "Distilled vs.\\ Teacher")]
cell = lambda k: f"{s(PR[k]['elo'])} {ci(PR[k]['ci_lo'], PR[k]['ci_hi'])}" if k in PR else "--"
rows = []
for k, lab in ABL:
    rows.append(f"{lab} & {cell(k)} & {cell('policy:' + k)} & {cell('value:' + k)} \\\\")
    for mode in ["policy", "value"]:
        q = PR.get(f"{mode}:{k}")
        if q:
            nums[f"{mode}-{k.replace('-', '')}-elo"] = s(q["elo"]); nums[f"{mode}-{k.replace('-', '')}-ci"] = ci(q["ci_lo"], q["ci_hi"])
_cfgall = json.loads((OUT / "review_cfg_full.json").read_text())
W05 = [("base", "Base"), ("control", "Control"), ("distill", "Distilled"), ("teacher", "Teacher")]
for m, _ in W05:
    q = PR[f"w05:{m}-base"]; nums[f"w05-{m}-elo"] = s(q["elo"]); nums[f"w05-{m}-ci"] = ci(q["ci_lo"], q["ci_hi"]); nums[f"w05-{m}-games"] = str(q["games"])
J05 = RT.joint(_cfgall, _cfgall["joint05"], "base_w05")  # relative to Base at 0.5
J05b = RT.joint(_cfgall, _cfgall["joint05"], "base")     # relative to Base at 0.7 (for the figure)
for k, r in J05.items():
    nums[f"j05-{k}"] = s(r["elo"]); nums[f"j05-{k}-ci"] = ci(r["ci_lo"], r["ci_hi"])
_others = [k for k in J05 if k not in ("base", "base_w05")]
nums["j05-lo"] = s(min(J05[k]["elo"] for k in _others)); nums["j05-hi"] = s(max(J05[k]["elo"] for k in _others))
nums["j05-cilo"] = s(min(J05[k]["ci_lo"] for k in _others)); nums["j05-cihi"] = s(max(J05[k]["ci_hi"] for k in _others))
# ---- weight sweep for Base (vs Base at 0.5) and direct matches with both sides at the best weight 0.3
for w in ["0.3", "0.4", "0.6"]:
    q = PR[f"sweep{w}:base-base05"]; nums[f"sweep{w}-elo"] = s(q["elo"]); nums[f"sweep{w}-ci"] = ci(q["ci_lo"], q["ci_hi"]); nums[f"sweep{w}-games"] = str(q["games"])
W03 = [("w03:distilled-control", "Distilled vs.\\ Control"), ("w03:control-base", "Control vs.\\ Base"),
       ("w03:distilled-base", "Distilled vs.\\ Base"), ("w03:teacher-base", "Teacher vs.\\ Base")]
for k, _ in W03:
    q = PR[k]; t = k.split(":")[1].replace("-", "")
    for f in ["wins", "draws", "losses", "games"]: nums[f"w03-{t}-{f}"] = str(q[f])
    nums[f"w03-{t}-elo"] = s(q["elo"]); nums[f"w03-{t}-ci"] = ci(q["ci_lo"], q["ci_hi"])
_e3 = RT.pentanomial(_cfgall["pairings"]["w03:distilled-control"]["files"], alpha_two_sided=0.10)
nums["eq03-lo"] = s(_e3["ci_lo"]); nums["eq03-hi"] = s(_e3["ci_hi"])
J03 = RT.joint(_cfgall, _cfgall["joint03"], "base_w03")
for k, r in J03.items():
    nums[f"j03-{k}"] = s(r["elo"]); nums[f"j03-{k}-ci"] = ci(r["ci_lo"], r["ci_hi"])
_o3 = [k for k in J03 if k != "base_w03"]
_b3 = [PR[k] for k in ["w03:control-base", "w03:distilled-base", "w03:teacher-base"]]  # pairwise, as in Table 5
nums["j03-cilo"] = s(min(q["ci_lo"] for q in _b3)); nums["j03-cihi"] = s(max(q["ci_hi"] for q in _b3))
# chained: Base@0.3 -> Base@0.5 -> Base@0.7, one joint fit over all weight-0.5/0.3 matches, anchored at Base@0.7
JALL = RT.joint(_cfgall, _cfgall["joint05"] + ["sweep0.3:base-base05"] + _cfgall["joint03"], "base")
nums["tuned-total"] = s(JALL["base_w03"]["elo"]); nums["tuned-total-ci"] = ci(JALL["base_w03"]["ci_lo"], JALL["base_w03"]["ci_hi"])
(GEN / "tab_tuned.tex").write_text(r"""\begin{table}[t]
\centering\footnotesize
\caption{Tuning the leaf weight $w$, then comparing at the tuned value. Top: Base at each weight against Base at 0.5
(100 games each). Bottom: direct matches with \emph{both} sides at $w=0.3$; $\Delta$Elo of the first-named model
(95\%% CI).}
\label{tab:tuned}
\setlength\tabcolsep{4pt}
\begin{tabular}{lcr}
\toprule
Pairing & $\Delta$Elo (95\%% CI) & Games \\
\midrule
Base $w{=}0.6$ vs.\ Base $w{=}0.5$ & %s & %s \\
Base $w{=}0.4$ vs.\ Base $w{=}0.5$ & %s & %s \\
Base $w{=}0.3$ vs.\ Base $w{=}0.5$ & %s & %s \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
""" % (cell("sweep0.6:base-base05"), PR["sweep0.6:base-base05"]["games"], cell("sweep0.4:base-base05"), PR["sweep0.4:base-base05"]["games"],
       cell("sweep0.3:base-base05"), PR["sweep0.3:base-base05"]["games"],
       "\n".join(f"{lab} & {cell(k)} & {PR[k]['games']} \\\\" for k, lab in W03)))
for w in ["0.9"]:
    q = PR[f"blend{w}:teacher-base"]; nums[f"blend{w}-elo"] = s(q["elo"]); nums[f"blend{w}-ci"] = ci(q["ci_lo"], q["ci_hi"]); nums[f"blend{w}-games"] = str(q["games"])
(GEN / "tab_ablation.tex").write_text(r"""\begin{table*}[t]
\centering\small
\caption{Which half of the network carries the playing difference? $\Delta$Elo (95\% CI) of the first-named model when
both sides use the same mode: full search (1{,}000 nodes), \emph{policy only} (play the policy's top move, no search)
or \emph{value only} (play the move whose resulting position the value head rates best, one ply). 200 games per cell
(100 colour-swapped openings). Lower block: full search with the first-named model's leaf weight $w$ on the network's
value changed from the default 0.7, against Base at 0.7 (200 games per row; 100 for weight 0.9).}
\label{tab:ablation}
\begin{tabular}{lccc}
\toprule
Pairing & Full search & Policy only & Value only \\
\midrule
""" + "\n".join(rows) + r"""
\midrule
Base (weight 0.5) vs.\ Base & %s & & \\
Control (weight 0.5) vs.\ Base & %s & & \\
Distilled (weight 0.5) vs.\ Base & %s & & \\
Teacher (weight 0.5) vs.\ Base & %s & & \\
Teacher (weight 0.9) vs.\ Base & %s & & \\
\bottomrule
\end{tabular}
\end{table*}
""" % (cell("w05:base-base"), cell("w05:control-base"), cell("w05:distill-base"), cell("w05:teacher-base"), cell("blend0.9:teacher-base")))
for k in ["rep:distilled2-control2"]:
    q = PR[k]; nums["rep-elo"] = s(q["elo"]); nums["rep-ci"] = ci(q["ci_lo"], q["ci_hi"]); nums["rep-games"] = str(q["games"])
_cfg = json.loads((OUT / "review_cfg_full.json").read_text())["pairings"]
# pooled over both runs: openings overlap between the two matches, so pool pair-scores, not games keyed by opening
P1 = RT.pair_scores(RT.load_games(_cfg["distilled-control"]["files"])); P2 = RT.pair_scores(RT.load_games(_cfg["rep:distilled2-control2"]["files"]))
pp = np.concatenate([P1, P2]).sum(1); sc = pp.mean() / 2; sd = pp.std(ddof=1) / 2 / np.sqrt(len(pp))
nums["pool-games"] = str(2 * len(pp)); nums["pool-elo"] = s(RT.elo(sc)); nums["pool-ci"] = ci(RT.elo(sc - 1.96 * sd), RT.elo(sc + 1.96 * sd))
nums["pool-ci90"] = ci(RT.elo(sc - 1.645 * sd), RT.elo(sc + 1.645 * sd))
CK = []
for tag in ["control2", "distill2"]:
    for st in [40000, 80000, 139793]:
        q = PR.get(f"ck:{tag}_s{st}-base")
        if q:
            CK.append((tag, st, q)); nums[f"ck-{tag}-{st}-elo"] = s(q["elo"]); nums[f"ck-{tag}-{st}-ci"] = ci(q["ci_lo"], q["ci_hi"]); nums[f"ck-{tag}-{st}-games"] = str(q["games"])
nums["ck-mingames"] = str(min(q["games"] for _, _, q in CK)); nums["ck-maxgames"] = str(max(q["games"] for _, _, q in CK))

# ------------------------------------------------------------------ probes (appendix)
CON = [("own_piece_hanging", "Own piece hanging"), ("opp_piece_hanging", "Opp.\\ piece hanging"),
       ("own_major_hanging", "Own R/Q hanging"), ("material_ahead", "Material ahead"),
       ("stockfish_says_winning", "SF: winning"), ("stockfish_says_losing", "SF: losing")]
PM = PRB["models"]; pm = ["random"] + MODELS
rows = []
for k, lab in CON:
    cells = [lab, pc(PRB["base_rates"][k]), f"{PRB['input'][k]['auc']:.2f}"]
    for m in pm:
        b = max(PM[m], key=lambda r: r[k]["auc"])
        cells.append(f"{b[k]['auc']:.2f} [{b[k]['ci_lo']:.2f}, {b[k]['ci_hi']:.2f}]")
    rows.append(" & ".join(cells) + r" \\")
for m in pm:
    for k, _ in CON:
        nums[f"probe-{m}-{k}"] = f"{max(r[k]['auc'] for r in PM[m]):.2f}"
for k, _ in CON:
    nums[f"probe-input-{k}"] = f"{PRB['input'][k]['auc']:.2f}"
nums["probe-train"] = f"{PRB['train']:,}".replace(",", "{,}")
(GEN / "tab_probes.tex").write_text(r"""\begin{table}[h]
\centering\footnotesize
\caption{Linear-probe AUC on the clean set (best layer; 95\%% bootstrap interval over the %s test positions; probes fit
on %s). Input: the same probe on the 909 input bits. Random init.: an untrained network of the base architecture,
the control task for any ``the network computed this'' claim.}
\label{tab:probes}
\setlength\tabcolsep{3pt}
\begin{tabular}{lrr%s}
\toprule
Concept & Rate (\%%) & Input & %s \\
\midrule
%s
\bottomrule
\end{tabular}
\end{table}
""" % (f"{PRB['positions'] - PRB['train']:,}".replace(",", "{,}"), nums["probe-train"], "c" * len(pm),
       " & ".join(NAME[m] for m in pm), "\n".join(rows)))

# ------------------------------------------------------------------ Figure 1: ratings (joint fit + pairwise)
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.7), gridspec_kw={"width_ratios": [1, 1.3]})
order = sorted(JT, key=lambda m: -JT[m]["elo"])
for i, m in enumerate(order):
    r = JT[m]
    ax[0].errorbar(r["elo"], i - 0.22, xerr=[[r["elo"] - r["ci_lo"]], [r["ci_hi"] - r["elo"]]], fmt="o", ms=4, color=COL[m], capsize=2, lw=1,
                   label="w = 0.7 (default)" if i == 0 else None)
    r5 = JALL[{"base": "base_w05", "control": "control_w05", "distilled": "distilled_w05", "teacher": "teacher_w05"}[m]]
    ax[0].errorbar(r5["elo"], i, xerr=[[r5["elo"] - r5["ci_lo"]], [r5["ci_hi"] - r5["elo"]]], fmt="o", ms=4, mfc="white",
                   color=COL[m], capsize=2, lw=1, label="w = 0.5" if i == 0 else None)
    r3 = JALL[{"base": "base_w03", "control": "control_w03", "distilled": "distilled_w03", "teacher": "teacher_w03"}[m]]
    ax[0].errorbar(r3["elo"], i + 0.22, xerr=[[r3["elo"] - r3["ci_lo"]], [r3["ci_hi"] - r3["elo"]]], fmt="s", ms=3.5,
                   color=COL[m], capsize=2, lw=1, label="w = 0.3 (tuned)" if i == 0 else None)
ax[0].set_yticks(range(len(order))); ax[0].set_yticklabels([NAME[m] for m in order]); ax[0].invert_yaxis()
ax[0].xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(100)); ax[0].grid(axis="x", color="0.9", lw=0.5)
ax[0].axvline(0, color="grey", lw=0.6); ax[0].set_xlabel("joint rating, Elo vs. Base (95% CI)")
ax[0].set_title("(a) joint fit at three leaf weights", fontsize=8.5); ax[0].legend(frameon=False, fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.33), ncol=3, markerscale=1.2, handletextpad=0.3, columnspacing=0.8)
for i, (k, _) in enumerate(PAIRS):
    m = RR["pairings"][k]
    ax[1].errorbar(m["elo"], i, xerr=[[m["elo"] - m["ci_lo"]], [m["ci_hi"] - m["elo"]]], fmt="o", ms=4, color="black", capsize=2, lw=1)
ax[1].axvspan(-EQ["margin"], EQ["margin"], color="#d62728", alpha=0.08, lw=0)
ax[1].axvline(0, color="grey", lw=0.6)
ax[1].set_yticks(range(len(PAIRS)))
ax[1].set_yticklabels([f"{l.replace(chr(92) + ' ', ' ')} ({RR['pairings'][k]['games']} g)" for k, l in PAIRS])
ax[1].invert_yaxis(); ax[1].set_xlabel("ΔElo (95% CI, pentanomial)")
ax[1].set_title("(b) pairwise; shaded: pre-registered ±35 margin", fontsize=8.5)
fig.tight_layout(); fig.savefig(FIG / "ratings.pdf"); plt.close(fig)

# ------------------------------------------------------------------ Figure 2: offline vs playing strength
fig, ax = plt.subplots(1, 4, figsize=(7.0, 2.1), sharey=True)
for a, (f, lab) in zip(ax, [("policy_top1", "(a) top-1 acc. (%)\nbetter →"), ("value_mae_vs_stockfish", "(b) value MAE vs SF\nbetter →"),
                            ("policy_nll", "(c) policy NLL\nbetter →"), ("value_ce_vs_result", "(d) value CE vs result\nbetter →")]):
    for m in MODELS:
        x = C[m][f] * (100 if f == "policy_top1" else 1); r = JT[m]
        a.errorbar(x, r["elo"], yerr=[[r["elo"] - r["ci_lo"]], [r["ci_hi"] - r["elo"]]], fmt="o", ms=4, color=COL[m], capsize=2, lw=0.8)
        a.annotate(NAME[m], (x, r["elo"]), textcoords="offset points", xytext=(4, 3), fontsize=6.5, color=COL[m])
    a.set_xlabel(lab, fontsize=7.5); a.margins(x=0.35)
    if f != "policy_top1":
        a.invert_xaxis()
ax[0].set_ylabel("joint Elo vs. Base")
fig.tight_layout(); fig.savefig(FIG / "scatter.pdf"); plt.close(fig)

# ------------------------------------------------------------------ Figure 3: memorisation / overconfidence
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.4), gridspec_kw={"width_ratios": [1.4, 1]})
w = 0.26; xs = np.arange(len(MODELS))
for j, (p, lab, alpha) in enumerate([("train_sf", "train: Stockfish rows (~18 epochs)", 1.0),
                                     ("train_game", "train: game rows (~1.6 epochs)", 0.55), ("clean", "clean, unseen month", 0.25)]):
    ax[0].bar(xs + (j - 1) * w, [100 * OFF["models"][m][p]["policy_top1"] for m in MODELS], w, color="black", alpha=alpha, label=lab)
ax[0].set_xticks(xs); ax[0].set_xticklabels([NAME[m] for m in MODELS]); ax[0].set_ylabel("top-1 accuracy (%)")
ax[0].legend(frameon=False, loc="upper left", fontsize=6.3, ncol=2); ax[0].set_ylim(0, 128); ax[0].set_yticks([0, 25, 50, 75, 100])
ax[0].set_title("(a) memorisation of the repeated Stockfish rows", fontsize=8.5)
for m in MODELS:
    o = OFF["models"][m]["clean"]; x, y = 100 * o["policy_top1"], 100 * o["mean_top1_prob"]
    ax[1].scatter(x, y, color=COL[m], s=18, zorder=3)
    ax[1].annotate(NAME[m], (x, y), textcoords="offset points", xytext=(5, -3), fontsize=7, color=COL[m])
ax[1].plot([37, 56], [37, 56], color="grey", lw=0.6, ls="--")
ax[1].text(41.3, 41.8, "calibrated (y = x)", fontsize=6.5, color="grey", ha="right")
ax[1].set_xlim(37, 41.5); ax[1].set_ylim(40, 56)
ax[1].set_xlabel("clean top-1 accuracy (%)"); ax[1].set_ylabel("mean top-1 probability (%)")
ax[1].set_title("(b) overconfidence on unseen positions", fontsize=8.5)
fig.tight_layout(); fig.savefig(FIG / "overconf.pdf"); plt.close(fig)


# ------------------------------------------------------------------ Figure 4: training curves, both runs (smoothed)
def smooth(y, k=5):
    y = np.asarray(y, float)
    return np.concatenate([np.full(k - 1, np.nan), np.convolve(y, np.ones(k) / k, mode="valid")])


fig, ax = plt.subplots(2, 1, figsize=(3.4, 3.6), sharex=True)
for name, col, ls, lab in [("control", COL["control"], "-", "Control, run 1"), ("control2", COL["control"], ":", "Control, run 2"),
                           ("distilled", COL["distilled"], "-", "Distilled, run 1"), ("distilled2", COL["distilled"], ":", "Distilled, run 2")]:
    R = runs[name]; st = sorted(R); x = [k / 1000 for k in st]
    ax[0].plot(x, smooth([100 * R[k]["policy_acc"] for k in st]), color=col, ls=ls, lw=1.1, label=lab)
    ax[1].plot(x, smooth([R[k]["judgment_error"] for k in st]), color=col, ls=ls, lw=1.1, label=lab)
for a, yl in zip(ax, ["top-1 accuracy (%)", "value MAE vs Stockfish"]):
    a.set_ylabel(yl)
ax[1].set_xlabel("training step (thousands)")
ax[0].legend(frameon=False, loc="lower right", fontsize=6)
fig.tight_layout(); fig.savefig(FIG / "curves.pdf"); plt.close(fig)

# ------------------------------------------------------------------ Figure 5: probes by depth (appendix)
show = ["opp_piece_hanging", "own_piece_hanging", "stockfish_says_winning"]
fig, ax = plt.subplots(1, 3, figsize=(7.0, 2.2), sharey=True)
for a, k in zip(ax, show):
    a.axhline(PRB["input"][k]["auc"], color="black", ls=":", lw=0.8, label="input bits")
    for m in pm:
        L = PM[m]; n = len(L); x = [r["layer"] / n for r in L]
        a.fill_between(x, [r[k]["ci_lo"] for r in L], [r[k]["ci_hi"] for r in L], color=COL[m], alpha=0.12, lw=0)
        a.plot(x, [r[k]["auc"] for r in L], marker="o", ms=2.5, lw=1, color=COL[m], ls="--" if m == "random" else "-", label=NAME[m])
    a.set_title(dict(CON)[k].replace("\\ ", " "), fontsize=8.5); a.set_xlabel("relative depth (layer / #layers)")
ax[0].set_ylabel("probe AUC (95% CI)"); ax[2].legend(frameon=False, fontsize=6.5, loc="lower right")
fig.tight_layout(); fig.savefig(FIG / "probes.pdf"); plt.close(fig)

# ------------------------------------------------------------------ Figure 6: checkpoints, offline accuracy vs play
fig, ax = plt.subplots(1, 2, figsize=(7.0, 2.2))
LOGK = {"control2": "control2", "distill2": "distilled2"}
for tag, lab in [("control2", "Control, run 2"), ("distill2", "Distilled, run 2")]:
    pts = [(st, q) for t2, st, q in CK if t2 == tag]
    R = runs[LOGK[tag]]
    acc = lambda st: 100 * np.mean([R[k]["policy_acc"] for k in sorted(R) if abs(k - st) <= 4000])
    xs_ = [st / 1000 for st, _ in pts]; ys = [q["elo"] for _, q in pts]
    err = [[q["elo"] - q["ci_lo"] for _, q in pts], [q["ci_hi"] - q["elo"] for _, q in pts]]
    off = -1.5 if tag == "control2" else 1.5
    ax[0].errorbar([x + off for x in xs_], ys, yerr=err, fmt="o-", ms=4, color=COL[tag], capsize=2, lw=1, label=lab)
    ax[1].errorbar([acc(st) for st, _ in pts], ys, yerr=err, fmt="o", ms=4, color=COL[tag], capsize=2, lw=0.8, label=lab)
for a in ax:
    a.axhline(0, color="grey", lw=0.6)
ax[0].set_xlabel("training step (thousands)"); ax[0].set_ylabel("ΔElo vs. Base (95% CI)")
ax[1].set_xlabel("training-time top-1 accuracy (%)"); ax[0].legend(frameon=False, fontsize=6.5, loc="lower left")
ax[0].set_title("(a) checkpoints against Base", fontsize=8.5); ax[1].set_title("(b) same points against offline accuracy", fontsize=8.5)
fig.tight_layout(); fig.savefig(FIG / "checkpoints.pdf"); plt.close(fig)

# ------------------------------------------------------------------ numbers file
nums.update({f"speed-{n}-{k}": str(v) for n, d in SPEED.items() for k, v in d.items()})
lines = ["% generated by make_paper2.py", r"\makeatletter",
         r"\newcommand{\num}[1]{\@ifundefined{num@#1}{\textbf{??}}{\@nameuse{num@#1}}}"]
lines += [rf"\@namedef{{num@{k}}}{{{v}}}" for k, v in nums.items()] + [r"\makeatother"]
(GEN / "numbers.tex").write_text("\n".join(lines) + "\n")

r = subprocess.run(["tectonic", "-X", "compile", "paper.tex"], cwd=P, capture_output=True, text=True)
print(r.stdout[-1500:], r.stderr[-3000:])
print("PDF:", P / "paper.pdf" if r.returncode == 0 else "failed")

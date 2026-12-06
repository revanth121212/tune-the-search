# Tune the Search Before Comparing Networks

Code, game records and paper for **"Tune the Search Before Comparing Networks: Growing and Distilling a Small Chess
Network on a CPU"** by V Revanth Reddy. 📄 [paper/paper.pdf](paper/paper.pdf)

A 12.4M-parameter MLP chess network was trained on a single laptop CPU and improved in two ways: by growing it to 24.9M
parameters with function-preserving residual layers, and by distilling the grown network back into the small
architecture, compared against a step-matched control. Both raised held-out accuracy, and distillation's gain
replicated. In play, though, one search parameter mattered more than either: tuning the engine's leaf weight on the
network's value (0.7 → 0.3) gained about +223 Elo (95% CI +174 to +274), and at the tuned weight no network
differed detectably from the base.

## Layout

| Path | What it is |
|---|---|
| `bigbrain.py`, `resbrain.py` | base MLP and grown (residual) network training |
| `distill.py` | distillation student and step-matched control |
| `engine.js`, `mlp.js` | alpha-beta engine with policy pruning and blended leaf evaluation |
| `match/match2.js` | fixed-node, colour-swapped match runner |
| `match/rv/*.json` | every game record used in the paper |
| `ratings.py` | pentanomial statistics, joint Bradley–Terry fit, TOST equivalence test |
| `analyze2.py` | offline metrics on the clean held-out set |
| `make_paper2.py` | regenerates all tables, figures and numbers, then compiles the paper |
| `out/preregistration.txt` | pre-registered equivalence test, written before the main match |
| `out/*.json`, `out/*.jsonl` | ratings, offline metrics, training logs |
| `run_*.sh` | the experiment queues as they were run |

## Reproducing

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
cd match && npm install && cd ..
.venv/bin/python ratings.py out/review_cfg_full.json      # recompute all match statistics from the game records
.venv/bin/python make_paper2.py                          # rebuild tables/figures/paper (needs tectonic)
```

Re-running matches or training needs the model weights and the Lichess Elite data (June–December 2020,
[database.nikonoel.fr](https://database.nikonoel.fr)), which are not included because of their size. Weights are
available on request.

Example match (both sides at leaf weight 0.3, openings 0–24):

```bash
cd match
A_OPTS='{"netWeight":0.3}' B_OPTS='{"netWeight":0.3}' node match2.js ../bigbrain_distill ../bigbrain_control 0 24 rv/out.json
```

## License

MIT for the code. Game records and results are released under CC BY 4.0.

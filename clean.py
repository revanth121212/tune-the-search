"""Leak-free evaluation data from a month never used in training (Lichess Elite, January 2021).

    clean.py heldout   -> data/clean/sf_clean2021.npy  (40k Stockfish-judged positions, same 120-byte rows as training)
    clean.py openings  -> data/openings.json            (300 distinct 8-ply opening lines, roughly level per Stockfish)

The training files (data/big/*) all come from June-December 2020, so no position or game here was trained on.
Kept outside data/big so the training and analysis globs never pick it up by accident.
"""
import json
import os
import random
import re
import sys

import bigbrain as bb

ZIP = bb.ROOT / "data" / "elite_clean" / "lichess_elite_2021-01.zip"
CLEAN = bb.ROOT / "data" / "clean"


def heldout():
    CLEAN.mkdir(exist_ok=True)
    bb.BIG = CLEAN  # label_one saves to bigbrain.BIG
    print(bb.label_one(("clean2021", [ZIP], 0.02, 180, 40_000)), flush=True)


def openings(skip_games=60_000, want=300, plies=8):
    """Distinct opening lines from games far past those used for the held-out labels; level positions only."""
    import chess
    import chess.engine
    os.nice(15)
    eng = chess.engine.SimpleEngine.popen_uci("stockfish"); eng.configure({"Threads": 1, "Hash": 32})
    seen, kept, n = set(), [], 0
    for h, mt in bb.zip_games(ZIP):
        n += 1
        if n < skip_games:
            continue
        mt = re.sub(r"\{[^}]*\}|\([^)]*\)|\$\d+", " ", mt); mt = re.sub(r"\b\d+\.+", " ", mt)
        board, line = chess.Board(), []
        for san in mt.split()[:plies]:
            try:
                mv = board.parse_san(san)
            except ValueError:
                break
            line.append(mv.uci()); board.push(mv)
        if len(line) < plies or board.is_game_over() or tuple(line) in seen:
            continue
        seen.add(tuple(line))
        cp = eng.analyse(board, chess.engine.Limit(depth=12))["score"].white().score(mate_score=10000)
        if abs(cp) <= 60:
            kept.append(line)
            if len(kept) >= want:
                break
    eng.quit()
    random.Random(2021).shuffle(kept)  # mix families so any contiguous range covers varied openings
    (bb.ROOT / "data" / "openings.json").write_text(json.dumps(kept))
    print(f"{len(kept)} openings from {n:,} games ({len(seen):,} distinct lines examined)", flush=True)


if __name__ == "__main__":
    {"heldout": heldout, "openings": openings}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: print(__doc__))()

"""Build the grandmaster-level training set for the browser chess network.

Sources:
  data/elite/lichess_elite_2020-06..12.zip   Lichess Elite Database (2400+ vs 2200+ online games)
  data/champions/*.zip                        PGN Mentor collections of world champions and top players

Writes (to the folder given as the first argument):
  gm_train_1.txt ... gm_train_7.txt   150,000 lines each
  test.txt, test_positions.json, meta.json
Line format: "<board> <w|b> <castling> <en passant> <move in UCI> <W|D|L>", the last field being the
game result for the side to move (trains the "who is winning" head).
"""
import hashlib
import io
import json
import random
import re
import sys
import zipfile
from pathlib import Path

import chess

ROOT = Path(__file__).parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "web"
CHUNK = 150_000
CHAMP_TARGET = 350_000          # positions from world champions' collections
ELITE_TARGET = 700_000          # positions from Lichess Elite, spread over the 7 months
TEST_TARGET = 10_000
random.seed(2020)


def pgn_games(text_stream):
    """Yield (headers, movetext) from a PGN text stream."""
    headers, moves = {}, []
    for line in text_stream:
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


def positions(movetext, result, keep_prob):
    """Yield sampled (line, fen, uci) for one game."""
    movetext = re.sub(r"\{[^}]*\}|\([^)]*\)|\$\d+", " ", movetext)
    movetext = re.sub(r"\b\d+\.+", " ", movetext)  # move numbers, also when glued to the move ("1.e4")
    tokens = [t for t in movetext.split() if not re.match(r"^(1-0|0-1|1/2-1/2|\*)$", t)]
    board = chess.Board()
    for san in tokens:
        try:
            move = board.parse_san(san)
        except ValueError:
            return
        if random.random() < keep_prob:
            white = board.turn == chess.WHITE
            res = {"1-0": "W" if white else "L", "0-1": "L" if white else "W"}.get(result, "D")
            fen4 = board.fen(en_passant="fen").rsplit(" ", 2)[0]  # board, side, castling, en passant
            yield f"{fen4} {move.uci()} {res}", board.fen(en_passant="fen"), move.uci()
        board.push(move)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, test_rows, test_json, seen = [], [], [], set()
    stats = {"champion_games": 0, "elite_games": 0}

    # 1. World champions and top players (deduplicated: the same game appears in both players' files)
    champ_files = [p for p in sorted((ROOT / "data" / "champions").glob("*.zip")) if zipfile.is_zipfile(p)]
    champ_rows = []
    for path in champ_files:
        for h, mt in zip_games(path):
            key = hashlib.md5(re.sub(r"\s+", " ", mt).encode()).hexdigest()
            if key in seen:
                continue
            seen.add(key)
            stats["champion_games"] += 1
            for line, _, _ in positions(mt, h.get("Result", "*"), 0.12):
                champ_rows.append(line)
    random.shuffle(champ_rows)
    rows += champ_rows[:CHAMP_TARGET]
    print(f"champions: {stats['champion_games']:,} unique games -> {min(len(champ_rows), CHAMP_TARGET):,} positions", flush=True)

    # 2. Lichess Elite, an equal share from each month; take every 8th game to spread over the month
    elite_files = []
    for p in sorted((ROOT / "data" / "elite").glob("lichess_elite_2020-*.zip")):
        if zipfile.is_zipfile(p):
            elite_files.append(p)
        else:
            print(f"skipping {p.name}: not a complete zip file", flush=True)
    per_file = ELITE_TARGET // max(1, len(elite_files))
    for path in elite_files:
        got, n = 0, 0
        for h, mt in zip_games(path):
            n += 1
            if n % 8:
                continue
            try:
                if int(h.get("TimeControl", "0+0").split("+")[0]) < 180:
                    continue
            except ValueError:
                continue
            stats["elite_games"] += 1
            for line, fen, uci in positions(mt, h.get("Result", "*"), 0.3):
                if len(test_rows) < TEST_TARGET and random.random() < 0.02:
                    test_rows.append(line)
                    if len(test_json) < 1000:
                        test_json.append({"fen": fen, "move": uci})
                    continue
                rows.append(line)
                got += 1
            if got >= per_file:
                break
        print(f"{path.name}: {got:,} positions", flush=True)

    random.shuffle(rows)
    total = (len(rows) // CHUNK) * CHUNK
    rows = rows[:total]
    for old in list(OUT.glob("train*.txt")) + list(OUT.glob("gm_train_*.txt")):
        old.unlink()
    files = []
    for i in range(0, total, CHUNK):
        name = f"gm_train_{i // CHUNK + 1}.txt"
        (OUT / name).write_text("\n".join(rows[i:i + CHUNK]) + "\n")
        files.append(name)
    (OUT / "test.txt").write_text("\n".join(test_rows) + "\n")
    (OUT / "test_positions.json").write_text(json.dumps(test_json))
    meta = {"train": total, "test": len(test_rows), "train_files": files, **stats,
            "sources": {"elite": "Lichess Elite Database, Jun-Dec 2020 (2400+ vs 2200+), 3+ minute games",
                        "champions": "PGN Mentor collections: " + ", ".join(p.stem for p in champ_files)},
            "format": "board, side to move, castling, en passant, move in UCI, result for the side to move (W/D/L)"}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps({k: v for k, v in meta.items() if k != "sources"}, indent=1))


if __name__ == "__main__":
    main()

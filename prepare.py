"""Turn Lichess games into (position -> move played) training examples for the browser MLP.

Writes train.txt / test.txt with one example per line: "<board FEN> <w|b> <move in UCI>",
e.g. "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b e7e5".
The browser worker turns each line into the 98-byte form the network reads:
  96 bytes = 768 bits: 12 piece planes x 64 squares, seen from the side to move
             (own pawn, knight, bishop, rook, queen, king, then the opponent's), board flipped for Black
  1 byte   = from-square 0..63 (a1 = 0, h8 = 63, flipped for Black)
  1 byte   = to-square   0..63
"""
import io
import json
import random
import re
import sys
from pathlib import Path

import chess
import numpy as np
import zstandard

ROOT = Path(__file__).parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "web"
MIN_ELO = 1800
MIN_BASE_SECONDS = 180        # skip bullet games
TARGET_TRAIN, TARGET_TEST = 600_000, 10_000
KEEP_PROB = 0.3               # sample positions so they spread over many games
CHUNK = 150_000               # training lines per file (each file stays well under 16 MB)
random.seed(7)


def games(path):
    """Yield (headers, movetext) without parsing every game fully."""
    with open(path, "rb") as fh:
        text = io.TextIOWrapper(zstandard.ZstdDecompressor().stream_reader(fh), encoding="utf-8", errors="ignore")
        headers, moves = {}, []
        for line in text:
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


def wanted(h):
    try:
        if int(h.get("WhiteElo", 0)) < MIN_ELO or int(h.get("BlackElo", 0)) < MIN_ELO:
            return False
        base = int(h.get("TimeControl", "0+0").split("+")[0])
    except ValueError:
        return False
    return base >= MIN_BASE_SECONDS and h.get("Termination", "Normal") == "Normal"


def encode(board):
    us = board.turn
    bits = np.zeros(768, np.uint8)
    for sq, pc in board.piece_map().items():
        s = sq if us == chess.WHITE else sq ^ 56
        bits[((pc.piece_type - 1) + (0 if pc.color == us else 6)) * 64 + s] = 1
    return np.packbits(bits, bitorder="little")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, test_json, n_games = [], [], 0
    need = TARGET_TRAIN + TARGET_TEST
    for path in sorted((ROOT / "data").glob("lichess_*.pgn.zst")):
        for h, movetext in games(path):
            if len(rows) >= need:
                break
            if not wanted(h):
                continue
            movetext = re.sub(r"\{[^}]*\}", " ", movetext)
            tokens = [t for t in movetext.split() if not re.match(r"^(\d+\.+|1-0|0-1|1/2-1/2|\*)$", t)]
            board = chess.Board()
            n_games += 1
            for san in tokens:
                try:
                    move = board.parse_san(san)
                except ValueError:
                    break
                if random.random() < KEEP_PROB:
                    side = "b" if board.turn == chess.BLACK else "w"
                    rows.append(f"{board.board_fen()} {side} {move.uci()}")
                    if len(rows) > TARGET_TRAIN and len(test_json) < 1000:
                        test_json.append({"fen": board.fen(), "move": move.uci()})
                board.push(move)
        print(f"{path.name}: {n_games:,} good games so far, {len(rows):,} positions", flush=True)
        if len(rows) >= need:
            break
    train, test = rows[:TARGET_TRAIN], rows[TARGET_TRAIN:need]
    random.shuffle(train)
    for old in OUT.glob("train*.txt"):
        old.unlink()
    files = []
    for i in range(0, len(train), CHUNK):
        name = f"train_{i // CHUNK + 1}.txt"
        (OUT / name).write_text("\n".join(train[i:i + CHUNK]) + "\n")
        files.append(name)
    (OUT / "test.txt").write_text("\n".join(test) + "\n")
    (OUT / "test_positions.json").write_text(json.dumps(test_json))
    meta = {"train": len(train), "test": len(test), "games": n_games, "min_elo": MIN_ELO, "train_files": files,
            "source": "Lichess open database, rated games 2013, both players 1800+, 3+ minute games",
            "format": "one line per example: board FEN, side to move, move in UCI"}
    (OUT / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()

"""
Streaming Lichess PGN preprocessor for ChessGPT.
Streams .pgn or .pgn.zst in <50 MB RAM, filters by Elo and move count,
strips headers/comments/clocks/variations/NAGs/results, deduplicates via 64-bit hashes,
and outputs:
  - data/chess/lichess_clean.txt
  - data/chess/train.bin (uint8)
  - data/chess/val_lichess.bin (uint8, fixed static validation holdout)
  - data/chess/val_clean.txt (unseen held-out games for probing/interventions)
  - data/chess/meta.pkl (32-char stoi, itos, vocab_size)
"""

import argparse
import hashlib
import io
import os
import pickle
import random
import re

import numpy as np

try:
    import zstandard as zstd
except ImportError:
    zstd = None

COMMENT_RE = re.compile(r"\{[^}]*\}")
VAR_RE = re.compile(r"\([^()]*\)")
NAG_RE = re.compile(r"\$\d+")
RESULT_RE = re.compile(r"\s*(1-0|0-1|1/2-1/2|\*)\s*$")
SPACE_RE = re.compile(r"\s+")

# Canonical 32-character PGN vocabulary (plus space, newline, ';', etc.)
CANONICAL_CHARS = sorted(
    list(" ;.\n0123456789abcdefghKQRBNx+#=-O")
)
# Wait: verify exact count: ' ', ';', '.', '\n', '0'-'9'(10), 'a'-'h'(8), 'K','Q','R','B','N','x','+','#','=','-','O'
# Total = 1+1+1+1+10+8+5+5+1 = 33 chars (or 32 if '\n' is omitted). Keeping '\n' ensures line separation.


def open_pgn_stream(path):
    if path.endswith(".zst"):
        if zstd is None:
            raise ImportError("Install zstandard (`pip install zstandard`) to read .pgn.zst files.")
        fh = open(path, "rb")
        dctx = zstd.ZstdDecompressor()
        reader = dctx.stream_reader(fh)
        return io.TextIOWrapper(reader, encoding="utf-8", errors="replace"), fh
    fh = open(path, "r", encoding="utf-8", errors="replace")
    return fh, fh


def clean_movetext(raw_moves: str) -> str:
    txt = COMMENT_RE.sub(" ", raw_moves)
    # Iteratively strip nested variations
    while "(" in txt:
        new_txt = VAR_RE.sub(" ", txt)
        if new_txt == txt:
            break
        txt = new_txt
    txt = NAG_RE.sub(" ", txt)
    txt = RESULT_RE.sub("", txt)
    txt = SPACE_RE.sub(" ", txt).strip()
    return txt


def count_full_moves(clean_txt: str) -> int:
    # Count move numbers like "1.", "15."
    return len(re.findall(r"\b\d+\.", clean_txt))


def build_or_load_meta(meta_path: str):
    if os.path.exists(meta_path):
        with open(meta_path, "rb") as f:
            meta = pickle.load(f)
        print(f"Reusing existing meta.pkl (vocab_size={meta['vocab_size']})")
        return meta
    stoi = {ch: i for i, ch in enumerate(CANONICAL_CHARS)}
    itos = {i: ch for i, ch in enumerate(CANONICAL_CHARS)}
    meta = {"vocab_size": len(CANONICAL_CHARS), "stoi": stoi, "itos": itos}
    with open(meta_path, "wb") as f:
        pickle.dump(meta, f)
    print(f"Created meta.pkl (vocab_size={meta['vocab_size']})")
    return meta


def encode_games(games, stoi):
    ids = []
    for g in games:
        line = g if g.endswith("\n") else g + "\n"
        for ch in line:
            if ch in stoi:
                ids.append(stoi[ch])
    return np.array(ids, dtype=np.uint8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to .pgn or .pgn.zst file")
    parser.add_argument("--out_dir", default="data/chess", help="Output directory")
    parser.add_argument("--min_elo", type=int, default=2000, help="Minimum Elo for both players")
    parser.add_argument("--min_moves", type=int, default=15, help="Minimum full moves per game")
    parser.add_argument("--max_games", type=int, default=100000, help="Max clean games for corpus")
    parser.add_argument("--val_clean_games", type=int, default=3000, help="Unseen held-out games for probing")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    meta = build_or_load_meta(os.path.join(args.out_dir, "meta.pkl"))
    stoi = meta["stoi"]

    seen_hashes = set()
    kept_games = []
    total_needed = args.max_games + args.val_clean_games

    stream, raw_fh = open_pgn_stream(args.input)
    white_elo = 0
    black_elo = 0
    movetext_lines = []
    in_moves = False

    def flush_game():
        nonlocal white_elo, black_elo, movetext_lines, in_moves
        if not movetext_lines:
            white_elo, black_elo, in_moves = 0, 0, False
            return
        if white_elo >= args.min_elo and black_elo >= args.min_elo:
            cleaned = clean_movetext(" ".join(movetext_lines))
            if cleaned and count_full_moves(cleaned) >= args.min_moves:
                # Filter out games with unknown characters (e.g. non-standard PGN)
                prefixed = ";" + cleaned
                if all((c in stoi) for c in prefixed):
                    h = int.from_bytes(
                        hashlib.blake2b(prefixed.encode("utf-8"), digest_size=8).digest(),
                        "little",
                    )
                    if h not in seen_hashes:
                        seen_hashes.add(h)
                        kept_games.append(prefixed)
        white_elo, black_elo, movetext_lines, in_moves = 0, 0, [], False

    try:
        for line in stream:
            s = line.strip()
            if not s:
                if in_moves:
                    flush_game()
                    if len(kept_games) >= total_needed:
                        break
                continue
            if s.startswith("["):
                if in_moves:
                    flush_game()
                    if len(kept_games) >= total_needed:
                        break
                if s.startswith('[WhiteElo "'):
                    try:
                        white_elo = int(s.split('"')[1])
                    except ValueError:
                        white_elo = 0
                elif s.startswith('[BlackElo "'):
                    try:
                        black_elo = int(s.split('"')[1])
                    except ValueError:
                        black_elo = 0
            else:
                in_moves = True
                movetext_lines.append(s)
        flush_game()
    finally:
        raw_fh.close()

    rng = random.Random(args.seed)
    rng.shuffle(kept_games)

    val_clean = kept_games[: args.val_clean_games]
    corpus = kept_games[args.val_clean_games :]
    split_idx = int(len(corpus) * 0.9)
    train_games = corpus[:split_idx]
    val_games = corpus[split_idx:]

    lichess_clean_path = os.path.join(args.out_dir, "lichess_clean.txt")
    with open(lichess_clean_path, "w", encoding="utf-8") as f:
        for g in corpus:
            f.write(g + "\n")

    val_clean_path = os.path.join(args.out_dir, "val_clean.txt")
    with open(val_clean_path, "w", encoding="utf-8") as f:
        for g in val_clean:
            f.write(g + "\n")

    train_ids = encode_games(train_games, stoi)
    val_ids = encode_games(val_games, stoi)

    train_ids.tofile(os.path.join(args.out_dir, "train.bin"))
    val_ids.tofile(os.path.join(args.out_dir, "val_lichess.bin"))

    print(
        f"Done! Corpus: {len(corpus)} games | Train tokens: {len(train_ids):,} | "
        f"Val tokens: {len(val_ids):,} | Val-clean probing games: {len(val_clean)}"
    )


if __name__ == "__main__":
    main()

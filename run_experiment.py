"""
Unified GPU-Batched Three-Arm Experiment Runner for ChessGPT (v4 / Experiment Plan v2).
Orchestrates:
  - Arm A: Unaugmented PGN-only baseline
  - Arm B: Always-on scaffold (832-dim board_proj + prefix trie)
  - Arm C: Deferred Generalization (Scaffold Fading + EDGE-style Privileged-to-Unguided Distillation)

v2 Fixes Included:
  1. Left-Padding Alignment: passes `pad_to_full_ctx=True` for Arms B & C in both
     `predict_moves_batched` (scaffolded + unassisted) and `evaluate_checkpoint` (probing).
  2. In-Distribution `val_base_loss` for Arms B & C: evaluates Arms B & C on cached
     left-padded turn-aligned samples from `val_clean.txt` (`board_vec=None`), eliminating
     the unpadded-slice OOD spike (~3.48-4.11).
  3. Sub-1320 Warm-Up Ladder: starts all arms against Stockfish `Skill Level 0` at
     `depth=1 -> depth=2 -> depth=3` before transitioning onto calibrated `UCI_Elo`
     (auto-detecting `UCI_Elo.min` and `.max` from the Stockfish binary).
  4. Balanced 2-4 Ply Opening Book Prefixes: seeds gauntlet games across 16 standard
     openings to prevent opening collapse and White-only repertoire bias.
  5. Per-Cycle Versioned Checkpoints & Optional Drive Sync (`--drive_dir`): saves
     `ckpt_cycle_{c}.pt` and optionally syncs `experiment_results.json` + `out-arm-*`
     to Google Drive after every cycle.
"""

import argparse
import atexit
import json
import multiprocessing as mp
import os
import pickle
import random
import re
import shutil
import subprocess
import sys

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import numpy as np
import torch

try:
    import chess
    import chess.engine
except ImportError:
    chess = None

from model import GPT, GPTConfig
from probe_board import evaluate_checkpoint
from trie_sampler import board_to_array, predict_moves_batched

# --- Experiment Configuration ---
STOCKFISH_PATH = "/usr/games/stockfish"
BASE_CKPT = "out-base/ckpt.pt"
ARM_A_DIR = "out-arm-a"
ARM_B_DIR = "out-arm-b"
ARM_C_DIR = "out-arm-c"
DATA_DIR = "data/chess"
ARM_B_DATA_DIR = "data/chess_arm_b"
ARM_C_DATA_DIR = "data/chess_arm_c"
META_PATH = os.path.join(DATA_DIR, "meta.pkl")
BASE_CORPUS = os.path.join(DATA_DIR, "lichess_clean.txt")
VAL_LICHESS_BIN = os.path.join(DATA_DIR, "val_lichess.bin")
VAL_PROBE_PGN = os.path.join(DATA_DIR, "val_clean.txt")
RESULTS_FILE = "experiment_results.json"

MAX_CYCLES = 8
GAMES_PER_CYCLE = 2000
UNASSISTED_GAMES = 100
GAUNTLET_BATCH = 32
MAX_FULL_MOVES = 80
WARMUP_PROMOTE_THRESHOLD = 0.50
PROMOTE_THRESHOLD = 0.55
MIN_ARM_A_LEGALITY = 0.92
ELO_STEP = 50
PLAY_NODES = 5000
EVAL_DEPTH = 6
BLUNDER_CP = 100
REPLAY_NEW_RATIO = 0.25

# Balanced 2-to-4 ply opening book prefixes (SAN sequences)
OPENING_BOOK = [
    ["e4", "e5"],
    ["e4", "c5"],
    ["e4", "e6"],
    ["e4", "c6"],
    ["d4", "d5"],
    ["d4", "Nf6"],
    ["c4", "e5"],
    ["Nf3", "d5"],
    ["e4", "e5", "Nf3", "Nc6"],
    ["e4", "c5", "Nf3", "d6"],
    ["e4", "e6", "d4", "d5"],
    ["e4", "c6", "d4", "d5"],
    ["d4", "d5", "c4", "e6"],
    ["d4", "Nf6", "c4", "g6"],
    ["d4", "Nf6", "c4", "e6"],
    ["c4", "c5", "Nc3", "Nc6"],
]

WARMUP_STAGES = [
    {"mode": "warmup", "skill": 0, "depth": 1, "approx_elo": 800, "label": "Skill0_d1"},
    {"mode": "warmup", "skill": 0, "depth": 2, "approx_elo": 1000, "label": "Skill0_d2"},
    {"mode": "warmup", "skill": 0, "depth": 3, "approx_elo": 1150, "label": "Skill0_d3"},
]


def resolve_stockfish():
    if os.path.exists(STOCKFISH_PATH):
        return STOCKFISH_PATH
    found = shutil.which("stockfish")
    if found:
        return found
    raise FileNotFoundError("Stockfish binary not found at /usr/games/stockfish or in PATH.")


def get_elo_bounds(sf_path):
    """Reads supported UCI_Elo min/max directly from the installed Stockfish binary."""
    eng = chess.engine.SimpleEngine.popen_uci(sf_path)
    try:
        opt = eng.options.get("UCI_Elo")
        if opt is None:
            return 1350, 3190
        return int(opt.min), int(opt.max)
    finally:
        eng.quit()


def tier_to_config(tier_idx, min_elo, max_elo):
    """Maps integer tier index (0..N) to warm-up or calibrated UCI_Elo config."""
    if tier_idx < len(WARMUP_STAGES):
        return dict(WARMUP_STAGES[tier_idx])
    elo_steps = tier_idx - len(WARMUP_STAGES)
    target_elo = min(max_elo, min_elo + elo_steps * ELO_STEP)
    return {
        "mode": "elo",
        "elo": target_elo,
        "approx_elo": target_elo,
        "label": f"Elo_{target_elo}",
    }


def atomic_write_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def load_results(min_elo):
    if os.path.exists(RESULTS_FILE) and os.path.getsize(RESULTS_FILE) > 0:
        with open(RESULTS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        for k in ("arm_a_tier", "arm_b_tier", "arm_c_tier"):
            data.setdefault(k, 0)
        return data
    tier0_elo = WARMUP_STAGES[0]["approx_elo"]
    return {
        "cycles": [],
        "min_uci_elo": min_elo,
        "arm_a_tier": 0,
        "arm_b_tier": 0,
        "arm_c_tier": 0,
        "arm_a_elo": tier0_elo,
        "arm_b_elo": tier0_elo,
        "arm_c_elo": tier0_elo,
    }


def sync_cycle_to_drive(drive_dir):
    if not drive_dir:
        return
    os.makedirs(drive_dir, exist_ok=True)
    if os.path.exists(RESULTS_FILE):
        shutil.copy2(RESULTS_FILE, os.path.join(drive_dir, RESULTS_FILE))
    for arm_dir in (ARM_A_DIR, ARM_B_DIR, ARM_C_DIR):
        if os.path.exists(arm_dir):
            dst = os.path.join(drive_dir, arm_dir)
            shutil.copytree(arm_dir, dst, dirs_exist_ok=True)
    print(f"[Drive Sync] Backed up {RESULTS_FILE} and arm checkpoints to {drive_dir}", flush=True)


def load_arm_model(ckpt_path, device="cuda"):
    if device == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    gptconf = GPTConfig(**ckpt["model_args"])
    model = GPT(gptconf)
    state_dict = ckpt["model"]
    for k in list(state_dict.keys()):
        if k.startswith("_orig_mod."):
            state_dict[k[len("_orig_mod.") :]] = state_dict.pop(k)
    model.load_state_dict(state_dict, strict=False)
    model.to(device)
    model.eval()
    return model, device


# --- Stockfish Multiprocessing Worker ---
_sf_engine = None
_sf_tier_cfg = None


def _quit_sf_worker():
    global _sf_engine
    if _sf_engine is not None:
        try:
            _sf_engine.quit()
        except Exception:
            pass
        _sf_engine = None


def _init_sf_worker(sf_path, tier_cfg):
    global _sf_engine, _sf_tier_cfg
    _sf_tier_cfg = tier_cfg
    _sf_engine = chess.engine.SimpleEngine.popen_uci(sf_path)
    atexit.register(_quit_sf_worker)
    if tier_cfg["mode"] == "warmup":
        if "UCI_LimitStrength" in _sf_engine.options:
            _sf_engine.configure({"UCI_LimitStrength": False})
        if "Skill Level" in _sf_engine.options:
            _sf_engine.configure({"Skill Level": int(tier_cfg["skill"])})
    else:
        opt = _sf_engine.options.get("UCI_Elo")
        if opt is not None:
            clamped = max(int(opt.min), min(int(opt.max), int(tier_cfg["elo"])))
            _sf_engine.configure({"UCI_LimitStrength": True, "UCI_Elo": clamped})


def _sf_play_move(fen):
    board = chess.Board(fen)
    if _sf_tier_cfg["mode"] == "warmup":
        limit = chess.engine.Limit(depth=int(_sf_tier_cfg["depth"]))
    else:
        limit = chess.engine.Limit(nodes=PLAY_NODES)
    res = _sf_engine.play(board, limit)
    return res.move.uci() if res.move else None


def _sf_eval_blunder(args):
    """Returns True if the move dropped > BLUNDER_CP centipawns from the mover's perspective."""
    fen_before, move_uci, mover_is_white = args
    board = chess.Board(fen_before)
    info_before = _sf_engine.analyse(board, chess.engine.Limit(depth=EVAL_DEPTH))
    cp_before = info_before["score"].white().score(mate_score=10000)

    board.push(chess.Move.from_uci(move_uci))
    info_after = _sf_engine.analyse(board, chess.engine.Limit(depth=EVAL_DEPTH))
    cp_after = info_after["score"].white().score(mate_score=10000)

    if cp_before is None or cp_after is None:
        return False
    delta = (cp_before - cp_after) if mover_is_white else (cp_after - cp_before)
    return delta > BLUNDER_CP


def _seed_opening(board, opening_sans):
    prompt = ";"
    history = []
    for san in opening_sans:
        mv = board.parse_san(san)
        fen_before = board.fen()
        move_num_prefix = f"{board.fullmove_number}." if board.turn == chess.WHITE else ""
        prompt += (" " if len(prompt) > 1 else "") + move_num_prefix + san
        # Mark opening book moves as non-model (is_m=False) so they aren't blunder-checked
        history.append((fen_before, san, mv.uci(), False, board.turn == chess.WHITE))
        board.push(mv)
    return prompt, history


def run_batched_gauntlet(
    model,
    stoi,
    itos,
    sf_path,
    tier_cfg,
    num_games,
    use_board_vec=False,
    use_trie=False,
    pad_to_full_ctx=False,
    eval_blunders=True,
    device="cuda",
):
    """
    Plays num_games against Stockfish in GPU batches of GAUNTLET_BATCH,
    using Xeon CPU Stockfish workers for opponent moves and depth-6 blunder checks.
    """
    if num_games <= 0:
        return {
            "score_rate": 0.0,
            "white_score_rate": 0.0,
            "black_score_rate": 0.0,
            "legality_rate": 1.0,
            "game_records": [],
            "num_games": 0,
        }

    n_workers = max(1, (os.cpu_count() or 2) - 1)
    pool = None
    if n_workers > 1:
        ctx = mp.get_context("spawn")
        pool = ctx.Pool(processes=n_workers, initializer=_init_sf_worker, initargs=(sf_path, tier_cfg))
    else:
        _init_sf_worker(sf_path, tier_cfg)

    def _map(fn, items):
        if pool is not None:
            return pool.map(fn, items)
        return [fn(x) for x in items]

    game_records = []
    white_score, white_games = 0.0, 0
    black_score, black_games = 0.0, 0
    total_legal, total_attempted = 0, 0

    try:
        for batch_start in range(0, num_games, GAUNTLET_BATCH):
            b_size = min(GAUNTLET_BATCH, num_games - batch_start)
            boards = [chess.Board() for _ in range(b_size)]
            prompts = []
            histories = []
            for i in range(b_size):
                opening = OPENING_BOOK[(batch_start + i) % len(OPENING_BOOK)]
                p, h = _seed_opening(boards[i], opening)
                prompts.append(p)
                histories.append(h)

            model_is_white = [(batch_start + i) % 2 == 0 for i in range(b_size)]
            active = [True] * b_size
            forfeited = [False] * b_size

            for _ in range(MAX_FULL_MOVES * 2):
                act_idx = [i for i in range(b_size) if active[i]]
                if not act_idx:
                    break

                still_running = []
                for i in act_idx:
                    if boards[i].is_game_over():
                        active[i] = False
                    else:
                        still_running.append(i)
                if not still_running:
                    break

                model_turn = [
                    i for i in still_running if (boards[i].turn == chess.WHITE) == model_is_white[i]
                ]
                sf_turn = [
                    i for i in still_running if (boards[i].turn == chess.WHITE) != model_is_white[i]
                ]

                if model_turn:
                    m_boards = [boards[i] for i in model_turn]
                    m_prompts = [prompts[i] for i in model_turn]
                    preds = predict_moves_batched(
                        model,
                        m_boards,
                        m_prompts,
                        stoi,
                        itos,
                        use_board_vec=use_board_vec,
                        use_trie=use_trie,
                        temperature=0.8,
                        pad_to_full_ctx=pad_to_full_ctx,
                        device=device,
                    )
                    for i, (_, mv) in zip(model_turn, preds):
                        total_attempted += 1
                        if mv is None or mv not in boards[i].legal_moves:
                            forfeited[i] = True
                            active[i] = False
                            continue
                        total_legal += 1
                        fen_before = boards[i].fen()
                        san = boards[i].san(mv)
                        move_num_prefix = f"{boards[i].fullmove_number}." if boards[i].turn == chess.WHITE else ""
                        prompts[i] = (
                            prompts[i]
                            + (" " if len(prompts[i]) > 1 else "")
                            + move_num_prefix
                            + san
                        )
                        histories[i].append((fen_before, san, mv.uci(), True, boards[i].turn == chess.WHITE))
                        boards[i].push(mv)

                if sf_turn:
                    fens = [boards[i].fen() for i in sf_turn]
                    ucis = _map(_sf_play_move, fens)
                    for i, uci in zip(sf_turn, ucis):
                        if uci is None:
                            active[i] = False
                            continue
                        mv = chess.Move.from_uci(uci)
                        fen_before = boards[i].fen()
                        san = boards[i].san(mv)
                        move_num_prefix = f"{boards[i].fullmove_number}." if boards[i].turn == chess.WHITE else ""
                        prompts[i] = (
                            prompts[i]
                            + (" " if len(prompts[i]) > 1 else "")
                            + move_num_prefix
                            + san
                        )
                        histories[i].append((fen_before, san, uci, False, boards[i].turn == chess.WHITE))
                        boards[i].push(mv)

            blunder_jobs = []
            blunder_refs = []
            for i in range(b_size):
                if forfeited[i]:
                    sc = 0.0
                elif boards[i].is_game_over():
                    res = boards[i].result()
                    if res == "1-0":
                        sc = 1.0 if model_is_white[i] else 0.0
                    elif res == "0-1":
                        sc = 0.0 if model_is_white[i] else 1.0
                    else:
                        sc = 0.5
                else:
                    sc = 0.5

                if model_is_white[i]:
                    white_score += sc
                    white_games += 1
                else:
                    black_score += sc
                    black_games += 1

                rec = {
                    "pgn": prompts[i],
                    "moves": histories[i],
                    "blunders": [False] * len(histories[i]),
                }
                if eval_blunders:
                    for m_idx, (fen_b, _, uci, is_m, m_white) in enumerate(histories[i]):
                        if is_m:
                            blunder_jobs.append((fen_b, uci, m_white))
                            blunder_refs.append((len(game_records), m_idx))
                game_records.append(rec)

            if eval_blunders and blunder_jobs:
                print(f"    checking blunders on {len(blunder_jobs)} moves...", flush=True)
                flags = _map(_sf_eval_blunder, blunder_jobs)
                for (g_idx, m_idx), is_blunder in zip(blunder_refs, flags):
                    game_records[g_idx]["blunders"][m_idx] = bool(is_blunder)
            print(f"    completed {min(batch_start + b_size, num_games)}/{num_games} games.", flush=True)
    except BaseException:
        if pool is not None:
            pool.terminate()
        else:
            _quit_sf_worker()
        raise
    else:
        if pool is not None:
            pool.close()
            pool.join()
        else:
            _quit_sf_worker()

    total_games = max(1, white_games + black_games)
    return {
        "score_rate": (white_score + black_score) / total_games,
        "white_score_rate": white_score / max(1, white_games),
        "black_score_rate": black_score / max(1, black_games),
        "legality_rate": total_legal / max(1, total_attempted),
        "game_records": game_records,
        "num_games": white_games + black_games,
    }


def merge_gauntlet_results(res_list):
    valid = [r for r in res_list if r["num_games"] > 0]
    if not valid:
        return res_list[0]
    tot_g = sum(r["num_games"] for r in valid)
    return {
        "score_rate": sum(r["score_rate"] * r["num_games"] for r in valid) / tot_g,
        "white_score_rate": sum(r["white_score_rate"] * r["num_games"] for r in valid) / tot_g,
        "black_score_rate": sum(r["black_score_rate"] * r["num_games"] for r in valid) / tot_g,
        "legality_rate": sum(r["legality_rate"] * r["num_games"] for r in valid) / tot_g,
        "game_records": [rec for r in valid for rec in r["game_records"]],
        "num_games": tot_g,
    }


def build_arm_a_dataset(game_records, stoi):
    """Builds masked train.bin and train_mask.bin (25% curriculum + 75% Lichess replay)."""
    with open(BASE_CORPUS, "r", encoding="utf-8") as f:
        base_lines = [ln.strip() for ln in f if ln.strip()]

    n_new = len(game_records)
    n_replay = int(n_new * (1.0 - REPLAY_NEW_RATIO) / REPLAY_NEW_RATIO)
    replay_sample = random.sample(base_lines, min(n_replay, len(base_lines)))

    token_chunks = []
    mask_chunks = []

    for rec in game_records:
        pgn = ";"
        masks = [1]
        for m_idx, (_, san, _, is_m, _) in enumerate(rec["moves"]):
            is_blunder = rec["blunders"][m_idx]
            prefix = (" " if len(pgn) > 1 else "") + (
                f"{(m_idx // 2) + 1}." if m_idx % 2 == 0 else ""
            )
            seg = prefix + san
            pgn += seg
            m_val = 0 if (is_m and is_blunder) else 1
            masks.extend([m_val] * len(seg))
        pgn += "\n"
        masks.append(1)
        ids = [stoi[c] for c in pgn if c in stoi]
        if len(ids) == len(masks):
            token_chunks.append(np.array(ids, dtype=np.uint8))
            mask_chunks.append(np.array(masks, dtype=np.uint8))

    for line in replay_sample:
        txt = line + "\n"
        ids = [stoi[c] for c in txt if c in stoi]
        token_chunks.append(np.array(ids, dtype=np.uint8))
        mask_chunks.append(np.ones(len(ids), dtype=np.uint8))

    all_tokens = np.concatenate(token_chunks) if token_chunks else np.array([], dtype=np.uint8)
    all_masks = np.concatenate(mask_chunks) if mask_chunks else np.array([], dtype=np.uint8)
    all_tokens.tofile(os.path.join(DATA_DIR, "train.bin"))
    all_masks.tofile(os.path.join(DATA_DIR, "train_mask.bin"))


def build_sharded_dataset(game_records, stoi, out_dir, block_size=256):
    """
    Builds memory-mapped turn-aligned .npy shards for Arm B / Arm C:
    prefixes.npy (N, block_size-1), boards.npy (N, 832), targets.npy (N, block_size-1), masks.npy (N, block_size-1).
    """
    os.makedirs(out_dir, exist_ok=True)
    with open(BASE_CORPUS, "r", encoding="utf-8") as f:
        base_lines = [ln.strip() for ln in f if ln.strip()]

    n_new = len(game_records)
    n_replay = int(n_new * (1.0 - REPLAY_NEW_RATIO) / REPLAY_NEW_RATIO)
    replay_sample = random.sample(base_lines, min(n_replay, len(base_lines)))

    seq_len = block_size - 1
    space_id = stoi[" "]
    prefixes, boards, targets, masks = [], [], [], []

    def add_game_turns(moves_list, blunders_list=None):
        board = chess.Board()
        pgn = ";"
        for m_idx, san in enumerate(moves_list):
            if m_idx >= 8 and m_idx % 4 == 0:
                b_arr = board_to_array(board)
                move_prefix = (" " if len(pgn) > 1 else "") + (
                    f"{(m_idx // 2) + 1}." if board.turn == chess.WHITE else ""
                )
                full_str = pgn + move_prefix + san + " "
                ids = [stoi[c] for c in full_str if c in stoi]
                if len(ids) >= 2:
                    x_ids = ids[:-1][-seq_len:]
                    y_ids = ids[1:][-seq_len:]
                    pad_len = seq_len - len(x_ids)
                    x_arr = np.full(seq_len, space_id, dtype=np.uint8)
                    y_arr = np.full(seq_len, 255, dtype=np.uint8)
                    m_arr = np.zeros(seq_len, dtype=np.uint8)
                    x_arr[pad_len:] = x_ids
                    y_arr[pad_len:] = y_ids
                    is_blunder = blunders_list[m_idx] if blunders_list else False
                    m_arr[pad_len:] = 0 if is_blunder else 1
                    prefixes.append(x_arr)
                    boards.append(b_arr)
                    targets.append(y_arr)
                    masks.append(m_arr)
            try:
                mv = board.parse_san(san)
            except Exception:
                break
            move_prefix = (" " if len(pgn) > 1 else "") + (
                f"{(m_idx // 2) + 1}." if board.turn == chess.WHITE else ""
            )
            pgn += move_prefix + san
            board.push(mv)

    for rec in game_records:
        sans = [m[1] for m in rec["moves"]]
        add_game_turns(sans, rec["blunders"])

    for line in replay_sample:
        raw = line[1:] if line.startswith(";") else line
        sans = []
        for tok in raw.split():
            if "." in tok and tok.rstrip(".").isdigit():
                continue
            m = re.match(r"^\d+\.+(.+)$", tok)
            sans.append(m.group(1) if m else tok)
        add_game_turns(sans, None)

    np.save(os.path.join(out_dir, "prefixes.npy"), np.stack(prefixes).astype(np.uint8))
    np.save(os.path.join(out_dir, "boards.npy"), np.stack(boards).astype(np.float16))
    np.save(os.path.join(out_dir, "targets.npy"), np.stack(targets).astype(np.uint8))
    np.save(os.path.join(out_dir, "masks.npy"), np.stack(masks).astype(np.uint8))


_SHARDED_VAL_CACHE = {}


def _get_sharded_val_tensors(stoi, val_pgn_path=VAL_PROBE_PGN, block_size=256, max_samples=1600):
    """Builds and caches left-padded turn-aligned validation tensors from val_clean.txt."""
    key = (val_pgn_path, block_size, max_samples)
    if key in _SHARDED_VAL_CACHE:
        return _SHARDED_VAL_CACHE[key]

    if not os.path.exists(val_pgn_path):
        return None

    seq_len = block_size - 1
    space_id = stoi[" "]
    xs, ys, ms = [], [], []

    with open(val_pgn_path, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]

    for line in lines:
        if len(xs) >= max_samples:
            break
        raw = line[1:] if line.startswith(";") else line
        board = chess.Board()
        pgn = ";"
        sans = []
        for tok in raw.split():
            if "." in tok and tok.rstrip(".").isdigit():
                continue
            m = re.match(r"^\d+\.+(.+)$", tok)
            sans.append(m.group(1) if m else tok)

        for m_idx, san in enumerate(sans):
            if m_idx >= 8 and m_idx % 8 == 0:
                move_prefix = (" " if len(pgn) > 1 else "") + (
                    f"{(m_idx // 2) + 1}." if board.turn == chess.WHITE else ""
                )
                full_str = pgn + move_prefix + san + " "
                ids = [stoi[c] for c in full_str if c in stoi]
                if len(ids) >= 2:
                    x_ids = ids[:-1][-seq_len:]
                    y_ids = ids[1:][-seq_len:]
                    pad_len = seq_len - len(x_ids)
                    x_arr = np.full(seq_len, space_id, dtype=np.int64)
                    y_arr = np.full(seq_len, -1, dtype=np.int64)
                    m_arr = np.zeros(seq_len, dtype=np.float32)
                    x_arr[pad_len:] = x_ids
                    y_arr[pad_len:] = y_ids
                    m_arr[pad_len:] = 1.0
                    xs.append(x_arr)
                    ys.append(y_arr)
                    ms.append(m_arr)
                    if len(xs) >= max_samples:
                        break
            try:
                mv = board.parse_san(san)
            except Exception:
                break
            move_prefix = (" " if len(pgn) > 1 else "") + (
                f"{(m_idx // 2) + 1}." if board.turn == chess.WHITE else ""
            )
            pgn += move_prefix + san
            board.push(mv)

    if not xs:
        return None
    tensors = (
        torch.from_numpy(np.stack(xs)),
        torch.from_numpy(np.stack(ys)),
        torch.from_numpy(np.stack(ms)),
    )
    _SHARDED_VAL_CACHE[key] = tensors
    return tensors


@torch.no_grad()
def eval_static_val_loss(model, device="cuda", eval_batches=25, batch_size=64):
    if not os.path.exists(VAL_LICHESS_BIN):
        return None
    data = np.memmap(VAL_LICHESS_BIN, dtype=np.uint8, mode="r")
    block_size = model.config.block_size
    if len(data) <= block_size + 2:
        return None
    losses = []
    for _ in range(eval_batches):
        ix = torch.randint(len(data) - block_size - 1, (batch_size,))
        x = torch.stack([torch.from_numpy((data[i : i + block_size]).astype(np.int64)) for i in ix]).to(device)
        y = torch.stack([torch.from_numpy((data[i + 1 : i + 1 + block_size]).astype(np.int64)) for i in ix]).to(device)
        _, loss = model(x, y, board_vec=None)
        losses.append(loss.item())
    return float(np.mean(losses))


@torch.no_grad()
def eval_sharded_val_loss(model, stoi, device="cuda", batch_size=64):
    """Evaluates Arms B & C on left-padded turn-aligned validation samples (board_vec=None)."""
    tensors = _get_sharded_val_tensors(stoi, VAL_PROBE_PGN, block_size=model.config.block_size)
    if tensors is None:
        return None
    X_all, Y_all, M_all = tensors
    losses = []
    for start in range(0, len(X_all), batch_size):
        x = X_all[start : start + batch_size].to(device)
        y = Y_all[start : start + batch_size].to(device)
        m = M_all[start : start + batch_size].to(device)
        _, loss = model(x, y, board_vec=None, loss_mask=m)
        losses.append(loss.item())
    return float(np.mean(losses)) if losses else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry_run", action="store_true", help="Run a tiny 1-cycle smoke test")
    parser.add_argument(
        "--drive_dir",
        default=os.environ.get("CHESSGPT_DRIVE_DIR", ""),
        help="Optional Google Drive directory for automatic per-cycle backups",
    )
    args = parser.parse_args()

    sf_path = resolve_stockfish()
    min_elo, max_elo = get_elo_bounds(sf_path)
    print(f"Stockfish UCI_Elo bounds: [{min_elo}, {max_elo}]", flush=True)

    with open(META_PATH, "rb") as f:
        meta = pickle.load(f)
    stoi, itos = meta["stoi"], meta["itos"]

    for arm_dir in (ARM_A_DIR, ARM_B_DIR, ARM_C_DIR):
        os.makedirs(arm_dir, exist_ok=True)
        ckpt_dst = os.path.join(arm_dir, "ckpt.pt")
        if not os.path.exists(ckpt_dst):
            shutil.copy2(BASE_CKPT, ckpt_dst)

    results = load_results(min_elo)
    start_cycle = len(results["cycles"]) + 1
    max_cycles = 1 if args.dry_run else MAX_CYCLES
    games_per_cycle = 8 if args.dry_run else GAMES_PER_CYCLE
    unassisted_games = 4 if args.dry_run else UNASSISTED_GAMES

    for cycle in range(start_cycle, start_cycle + max_cycles):
        p_scaffold = max(0.0, 1.0 - (cycle - 1) / max(1, MAX_CYCLES - 1))
        cfg_a = tier_to_config(results["arm_a_tier"], min_elo, max_elo)
        cfg_b = tier_to_config(results["arm_b_tier"], min_elo, max_elo)
        cfg_c = tier_to_config(results["arm_c_tier"], min_elo, max_elo)

        print(f"\n================ CYCLE {cycle} (Arm C p_scaffold={p_scaffold:.2f}) ================")
        model_a, dev = load_arm_model(os.path.join(ARM_A_DIR, "ckpt.pt"))
        model_b, _ = load_arm_model(os.path.join(ARM_B_DIR, "ckpt.pt"))
        model_c, _ = load_arm_model(os.path.join(ARM_C_DIR, "ckpt.pt"))

        print(f"  [Arm A] Gauntlet ({games_per_cycle} games @ {cfg_a['label']})...", flush=True)
        res_a = run_batched_gauntlet(
            model_a, stoi, itos, sf_path, cfg_a, games_per_cycle,
            use_board_vec=False, use_trie=False, pad_to_full_ctx=False, eval_blunders=True, device=dev,
        )
        print(f"  [Arm B] Gauntlet ({games_per_cycle} scaffolded + {unassisted_games} unassisted @ {cfg_b['label']})...", flush=True)
        res_b = run_batched_gauntlet(
            model_b, stoi, itos, sf_path, cfg_b, games_per_cycle,
            use_board_vec=True, use_trie=True, pad_to_full_ctx=True, eval_blunders=True, device=dev,
        )
        res_b_unassisted = run_batched_gauntlet(
            model_b, stoi, itos, sf_path, cfg_b, unassisted_games,
            use_board_vec=False, use_trie=False, pad_to_full_ctx=True, eval_blunders=False, device=dev,
        )
        print(f"  [Arm C] Gauntlet ({games_per_cycle} games + {unassisted_games} unassisted @ {cfg_c['label']})...", flush=True)

        # Arm C: Scaffold Fading split (p_scaffold assisted + (1 - p_scaffold) unassisted)
        n_c_scaff = int(round(games_per_cycle * p_scaffold))
        n_c_unass = games_per_cycle - n_c_scaff
        res_c_scaff = run_batched_gauntlet(
            model_c, stoi, itos, sf_path, cfg_c, n_c_scaff,
            use_board_vec=True, use_trie=True, pad_to_full_ctx=True, eval_blunders=True, device=dev,
        )
        res_c_unass_train = run_batched_gauntlet(
            model_c, stoi, itos, sf_path, cfg_c, n_c_unass,
            use_board_vec=False, use_trie=False, pad_to_full_ctx=True, eval_blunders=True, device=dev,
        )
        res_c = merge_gauntlet_results([res_c_scaff, res_c_unass_train])
        res_c_unassisted = run_batched_gauntlet(
            model_c, stoi, itos, sf_path, cfg_c, unassisted_games,
            use_board_vec=False, use_trie=False, pad_to_full_ctx=True, eval_blunders=False, device=dev,
        )

        # Scaffolding Brittleness Index (1 - unassisted / scaffolded)
        sbi_c = (
            1.0 - (res_c_unassisted["score_rate"] / max(res_c_scaff["score_rate"], 1e-6))
            if n_c_scaff > 0
            else 0.0
        )

        val_loss_a = eval_static_val_loss(model_a, device=dev)
        val_loss_b = eval_sharded_val_loss(model_b, stoi, device=dev)
        val_loss_c = eval_sharded_val_loss(model_c, stoi, device=dev)

        probe_samples = 100 if args.dry_run else 2000
        ov_a, occ_a = evaluate_checkpoint(
            os.path.join(ARM_A_DIR, "ckpt.pt"), META_PATH, VAL_PROBE_PGN,
            samples=probe_samples, pad_to_full_ctx=False, device=dev,
        )
        ov_b, occ_b = evaluate_checkpoint(
            os.path.join(ARM_B_DIR, "ckpt.pt"), META_PATH, VAL_PROBE_PGN,
            samples=probe_samples, pad_to_full_ctx=True, device=dev,
        )
        ov_c, occ_c = evaluate_checkpoint(
            os.path.join(ARM_C_DIR, "ckpt.pt"), META_PATH, VAL_PROBE_PGN,
            samples=probe_samples, pad_to_full_ctx=True, device=dev,
        )

        cycle_entry = {
            "cycle": cycle,
            "arm_a": {
                "elo": cfg_a["approx_elo"],
                "tier_label": cfg_a["label"],
                "score_rate": round(res_a["score_rate"], 4),
                "white_score": round(res_a["white_score_rate"], 4),
                "black_score": round(res_a["black_score_rate"], 4),
                "legality_rate": round(res_a["legality_rate"], 4),
                "val_base_loss": val_loss_a,
                "probe_overall_acc": round(ov_a, 4),
                "probe_occupied_acc": round(occ_a, 4),
            },
            "arm_b": {
                "elo": cfg_b["approx_elo"],
                "tier_label": cfg_b["label"],
                "score_rate": round(res_b["score_rate"], 4),
                "white_score": round(res_b["white_score_rate"], 4),
                "black_score": round(res_b["black_score_rate"], 4),
                "unassisted_score_rate": round(res_b_unassisted["score_rate"], 4),
                "unassisted_legality_rate": round(res_b_unassisted["legality_rate"], 4),
                "val_base_loss": val_loss_b,
                "probe_overall_acc": round(ov_b, 4),
                "probe_occupied_acc": round(occ_b, 4),
            },
            "arm_c": {
                "elo": cfg_c["approx_elo"],
                "tier_label": cfg_c["label"],
                "p_scaffold": round(p_scaffold, 4),
                "score_rate": round(res_c["score_rate"], 4),
                "white_score": round(res_c["white_score_rate"], 4),
                "black_score": round(res_c["black_score_rate"], 4),
                "unassisted_score_rate": round(res_c_unassisted["score_rate"], 4),
                "unassisted_legality_rate": round(res_c_unassisted["legality_rate"], 4),
                "scaffolding_brittleness_index": round(sbi_c, 4),
                "val_base_loss": val_loss_c,
                "probe_overall_acc": round(ov_c, 4),
                "probe_occupied_acc": round(occ_c, 4),
            },
        }
        results["cycles"].append(cycle_entry)

        thresh_a = WARMUP_PROMOTE_THRESHOLD if cfg_a["mode"] == "warmup" else PROMOTE_THRESHOLD
        thresh_b = WARMUP_PROMOTE_THRESHOLD if cfg_b["mode"] == "warmup" else PROMOTE_THRESHOLD
        thresh_c = WARMUP_PROMOTE_THRESHOLD if cfg_c["mode"] == "warmup" else PROMOTE_THRESHOLD

        if res_a["score_rate"] >= thresh_a and res_a["legality_rate"] >= MIN_ARM_A_LEGALITY:
            results["arm_a_tier"] += 1
        if res_b["score_rate"] >= thresh_b:
            results["arm_b_tier"] += 1
        if res_c["score_rate"] >= thresh_c and res_c_unassisted["legality_rate"] >= MIN_ARM_A_LEGALITY:
            results["arm_c_tier"] += 1

        results["arm_a_elo"] = tier_to_config(results["arm_a_tier"], min_elo, max_elo)["approx_elo"]
        results["arm_b_elo"] = tier_to_config(results["arm_b_tier"], min_elo, max_elo)["approx_elo"]
        results["arm_c_elo"] = tier_to_config(results["arm_c_tier"], min_elo, max_elo)["approx_elo"]

        atomic_write_json(RESULTS_FILE, results)
        print(f"Saved cycle {cycle} metrics to {RESULTS_FILE}")

        # Build datasets & fine-tune all three arms
        build_arm_a_dataset(res_a["game_records"], stoi)
        build_sharded_dataset(res_b["game_records"], stoi, ARM_B_DATA_DIR)
        build_sharded_dataset(res_c["game_records"], stoi, ARM_C_DATA_DIR)

        train_iters_override = ["--max_iters=10", "--eval_interval=10"] if args.dry_run else []
        for arm_dir, cfg in (
            (ARM_A_DIR, "config/finetune_arm_a.py"),
            (ARM_B_DIR, "config/finetune_arm_b.py"),
            (ARM_C_DIR, "config/finetune_arm_c.py"),
        ):
            subprocess.run(
                [sys.executable, "train.py", cfg] + train_iters_override,
                check=True,
            )
            ckpt_cur = os.path.join(arm_dir, "ckpt.pt")
            if os.path.exists(ckpt_cur):
                shutil.copy2(ckpt_cur, os.path.join(arm_dir, f"ckpt_cycle_{cycle}.pt"))

        sync_cycle_to_drive(args.drive_dir)


if __name__ == "__main__":
    main()

"""
Unified GPU-Batched Three-Arm Experiment Runner for ChessGPT (Colab L4/T4).
Orchestrates:
  - Arm A: Unaugmented PGN-only baseline
  - Arm B: Always-on scaffold (832-dim board_proj + prefix trie)
  - Arm C: Deferred Generalization (Scaffold Fading + EDGE-style Privileged-to-Unguided Distillation)
across curriculum cycles, blunder masking, 75/25 Lichess replay, unassisted cross-eval,
Scaffolding Brittleness Index (SBI), 64-square linear probing, and atomic Google Drive-safe checkpointing.
"""

import argparse
import json
import multiprocessing as mp
import os
import pickle
import random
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
PROMOTE_THRESHOLD = 0.55
MIN_ARM_A_LEGALITY = 0.92
ELO_STEP = 50
PLAY_NODES = 5000
EVAL_DEPTH = 6
BLUNDER_CP = 100
REPLAY_NEW_RATIO = 0.25


def resolve_stockfish():
    if os.path.exists(STOCKFISH_PATH):
        return STOCKFISH_PATH
    found = shutil.which("stockfish")
    if found:
        return found
    raise FileNotFoundError("Stockfish binary not found at /usr/games/stockfish or in PATH.")


def atomic_write_json(path, data):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def load_results():
    if os.path.exists(RESULTS_FILE) and os.path.getsize(RESULTS_FILE) > 0:
        with open(RESULTS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        data.setdefault("arm_c_elo", 1350)
        return data
    return {"cycles": [], "arm_a_elo": 1350, "arm_b_elo": 1350, "arm_c_elo": 1350}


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


def _init_sf_worker(sf_path, elo):
    global _sf_engine
    _sf_engine = chess.engine.SimpleEngine.popen_uci(sf_path)
    opt = _sf_engine.options.get("UCI_Elo")
    if opt is not None:
        clamped = max(int(opt.min), min(int(opt.max), int(elo)))
        _sf_engine.configure({"UCI_LimitStrength": True, "UCI_Elo": clamped})


def _sf_play_move(fen):
    board = chess.Board(fen)
    res = _sf_engine.play(board, chess.engine.Limit(nodes=PLAY_NODES))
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


def run_batched_gauntlet(
    model,
    stoi,
    itos,
    sf_path,
    elo,
    num_games,
    use_board_vec=False,
    use_trie=False,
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
    pool = mp.Pool(processes=n_workers, initializer=_init_sf_worker, initargs=(sf_path, elo))

    game_records = []
    white_score, white_games = 0.0, 0
    black_score, black_games = 0.0, 0
    total_legal, total_attempted = 0, 0

    try:
        for batch_start in range(0, num_games, GAUNTLET_BATCH):
            b_size = min(GAUNTLET_BATCH, num_games - batch_start)
            boards = [chess.Board() for _ in range(b_size)]
            prompts = [";" for _ in range(b_size)]
            model_is_white = [(batch_start + i) % 2 == 0 for i in range(b_size)]
            active = [True] * b_size
            forfeited = [False] * b_size
            histories = [[] for _ in range(b_size)]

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
                    ucis = pool.map(_sf_play_move, fens)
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
                flags = pool.map(_sf_eval_blunder, blunder_jobs)
                for (g_idx, m_idx), is_blunder in zip(blunder_refs, flags):
                    game_records[g_idx]["blunders"][m_idx] = bool(is_blunder)
    finally:
        pool.close()
        pool.join()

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
        sans = [
            (tok.split(".", 1)[1] if ("." in tok and tok.split(".", 1)[0].isdigit()) else tok)
            for tok in raw.split()
            if not (tok.endswith(".") and tok[:-1].isdigit())
        ]
        add_game_turns(sans, None)

    np.save(os.path.join(out_dir, "prefixes.npy"), np.stack(prefixes).astype(np.uint8))
    np.save(os.path.join(out_dir, "boards.npy"), np.stack(boards).astype(np.float16))
    np.save(os.path.join(out_dir, "targets.npy"), np.stack(targets).astype(np.uint8))
    np.save(os.path.join(out_dir, "masks.npy"), np.stack(masks).astype(np.uint8))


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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry_run", action="store_true", help="Run a tiny 1-cycle smoke test")
    args = parser.parse_args()

    sf_path = resolve_stockfish()
    with open(META_PATH, "rb") as f:
        meta = pickle.load(f)
    stoi, itos = meta["stoi"], meta["itos"]

    for arm_dir in (ARM_A_DIR, ARM_B_DIR, ARM_C_DIR):
        os.makedirs(arm_dir, exist_ok=True)
        ckpt_dst = os.path.join(arm_dir, "ckpt.pt")
        if not os.path.exists(ckpt_dst):
            shutil.copy2(BASE_CKPT, ckpt_dst)

    results = load_results()
    start_cycle = len(results["cycles"]) + 1
    max_cycles = 1 if args.dry_run else MAX_CYCLES
    games_per_cycle = 8 if args.dry_run else GAMES_PER_CYCLE
    unassisted_games = 4 if args.dry_run else UNASSISTED_GAMES

    for cycle in range(start_cycle, start_cycle + max_cycles):
        p_scaffold = max(0.0, 1.0 - (cycle - 1) / max(1, MAX_CYCLES - 1))
        print(f"\n================ CYCLE {cycle} (Arm C p_scaffold={p_scaffold:.2f}) ================")
        model_a, dev = load_arm_model(os.path.join(ARM_A_DIR, "ckpt.pt"))
        model_b, _ = load_arm_model(os.path.join(ARM_B_DIR, "ckpt.pt"))
        model_c, _ = load_arm_model(os.path.join(ARM_C_DIR, "ckpt.pt"))

        res_a = run_batched_gauntlet(
            model_a, stoi, itos, sf_path, results["arm_a_elo"], games_per_cycle,
            use_board_vec=False, use_trie=False, eval_blunders=True, device=dev,
        )
        res_b = run_batched_gauntlet(
            model_b, stoi, itos, sf_path, results["arm_b_elo"], games_per_cycle,
            use_board_vec=True, use_trie=True, eval_blunders=True, device=dev,
        )
        res_b_unassisted = run_batched_gauntlet(
            model_b, stoi, itos, sf_path, results["arm_b_elo"], unassisted_games,
            use_board_vec=False, use_trie=False, eval_blunders=False, device=dev,
        )

        # Arm C: Scaffold Fading split (p_scaffold assisted + (1 - p_scaffold) unassisted)
        n_c_scaff = int(round(games_per_cycle * p_scaffold))
        n_c_unass = games_per_cycle - n_c_scaff
        res_c_scaff = run_batched_gauntlet(
            model_c, stoi, itos, sf_path, results["arm_c_elo"], n_c_scaff,
            use_board_vec=True, use_trie=True, eval_blunders=True, device=dev,
        )
        res_c_unass_train = run_batched_gauntlet(
            model_c, stoi, itos, sf_path, results["arm_c_elo"], n_c_unass,
            use_board_vec=False, use_trie=False, eval_blunders=True, device=dev,
        )
        res_c = merge_gauntlet_results([res_c_scaff, res_c_unass_train])
        res_c_unassisted = run_batched_gauntlet(
            model_c, stoi, itos, sf_path, results["arm_c_elo"], unassisted_games,
            use_board_vec=False, use_trie=False, eval_blunders=False, device=dev,
        )

        # Scaffolding Brittleness Index (1 - unassisted / scaffolded)
        sbi_c = (
            1.0 - (res_c_unassisted["score_rate"] / max(res_c_scaff["score_rate"], 1e-6))
            if n_c_scaff > 0
            else 0.0
        )

        val_loss_a = eval_static_val_loss(model_a, device=dev)
        val_loss_b = eval_static_val_loss(model_b, device=dev)
        val_loss_c = eval_static_val_loss(model_c, device=dev)

        probe_samples = 100 if args.dry_run else 2000
        ov_a, occ_a = evaluate_checkpoint(
            os.path.join(ARM_A_DIR, "ckpt.pt"), META_PATH, VAL_PROBE_PGN, samples=probe_samples, device=dev
        )
        ov_b, occ_b = evaluate_checkpoint(
            os.path.join(ARM_B_DIR, "ckpt.pt"), META_PATH, VAL_PROBE_PGN, samples=probe_samples, device=dev
        )
        ov_c, occ_c = evaluate_checkpoint(
            os.path.join(ARM_C_DIR, "ckpt.pt"), META_PATH, VAL_PROBE_PGN, samples=probe_samples, device=dev
        )

        cycle_entry = {
            "cycle": cycle,
            "arm_a": {
                "elo": results["arm_a_elo"],
                "score_rate": round(res_a["score_rate"], 4),
                "white_score": round(res_a["white_score_rate"], 4),
                "black_score": round(res_a["black_score_rate"], 4),
                "legality_rate": round(res_a["legality_rate"], 4),
                "val_base_loss": val_loss_a,
                "probe_overall_acc": round(ov_a, 4),
                "probe_occupied_acc": round(occ_a, 4),
            },
            "arm_b": {
                "elo": results["arm_b_elo"],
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
                "elo": results["arm_c_elo"],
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

        if res_a["score_rate"] >= PROMOTE_THRESHOLD and res_a["legality_rate"] >= MIN_ARM_A_LEGALITY:
            results["arm_a_elo"] += ELO_STEP
        if res_b["score_rate"] >= PROMOTE_THRESHOLD:
            results["arm_b_elo"] += ELO_STEP
        if res_c["score_rate"] >= PROMOTE_THRESHOLD and res_c_unassisted["legality_rate"] >= MIN_ARM_A_LEGALITY:
            results["arm_c_elo"] += ELO_STEP

        atomic_write_json(RESULTS_FILE, results)
        print(f"Saved cycle {cycle} metrics to {RESULTS_FILE}")

        # Build datasets & fine-tune all three arms
        build_arm_a_dataset(res_a["game_records"], stoi)
        build_sharded_dataset(res_b["game_records"], stoi, ARM_B_DATA_DIR)
        build_sharded_dataset(res_c["game_records"], stoi, ARM_C_DATA_DIR)

        train_iters_override = ["--max_iters=10", "--eval_interval=10"] if args.dry_run else []
        for cfg in ("config/finetune_arm_a.py", "config/finetune_arm_b.py", "config/finetune_arm_c.py"):
            subprocess.run(
                [sys.executable, "train.py", cfg] + train_iters_override,
                check=True,
            )


if __name__ == "__main__":
    main()

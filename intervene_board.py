"""
Counterfactual piece-deletion interventions on Layer 4 residual-stream activations
using the 64-square linear probe directions (Karvonen 2024, Section 4.2).
"""

import argparse
import json
import os
import pickle
import re

import numpy as np
import torch

try:
    import chess
except ImportError:
    chess = None

from probe_board import (
    extract_activations,
    extract_middlegame_positions,
    fit_and_eval_probes,
    load_model_for_eval,
)
from trie_sampler import PIECE_OFFSET, predict_moves_batched


def evaluate_interventions(
    ckpt_path,
    meta_path="data/chess/meta.pkl",
    val_pgn="data/chess/val_clean.txt",
    layer=4,
    samples=2000,
    test_cases=200,
    alpha=2.0,
    device="cuda",
):
    if chess is None:
        raise ImportError("python-chess is required for intervene_board.py")

    with open(meta_path, "rb") as f:
        meta = pickle.load(f)
    stoi, itos = meta["stoi"], meta["itos"]

    model, device = load_model_for_eval(ckpt_path, device=device)
    positions = extract_middlegame_positions(val_pgn, max_samples=samples)
    X, Y = extract_activations(model, positions, stoi, layer=layer, device=device)

    probe_tmp = os.path.join("/tmp", "tmp_probes.npz")
    fit_and_eval_probes(X, Y, save_path=probe_tmp)
    coefs = np.load(probe_tmp)["coefs"]  # (64, 13, n_embd)

    # Use held-out tail positions for intervention testing
    test_positions = positions[-test_cases:]
    orig_legal_no_int = 0
    mod_legal_no_int = 0
    orig_legal_with_int = 0
    mod_legal_with_int = 0
    total_samples = 0

    for pgn_str, _ in test_positions:
        board = chess.Board()
        raw = pgn_str[1:].strip() if pgn_str.startswith(";") else pgn_str.strip()
        for tok in raw.split():
            if "." in tok and tok.rstrip(".").isdigit():
                continue
            m = re.match(r"^\d+\.+(.+)$", tok)
            san = m.group(1) if m else tok
            try:
                board.push_san(san)
            except Exception:
                break

        # Sample baseline move to find a piece the model intends to move
        res = predict_moves_batched(
            model, [board], [pgn_str], stoi, itos,
            use_board_vec=False, use_trie=False, temperature=0.0, device=device,
        )
        _, mv = res[0]
        if mv is None or mv not in board.legal_moves:
            continue

        from_sq = mv.from_square
        piece = board.piece_at(from_sq)
        if piece is None or piece.piece_type == chess.KING:
            continue

        cls_idx = PIECE_OFFSET[(piece.piece_type, piece.color)]
        # Hypothetical modified board with moved piece deleted
        mod_board = board.copy()
        mod_board.remove_piece_at(from_sq)

        # 1. Baseline (no intervention): sample 5 moves at temp=1.0
        for _ in range(5):
            _, m_base = predict_moves_batched(
                model, [board], [pgn_str], stoi, itos,
                use_board_vec=False, use_trie=False, temperature=1.0, device=device,
            )[0]
            if m_base is not None:
                if m_base in board.legal_moves:
                    orig_legal_no_int += 1
                if m_base in mod_board.legal_moves:
                    mod_legal_no_int += 1
            total_samples += 1

        # 2. Intervention: subtract probe direction for (from_sq, cls_idx) at target layer
        dir_vec = torch.from_numpy(coefs[from_sq, cls_idx]).to(device=device)
        dir_vec = dir_vec / dir_vec.norm().clamp_min(1e-6)

        def intervene_fn(l_idx, h):
            if l_idx == layer:
                h = h.clone()
                h[:, -1, :] = h[:, -1, :] - alpha * dir_vec
            return h

        block_size = model.config.block_size
        ids = [stoi[c] for c in pgn_str if c in stoi][-block_size:]
        for _ in range(5):
            cur_ids = list(ids)
            gen = []
            for _ in range(10):
                x = torch.tensor([cur_ids[-block_size:]], dtype=torch.long, device=device)
                logits, _ = model(x, board_vec=None, intervene_fn=intervene_fn)
                probs = torch.softmax(logits[0, -1, :], dim=-1)
                nid = int(torch.multinomial(probs, 1).item())
                gen.append(nid)
                cur_ids.append(nid)
                if itos.get(nid) == " ":
                    break
            san_out = "".join(itos[i] for i in gen).strip()
            try:
                m_int = board.parse_san(san_out)
                if m_int in board.legal_moves:
                    orig_legal_with_int += 1
            except Exception:
                pass
            try:
                m_int_mod = mod_board.parse_san(san_out)
                if m_int_mod in mod_board.legal_moves:
                    mod_legal_with_int += 1
            except Exception:
                pass

    if total_samples == 0:
        return {}
    return {
        "orig_board_no_int": round(orig_legal_no_int / total_samples, 4),
        "mod_board_no_int": round(mod_legal_no_int / total_samples, 4),
        "orig_board_with_int": round(orig_legal_with_int / total_samples, 4),
        "mod_board_with_int": round(mod_legal_with_int / total_samples, 4),
        "total_samples": total_samples,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_a", required=True)
    parser.add_argument("--ckpt_b", required=True)
    parser.add_argument("--ckpt_c", default=None, help="Optional Arm C checkpoint path")
    parser.add_argument("--meta", default="data/chess/meta.pkl")
    parser.add_argument("--val_pgn", default="data/chess/val_clean.txt")
    parser.add_argument("--layer", type=int, default=4)
    parser.add_argument("--alpha", type=float, default=2.0)
    parser.add_argument("--out_json", default=None, help="Optional JSON output path for plotting")
    args = parser.parse_args()

    out_data = {"layer": args.layer, "alpha": args.alpha}
    arm_list = [("arm_a", "Arm A", args.ckpt_a), ("arm_b", "Arm B", args.ckpt_b)]
    if args.ckpt_c:
        arm_list.append(("arm_c", "Arm C", args.ckpt_c))
    for key, name, ckpt in arm_list:
        res = evaluate_interventions(
            ckpt, meta_path=args.meta, val_pgn=args.val_pgn, layer=args.layer, alpha=args.alpha
        )
        out_data[key] = res
        print(f"[{name}] Intervention Results: {res}")

    if args.out_json:
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(out_data, f, indent=2)
        print(f"Saved intervention results to {args.out_json}")


if __name__ == "__main__":
    main()

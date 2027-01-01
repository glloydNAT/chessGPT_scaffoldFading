"""
64-square linear probe evaluation on residual-stream activations (board_vec=None for all arms) (v3).
Fits 64 multinomial LogisticRegression classifiers (13 piece-occupancy classes) on unseen
middlegame positions (plies 20-50) from val_clean.txt, and reports overall and occupied-square accuracy.
Supports --all_layers and --out_json to export Layer 0-5 curves for plot_results.py.

v3 Fixes:
  - Adds `pad_to_full_ctx` (default False for Arm A; True for Arms B & C) so activation
    extraction left-pads to `block_size - 1` (matching `prefixes.npy` training positional
    embeddings 1:1 instead of batch `max_len`).
"""

import argparse
import json
import os
import pickle
import re
import warnings

import numpy as np
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

try:
    import chess
except ImportError:
    chess = None

from model import GPT, GPTConfig
from trie_sampler import PIECE_OFFSET


def load_model_for_eval(ckpt_path, device="cuda"):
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


def extract_middlegame_positions(val_pgn_path, max_samples=2000, min_ply=20, max_ply=50, seed=42):
    if chess is None:
        raise ImportError("python-chess is required for probe_board.py")
    rng = np.random.default_rng(seed)
    positions = []

    with open(val_pgn_path, "r", encoding="utf-8") as f:
        lines = [ln.strip() for ln in f if ln.strip()]

    for line in lines:
        if len(positions) >= max_samples:
            break
        raw = line[1:] if line.startswith(";") else line
        tokens = raw.split()
        board = chess.Board()
        prefix_parts = [";"]
        ply = 0
        ply_candidates = []

        for tok in tokens:
            if "." in tok and tok.rstrip(".").isdigit():
                prefix_parts.append(tok)
                continue
            m = re.match(r"^(\d+\.+)(.+)$", tok)
            if m:
                num_part, san = m.group(1), m.group(2)
                prefix_parts.append(num_part)
            else:
                san = tok
            try:
                move = board.parse_san(san)
            except Exception:
                break
            board.push(move)
            ply += 1
            prefix_parts.append(san)
            if min_ply <= ply <= max_ply:
                labels = np.zeros(64, dtype=np.int64)
                for sq in range(64):
                    p = board.piece_at(sq)
                    labels[sq] = 0 if p is None else PIECE_OFFSET[(p.piece_type, p.color)]
                ply_candidates.append((";" + " ".join(prefix_parts[1:]) + " ", labels))

        if ply_candidates:
            pick = ply_candidates[int(rng.integers(len(ply_candidates)))]
            positions.append(pick)

    return positions[:max_samples]


@torch.no_grad()
def extract_activations(
    model,
    positions,
    stoi,
    layer=4,
    batch_size=64,
    pad_to_full_ctx=False,
    device="cuda",
):
    block_size = model.config.block_size
    max_ctx = block_size - 1 if pad_to_full_ctx else block_size
    space_id = stoi[" "]
    acts = []

    for start in range(0, len(positions), batch_size):
        batch = positions[start : start + batch_size]
        seqs = []
        for pgn_str, _ in batch:
            ids = [stoi[c] for c in pgn_str if c in stoi][-max_ctx:]
            seqs.append(ids)
        target_len = max_ctx if pad_to_full_ctx else max(len(s) for s in seqs)
        x = torch.full((len(seqs), target_len), space_id, dtype=torch.long, device=device)
        for i, s in enumerate(seqs):
            x[i, target_len - len(s) :] = torch.tensor(s, dtype=torch.long, device=device)
        _, _, hidden = model(x, board_vec=None, return_layer=layer)
        # Take activation at the final token position
        acts.append(hidden[:, -1, :].float().cpu().numpy())

    X = np.concatenate(acts, axis=0)
    Y = np.stack([lbl for _, lbl in positions], axis=0)
    return X, Y


def fit_and_eval_probes(X, Y, train_frac=0.75, save_path=None):
    split = int(len(X) * train_frac)
    X_train, X_test = X[:split], X[split:]
    Y_train, Y_test = Y[:split], Y[split:]

    all_preds = np.zeros_like(Y_test)
    coefs = np.zeros((64, 13, X.shape[1]), dtype=np.float32)
    intercepts = np.zeros((64, 13), dtype=np.float32)

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
        for sq in range(64):
            y_tr = Y_train[:, sq]
            classes_present = np.unique(y_tr)
            if len(classes_present) < 2:
                all_preds[:, sq] = classes_present[0]
                continue
            clf = LogisticRegression(max_iter=300, C=1.0)
            clf.fit(X_train, y_tr)
            all_preds[:, sq] = clf.predict(X_test)
            for idx, cls in enumerate(clf.classes_):
                coefs[sq, cls] = clf.coef_[idx] if clf.coef_.shape[0] > 1 else clf.coef_[0]
                if len(clf.intercept_) > idx:
                    intercepts[sq, cls] = clf.intercept_[idx]

    overall_acc = float((all_preds == Y_test).mean())
    occ_mask = Y_test > 0
    occupied_acc = float((all_preds[occ_mask] == Y_test[occ_mask]).mean()) if occ_mask.any() else 0.0

    if save_path is not None:
        np.savez(save_path, coefs=coefs, intercepts=intercepts)

    return overall_acc, occupied_acc


def evaluate_checkpoint(
    ckpt_path,
    meta_path="data/chess/meta.pkl",
    val_pgn="data/chess/val_clean.txt",
    layer=4,
    samples=2000,
    pad_to_full_ctx=False,
    device="cuda",
    save_probes=None,
):
    with open(meta_path, "rb") as f:
        stoi = pickle.load(f)["stoi"]
    model, device = load_model_for_eval(ckpt_path, device=device)
    positions = extract_middlegame_positions(val_pgn, max_samples=samples)
    X, Y = extract_activations(
        model,
        positions,
        stoi,
        layer=layer,
        pad_to_full_ctx=pad_to_full_ctx,
        device=device,
    )
    overall_acc, occupied_acc = fit_and_eval_probes(X, Y, save_path=save_probes)
    return overall_acc, occupied_acc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", help="Single checkpoint path")
    parser.add_argument("--ckpt_a", help="Arm A checkpoint path")
    parser.add_argument("--ckpt_b", help="Arm B checkpoint path")
    parser.add_argument("--ckpt_c", help="Arm C checkpoint path")
    parser.add_argument("--meta", default="data/chess/meta.pkl")
    parser.add_argument("--val_pgn", default="data/chess/val_clean.txt")
    parser.add_argument("--layer", type=int, default=4)
    parser.add_argument("--all_layers", action="store_true", help="Evaluate layers 0..n_layer-1")
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument(
        "--pad_to_full_ctx",
        action="store_true",
        help="Left-pad single --ckpt to block_size - 1 (automatically enabled for --ckpt_b and --ckpt_c)",
    )
    parser.add_argument("--save_probes_dir", default=None)
    parser.add_argument("--out_json", default=None, help="Save layer-by-layer probe results to JSON")
    args = parser.parse_args()

    targets = []
    if args.ckpt:
        targets.append(("model", args.ckpt, args.pad_to_full_ctx))
    if args.ckpt_a:
        targets.append(("arm_a", args.ckpt_a, False))
    if args.ckpt_b:
        targets.append(("arm_b", args.ckpt_b, True))
    if args.ckpt_c:
        targets.append(("arm_c", args.ckpt_c, True))

    with open(args.meta, "rb") as f:
        stoi = pickle.load(f)["stoi"]
    positions = extract_middlegame_positions(args.val_pgn, max_samples=args.samples)

    results_json = {"layers": []}

    for name, ckpt, use_full_pad in targets:
        if not os.path.exists(ckpt):
            print(f"[{name}] Missing checkpoint: {ckpt}")
            continue
        model, dev = load_model_for_eval(ckpt)
        n_layers = model.config.n_layer
        layers = list(range(n_layers)) if args.all_layers else [args.layer]
        if not results_json["layers"]:
            results_json["layers"] = layers
        results_json[name] = {"overall_acc": [], "occupied_acc": []}

        for lyr in layers:
            save_path = (
                os.path.join(args.save_probes_dir, f"{name}_layer{lyr}_probes.npz")
                if args.save_probes_dir
                else None
            )
            if args.save_probes_dir:
                os.makedirs(args.save_probes_dir, exist_ok=True)
            X, Y = extract_activations(
                model,
                positions,
                stoi,
                layer=lyr,
                pad_to_full_ctx=use_full_pad,
                device=dev,
            )
            ov, occ = fit_and_eval_probes(X, Y, save_path=save_path)
            results_json[name]["overall_acc"].append(round(ov, 4))
            results_json[name]["occupied_acc"].append(round(occ, 4))
            print(
                f"[{name} | Layer {lyr} | full_pad={use_full_pad}] "
                f"Overall Acc: {ov:.2%} | Occupied-Square Acc: {occ:.2%}"
            )

    if args.out_json:
        out_dir = os.path.dirname(args.out_json)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(results_json, f, indent=2)
        print(f"Saved probe results to {args.out_json}")


if __name__ == "__main__":
    main()

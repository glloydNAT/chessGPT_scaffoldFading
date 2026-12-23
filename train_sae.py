"""
Tied-weight Sparse Autoencoder (R=4, d_hid=768) trained on Layer 4 residual-stream
activations (board_vec=None) to compare L0 sparsity, unexplained variance (1 - R^2),
dead-feature percentage, and surgical causal steering (KL divergence vs. edit magnitude)
between Arm A and Arm B.
"""

import argparse
import json
import os
import pickle

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from probe_board import (
    extract_activations,
    extract_middlegame_positions,
    load_model_for_eval,
)


class TiedSparseAutoencoder(nn.Module):
    def __init__(self, d_in=192, r_mult=4):
        super().__init__()
        self.d_in = d_in
        self.d_hid = d_in * r_mult
        self.M = nn.Parameter(torch.randn(self.d_hid, d_in) * 0.05)
        self.b = nn.Parameter(torch.zeros(self.d_hid))
        self.normalize_dictionary()

    @torch.no_grad()
    def normalize_dictionary(self):
        # Footnote 3 of Cunningham et al.: keep rows of M unit L2 norm
        self.M.data = F.normalize(self.M.data, p=2, dim=1)

    def forward(self, x):
        c = F.relu(x @ self.M.t() + self.b)
        x_hat = c @ self.M
        return x_hat, c


@torch.no_grad()
def forward_from_layer(model, h_start, start_layer):
    """Run remaining transformer blocks (start_layer+1 .. n_layer-1), ln_f, and lm_head."""
    h = h_start
    for block in model.transformer.h[start_layer + 1 :]:
        h = block(h)
    h = model.transformer.ln_f(h)
    logits = model.lm_head(h[:, [-1], :]).squeeze(1)  # (B, vocab_size)
    return logits


@torch.no_grad()
def eval_sae_steering(
    model,
    sae,
    positions,
    stoi,
    layer=4,
    n_pairs=50,
    k_values=(1, 2, 4, 8, 16, 32, 64, 128, 256),
    device="cuda",
):
    """
    Causal activation patching via SAE dictionary features (Cunningham et al. Fig 3):
    For pairs (base, target), patch top-k differing SAE features at `layer` and measure
    KL divergence from target next-token distribution vs. mean L2 edit magnitude.
    """
    if len(positions) < 2:
        return []
    n_pairs = min(n_pairs, len(positions) // 2)
    block_size = model.config.block_size
    space_id = stoi[" "]

    def encode_pgns(pgn_list):
        seqs = [[stoi[c] for c in p if c in stoi][-block_size:] for p in pgn_list]
        max_len = max(len(s) for s in seqs)
        x = torch.full((len(seqs), max_len), space_id, dtype=torch.long, device=device)
        for i, s in enumerate(seqs):
            x[i, max_len - len(s) :] = torch.tensor(s, dtype=torch.long, device=device)
        return x

    base_pgns = [positions[2 * i][0] for i in range(n_pairs)]
    targ_pgns = [positions[2 * i + 1][0] for i in range(n_pairs)]

    x_base_tok = encode_pgns(base_pgns)
    x_targ_tok = encode_pgns(targ_pgns)

    logits_targ, _, h_targ = model(x_targ_tok, board_vec=None, return_layer=layer)
    _, _, h_base = model(x_base_tok, board_vec=None, return_layer=layer)

    p_targ = F.softmax(logits_targ[:, -1, :].float(), dim=-1).clamp(min=1e-8)

    h_b_last = h_base[:, -1, :].float()
    h_t_last = h_targ[:, -1, :].float()

    _, c_base = sae(h_b_last)
    _, c_targ = sae(h_t_last)
    delta_c = c_targ - c_base  # (B, d_hid)

    # Rank features per example by |delta_c|
    abs_delta = delta_c.abs()
    steering_curve = []

    for k in k_values:
        if k > sae.d_hid:
            continue
        _, top_idx = torch.topk(abs_delta, k=k, dim=-1)
        mask = torch.zeros_like(delta_c)
        mask.scatter_(1, top_idx, 1.0)
        masked_delta = delta_c * mask

        # x' = x + sum_{j in F_k} (c_targ_j - c_base_j) * M_j
        edit_vec = masked_delta @ sae.M  # (B, d_in)
        mean_edit_mag = float(edit_vec.norm(dim=-1).mean().item())

        h_patched = h_base.clone()
        h_patched[:, -1, :] = (h_b_last + edit_vec).to(h_base.dtype)
        logits_patched = forward_from_layer(model, h_patched, layer).float()
        log_p_patched = F.log_softmax(logits_patched, dim=-1)

        # KL(p_targ || p_patched)
        kl = float(F.kl_div(log_p_patched, p_targ, reduction="batchmean").item())
        steering_curve.append({
            "k_features": int(k),
            "mean_edit_magnitude": round(mean_edit_mag, 4),
            "kl_divergence": round(kl, 4),
        })

    return steering_curve


def train_and_eval_sae(
    ckpt_path,
    meta_path="data/chess/meta.pkl",
    val_pgn="data/chess/val_clean.txt",
    layer=4,
    samples=5000,
    alpha=8.6e-4,
    epochs=20,
    batch_size=256,
    eval_steering=True,
    device="cuda",
):
    with open(meta_path, "rb") as f:
        stoi = pickle.load(f)["stoi"]
    model, device = load_model_for_eval(ckpt_path, device=device)
    positions = extract_middlegame_positions(val_pgn, max_samples=samples)
    X_np, _ = extract_activations(model, positions, stoi, layer=layer, device=device)

    split = int(len(X_np) * 0.8)
    X_tr = torch.from_numpy(X_np[:split]).to(device)
    X_va = torch.from_numpy(X_np[split:]).to(device)

    sae = TiedSparseAutoencoder(d_in=X_np.shape[1], r_mult=4).to(device)
    opt = torch.optim.Adam(sae.parameters(), lr=1e-3)

    for _ in range(epochs):
        perm = torch.randperm(len(X_tr), device=device)
        for start in range(0, len(X_tr), batch_size):
            xb = X_tr[perm[start : start + batch_size]]
            x_hat, c = sae(xb)
            recon_loss = F.mse_loss(x_hat, xb, reduction="sum") / xb.size(0)
            l1_loss = alpha * c.abs().sum(dim=1).mean()
            loss = recon_loss + l1_loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            sae.normalize_dictionary()

    with torch.no_grad():
        x_hat, c = sae(X_va)
        l0 = float((c > 0).float().sum(dim=1).mean().item())
        total_var = float(((X_va - X_va.mean(dim=0)) ** 2).sum().item())
        resid_var = float(((X_va - x_hat) ** 2).sum().item())
        unexplained_var = resid_var / max(total_var, 1e-8)
        act_counts = (c > 0).sum(dim=0)
        dead_frac = float((act_counts < 1).float().mean().item())

    out = {
        "alpha": alpha,
        "l0_sparsity": round(l0, 2),
        "unexplained_variance": round(unexplained_var, 4),
        "dead_feature_pct": round(dead_frac * 100.0, 2),
    }

    if eval_steering:
        out["steering_curve"] = eval_sae_steering(
            model, sae, positions[split:], stoi, layer=layer, device=device
        )

    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_a", required=True)
    parser.add_argument("--ckpt_b", required=True)
    parser.add_argument("--ckpt_c", default=None, help="Optional Arm C checkpoint path")
    parser.add_argument("--meta", default="data/chess/meta.pkl")
    parser.add_argument("--val_pgn", default="data/chess/val_clean.txt")
    parser.add_argument("--layer", type=int, default=4)
    parser.add_argument("--samples", type=int, default=5000)
    parser.add_argument(
        "--alphas",
        type=float,
        nargs="+",
        default=[3e-4, 8.6e-4, 2e-3],
        help="Sparsity coefficients to sweep",
    )
    parser.add_argument("--steering_alpha", type=float, default=8.6e-4)
    parser.add_argument("--out_json", default="sae_results.json")
    args = parser.parse_args()

    results = {"layer": args.layer, "arm_a": {"sweep": []}, "arm_b": {"sweep": []}}
    if args.ckpt_c:
        results["arm_c"] = {"sweep": []}

    for arm_key, label, ckpt in [
        ("arm_a", "Arm A", args.ckpt_a),
        ("arm_b", "Arm B", args.ckpt_b),
    ] + ([("arm_c", "Arm C", args.ckpt_c)] if args.ckpt_c else []):
        for alpha in args.alphas:
            do_steer = abs(alpha - args.steering_alpha) < 1e-9
            res = train_and_eval_sae(
                ckpt,
                meta_path=args.meta,
                val_pgn=args.val_pgn,
                layer=args.layer,
                samples=args.samples,
                alpha=alpha,
                eval_steering=do_steer,
            )
            results[arm_key]["sweep"].append(res)
            if do_steer and "steering_curve" in res:
                results[arm_key]["steering_curve"] = res["steering_curve"]
            summary = {k: v for k, v in res.items() if k != "steering_curve"}
            print(f"[{label} | alpha={alpha}] SAE Metrics: {summary}")

    if args.out_json:
        out_dir = os.path.dirname(args.out_json)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"Saved SAE results to {args.out_json}")


if __name__ == "__main__":
    main()

"""
Plot three-arm ChessGPT experiment results, layer-by-layer probe curves (Layers 0-5),
counterfactual piece-deletion interventions, Scaffolding Brittleness Index,
and Sparse Autoencoder (SAE) steering & sparsity-reconstruction tradeoff plots.

Generates (when corresponding JSON files exist):
  From experiment_results.json:
    - plots/chessgpt_dashboard.png      (2x2 overview)
    - plots/elo_progression.png
    - plots/legality_vs_crutch.png
    - plots/probe_accuracy.png
    - plots/score_and_val_loss.png
    - plots/scaffolding_brittleness.png (when arm_c is present)
  From probe_layers.json (--probe_json):
    - plots/layer_probe_curves.png      (Layers 0-5 Occupied & Overall Accuracy)
  From intervention_results.json (--intervention_json):
    - plots/counterfactual_interventions.png
  From sae_results.json (--sae_json):
    - plots/sae_steering.png
    - plots/sae_sparsity_tradeoff.png
"""

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ARM_A_COLOR = "#0072B2"   # Blue (Unaugmented PGN-only)
ARM_B_COLOR = "#D55E00"   # Vermilion (Always-on Scaffold: board_vec + trie)
ARM_C_COLOR = "#009E73"   # Teal/Green (Deferred Generalization: Fading + Distillation)
ACCENT_GRAY = "#555555"


def apply_clean_style():
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#CCCCCC",
        "axes.linewidth": 0.9,
        "axes.grid": True,
        "grid.color": "#E6E6E6",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "font.size": 10.5,
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.labelsize": 10.5,
        "legend.frameon": True,
        "legend.framealpha": 0.92,
        "legend.edgecolor": "#DDDDDD",
        "legend.fontsize": 9.0,
    })


def extract_series(results):
    cycles_data = results.get("cycles", [])
    if not cycles_data:
        raise ValueError("No cycles found in experiment_results.json.")

    cycles = [c["cycle"] for c in cycles_data]
    has_c = any("arm_c" in c for c in cycles_data)

    def get_metric(arm_key, metric_key, scale=1.0):
        vals = []
        for c in cycles_data:
            v = c.get(arm_key, {}).get(metric_key)
            vals.append(np.nan if v is None else float(v) * scale)
        return np.array(vals, dtype=float)

    return {
        "cycles": np.array(cycles, dtype=int),
        "has_c": has_c,
        "a_elo": get_metric("arm_a", "elo"),
        "b_elo": get_metric("arm_b", "elo"),
        "c_elo": get_metric("arm_c", "elo"),
        "a_score": get_metric("arm_a", "score_rate", 100.0),
        "b_score": get_metric("arm_b", "score_rate", 100.0),
        "c_score": get_metric("arm_c", "score_rate", 100.0),
        "b_unassisted_score": get_metric("arm_b", "unassisted_score_rate", 100.0),
        "c_unassisted_score": get_metric("arm_c", "unassisted_score_rate", 100.0),
        "a_legality": get_metric("arm_a", "legality_rate", 100.0),
        "b_unassisted_legality": get_metric("arm_b", "unassisted_legality_rate", 100.0),
        "c_unassisted_legality": get_metric("arm_c", "unassisted_legality_rate", 100.0),
        "c_p_scaffold": get_metric("arm_c", "p_scaffold", 100.0),
        "c_sbi": get_metric("arm_c", "scaffolding_brittleness_index"),
        "a_probe_occ": get_metric("arm_a", "probe_occupied_acc", 100.0),
        "b_probe_occ": get_metric("arm_b", "probe_occupied_acc", 100.0),
        "c_probe_occ": get_metric("arm_c", "probe_occupied_acc", 100.0),
        "a_probe_all": get_metric("arm_a", "probe_overall_acc", 100.0),
        "b_probe_all": get_metric("arm_b", "probe_overall_acc", 100.0),
        "c_probe_all": get_metric("arm_c", "probe_overall_acc", 100.0),
        "a_val_loss": get_metric("arm_a", "val_base_loss"),
        "b_val_loss": get_metric("arm_b", "val_base_loss"),
        "c_val_loss": get_metric("arm_c", "val_base_loss"),
    }


def plot_elo(ax, s):
    c = s["cycles"]
    ax.plot(c, s["a_elo"], marker="o", lw=2.2, color=ARM_A_COLOR, label="Arm A (Unaugmented)")
    ax.plot(c, s["b_elo"], marker="s", lw=2.2, color=ARM_B_COLOR, label="Arm B (Board + Trie)")
    if s["has_c"]:
        ax.plot(c, s["c_elo"], marker="^", lw=2.2, color=ARM_C_COLOR, label="Arm C (Fading + Distill)")
    ax.set_title("Calibrated Stockfish UCI_Elo Progression")
    ax.set_xlabel("Curriculum Cycle")
    ax.set_ylabel("Stockfish UCI_Elo")
    ax.set_xticks(c)
    ax.legend(loc="upper left")


def plot_legality(ax, s):
    c = s["cycles"]
    ax.plot(c, s["a_legality"], marker="o", lw=2.2, color=ARM_A_COLOR, label="Arm A (Native)")
    ax.plot(
        c, s["b_unassisted_legality"], marker="s", lw=2.2, color=ARM_B_COLOR,
        label="Arm B (Unassisted Cross-Eval)"
    )
    if s["has_c"]:
        ax.plot(
            c, s["c_unassisted_legality"], marker="^", lw=2.2, color=ARM_C_COLOR,
            label="Arm C (Unassisted Cross-Eval)"
        )
    ax.axhline(92.0, color=ACCENT_GRAY, ls=":", lw=1.2, label="92% Promotion Gate")
    ax.set_title("Unassisted Move Legality (Rule Internalization)")
    ax.set_xlabel("Curriculum Cycle")
    ax.set_ylabel("Legal Moves (%)")
    ax.set_ylim(0, 105)
    ax.set_xticks(c)
    ax.legend(loc="lower right")


def plot_probe(ax, s):
    c = s["cycles"]
    ax.plot(c, s["a_probe_occ"], marker="o", lw=2.2, color=ARM_A_COLOR, label="Arm A Occupied")
    ax.plot(c, s["b_probe_occ"], marker="s", lw=2.2, color=ARM_B_COLOR, label="Arm B Occupied")
    if s["has_c"]:
        ax.plot(c, s["c_probe_occ"], marker="^", lw=2.2, color=ARM_C_COLOR, label="Arm C Occupied")
    ax.plot(c, s["a_probe_all"], marker="o", lw=1.2, ls="--", alpha=0.5, color=ARM_A_COLOR, label="Arm A Overall")
    ax.plot(c, s["b_probe_all"], marker="s", lw=1.2, ls="--", alpha=0.5, color=ARM_B_COLOR, label="Arm B Overall")
    if s["has_c"]:
        ax.plot(c, s["c_probe_all"], marker="^", lw=1.2, ls="--", alpha=0.5, color=ARM_C_COLOR, label="Arm C Overall")
    ax.set_title("64-Square Linear Probe (board_vec=None)")
    ax.set_xlabel("Curriculum Cycle")
    ax.set_ylabel("Probe Accuracy (%)")
    ax.set_ylim(0, 105)
    ax.set_xticks(c)
    ax.legend(loc="lower right", ncol=2, fontsize=8.5)


def plot_score_and_val(ax, s):
    c = s["cycles"]
    ax.plot(c, s["a_score"], marker="o", lw=2.0, color=ARM_A_COLOR, label="Arm A Score (%)")
    ax.plot(c, s["b_score"], marker="s", lw=2.0, color=ARM_B_COLOR, label="Arm B Score (%)")
    if s["has_c"]:
        ax.plot(c, s["c_unassisted_score"], marker="^", lw=2.0, color=ARM_C_COLOR, label="Arm C Unassisted (%)")
    ax.plot(c, s["b_unassisted_score"], marker="s", lw=1.4, ls=":", color=ARM_B_COLOR, label="Arm B Unassisted (%)")
    ax.axhline(55.0, color=ACCENT_GRAY, ls="--", lw=1.1, label="55% Elo Promotion")
    ax.set_title("Gauntlet Score Rate & Static Val Loss")
    ax.set_xlabel("Curriculum Cycle")
    ax.set_ylabel("Score Rate (%)")
    ax.set_ylim(0, 105)
    ax.set_xticks(c)

    has_val = not (np.all(np.isnan(s["a_val_loss"])) and np.all(np.isnan(s["b_val_loss"])))
    if has_val:
        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        ax2.grid(False)
        ax2.plot(c, s["a_val_loss"], lw=1.4, ls="-.", color=ARM_A_COLOR, alpha=0.65, label="Arm A Val Loss")
        ax2.plot(c, s["b_val_loss"], lw=1.4, ls="-.", color=ARM_B_COLOR, alpha=0.65, label="Arm B Val Loss")
        if s["has_c"]:
            ax2.plot(c, s["c_val_loss"], lw=1.4, ls="-.", color=ARM_C_COLOR, alpha=0.65, label="Arm C Val Loss")
        ax2.set_ylabel("Static Lichess Val Loss")
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, loc="upper right", fontsize=8.0, ncol=2)
    else:
        ax.legend(loc="upper right")


def plot_scaffolding_brittleness(s, out_path):
    c = s["cycles"]
    fig, ax = plt.subplots(figsize=(7.6, 4.6))
    ax.plot(c, s["c_unassisted_legality"], marker="^", lw=2.2, color=ARM_C_COLOR, label="Arm C Unassisted Legality (%)")
    ax.plot(c, s["c_p_scaffold"], marker="o", lw=1.8, ls="--", color="#888888", label="Scaffold Probability p_scaffold (%)")
    ax.set_title("Arm C: Scaffold Fading & Scaffolding Brittleness Index")
    ax.set_xlabel("Curriculum Cycle")
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 105)
    ax.set_xticks(c)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.grid(False)
    ax2.plot(c, s["c_sbi"], marker="d", lw=2.0, color="#CC79A7", label="Scaffolding Brittleness Index (SBI)")
    ax2.set_ylabel("Scaffolding Brittleness Index (lower = internalized)")
    ax2.set_ylim(-0.2, 1.05)

    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="center right", fontsize=8.8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def save_single(plot_fn, s, path, figsize=(7.2, 4.6)):
    fig, ax = plt.subplots(figsize=figsize)
    plot_fn(ax, s)
    fig.tight_layout()
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_layer_probe_curves(probe_data, out_path):
    layers = np.array(probe_data["layers"], dtype=int)
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.6), sharey=True)

    for arm_key, label, color, marker in [
        ("arm_a", "Arm A (Unaugmented)", ARM_A_COLOR, "o"),
        ("arm_b", "Arm B (Unassisted, board_vec=None)", ARM_B_COLOR, "s"),
        ("arm_c", "Arm C (Fading + Distill, board_vec=None)", ARM_C_COLOR, "^"),
    ]:
        if arm_key not in probe_data:
            continue
        occ = np.array(probe_data[arm_key]["occupied_acc"], dtype=float) * 100.0
        ov = np.array(probe_data[arm_key]["overall_acc"], dtype=float) * 100.0
        axes[0].plot(layers, occ, marker=marker, lw=2.2, color=color, label=label)
        axes[1].plot(layers, ov, marker=marker, lw=2.2, color=color, label=label)

    axes[0].set_title("Occupied-Square Accuracy by Layer")
    axes[0].set_xlabel("Transformer Layer (0-indexed)")
    axes[0].set_ylabel("Probe Accuracy (%)")
    axes[0].set_xticks(layers)
    axes[0].set_ylim(0, 105)
    axes[0].legend(loc="lower right")

    axes[1].set_title("Overall 64-Square Accuracy by Layer")
    axes[1].set_xlabel("Transformer Layer (0-indexed)")
    axes[1].set_xticks(layers)
    axes[1].set_ylim(0, 105)
    axes[1].legend(loc="lower right")

    fig.suptitle("Layer-by-Layer Internal Board Representation (Layers 0–5)", fontsize=13, fontweight="bold", y=1.01)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_interventions(int_data, out_path):
    layer = int_data.get("layer", 4)
    alpha = int_data.get("alpha", 2.0)

    metrics = [
        ("orig_board_no_int", "Original Board\n(Baseline)"),
        ("orig_board_with_int", "Original Board\n(With Intervention)"),
        ("mod_board_no_int", "Modified Board\n(Baseline)"),
        ("mod_board_with_int", "Modified Board\n(With Intervention)"),
    ]
    x = np.arange(len(metrics))
    arms = [
        (k, lbl, col)
        for k, lbl, col in [
            ("arm_a", "Arm A (Unaugmented)", ARM_A_COLOR),
            ("arm_b", "Arm B (Unassisted)", ARM_B_COLOR),
            ("arm_c", "Arm C (Fading + Distill)", ARM_C_COLOR),
        ]
        if k in int_data and int_data[k]
    ]
    if not arms:
        return

    width = 0.72 / len(arms)
    fig, ax = plt.subplots(figsize=(8.6, 4.8))

    for idx, (arm_key, label, color) in enumerate(arms):
        vals = [int_data[arm_key].get(m_key, 0.0) * 100.0 for m_key, _ in metrics]
        offset = (idx - (len(arms) - 1) / 2.0) * width
        bars = ax.bar(x + offset, vals, width, label=label, color=color, alpha=0.92)
        for bar, v in zip(bars, vals):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 1.5,
                f"{v:.1f}%",
                ha="center",
                va="bottom",
                fontsize=8.5,
            )

    ax.set_title(f"Counterfactual Piece-Deletion Interventions (Layer {layer}, α={alpha})")
    ax.set_ylabel("Legal Move Rate (%)")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl in metrics])
    ax.set_ylim(0, 112)
    ax.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_sae_results(sae_data, out_dir):
    layer = sae_data.get("layer", 4)
    arms = [
        (k, lbl, col, mk)
        for k, lbl, col, mk in [
            ("arm_a", "Arm A (Unaugmented)", ARM_A_COLOR, "o"),
            ("arm_b", "Arm B (Unassisted, board_vec=None)", ARM_B_COLOR, "s"),
            ("arm_c", "Arm C (Fading + Distill, board_vec=None)", ARM_C_COLOR, "^"),
        ]
        if k in sae_data
    ]

    has_steer = any("steering_curve" in sae_data.get(k, {}) for k, _, _, _ in arms)
    if has_steer:
        fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.6), sharey=True)
        for arm_key, label, color, marker in arms:
            curve = sae_data.get(arm_key, {}).get("steering_curve", [])
            if not curve:
                continue
            ks = [pt["k_features"] for pt in curve]
            mags = [pt["mean_edit_magnitude"] for pt in curve]
            kls = [pt["kl_divergence"] for pt in curve]
            axes[0].plot(ks, kls, marker=marker, lw=2.2, color=color, label=label)
            axes[1].plot(mags, kls, marker=marker, lw=2.2, color=color, label=label)

        axes[0].set_title("Patched SAE Features vs. Target KL Divergence")
        axes[0].set_xlabel("Number of Patched SAE Features (k)")
        axes[0].set_ylabel("KL Divergence From Target")
        axes[0].set_xscale("log", base=2)
        axes[0].legend(loc="upper right")

        axes[1].set_title("Edit Magnitude vs. Target KL Divergence (Pareto)")
        axes[1].set_xlabel("Mean L2 Edit Magnitude")
        axes[1].legend(loc="upper right")

        fig.suptitle(f"SAE Surgical Causal Steering (Layer {layer}, R=4, d_hid=768)", fontsize=13, fontweight="bold", y=1.01)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "sae_steering.png"), dpi=200, bbox_inches="tight")
        plt.close(fig)

    has_sweep = any(len(sae_data.get(k, {}).get("sweep", [])) > 0 for k, _, _, _ in arms)
    if has_sweep:
        fig, ax = plt.subplots(figsize=(7.4, 4.6))
        for arm_key, label, color, marker in arms:
            sweep = sorted(sae_data.get(arm_key, {}).get("sweep", []), key=lambda r: r["l0_sparsity"])
            if not sweep:
                continue
            l0s = [r["l0_sparsity"] for r in sweep]
            uvs = [r["unexplained_variance"] for r in sweep]
            alphas = [r["alpha"] for r in sweep]
            ax.plot(l0s, uvs, marker=marker, lw=2.0, markersize=7, color=color, label=label)
            for l0, uv, a in zip(l0s, uvs, alphas):
                ax.annotate(f"α={a:.1e}", (l0, uv), textcoords="offset points", xytext=(6, 5), fontsize=8.5, color=color)

        ax.set_title(f"SAE Sparsity vs. Reconstruction Tradeoff (Layer {layer})")
        ax.set_xlabel("L0 Sparsity (Mean Active Features)")
        ax.set_ylabel("Unexplained Variance (1 - R²)")
        ax.legend(loc="upper right")
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, "sae_sparsity_tradeoff.png"), dpi=200, bbox_inches="tight")
        plt.close(fig)


def print_summary(s):
    print("\n=== ChessGPT Experiment Summary ===")
    if s["has_c"]:
        header = (
            f"{'Cycle':>5} | {'A Elo':>5} | {'B Elo':>5} | {'C Elo':>5} | "
            f"{'A Leg%':>6} | {'B Unas%':>7} | {'C Unas%':>7} | {'C SBI':>5}"
        )
    else:
        header = (
            f"{'Cycle':>5} | {'A Elo':>5} | {'B Elo':>5} | "
            f"{'A Leg%':>6} | {'B Unas%':>7} | {'A Occ%':>6} | {'B Occ%':>6}"
        )
    print(header)
    print("-" * len(header))
    for i in range(len(s["cycles"])):
        if s["has_c"]:
            print(
                f"{s['cycles'][i]:5d} | {s['a_elo'][i]:5.0f} | {s['b_elo'][i]:5.0f} | {s['c_elo'][i]:5.0f} | "
                f"{s['a_legality'][i]:6.1f} | {s['b_unassisted_legality'][i]:7.1f} | "
                f"{s['c_unassisted_legality'][i]:7.1f} | {s['c_sbi'][i]:5.2f}"
            )
        else:
            print(
                f"{s['cycles'][i]:5d} | {s['a_elo'][i]:5.0f} | {s['b_elo'][i]:5.0f} | "
                f"{s['a_legality'][i]:6.1f} | {s['b_unassisted_legality'][i]:7.1f} | "
                f"{s['a_probe_occ'][i]:6.1f} | {s['b_probe_occ'][i]:6.1f}"
            )


def main():
    parser = argparse.ArgumentParser(description="Plot ChessGPT three-arm experiment results.")
    parser.add_argument("--input", default="experiment_results.json", help="Path to experiment_results.json")
    parser.add_argument("--probe_json", default="probe_layers.json", help="Optional path to layer-by-layer probe JSON")
    parser.add_argument("--intervention_json", default="intervention_results.json", help="Optional path to intervention JSON")
    parser.add_argument("--sae_json", default="sae_results.json", help="Optional path to SAE steering/sweep JSON")
    parser.add_argument("--out_dir", default="plots", help="Output directory for PNG charts")
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    apply_clean_style()
    generated = []

    if args.input and os.path.exists(args.input):
        with open(args.input, "r", encoding="utf-8") as f:
            results = json.load(f)
        s = extract_series(results)

        fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.2))
        plot_elo(axes[0, 0], s)
        plot_legality(axes[0, 1], s)
        plot_probe(axes[1, 0], s)
        plot_score_and_val(axes[1, 1], s)
        title = (
            "ChessGPT Three-Arm Experiment: Unaugmented (A) vs. Scaffolded (B) vs. Fading+Distill (C)"
            if s["has_c"]
            else "ChessGPT Two-Arm Experiment: Unaugmented (Arm A) vs. Scaffolded (Arm B)"
        )
        fig.suptitle(title, fontsize=14, fontweight="bold", y=0.99)
        fig.tight_layout(rect=[0, 0, 1, 0.965])
        dash_path = os.path.join(args.out_dir, "chessgpt_dashboard.png")
        fig.savefig(dash_path, dpi=200, bbox_inches="tight")
        plt.close(fig)

        save_single(plot_elo, s, os.path.join(args.out_dir, "elo_progression.png"))
        save_single(plot_legality, s, os.path.join(args.out_dir, "legality_vs_crutch.png"))
        save_single(plot_probe, s, os.path.join(args.out_dir, "probe_accuracy.png"))
        save_single(plot_score_and_val, s, os.path.join(args.out_dir, "score_and_val_loss.png"))
        generated.extend(["chessgpt_dashboard.png", "elo_progression.png", "legality_vs_crutch.png", "probe_accuracy.png", "score_and_val_loss.png"])
        if s["has_c"]:
            plot_scaffolding_brittleness(s, os.path.join(args.out_dir, "scaffolding_brittleness.png"))
            generated.append("scaffolding_brittleness.png")
        print_summary(s)

    if args.probe_json and os.path.exists(args.probe_json):
        with open(args.probe_json, "r", encoding="utf-8") as f:
            probe_data = json.load(f)
        plot_layer_probe_curves(probe_data, os.path.join(args.out_dir, "layer_probe_curves.png"))
        generated.append("layer_probe_curves.png")

    if args.intervention_json and os.path.exists(args.intervention_json):
        with open(args.intervention_json, "r", encoding="utf-8") as f:
            int_data = json.load(f)
        plot_interventions(int_data, os.path.join(args.out_dir, "counterfactual_interventions.png"))
        generated.append("counterfactual_interventions.png")

    if args.sae_json and os.path.exists(args.sae_json):
        with open(args.sae_json, "r", encoding="utf-8") as f:
            sae_data = json.load(f)
        plot_sae_results(sae_data, args.out_dir)
        generated.extend(["sae_steering.png", "sae_sparsity_tradeoff.png"])

    if not generated:
        raise FileNotFoundError(
            "No input JSON files found. Provide at least one of --input, --probe_json, --intervention_json, or --sae_json."
        )

    print(f"\nGenerated plots in {args.out_dir}/: {', '.join(generated)}")


if __name__ == "__main__":
    main()

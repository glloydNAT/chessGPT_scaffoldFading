# chessGPT_scaffoldFading

A nanoGPT-based experimental repository for studying **internal world-model emergence**, **scaffolding reliance**, and **deferred generalization** in character-level chess language models.

Starting from a single shared ~3.2M-parameter base checkpoint pretrained on high-Elo Lichess games, the pipeline forks into three parallel experimental arms trained against a Stockfish curriculum ladder and evaluated on equal footing without external aids.

**Paper:** [Lloyd (2026) — Scaffold Fading in Chess Transformers (PDF)](docs/Lloyd%20%282026%29_scaffold-fading-chess-transformers.pdf)

![ChessGPT Experiment Dashboard](plots/chessgpt_dashboard.png)

---

## Experimental Arms

| Arm | Training Setup | Inference Aids | Hypothesis Tested |
| :--- | :--- | :--- | :--- |
| **Arm A** (`out-arm-a/`) | Raw PGN history only (`board_vec=None`); forfeits immediately on first illegal move | None | Survival pressure forces internal board-state tracking from PGN tokens alone |
| **Arm B** (`out-arm-b/`) | Always-on scaffolding: 832-dim (`64 × 13`) binary board tensor projected at position 0 (`board_proj`) + turn-aligned `.npy` shards | `board_vec` + legal-move prefix trie | Tests whether permanent scaffolding accelerates learning or acts as a crutch |
| **Arm C** (`out-arm-c/`) | **Scaffold Fading + Privileged-to-Unguided Distillation**: `p_scaffold` anneals `1.0 → 0.0` across cycles; student (`board_vec=None`) distills via reverse-KL (`distill_alpha=0.5`) from stop-grad teacher (`board_vec`) | Annealed `1.0 → 0.0` during training; none at test | Tests whether gradually removing scaffolds forces internal world-model formation |

---

## Model & Experimental Controls

- **Architecture (`model.py`)**: 6-layer, 6-head GPT (`n_embd=192`, `block_size=256`, `dropout=0.1`, `bias=False`, ~3.2M parameters) over a character-level PGN vocabulary (`;` game-start prefix).
- **75/25 Replay Anchor**: Each curriculum cycle blends 25% new Stockfish gauntlet games with 75% unmasked replay games sampled from `lichess_clean.txt` (`REPLAY_NEW_RATIO = 0.25`) to reduce catastrophic forgetting.
- **Depth-6 Blunder Masking**: Model moves losing `> 100` centipawns at Stockfish `depth=6` are masked (`0`) in `train_mask.bin` / `masks.npy`.
- **Turn-Aligned `.npy` Shards & Left-Padding Alignment**: Arm B and Arm C data is stored as memory-mapped `(prefixes.npy, boards.npy, targets.npy, masks.npy)` arrays. `trie_sampler.py` and `probe_board.py` support `pad_to_full_ctx=True` (automatically enabled for Arms B & C) so batched inference and probing left-pad to `block_size - 1`, matching training positional embeddings 1:1.
- **In-Distribution `val_base_loss`**: `run_experiment.py` evaluates Arms B & C on cached left-padded, turn-aligned samples from `val_clean.txt` (`board_vec=None`).
- **Warm-Up & Calibrated Elo Ladder**: Games are seeded from a balanced 16-entry, 2–4 ply `OPENING_BOOK` and alternate White/Black. All arms start on Stockfish `Skill Level 0` warm-up stages (`Skill0_d1 → Skill0_d2 → Skill0_d3`, approximate Elo `800 / 1000 / 1150`) before transitioning onto calibrated `UCI_Elo` (auto-detected from the Stockfish binary; `min_uci_elo: 1320` in the recorded run) in `+50` steps when score reaches `50%` (warm-up) / `55%` (Elo), with Arm A/C unassisted legality `>= 92%`.
- **Unassisted Cross-Evaluation & SBI**: Each cycle evaluates Arms B & C with `board_vec=None` and no trie (`UNASSISTED_GAMES = 100`), logging unassisted legality, unassisted score rate, and Arm C's **Scaffolding Brittleness Index** (`1 - unassisted_score / scaffolded_score`).
- **Checkpointing & Drive Sync**: `run_experiment.py` writes `experiment_results.json` atomically, saves per-cycle checkpoints (`ckpt_cycle_{c}.pt`), and supports optional `--drive_dir` syncing on Colab.

---

## Recorded 8-Cycle Results (`results/`)

Summary of the 8-cycle run stored in `results/experiment_results.json`, `results/probe_layers.json`, `results/intervention_results.json`, and `results/sae_results.json`:

### Curriculum Metrics (Cycle 1 vs. Cycle 8)

All three arms remained at warm-up stage `Skill0_d1` (`approx_elo: 800`, `score_rate ≈ 0.0`) across all 8 cycles:

| Arm | Legality (C1 → C8) | Unassisted Score (C1 → C8) | `val_base_loss` (C1 → C8) | Layer 4 Probe Overall / Occ (C8) |
| :--- | :---: | :---: | :---: | :---: |
| **Arm A** | 45.23% → **79.64%** | 0.00% → 0.00% | 0.5506 → **0.4807** | 69.11% / **38.04%** |
| **Arm B** | 38.27% → 0.00%* | 0.00% → 0.00% | 1.3852 → 0.6987 | 68.89% / 37.01% |
| **Arm C** (`p_scaffold`: `1.0 → 0.0`) | 37.50% → 0.00%* | 0.00% → 0.00% | 1.3852 → 0.5955 | **69.27%** / 37.57% |

*\*Unassisted legality peaked at Cycle 2 for Arm B (71.35%) and Arm C (74.16%) before collapsing to 0.00% by Cycle 4 (Arm B) and Cycle 6 (Arm C).*

![Elo Progression](plots/elo_progression.png)
![Unassisted Legality vs. Crutch](plots/legality_vs_crutch.png)
![Gauntlet Score and Validation Loss](plots/score_and_val_loss.png)
![Scaffolding Brittleness](plots/scaffolding_brittleness.png)
![Layer 4 Probe Accuracy Over Cycles](plots/probe_accuracy.png)

### Layer-by-Layer Linear Probes (`results/probe_layers.json`)

| Arm | L0 | L1 | L2 | L3 | L4 | L5 (Overall / Occ) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm A** | 67.51% / 34.35% | 68.84% / 36.71% | 68.82% / 37.04% | 69.05% / 37.41% | 69.33% / 38.33% | 70.17% / **40.45%** |
| **Arm B** | 67.30% / 34.12% | 68.46% / 35.70% | 68.55% / 36.21% | 68.76% / 36.58% | 69.00% / 37.08% | 70.31% / 40.41% |
| **Arm C** | 68.07% / 35.00% | 68.95% / 36.67% | 68.95% / 37.19% | 69.21% / 37.42% | 69.41% / 37.84% | **70.47%** / 39.67% |

![Layer-by-Layer Probe Curves](plots/layer_probe_curves.png)

### Counterfactual Piece-Deletion Interventions (`results/intervention_results.json`)

Layer 4 (`alpha = 2.0`, `total_samples = 405`). Only **Arm A** has recorded entries (`arm_b` and `arm_c` are currently empty objects `{}`):

| Arm | Original (No Int) | Modified (No Int) | Original (With Int) | Modified (With Int) |
| :--- | :---: | :---: | :---: | :---: |
| **Arm A** | 47.65% | 29.14% | 49.14% | 32.59% |

![Counterfactual Piece-Deletion Interventions](plots/counterfactual_interventions.png)

### Sparse Autoencoder Sweep (`results/sae_results.json`, Layer 4, `alpha = 0.00086`)

| Arm | L0 Sparsity | Unexplained Variance | Dead Features | KL @ `k=1` | KL @ `k=64` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Arm A** | 182.23 | **6.56%** | **54.82%** | 5.5408 | 0.0053 |
| **Arm B** | 170.78 | 26.15% | 68.49% | 0.0000 | 0.0000 |
| **Arm C** | 181.39 | 31.31% | 67.45% | 0.0000 | 0.0000 |

![SAE Sparsity vs. Unexplained Variance](plots/sae_sparsity_tradeoff.png)
![SAE Causal Steering KL Divergence](plots/sae_steering.png)

---

## Repository Structure

```text
chessGPT_scaffoldFading/
├── ChessGPT_Hybrid_Runner.ipynb   # Google Colab L4/T4 execution notebook
├── model.py                       # 3.2M-param GPT with board_proj, loss masking, & hooks
├── train.py                       # Training loop (AMP, torch.compile, Arm C reverse-KL, safetensors)
├── run_experiment.py              # GPU-batched 3-arm curriculum & Stockfish multiprocessing runner
├── prepare_lichess.py             # Low-RAM (<50 MB) streaming .pgn / .pgn.zst preprocessor
├── trie_sampler.py                # 832-dim board encoder & batched prefix-trie sampler (pad_to_full_ctx)
├── probe_board.py                 # 64-square multinomial linear probes across Layers 0–5
├── intervene_board.py             # Counterfactual piece-deletion residual-stream interventions
├── train_sae.py                   # Tied-weight Sparse Autoencoder (R=4, d_hid=768) & steering
├── plot_results.py                # Publication-ready PNG chart & dashboard generator
├── requirements.txt               # Python dependencies
├── LICENSE                        # MIT License
├── config/
│   ├── pretrain_chess_base.py     # Shared base pretraining config
│   ├── finetune_arm_a.py          # Arm A fine-tuning config
│   ├── finetune_arm_b.py          # Arm B fine-tuning config
│   └── finetune_arm_c.py          # Arm C fine-tuning + distillation config
├── results/                       # Saved JSON outputs from the 8-cycle run
│   ├── experiment_results.json
│   ├── probe_layers.json
│   ├── intervention_results.json
│   └── sae_results.json
├── docs/                          # Project paper / report
│   └── Lloyd (2026)_scaffold-fading-chess-transformers.pdf
└── plots/                         # Generated PNG visualizations
```

---

## Quickstart (Hybrid Local + Colab L4/T4 Workflow)

### 1. Local Environment & Dataset Preparation
Install dependencies (plus the `stockfish` binary for running the gauntlet):

```bash
pip install -r requirements.txt
```

Stream a raw `.pgn` or `.pgn.zst` Lichess archive locally in `< 50 MB` RAM:

```bash
python prepare_lichess.py \
  --input lichess_db_standard_rated.pgn.zst \
  --out_dir data/chess \
  --min_elo 2000 \
  --min_moves 15 \
  --max_games 100000 \
  --val_clean_games 3000
```

This writes `lichess_clean.txt`, `train.bin`, `val_lichess.bin` (fixed 10% holdout), `val_clean.txt` (unseen probing holdout), and `meta.pkl` into `data/chess/`. Upload `data/chess/` to `MyDrive/ChessGPT_Experiment/data/chess/` on Google Drive.

### 2. Colab GPU Setup & Base Pretraining
Open `ChessGPT_Hybrid_Runner.ipynb` in Google Colab with an **L4** (recommended) or **T4** GPU runtime:
1. **Install & mount Drive**: Installs `stockfish` and Python dependencies, mounts Google Drive, and links experiment directories.
2. **Base pretraining**:
   ```bash
   python train.py config/pretrain_chess_base.py
   ```

### 3. Three-Arm Curriculum (`run_experiment.py`)
Run the GPU-batched curriculum across all three arms (optionally pass `--drive_dir` for per-cycle Drive backups):

```bash
python run_experiment.py
```

Checkpoints and `experiment_results.json` are saved atomically after every cycle so interrupted sessions resume cleanly.

### 4. World-Model Probing, Interventions & SAE
Evaluate all three checkpoints on unseen `val_clean.txt` middlegame positions with `board_vec=None` (`pad_to_full_ctx=True` is enabled automatically for `--ckpt_b` and `--ckpt_c` in `probe_board.py`):

```bash
# Layer 0–5 64-square linear probes
python probe_board.py \
  --ckpt_a out-arm-a/ckpt.pt \
  --ckpt_b out-arm-b/ckpt.pt \
  --ckpt_c out-arm-c/ckpt.pt \
  --all_layers --out_json results/probe_layers.json

# Layer 4 counterfactual piece-deletion interventions
python intervene_board.py \
  --ckpt_a out-arm-a/ckpt.pt \
  --ckpt_b out-arm-b/ckpt.pt \
  --ckpt_c out-arm-c/ckpt.pt \
  --out_json results/intervention_results.json

# Tied-weight Sparse Autoencoder (R=4, d_hid=768) & causal steering
python train_sae.py \
  --ckpt_a out-arm-a/ckpt.pt \
  --ckpt_b out-arm-b/ckpt.pt \
  --ckpt_c out-arm-c/ckpt.pt \
  --out_json results/sae_results.json
```

### 5. Local Visualization
Regenerate all summary charts in `plots/` from the saved JSON files:

```bash
python plot_results.py \
  --input results/experiment_results.json \
  --probe_json results/probe_layers.json \
  --intervention_json results/intervention_results.json \
  --sae_json results/sae_results.json \
  --out_dir plots
```

**Generated Charts (`plots/`)**:
- `chessgpt_dashboard.png` — 2×2 overview (Elo, unassisted legality, probe accuracy, gauntlet score & val loss)
- `elo_progression.png`, `legality_vs_crutch.png`, `probe_accuracy.png`, `score_and_val_loss.png`
- `scaffolding_brittleness.png` — Arm C `p_scaffold` annealing, Scaffolding Brittleness Index (SBI), and unassisted legality
- `layer_probe_curves.png` — Occupied-square and overall accuracy across Layers 0–5
- `counterfactual_interventions.png` — Original vs. piece-deleted board legality before/after Layer 4 intervention
- `sae_steering.png` & `sae_sparsity_tradeoff.png` — Causal steering KL divergence and L0 vs. unexplained variance

---

## License

This project is licensed under the [MIT License](LICENSE).

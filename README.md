# train_ChessGPT

A nanoGPT-based experimental repository for studying **internal world-model emergence**, **scaffolding reliance**, and **deferred generalization** in character-level chess language models.

Starting from a single shared ~3.2M-parameter base checkpoint pretrained on high-Elo Lichess games, the pipeline forks into three parallel experimental arms trained against a progressively stronger Stockfish opponent ladder and evaluated on equal footing without external aids.

---

## Experimental Arms

| Arm | Training Setup | Inference Aids | Hypothesis Tested |
| :--- | :--- | :--- | :--- |
| **Arm A** (`out-arm-a/`) | Raw PGN history only (`board_vec=None`); forfeits immediately on first illegal move | None | Survival pressure forces internal board-state tracking from PGN tokens alone |
| **Arm B** (`out-arm-b/`) | Always-on scaffolding: 832-dim (`64 × 13`) binary board tensor projected at position 0 (`board_proj`) + turn-aligned `.npy` shards | `board_vec` + legal-move prefix trie | Tests whether permanent scaffolding accelerates learning or acts as a crutch |
| **Arm C** (`out-arm-c/`) | **Scaffold Fading + Privileged-to-Unguided Distillation**: `p_scaffold` anneals `1.0 → 0.0` across cycles; student (`board_vec=None`) distills via reverse-KL (`distill_alpha=0.5`) from stop-grad teacher (`board_vec`) | Annealed `1.0 → 0.0` during training; none at test | Tests whether gradually removing scaffolds forces internal world-model formation |

---

## Model & Key Experimental Controls

- **Architecture (`model.py`)**: 6-layer, 6-head GPT (`n_embd=192`, `block_size=256`, `dropout=0.1`, ~3.2M parameters) operating over a character-level PGN vocabulary (`;` game-start prefix, `vocab_size ≈ 33`).
- **75/25 Replay Anchor**: Each curriculum cycle blends 25% new Stockfish gauntlet games with 75% unmasked replay games sampled from `lichess_clean.txt` to prevent catastrophic forgetting and opening collapse.
- **Depth-6 Blunder Masking**: Model moves losing `> 100` centipawns at Stockfish `depth=6` are masked (`0`) in `train_mask.bin` / `masks.npy`.
- **Turn-Aligned `.npy` Shards**: Arm B and Arm C fine-tuning data is stored as memory-mapped `(prefixes.npy, boards.npy, targets.npy, masks.npy)` arrays so every target move aligns with its exact 832-dim board state.
- **Unassisted Cross-Evaluation & SBI**: Every cycle evaluates Arm B and Arm C with `board_vec=None` and no trie, logging unassisted legality, unassisted score rate, and Arm C's **Scaffolding Brittleness Index** (`1 - unassisted_score / scaffolded_score`).
- **Balanced Color & Elo Ladder**: Games alternate White/Black (`game_idx % 2 == 0`) with separate `white_score` / `black_score` logging, stepping Stockfish `UCI_Elo` by `+50` when cycle score `>= 55%` (and Arm A legality `>= 92%`).

---

## Repository Structure

```text
train_ChessGPT/
├── ChessGPT_Hybrid_Runner.ipynb   # Google Colab L4/T4 execution notebook
├── model.py                       # 3.2M-param GPT with board_proj, loss masking, & hooks
├── train.py                       # Training loop (AMP, torch.compile, Arm C reverse-KL, safetensors)
├── run_experiment.py              # GPU-batched 3-arm curriculum & Stockfish multiprocessing runner
├── prepare_lichess.py             # Low-RAM (<50 MB) streaming .pgn / .pgn.zst preprocessor
├── trie_sampler.py                # 832-dim board encoder & batched legal-move prefix trie sampler
├── probe_board.py                 # 64-square multinomial linear probes across Layers 0–5
├── intervene_board.py             # Counterfactual piece-deletion residual-stream interventions
├── train_sae.py                   # Tied-weight Sparse Autoencoder (R=4, d_hid=768) & steering
├── plot_results.py                # Publication-ready PNG chart & dashboard generator
└── config/
    ├── pretrain_chess_base.py     # Shared base pretraining config
    ├── finetune_arm_a.py          # Arm A fine-tuning config
    ├── finetune_arm_b.py          # Arm B fine-tuning config
    └── finetune_arm_c.py          # Arm C fine-tuning + distillation config
```

---

## Quickstart (Hybrid Local + Colab L4/T4 Workflow)

### 1. Local Dataset Preparation
Stream a raw `.pgn` or `.pgn.zst` Lichess archive locally in `< 50 MB` RAM (requires `numpy`, `zstandard`):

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
1. **Cell 1–2**: Installs `stockfish`, `python-chess`, `safetensors`, `scikit-learn`, and `matplotlib`, mounts Google Drive, and symlinks `data/chess`, `out-base`, `out-arm-a`, `out-arm-b`, `out-arm-c`, `plots`, and `experiment_results.json`.
2. **Cell 3**: Runs shared base pretraining (~3–4 mins on L4):
   ```bash
   python train.py config/pretrain_chess_base.py
   ```

### 3. Three-Arm Curriculum (`run_experiment.py`)
Run the GPU-batched curriculum across all three arms (set `DRY_RUN = True` in Cell 4 for a fast 1-cycle smoke test):

```bash
python run_experiment.py
```

Checkpoints and `experiment_results.json` are saved atomically to Google Drive after every cycle so interrupted Colab sessions resume cleanly.

### 4. World-Model Probing, Interventions & SAE
Evaluate all three checkpoints on unseen `val_clean.txt` middlegame positions with `board_vec=None`:

```bash
# Layer 0–5 64-square linear probes
python probe_board.py \
  --ckpt_a out-arm-a/ckpt.pt \
  --ckpt_b out-arm-b/ckpt.pt \
  --ckpt_c out-arm-c/ckpt.pt \
  --all_layers --out_json probe_layers.json

# Layer 4 counterfactual piece-deletion interventions
python intervene_board.py \
  --ckpt_a out-arm-a/ckpt.pt \
  --ckpt_b out-arm-b/ckpt.pt \
  --ckpt_c out-arm-c/ckpt.pt \
  --out_json intervention_results.json

# Tied-weight Sparse Autoencoder (R=4, d_hid=768) & causal steering
python train_sae.py \
  --ckpt_a out-arm-a/ckpt.pt \
  --ckpt_b out-arm-b/ckpt.pt \
  --ckpt_c out-arm-c/ckpt.pt \
  --out_json sae_results.json
```

### 5. Local Visualization
Once the JSON files sync back to your local machine, generate all summary charts in `plots/`:

```bash
python plot_results.py \
  --input experiment_results.json \
  --probe_json probe_layers.json \
  --intervention_json intervention_results.json \
  --sae_json sae_results.json \
  --out_dir plots
```

**Generated Charts**:
- `chessgpt_dashboard.png` — 2×2 overview (Elo, unassisted legality, probe accuracy, gauntlet score & val loss)
- `elo_progression.png`, `legality_vs_crutch.png`, `probe_accuracy.png`, `score_and_val_loss.png`
- `scaffolding_brittleness.png` — Arm C `p_scaffold` annealing, Scaffolding Brittleness Index (SBI), and unassisted legality
- `layer_probe_curves.png` — Occupied-square and overall accuracy across Layers 0–5
- `counterfactual_interventions.png` — Original vs. piece-deleted board legality before/after Layer 4 intervention
- `sae_steering.png` & `sae_sparsity_tradeoff.png` — Causal steering KL divergence and L0 vs. unexplained variance

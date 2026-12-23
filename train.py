"""
Colab GPU-optimized training script for ChessGPT (pretraining, Arm A, Arm B, and Arm C).
Supports:
  - Token-level loss masking (train_mask.bin) for Arm A blunder masking
  - Turn-aligned memory-mapped .npy shards (prefixes.npy, boards.npy, targets.npy, masks.npy) for Arm B & Arm C
  - Arm C EDGE-style privileged-to-unguided reverse-KL distillation (board_vec teacher -> unassisted student)
  - torch.amp.autocast (bfloat16 on L4, float16 + GradScaler on T4)
  - torch.compile
  - Strict=False resume when loading out-base/ckpt.pt into Arm B / Arm C (initializes board_proj)
  - Exports both ckpt.pt (resume) and model.safetensors (zero-copy inference)
"""

import math
import os
import pickle
import sys
import time
from contextlib import nullcontext

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import save_file as save_safetensors

from model import GPT, GPTConfig

# -----------------------------------------------------------------------------
# Default config values (overridden by config/*.py)
out_dir = "out-base"
eval_interval = 250
log_interval = 50
eval_iters = 50
always_save_checkpoint = True
init_from = "scratch"  # 'scratch' or 'resume'

dataset = "chess"  # 'chess', 'chess_arm_b', or 'chess_arm_c'
gradient_accumulation_steps = 2
batch_size = 64
block_size = 256

n_layer = 6
n_head = 6
n_embd = 192
dropout = 0.1
bias = False

learning_rate = 1e-3
max_iters = 2000
weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0

decay_lr = True
warmup_iters = 100
lr_decay_iters = 2000
min_lr = 1e-4

# Arm C privileged-to-unguided reverse-KL distillation weight
distill_alpha = 0.0

device = "cuda"
dtype = (
    "bfloat16"
    if (torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    else "float16"
)
compile = True
# -----------------------------------------------------------------------------
for arg in sys.argv[1:]:
    if arg.endswith(".py") and os.path.exists(arg):
        with open(arg, "r") as f:
            exec(f.read(), globals())
    elif "=" in arg:
        k, v = arg.lstrip("-").split("=", 1)
        if k in globals():
            try:
                v = eval(v)
            except Exception:
                pass
            globals()[k] = v

os.makedirs(out_dir, exist_ok=True)
torch.manual_seed(1337)
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

device_type = "cuda" if "cuda" in device and torch.cuda.is_available() else "cpu"
if device_type == "cpu":
    dtype = "float32"
    compile = False

ptdtype = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}[dtype]
ctx = (
    nullcontext()
    if device_type == "cpu"
    else torch.amp.autocast(device_type=device_type, dtype=ptdtype)
)

data_dir = os.path.join("data", dataset)
meta_path = os.path.join("data", "chess", "meta.pkl")
if os.path.exists(meta_path):
    with open(meta_path, "rb") as f:
        meta = pickle.load(f)
    vocab_size = meta["vocab_size"]
else:
    vocab_size = 33

is_sharded = dataset in ("chess_arm_b", "chess_arm_c")
is_arm_c = dataset == "chess_arm_c"


def get_batch(split):
    if is_sharded and split == "train":
        prefixes = np.load(os.path.join(data_dir, "prefixes.npy"), mmap_mode="r")
        boards = np.load(os.path.join(data_dir, "boards.npy"), mmap_mode="r")
        targets = np.load(os.path.join(data_dir, "targets.npy"), mmap_mode="r")
        masks_path = os.path.join(data_dir, "masks.npy")
        masks = np.load(masks_path, mmap_mode="r") if os.path.exists(masks_path) else None

        ix = torch.randint(len(prefixes), (batch_size,)).numpy()
        x = torch.from_numpy(prefixes[ix].astype(np.int64))
        y_np = targets[ix].astype(np.int64)
        y_np[y_np == 255] = -1
        y = torch.from_numpy(y_np)
        b = torch.from_numpy(boards[ix].astype(np.float32))
        m = (
            torch.from_numpy(masks[ix].astype(np.float32))
            if masks is not None
            else None
        )
        if device_type == "cuda":
            x = x.pin_memory().to(device, non_blocking=True)
            y = y.pin_memory().to(device, non_blocking=True)
            b = b.pin_memory().to(device, non_blocking=True)
            if m is not None:
                m = m.pin_memory().to(device, non_blocking=True)
        return x, y, b, m

    # Standard Arm A / base / val stream
    bin_dir = os.path.join("data", "chess")
    if split == "train":
        data = np.memmap(os.path.join(bin_dir, "train.bin"), dtype=np.uint8, mode="r")
        mask_path = os.path.join(bin_dir, "train_mask.bin")
        mask_data = (
            np.memmap(mask_path, dtype=np.uint8, mode="r")
            if os.path.exists(mask_path)
            else None
        )
    else:
        val_file = "val_lichess.bin" if os.path.exists(os.path.join(bin_dir, "val_lichess.bin")) else "val.bin"
        data = np.memmap(os.path.join(bin_dir, val_file), dtype=np.uint8, mode="r")
        mask_data = None

    ix = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([torch.from_numpy((data[i : i + block_size]).astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy((data[i + 1 : i + 1 + block_size]).astype(np.int64)) for i in ix])
    m = (
        torch.stack(
            [torch.from_numpy((mask_data[i + 1 : i + 1 + block_size]).astype(np.float32)) for i in ix]
        )
        if mask_data is not None
        else None
    )

    if device_type == "cuda":
        x = x.pin_memory().to(device, non_blocking=True)
        y = y.pin_memory().to(device, non_blocking=True)
        if m is not None:
            m = m.pin_memory().to(device, non_blocking=True)
    return x, y, None, m


model_args = dict(
    n_layer=n_layer,
    n_head=n_head,
    n_embd=n_embd,
    block_size=block_size,
    bias=bias,
    vocab_size=vocab_size,
    dropout=dropout,
)

iter_num = 0
best_val_loss = 1e9

if init_from == "scratch":
    print("Initializing a new model from scratch")
    gptconf = GPTConfig(**model_args)
    model = GPT(gptconf)
elif init_from == "resume":
    ckpt_path = os.path.join(out_dir, "ckpt.pt")
    print(f"Resuming training from {ckpt_path}")
    checkpoint = torch.load(ckpt_path, map_location=device_type, weights_only=False)
    checkpoint_model_args = checkpoint["model_args"]
    for k in ["n_layer", "n_head", "n_embd", "block_size", "bias", "vocab_size"]:
        model_args[k] = checkpoint_model_args[k]
    gptconf = GPTConfig(**model_args)
    model = GPT(gptconf)
    state_dict = checkpoint["model"]
    unwanted_prefix = "_orig_mod."
    for k, v in list(state_dict.items()):
        if k.startswith(unwanted_prefix):
            state_dict[k[len(unwanted_prefix) :]] = state_dict.pop(k)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"Initialized new parameters (strict=False): {missing}")
    iter_num = 0
    best_val_loss = checkpoint.get("best_val_loss", 1e9)
else:
    raise ValueError(f"Unknown init_from: {init_from}")

model.to(device_type)
scaler = torch.amp.GradScaler("cuda", enabled=(dtype == "float16" and device_type == "cuda"))
optimizer = model.configure_optimizers(weight_decay, learning_rate, (beta1, beta2), device_type)

raw_model = model
if compile and device_type == "cuda":
    print("Compiling the model with torch.compile...")
    model = torch.compile(model)


def compute_step_loss(X, Y, B, M):
    if not is_arm_c:
        _, loss = model(X, Y, board_vec=B, loss_mask=M)
        return loss

    # Arm C: unassisted student (board_vec=None) + optional EDGE reverse-KL from privileged teacher
    logits_s, ce_loss = model(X, Y, board_vec=None, loss_mask=M)
    if distill_alpha > 0.0 and B is not None:
        with torch.no_grad():
            logits_t, _ = model(X, Y, board_vec=B, loss_mask=None)
        # Align teacher logits (prepended board token at pos 0) with student logits
        t_logits = logits_t[:, 1 : 1 + logits_s.size(1), :]
        log_p_s = F.log_softmax(logits_s, dim=-1)
        p_s = log_p_s.exp()
        log_p_t = F.log_softmax(t_logits, dim=-1)
        kl_tok = (p_s * (log_p_s - log_p_t)).sum(dim=-1)
        valid = (Y != -1).to(dtype=kl_tok.dtype)
        if M is not None:
            valid = valid * M.to(dtype=kl_tok.dtype)
        kl_loss = (kl_tok * valid).sum() / valid.sum().clamp_min(1.0)
        return ce_loss + distill_alpha * kl_loss
    return ce_loss


@torch.no_grad()
def estimate_loss():
    out = {}
    model.eval()
    for split in ["train", "val"]:
        losses = torch.zeros(eval_iters)
        for k in range(eval_iters):
            X, Y, B, M = get_batch(split)
            b_eval = None if is_arm_c else B
            with ctx:
                _, loss = model(X, Y, board_vec=b_eval, loss_mask=M)
            losses[k] = loss.item()
        out[split] = losses.mean().item()
    model.train()
    return out


def get_lr(it):
    if it < warmup_iters:
        return learning_rate * (it + 1) / (warmup_iters + 1)
    if it > lr_decay_iters:
        return min_lr
    decay_ratio = (it - warmup_iters) / max(1, lr_decay_iters - warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * decay_ratio))
    return min_lr + coeff * (learning_rate - min_lr)


def save_checkpoint(val_loss):
    ckpt = {
        "model": raw_model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "model_args": model_args,
        "iter_num": iter_num,
        "best_val_loss": best_val_loss,
    }
    torch.save(ckpt, os.path.join(out_dir, "ckpt.pt"))
    st_dict = {
        k: v.detach().cpu().contiguous()
        for k, v in raw_model.state_dict().items()
        if k != "lm_head.weight"
    }
    save_safetensors(st_dict, os.path.join(out_dir, "model.safetensors"))


X, Y, B, M = get_batch("train")
t0 = time.time()

while iter_num < max_iters:
    lr = get_lr(iter_num) if decay_lr else learning_rate
    for param_group in optimizer.param_groups:
        param_group["lr"] = lr

    if iter_num % eval_interval == 0:
        losses = estimate_loss()
        print(
            f"step {iter_num}: train loss {losses['train']:.4f}, val loss {losses['val']:.4f}"
        )
        if losses["val"] < best_val_loss or always_save_checkpoint:
            best_val_loss = min(best_val_loss, losses["val"])
            if iter_num > 0:
                save_checkpoint(losses["val"])

    for micro_step in range(gradient_accumulation_steps):
        with ctx:
            loss = compute_step_loss(X, Y, B, M) / gradient_accumulation_steps
        X, Y, B, M = get_batch("train")
        scaler.scale(loss).backward()

    if grad_clip != 0.0:
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    scaler.step(optimizer)
    scaler.update()
    optimizer.zero_grad(set_to_none=True)

    t1 = time.time()
    dt = t1 - t0
    t0 = t1
    if iter_num % log_interval == 0:
        lossf = loss.item() * gradient_accumulation_steps
        print(f"iter {iter_num}: loss {lossf:.4f}, time {dt*1000:.2f}ms")
    iter_num += 1

save_checkpoint(best_val_loss)
print(f"Training complete. Saved {out_dir}/ckpt.pt and {out_dir}/model.safetensors")

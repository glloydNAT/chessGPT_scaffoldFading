import torch

# Base pretraining config (Colab L4/T4 GPU)
out_dir = "out-base"
eval_interval = 250
eval_iters = 50
log_interval = 50

always_save_checkpoint = True
init_from = "scratch"

dataset = "chess"
gradient_accumulation_steps = 2
batch_size = 64
block_size = 256

# ~3.2M parameter GPT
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

device = "cuda"
dtype = "bfloat16" if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else "float16"
compile = True

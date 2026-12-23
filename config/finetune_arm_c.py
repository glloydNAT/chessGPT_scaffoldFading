import torch

# Arm C (Deferred Generalization: Scaffold Fading + Privileged-to-Unguided Distillation)
out_dir = "out-arm-c"
eval_interval = 100
eval_iters = 40
log_interval = 25

always_save_checkpoint = True
init_from = "resume"

dataset = "chess_arm_c"
gradient_accumulation_steps = 2
batch_size = 64
block_size = 256

n_layer = 6
n_head = 6
n_embd = 192
dropout = 0.1
bias = False

learning_rate = 3e-4
max_iters = 400
weight_decay = 1e-1
beta1 = 0.9
beta2 = 0.95
grad_clip = 1.0

decay_lr = True
warmup_iters = 20
lr_decay_iters = 400
min_lr = 3e-5

# EDGE-style privileged-to-unguided reverse-KL distillation weight
distill_alpha = 0.5

device = "cuda"
dtype = "bfloat16" if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else "float16"
compile = True

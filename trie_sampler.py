"""
Board encoding (832-dim binary vector) and prefix-trie constrained move sampler (v2).
Supports both single-game sampling and GPU-batched sampling across 32-64 parallel games.

v2 Fixes:
  - Adds `pad_to_full_ctx` (default False for Arm A unpadded PGN; True for Arms B & C)
    so batched inference left-pads `batch_x` to `block_size - 1` (matching `prefixes.npy`
    training positional embeddings 1:1, both when `use_board_vec=True` and during
    unassisted `use_board_vec=False` cross-evaluation).
"""

import numpy as np
import torch
import torch.nn.functional as F

try:
    import chess
except ImportError:
    chess = None

if chess is not None:
    PIECE_OFFSET = {
        (chess.PAWN, chess.WHITE): 1,
        (chess.KNIGHT, chess.WHITE): 2,
        (chess.BISHOP, chess.WHITE): 3,
        (chess.ROOK, chess.WHITE): 4,
        (chess.QUEEN, chess.WHITE): 5,
        (chess.KING, chess.WHITE): 6,
        (chess.PAWN, chess.BLACK): 7,
        (chess.KNIGHT, chess.BLACK): 8,
        (chess.BISHOP, chess.BLACK): 9,
        (chess.ROOK, chess.BLACK): 10,
        (chess.QUEEN, chess.BLACK): 11,
        (chess.KING, chess.BLACK): 12,
    }
else:
    PIECE_OFFSET = {}


def board_to_array(board) -> np.ndarray:
    """Encodes a chess.Board into a (832,) float32 binary vector."""
    vec = np.zeros(832, dtype=np.float32)
    for sq in range(64):
        piece = board.piece_at(sq)
        cls = 0 if piece is None else PIECE_OFFSET[(piece.piece_type, piece.color)]
        vec[sq * 13 + cls] = 1.0
    return vec


def board_to_tensor(board, device="cpu") -> torch.Tensor:
    """Encodes a chess.Board into a (1, 832) float32 tensor."""
    return torch.from_numpy(board_to_array(board)).unsqueeze(0).to(device)


class MoveTrie:
    """Character-level prefix trie over legal SAN moves (terminated by space ' ')."""

    def __init__(self, legal_sans, stoi):
        self.root = {}
        self.stoi = stoi
        self.san_to_move = {}
        for san, move in legal_sans:
            self.san_to_move[san] = move
            node = self.root
            for ch in san + " ":
                tid = stoi.get(ch)
                if tid is None:
                    continue
                if tid not in node:
                    node[tid] = {}
                node = node[tid]
            node["__end__"] = san

    def allowed_tokens(self, prefix_ids):
        node = self.root
        for tid in prefix_ids:
            if tid not in node:
                return []
            node = node[tid]
        return [k for k in node.keys() if k != "__end__"]

    def is_complete(self, prefix_ids):
        node = self.root
        for tid in prefix_ids:
            if tid not in node:
                return None
            node = node[tid]
        return node.get("__end__", None)


def _encode_prompt_window(prompt_str, stoi, max_ctx):
    ids = [stoi[c] for c in prompt_str if c in stoi]
    if len(ids) > max_ctx:
        ids = ids[-max_ctx:]
    return ids


@torch.no_grad()
def predict_move_constrained(
    model,
    board,
    prompt_str,
    stoi,
    itos,
    board_vec=None,
    temperature=1.0,
    pad_to_full_ctx=False,
    device="cuda",
):
    """Single-board prefix-trie constrained move prediction."""
    legal_sans = [(board.san(m), m) for m in board.legal_moves]
    trie = MoveTrie(legal_sans, stoi)
    block_size = model.config.block_size
    max_ctx = block_size - 1 if (board_vec is not None or pad_to_full_ctx) else block_size
    ctx_ids = _encode_prompt_window(prompt_str, stoi, max_ctx)
    if board_vec is not None:
        board_vec = board_vec.to(device)
    space_id = stoi[" "]

    generated_ids = []
    for _ in range(12):  # Max SAN length
        allowed = trie.allowed_tokens(generated_ids)
        if not allowed:
            break
        cur_ids = (ctx_ids + generated_ids)[-max_ctx:]
        if pad_to_full_ctx and len(cur_ids) < max_ctx:
            padded = [space_id] * (max_ctx - len(cur_ids)) + cur_ids
            x = torch.tensor([padded], dtype=torch.long, device=device)
        else:
            x = torch.tensor([cur_ids], dtype=torch.long, device=device)
        logits, _ = model(x, board_vec=board_vec)
        next_logits = logits[0, -1, :]

        mask = torch.full_like(next_logits, float("-inf"))
        mask[allowed] = next_logits[allowed]
        if temperature <= 0.0:
            next_id = int(torch.argmax(mask).item())
        else:
            probs = F.softmax(mask / temperature, dim=-1)
            next_id = int(torch.multinomial(probs, num_samples=1).item())

        generated_ids.append(next_id)
        san = trie.is_complete(generated_ids)
        if san is not None:
            return trie.san_to_move[san]

    # Fallback: return first legal move if trie somehow didn't terminate
    return legal_sans[0][1]


@torch.no_grad()
def predict_moves_batched(
    model,
    boards,
    prompt_strs,
    stoi,
    itos,
    use_board_vec=True,
    use_trie=True,
    temperature=1.0,
    pad_to_full_ctx=None,
    device="cuda",
):
    """
    Batched GPU move prediction across N active games in parallel.
    Returns a list of (san_or_raw_str, chess.Move_or_None) per game.

    If `pad_to_full_ctx` is True (or None and `use_board_vec=True`), always left-pads
    `batch_x` to `block_size - 1` so positional indices match `prefixes.npy` shards 1:1.
    """
    n = len(boards)
    if n == 0:
        return []

    if pad_to_full_ctx is None:
        pad_to_full_ctx = bool(use_board_vec)

    block_size = model.config.block_size
    max_ctx = block_size - 1 if (use_board_vec or pad_to_full_ctx) else block_size
    space_id = stoi[" "]

    tries = []
    if use_trie:
        for b in boards:
            legal_sans = [(b.san(m), m) for m in b.legal_moves]
            tries.append(MoveTrie(legal_sans, stoi))

    board_tensor = None
    if use_board_vec:
        arr = np.stack([board_to_array(b) for b in boards], axis=0)
        board_tensor = torch.from_numpy(arr).to(device=device, non_blocking=True)

    contexts = [_encode_prompt_window(p, stoi, max_ctx) for p in prompt_strs]
    gen_ids = [[] for _ in range(n)]
    done = [False] * n
    results = [None] * n

    for _ in range(12):
        active_indices = [i for i in range(n) if not done[i]]
        if not active_indices:
            break

        seqs = [(contexts[i] + gen_ids[i])[-max_ctx:] for i in active_indices]
        target_len = max_ctx if pad_to_full_ctx else max(len(s) for s in seqs)
        batch_x = torch.full((len(active_indices), target_len), space_id, dtype=torch.long, device=device)
        # Left-pad so the last token is always at index -1
        for row_idx, s in enumerate(seqs):
            batch_x[row_idx, target_len - len(s) :] = torch.tensor(s, dtype=torch.long, device=device)

        b_sub = board_tensor[active_indices] if board_tensor is not None else None
        logits, _ = model(batch_x, board_vec=b_sub)
        next_logits = logits[:, -1, :]  # (B_act, V)

        for row_idx, g_idx in enumerate(active_indices):
            row_logits = next_logits[row_idx]
            if use_trie:
                allowed = tries[g_idx].allowed_tokens(gen_ids[g_idx])
                if not allowed:
                    done[g_idx] = True
                    continue
                masked = torch.full_like(row_logits, float("-inf"))
                masked[allowed] = row_logits[allowed]
                row_logits = masked

            if temperature <= 0.0:
                next_id = int(torch.argmax(row_logits).item())
            else:
                probs = F.softmax(row_logits / temperature, dim=-1)
                next_id = int(torch.multinomial(probs, num_samples=1).item())

            gen_ids[g_idx].append(next_id)
            if use_trie:
                san = tries[g_idx].is_complete(gen_ids[g_idx])
                if san is not None:
                    results[g_idx] = (san, tries[g_idx].san_to_move[san])
                    done[g_idx] = True
            else:
                if next_id == space_id or itos.get(next_id) == "\n":
                    raw_san = "".join(itos[tid] for tid in gen_ids[g_idx]).strip()
                    try:
                        mv = boards[g_idx].parse_san(raw_san)
                        results[g_idx] = (raw_san, mv)
                    except Exception:
                        results[g_idx] = (raw_san, None)
                    done[g_idx] = True

    for i in range(n):
        if results[i] is None:
            raw_san = "".join(itos[tid] for tid in gen_ids[i]).strip()
            results[i] = (raw_san, None)
    return results

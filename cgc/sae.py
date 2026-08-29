"""
cgc/sae.py
----------
TopK Sparse Autoencoder (SAE) for CGC v1 experiments.

Architecture (Gao et al., 2024 — "Scaling and Evaluating Sparse Autoencoders"):
  Encoder: Linear(input_dim → dict_size) → TopK activation
  Decoder: Linear(dict_size → input_dim), columns kept unit-normalized

Hyperparameters used in CGC v1 (GPT-2 Medium experiments):
  input_dim = 64   (attention head dimension: n_embd / n_heads = 1024 / 16)
  dict_size = 512  (8× expansion: 64 × 8)
  k         = 25   (≈5% of dict_size active per token)
  lr        = 2e-4
  epochs    = 5
  batch_sz  = 512  tokens per gradient step

Note: Original experiments were run without a fixed random seed.
Rerunning with SEED=42 (set in every script) produces approximately
equivalent results — same statistical patterns, not bit-for-bit identical.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam

# ── Hyperparameters ───────────────────────────────────────────────────────────

DICT_MULT  = 8       # dict_size = input_dim × DICT_MULT
K_FRAC     = 0.05    # k = int(dict_size × K_FRAC)
LR         = 2e-4
EPOCHS     = 5
BATCH_SIZE = 512


class TopKSAE(nn.Module):
    """
    TopK Sparse Autoencoder.

    Activation function: TopK — only the k largest pre-activation values
    are kept (after ReLU); all others are set to zero.
    This enforces exact sparsity of k active features per token.

    Decoder columns are constrained to unit norm via normalization after
    each optimizer step, following standard SAE training practice.
    """

    def __init__(self, input_dim: int, dict_size: int, k: int):
        super().__init__()
        self.input_dim = input_dim
        self.dict_size = dict_size
        self.k = k

        self.encoder = nn.Linear(input_dim, dict_size, bias=True)
        self.decoder = nn.Linear(dict_size, input_dim, bias=True)

        # Initialize decoder with orthonormal columns
        nn.init.orthogonal_(self.decoder.weight)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """
        Encode input activations to sparse feature activations.

        Args:
            x: (batch, input_dim)

        Returns:
            acts: (batch, dict_size) — at most k nonzero values per row
        """
        pre_acts = self.encoder(x)                          # (batch, dict_size)
        topk_vals, topk_idx = torch.topk(pre_acts, self.k, dim=-1)
        acts = torch.zeros_like(pre_acts)
        acts.scatter_(-1, topk_idx, F.relu(topk_vals))     # zero negatives
        return acts

    def forward(self, x: torch.Tensor):
        acts  = self.encode(x)
        recon = self.decoder(acts)
        return recon, acts

    def normalize_decoder(self):
        """Project decoder columns back to unit norm. Call after every optimizer step."""
        with torch.no_grad():
            norms = self.decoder.weight.norm(dim=0, keepdim=True)
            self.decoder.weight.div_(norms.clamp(min=1e-8))


def train_sae(
    activations: torch.Tensor,
    input_dim:   int,
    dict_mult:   int  = DICT_MULT,
    k_frac:      float = K_FRAC,
    lr:          float = LR,
    epochs:      int   = EPOCHS,
    batch_size:  int   = BATCH_SIZE,
    device:      torch.device = None,
) -> torch.Tensor:
    """
    Train a TopK SAE and return its feature activation matrix.

    Args:
        activations: (N_tokens, input_dim) on CPU — head activation data
        input_dim:   64 for GPT-2 Medium attention heads
        dict_mult:   dictionary expansion factor (default: 8)
        k_frac:      fraction of dict_size active per token (default: 0.05)
        lr:          Adam learning rate
        epochs:      training epochs over full activation set
        batch_size:  tokens per gradient step
        device:      GPU device for training

    Returns:
        feature_acts: (N_tokens, dict_size) — sparse feature activations (on CPU)
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    dict_size = input_dim * dict_mult
    k         = max(1, int(dict_size * k_frac))

    sae  = TopKSAE(input_dim, dict_size, k).to(device)
    opt  = Adam(sae.parameters(), lr=lr)
    data = activations.float().to(device)
    N    = data.shape[0]

    sae.train()
    for _ in range(epochs):
        perm = torch.randperm(N, device=device)
        for start in range(0, N, batch_size):
            idx   = perm[start:start + batch_size]
            batch = data[idx]
            recon, acts = sae(batch)
            loss = F.mse_loss(recon, batch)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sae.normalize_decoder()

    # Collect feature activations over full dataset
    sae.eval()
    all_acts = []
    with torch.no_grad():
        for start in range(0, N, batch_size):
            batch = data[start:start + batch_size]
            _, acts = sae(batch)
            all_acts.append(acts.cpu())

    return torch.cat(all_acts, dim=0)  # (N_tokens, dict_size) on CPU

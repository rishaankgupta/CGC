"""
cgc/compress.py
---------------
Budget allocation and compression for CGC v1 (GPT-2 Medium).

Compression target:
  Attention output projection: model.transformer.h[l].attn.c_proj.weight
  Shape: (n_embd=1024, n_embd=1024)
  Head h occupies columns [h*HEAD_DIM : (h+1)*HEAD_DIM] = columns [h*64 : (h+1)*64]

Wanda importance (Sun et al., 2024):
  For each weight w_ij in the output projection:
    I_ij = |w_ij| × ||X_j||_RMS
  where X_j is the j-th input channel of the output projection
  (i.e., the j-th dimension of the concatenated head outputs),
  and ||X_j||_RMS = sqrt( (1/T) × sum_t X_{t,j}^2 ) is the
  root-mean-square norm across all calibration tokens T.

  Per-head importance is the mean of per-weight importances for that
  head's column slice of the weight matrix.

CGC-L allocation (Section 4.3 of paper):
  Retention ratio for head (l, h) is proportional to its capability
  density, bounded by a concave ceiling and normalized to meet the
  global retention target.

Magnitude pruning:
  Within each head's weight slice, the lowest-|w| weights are zeroed
  until the target sparsity is reached.
"""

import torch
import numpy as np
import copy

from cgc.density import CapabilityDensityMap, N_LAYERS, N_HEADS, HEAD_DIM

# ── Constants ─────────────────────────────────────────────────────────────────

RHO_MIN = 0.05   # minimum retention ratio
RHO_MAX = 0.95   # maximum retention ratio
GAMMA   = 2.0    # concave transfer exponent (same as density formula)
ALPHA   = 1 / 3


# ── Wanda importance — two implementations ───────────────────────────────────
#
# PAPER MODE  (--wanda_mode paper):
#   compute_wanda_importance_paper()
#   Per-head approximation used during the initial v1 experiment.
#   Intended to reproduce the conditions of the original paper experiment.
#   Results may differ from the paper's reported ρ = -0.054 due to
#   stochastic SAE training (non-fixed seed in original run).
#
# REAL MODE   (--wanda_mode real):
#   compute_wanda_importance_real()
#   Correct per-weight Wanda criterion (Sun et al., 2024).
#   Recommended for future work building on CGC.
#   Results may differ from the paper's reported ρ value.


def compute_wanda_importance_paper(
    model,
    head_acts: dict,
) -> np.ndarray:
    """
    Per-head Wanda importance approximation used in the CGC v1 paper experiment.

    Computes a head-level proxy for Wanda importance using stored head
    output activations (already collected during density map computation):

        importance[l][h] = ||W_h||_F × mean(||act_h||_2)

    where W_h is the head's output projection slice (columns
    h*HEAD_DIM : (h+1)*HEAD_DIM of c_proj.weight) and act_h are the
    stored head output activations from the calibration forward pass.

    This approximation uses head outputs (post-attention, pre-projection)
    rather than the per-channel norms of the projection input, which is
    what the strict Wanda criterion requires. It was used in the original
    experiment because those activations were already stored from the
    density map computation step, avoiding an additional forward pass.

    Args:
        model:     GPT2LMHeadModel
        head_acts: dict[layer][head] -> Tensor (N_tokens, HEAD_DIM)
                   stored from collect_head_activations()

    Returns:
        importance: np.ndarray (N_LAYERS, N_HEADS)
    """
    importance = np.zeros((N_LAYERS, N_HEADS))

    for l in range(N_LAYERS):
        W = model.transformer.h[l].attn.c_proj.weight.data.float().cpu().numpy()

        for h in range(N_HEADS):
            start = h * HEAD_DIM
            end   = (h + 1) * HEAD_DIM
            W_h   = W[:, start:end]                         # (n_embd, HEAD_DIM)

            w_norm   = float(np.linalg.norm(W_h, 'fro'))
            acts_h   = head_acts[l][h].float().numpy()      # (N_tokens, HEAD_DIM)
            act_norm = float(np.linalg.norm(acts_h, axis=1).mean())

            importance[l][h] = w_norm * act_norm

    return importance


def compute_wanda_importance_real(
    model,
    calibration_data: torch.Tensor,
    device: torch.device,
    batch_size: int = 8,
) -> np.ndarray:
    """
    Compute per-head Wanda importance scores.

    Implements the Wanda criterion (Sun et al., 2024) at head granularity.

    For each weight w_ij in the output projection of head h:
        I_ij = |w_ij| × ||X_j||_RMS
    where X_j is the j-th input channel of the output projection
    and ||X_j||_RMS is its root-mean-square norm across calibration tokens.

    Per-head importance = mean(I_ij) over all weights in that head's slice.

    Implementation:
      1. Hook the INPUT to each layer's c_proj (output projection).
      2. Accumulate sum of squared activations per channel across all tokens.
      3. Compute RMS norms: sqrt(sum_sq / n_tokens).
      4. Multiply weight magnitudes by channel RMS norms.
      5. Average over each head's weight slice.

    Args:
        model:            GPT2LMHeadModel
        calibration_data: (N_seqs, seq_len) token ids on device
        device:           GPU device
        batch_size:       sequences per forward pass

    Returns:
        importance: np.ndarray (N_LAYERS, N_HEADS)
    """
    model.eval()
    N_seqs   = calibration_data.shape[0]
    n_embd   = model.config.n_embd  # 1024 for GPT-2 Medium

    # Accumulators: sum of squared activations per input channel, per layer
    sum_sq  = {l: torch.zeros(n_embd, device="cpu") for l in range(N_LAYERS)}
    n_tok   = {l: 0 for l in range(N_LAYERS)}

    def make_hook(layer_idx: int):
        def hook_fn(module, inp, output):
            # inp[0]: (batch, seq_len, n_embd) — input to c_proj
            x = inp[0].detach().float().cpu()
            x_flat = x.reshape(-1, n_embd)              # (batch*seq_len, n_embd)
            sum_sq[layer_idx]  += (x_flat ** 2).sum(dim=0)
            n_tok[layer_idx]   += x_flat.shape[0]
        return hook_fn

    # Hook the INPUT to c_proj (output projection) in each layer
    hooks = [
        model.transformer.h[l].attn.c_proj.register_forward_hook(make_hook(l))
        for l in range(N_LAYERS)
    ]

    with torch.no_grad():
        for i in range(0, N_seqs, batch_size):
            batch = calibration_data[i:i + batch_size].to(device)
            _ = model(batch)

    for h in hooks:
        h.remove()

    # Compute per-head Wanda importance
    importance = np.zeros((N_LAYERS, N_HEADS))

    for l in range(N_LAYERS):
        # RMS norm per input channel: sqrt(E[x_j^2])
        rms_norms = (sum_sq[l] / n_tok[l]).sqrt().numpy()  # (n_embd,)

        # Output projection weights: (n_embd, n_embd)
        W = model.transformer.h[l].attn.c_proj.weight.data.float().cpu().numpy()

        for h in range(N_HEADS):
            start = h * HEAD_DIM
            end   = (h + 1) * HEAD_DIM

            W_h        = W[:, start:end]           # (n_embd, HEAD_DIM)
            rms_h      = rms_norms[start:end]      # (HEAD_DIM,)

            # Per-weight importance: |w_ij| × rms_norm_j
            # Broadcasting: rms_h applied across rows
            importance_matrix = np.abs(W_h) * rms_h[np.newaxis, :]  # (n_embd, HEAD_DIM)
            importance[l][h]  = importance_matrix.mean()

    return importance


# ── Budget allocation ─────────────────────────────────────────────────────────

def cgc_allocate_budget(
    density_map: CapabilityDensityMap,
    target_retention: float,
    rho_min: float = RHO_MIN,
    rho_max: float = RHO_MAX,
) -> np.ndarray:
    """
    CGC-L: density-proportional budget allocation (Section 4.3 of paper).

    High-density heads receive higher retention (protected from compression).
    Low-density heads receive lower retention (compressed more aggressively).
    Global constraint: mean(retention) ≈ target_retention.

    Args:
        density_map:      CapabilityDensityMap from compute_density_map()
        target_retention: Global fraction of weights to keep [0, 1]
        rho_min:          Safety floor (default: 0.05)
        rho_max:          Safety ceiling (default: 0.95)

    Returns:
        retention_ratios: np.ndarray (N_LAYERS, N_HEADS)
    """
    assert 0 < target_retention < 1, "target_retention must be in (0, 1)"

    delta = density_map.density   # (N_LAYERS, N_HEADS)

    # Density-induced budget ceilings via concave transfer phi(x) = x^(1/gamma)
    ceilings = rho_min + (rho_max - rho_min) * (delta ** (1.0 / GAMMA))

    # Density-relative weights: w_c = delta_c / mean_delta
    mean_delta = delta.mean()
    if mean_delta < 1e-8:
        return np.full((N_LAYERS, N_HEADS), target_retention)
    weights = delta / mean_delta

    # Proportional allocation, normalized to global target
    retention = target_retention * weights / weights.mean()

    # Apply safety bounds
    retention = np.clip(retention, rho_min, rho_max)

    # Apply density-induced ceilings
    retention = np.minimum(retention, ceilings)

    # Re-normalize to meet global target exactly
    current_mean = retention.mean()
    if abs(current_mean - target_retention) > 1e-4:
        retention = np.clip(
            retention * (target_retention / current_mean),
            rho_min, rho_max,
        )

    return retention


def uniform_allocate_budget(target_retention: float) -> np.ndarray:
    """Uniform baseline: same retention for all 384 heads."""
    return np.full((N_LAYERS, N_HEADS), target_retention)


# ── Compression (magnitude pruning) ──────────────────────────────────────────

def apply_compression(
    model,
    retention_ratios: np.ndarray,
    inplace: bool = False,
) -> object:
    """
    Apply unstructured magnitude pruning to attention output projections.

    For each head (l, h), zeros out the (1 - retention_ratios[l][h])
    fraction of weights with smallest absolute value in that head's
    column slice of the output projection matrix.

    Args:
        model:            GPT2LMHeadModel
        retention_ratios: np.ndarray (N_LAYERS, N_HEADS) — fraction to keep
        inplace:          Modify model in place (default: deep copy first)

    Returns:
        Compressed model (original model unchanged if inplace=False)
    """
    assert retention_ratios.shape == (N_LAYERS, N_HEADS)

    compressed = model if inplace else copy.deepcopy(model)
    compressed.eval()

    for l in range(N_LAYERS):
        W = compressed.transformer.h[l].attn.c_proj.weight.data

        for h in range(N_HEADS):
            sparsity = 1.0 - float(retention_ratios[l][h])
            if sparsity <= 0:
                continue

            start   = h * HEAD_DIM
            end     = (h + 1) * HEAD_DIM
            W_slice = W[:, start:end]      # (n_embd, HEAD_DIM)

            n_prune = int(W_slice.numel() * sparsity)
            if n_prune == 0:
                continue

            # Find threshold: keep weights with |w| >= threshold
            threshold = torch.kthvalue(W_slice.abs().flatten(), n_prune).values
            mask      = W_slice.abs() >= threshold
            W[:, start:end] = W_slice * mask

    return compressed

"""
cgc/density.py
--------------
Computes capability density maps for GPT-2 Medium (24 layers × 16 heads).

Three sub-measures per attention head (Definitions 1-3 of CGC paper):

  beta : Feature breadth
         Fraction of SAE dictionary features that activate on ≥ tau_min
         fraction of calibration tokens. Measures how many distinct
         functional concepts the component encodes.

  H    : Shannon entropy of the feature activation frequency distribution.
         Measures how evenly the active features are used. Maximum entropy
         means all features activate equally; minimum means one dominates.

  psi  : Cross-sequence Jaccard consistency.
         Average Jaccard similarity between active feature sets from
         the first and second half of calibration sequences. Measures
         how consistently the same features activate across diverse inputs.

Capability density (Definition 4):
  delta = phi(beta_norm)^(1/3) * phi(H_norm)^(1/3) * phi(psi)^(1/3)
  where phi(x) = x^(1/gamma) = x^0.5  [concave transfer, gamma=2]

GPT-2 Medium architecture constants:
  N_LAYERS = 24
  N_HEADS  = 16
  HEAD_DIM = 64   (n_embd=1024 / n_heads=16)

Note on reproducibility:
  SAE training involves stochastic weight initialization and mini-batch
  permutation. Results are approximately reproducible when using a fixed
  seed (SEED=42 set in all scripts), but will differ slightly from the
  original experiment which was run without a fixed seed.
"""

import torch
import numpy as np
from dataclasses import dataclass
from scipy.stats import entropy as scipy_entropy
from tqdm import tqdm
from typing import Tuple

from cgc.sae import train_sae, DICT_MULT, K_FRAC

# ── Architecture constants ────────────────────────────────────────────────────

N_LAYERS  = 24
N_HEADS   = 16
HEAD_DIM  = 64
DICT_SIZE = HEAD_DIM * DICT_MULT   # 512

# ── Density hyperparameters ───────────────────────────────────────────────────

TAU_MIN = 1e-3    # min activation frequency for beta
ALPHA   = 1 / 3  # equal weight for all three sub-measures
GAMMA   = 2.0     # concave transfer: phi(x) = x ^ (1/GAMMA)
N_PAIRS = 500     # token pairs for psi (Jaccard consistency)


# ── Data class ────────────────────────────────────────────────────────────────

@dataclass
class CapabilityDensityMap:
    """
    Per-head capability density and sub-measures for GPT-2 Medium.
    All arrays: shape (N_LAYERS=24, N_HEADS=16).
    """
    density:   np.ndarray   # final delta values
    beta_norm: np.ndarray   # normalized feature breadth
    H_norm:    np.ndarray   # normalized Shannon entropy
    psi:       np.ndarray   # cross-sequence Jaccard consistency
    n_layers:  int = N_LAYERS
    n_heads:   int = N_HEADS

    def save(self, path: str) -> None:
        np.savez(path,
                 density=self.density,
                 beta_norm=self.beta_norm,
                 H_norm=self.H_norm,
                 psi=self.psi)
        print(f"Density map saved: {path}")

    @classmethod
    def load(cls, path: str) -> "CapabilityDensityMap":
        d = np.load(path)
        return cls(density=d["density"], beta_norm=d["beta_norm"],
                   H_norm=d["H_norm"], psi=d["psi"])

    def summary(self) -> str:
        d = self.density
        return (
            f"Capability Density Map — GPT-2 Medium "
            f"({self.n_layers} layers × {self.n_heads} heads)\n"
            f"  Mean:  {d.mean():.4f}\n"
            f"  Max:   {d.max():.4f}  "
            f"(Layer {d.max(1).argmax()}, "
            f"Head {d.argmax(1)[d.max(1).argmax()]})\n"
            f"  Min:   {d.min():.4f}"
        )


# ── Activation collection ─────────────────────────────────────────────────────

def collect_head_activations(
    model,
    calibration_data: torch.Tensor,
    device: torch.device,
    batch_size: int = 8,
) -> dict:
    """
    Collect per-head attention output activations for all 384 heads.

    Hooks on each attention module (model.h[l].attn), captures the
    attention output (pre-output-projection), and splits by head index.

    GPT-2 attention hook returns a tuple; output[0] is the attention
    output of shape (batch, seq_len, n_embd). We reshape to
    (batch, seq_len, n_heads, head_dim) and split by head.

    Args:
        model:            GPT2Model (not LM head version)
        calibration_data: (N_seqs, seq_len) token ids on device
        device:           GPU device
        batch_size:       sequences per forward pass

    Returns:
        head_acts: dict[layer][head] -> Tensor (N_tokens, HEAD_DIM) on CPU
    """
    model.eval()
    N_seqs = calibration_data.shape[0]

    storage = {l: {h: [] for h in range(N_HEADS)} for l in range(N_LAYERS)}

    def make_hook(layer_idx: int):
        def hook_fn(module, inp):
            # inp[0]: (batch, seq_len, n_embd) — pre-projection head outputs
            # This is the concatenated per-head output BEFORE c_proj mixes them
            out = inp[0].detach().cpu()
            b, s, _ = out.shape
            acts = out.reshape(b, s, N_HEADS, HEAD_DIM)
            for h in range(N_HEADS):
                storage[layer_idx][h].append(
                    acts[:, :, h, :].reshape(-1, HEAD_DIM)
                )
        return hook_fn

    hooks = [
        model.h[l].attn.c_proj.register_forward_pre_hook(make_hook(l))
        for l in range(N_LAYERS)
    ]

    print(f"Collecting activations ({N_seqs} sequences × "
          f"{calibration_data.shape[1]} tokens)...")
    with torch.no_grad():
        for i in range(0, N_seqs, batch_size):
            batch = calibration_data[i:i + batch_size]
            _ = model(batch)
            if (i // batch_size) % 4 == 0:
                print(f"  {min(i + batch_size, N_seqs)}/{N_seqs} sequences")

    for h in hooks:
        h.remove()

    head_acts = {
        l: {h: torch.cat(storage[l][h], dim=0) for h in range(N_HEADS)}
        for l in range(N_LAYERS)
    }
    n_tok = head_acts[0][0].shape[0]
    print(f"Done. {n_tok:,} tokens × {HEAD_DIM} dims per head.")
    return head_acts


# ── Density computation ───────────────────────────────────────────────────────

def compute_density_map(
    head_acts: dict,
    device: torch.device,
    seq_len: int = 512,
    n_pairs: int = N_PAIRS,
    tau_min: float = TAU_MIN,
) -> Tuple[CapabilityDensityMap, dict]:
    """
    Train one SAE per attention head and compute per-head capability density.

    Args:
        head_acts: dict[layer][head] -> (N_tokens, HEAD_DIM) on CPU
        device:    GPU device for SAE training
        seq_len:   tokens per calibration sequence (512)
        n_pairs:   token pairs for Jaccard consistency (psi)
        tau_min:   minimum activation frequency for beta

    Returns:
        density_map:  CapabilityDensityMap
        feature_acts: dict[layer][head] -> (N_tokens, DICT_SIZE) on CPU
    """
    N_tokens = head_acts[0][0].shape[0]
    n_seqs   = N_tokens // seq_len
    half     = seq_len // 2

    # Build index arrays from actual collected tokens
    first_half  = np.concatenate([
        np.arange(s * seq_len, s * seq_len + half)
        for s in range(n_seqs)
    ])
    second_half = np.concatenate([
        np.arange(s * seq_len + half, (s + 1) * seq_len)
        for s in range(n_seqs)
    ])

    density_arr = np.zeros((N_LAYERS, N_HEADS))
    beta_arr    = np.zeros((N_LAYERS, N_HEADS))
    H_arr       = np.zeros((N_LAYERS, N_HEADS))
    psi_arr     = np.zeros((N_LAYERS, N_HEADS))
    feat_acts   = {}

    rng   = np.random.default_rng(seed=42)
    total = N_LAYERS * N_HEADS
    done  = 0

    print(f"\nTraining {total} SAEs and computing capability density...")
    print(f"Config: input={HEAD_DIM}, dict={DICT_SIZE}, "
          f"k={max(1, int(DICT_SIZE * K_FRAC))}, epochs=5\n")

    for l in range(N_LAYERS):
        feat_acts[l] = {}
        for h in range(N_HEADS):

            # ── Train SAE + get feature activations ───────────────────────
            f_acts = train_sae(head_acts[l][h], HEAD_DIM, device=device)
            feat_acts[l][h] = f_acts
            binary = (f_acts.numpy() > 0).astype(np.float32)

            # ── Beta: feature breadth ──────────────────────────────────────
            freq      = binary.mean(axis=0)               # (DICT_SIZE,)
            beta_norm = float((freq >= tau_min).sum()) / DICT_SIZE

            # ── H: Shannon entropy ─────────────────────────────────────────
            freq_p = freq + 1e-12
            freq_p = freq_p / freq_p.sum()
            H_norm = float(scipy_entropy(freq_p, base=np.e)) / np.log(DICT_SIZE)

            # ── Psi: cross-sequence Jaccard consistency ────────────────────
            n_sample = min(n_pairs, len(first_half), len(second_half))
            sf = rng.choice(first_half,  n_sample, replace=False)
            ss = rng.choice(second_half, n_sample, replace=False)
            f1 = binary[sf]   # (n_sample, DICT_SIZE)
            f2 = binary[ss]
            inter = (f1 * f2).sum(axis=1)
            union = ((f1 + f2) > 0).sum(axis=1).astype(np.float32)
            union = np.where(union == 0, 1.0, union)
            psi   = float((inter / union).mean())

            # ── Capability density ─────────────────────────────────────────
            delta = (
                (beta_norm ** (1.0 / GAMMA)) ** ALPHA *
                (H_norm    ** (1.0 / GAMMA)) ** ALPHA *
                (psi       ** (1.0 / GAMMA)) ** ALPHA
            )

            density_arr[l][h] = delta
            beta_arr[l][h]    = beta_norm
            H_arr[l][h]       = H_norm
            psi_arr[l][h]     = psi

            done += 1
            if done % 24 == 0:
                print(f"  [{done:3d}/{total}] L{l:02d} H{h:02d} | "
                      f"β={beta_norm:.3f}  H={H_norm:.3f}  "
                      f"ψ={psi:.4f}  δ={delta:.4f}")

    dm = CapabilityDensityMap(
        density=density_arr,
        beta_norm=beta_arr,
        H_norm=H_arr,
        psi=psi_arr,
    )
    print("\n" + dm.summary())
    return dm, feat_acts

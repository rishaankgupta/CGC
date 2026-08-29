"""
Capability-Guided Compression (CGC) v1
---------------------------------------
GPT-2 Medium experiments.
Paper: https://arxiv.org/abs/[your-arxiv-id]
"""
from cgc.sae import TopKSAE, train_sae
from cgc.density import (
    compute_density_map,
    collect_head_activations,
    CapabilityDensityMap,
    N_LAYERS, N_HEADS, HEAD_DIM, DICT_SIZE,
)
from cgc.compress import (
    compute_wanda_importance_paper,
    compute_wanda_importance_real,
    cgc_allocate_budget,
    uniform_allocate_budget,
    apply_compression,
)
from cgc.evaluate import load_eval_data, compute_perplexity

__version__ = "1.0.0"

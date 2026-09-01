"""
cgc/evaluate.py
---------------
Perplexity computation on WikiText-103-Raw-v1 test set.

Evaluation protocol used in CGC v1 paper (Section 5.1):
  - Dataset: wikitext-103-raw-v1 test split
  - Sequences: 32 non-overlapping chunks of 512 tokens
  - No padding: chunks extracted from concatenated token stream
  - Batch size: 1 (to avoid any padding-related artifacts)
"""

import torch
from datasets import load_dataset
from typing import Optional


def load_eval_data(
    tokenizer,
    n_sequences: int = 32,
    seq_len: int = 512,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """
    Load WikiText-2 test set as clean non-overlapping token chunks.

    All tokens come from a single concatenated stream — no padding,
    no truncation artifacts. Every chunk is exactly seq_len tokens.

    Args:
        tokenizer:   GPT-2 tokenizer
        n_sequences: Number of chunks (32 in paper)
        seq_len:     Tokens per chunk (512 in paper)
        device:      Move tensor to this device if provided

    Returns:
        Tensor of shape (n_sequences, seq_len)
    """
    dataset = load_dataset(
        "Salesforce/wikitext", "wikitext-103-raw-v1", split="test"
    )
    full_text  = " ".join([
        item["text"].strip()
        for item in dataset
        if len(item["text"].strip()) > 50
    ])
    all_tokens = tokenizer.encode(full_text)

    chunks = []
    for i in range(n_sequences):
        start = i * seq_len
        end   = start + seq_len
        if end > len(all_tokens):
            raise ValueError(
                f"Not enough tokens for {n_sequences} sequences of length {seq_len}. "
                f"Available: {len(all_tokens)} tokens."
            )
        chunks.append(torch.tensor(all_tokens[start:end], dtype=torch.long))

    data = torch.stack(chunks)
    return data.to(device) if device is not None else data


def compute_perplexity(
    model,
    eval_data: torch.Tensor,
    batch_size: int = 1,
) -> float:
    """
    Compute mean perplexity over evaluation sequences.

    Uses the model's built-in causal language modeling loss.
    For causal LM, labels = input_ids (loss is computed with a 1-position
    shift internally by the transformers library).

    Args:
        model:     GPT2LMHeadModel
        eval_data: (N_seqs, seq_len) — no padding tokens
        batch_size: sequences per forward pass (1 recommended to avoid
                    any padding when seq counts are not divisible)

    Returns:
        Perplexity as a float
    """
    model.eval()
    total_loss = 0.0
    n_batches  = 0

    with torch.no_grad():
        for i in range(0, eval_data.shape[0], batch_size):
            batch   = eval_data[i:i + batch_size]
            outputs = model(batch, labels=batch)
            total_loss += outputs.loss.item()
            n_batches  += 1

    avg_loss = total_loss / n_batches
    return float(torch.exp(torch.tensor(avg_loss)).item())

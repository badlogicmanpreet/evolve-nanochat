# Evolve Nanochat: Evolution Report

## Target: Nanochat GPT Loss V2 (Advanced)

Advanced evolution with novel techniques to beat V1

Generated: 2026-01-11T12:34:58.029569
Duration: 0:29:00.508331

## Summary

| Metric | Value |
|--------|-------|
| Final Score | 1.5910 |
| Iterations | 60 |
| Initial Program | `output/nanochat-loss/best_evolved.py` |
| Evaluator | `src/evaluators/nanochat_loss_evaluator_v2.py` |

## Evolution Goals

1. **Performance**: Optimize for training and inference speed
2. **Architecture**: Modern PyTorch patterns (RoPE, GQA, RMSNorm)
3. **Code Quality**: Clean, modular, well-documented code
4. **Correctness**: Maintain numerical equivalence

## Best Evolved Program

```python
"""
GPT model (rewrite, a lot simpler)
Notable features:
- rotary embeddings (and no positional embeddings)
- QK norm
- untied weights for token embedding and lm_head
- relu^2 activation in MLP
- norm after token embedding
- no learnable params in rmsnorm
- no bias in linear layers
- Group-Query Attention (GQA) support for more efficient inference
"""

import math
from functools import partial
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from nanochat.common import get_dist_info, print0
from nanochat.muon import Muon, DistMuon
from nanochat.adamw import DistAdamW

@dataclass
class GPTConfig:
    sequence_len: int = 1024
    vocab_size: int = 50304
    n_layer: int = 12
    n_head: int = 6 # number of query heads
    n_kv_head: int = 6 # number of key/value heads (GQA)
    n_embd: int = 768


def norm(x):
    # Purely functional rmsnorm with no learnable params
    return F.rms_norm(x, (x.size(-1),))


def apply_rotary_emb(x, cos, sin):
    assert x.ndim == 4  # multihead attention
    d = x.shape[3] // 2
    x1, x2 = x[..., :d], x[..., d:] # split up last dim into two halves
    y1 = x1 * cos + x2 * sin # rotate pairs of dims
    y2 = x1 * (-sin) + x2 * cos
    return torch.cat([y1, y2], 3)

class CausalSelfAttention(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_head = config.n_head
        self.n_kv_head = config.n_kv_head
        self.n_embd = config.n_embd
        self.head_dim = self.n_embd // self.n_head
        assert self.n_embd % self.n_head == 0
        assert self.n_kv_head <= self.n_head and self.n_head % self.n_kv_head == 0
        
        # Differential attention: double the Q/K projections for two attention patterns
        self.c_q = nn.Linear(self.n_embd, 2 * self.n_head * self.head_dim, bias=False)
        self.c_k = nn.Linear(self.n_embd, 2 * self.n_kv_head * self.head_dim, bias=False)
        self.c_v = nn.Linear(self.n_embd, self.n_kv_head * self.head_dim, bias=False)
        self.c_proj = nn.Linear(self.n_embd, self.n_embd, bias=False)
        
        # Learnable lambda parameters for differential attention
        lambda_init = 0.8
        self.lambda_q1 = nn.Parameter(torch.ones(self.n_head) * lambda_init)
        self.lambda_q2 = nn.Parameter(torch.ones(self.n_head) * lambda_init)
        self.lambda_k1 = nn.Parameter(torch.ones(self.n_kv_head) * lambda_init)
        self.lambda_k2 = nn.Parameter(torch.ones(self.n_kv_head) * lambda_init)
        
        # Learnable temperature per head for better attention control
        self.temperature = nn.Parameter(torch.ones(self.n_head))

    def forward(self, x, cos_sin, kv_cache):
        B, T, C = x.size()

        # Project the input to get queries, keys, and values (double Q/K for differential attention)
        q_all = self.c_q(x).view(B, T, 2 * self.n_head, self.head_dim)
        k_all = self.c_k(x).view(B, T, 2 * self.n_kv_head, self.head_dim)
        v = self.c_v(x).view(B, T, self.n_kv_head, self.head_dim)
        
        # Split Q/K into two groups for differential attention
        q1, q2 = q_all.chunk(2, dim=2)  # Each is (B, T, n_head, head_dim)
        k1, k2 = k_all.chunk(2, dim=2)  # Each is (B, T, n_kv_head, head_dim)

        # Apply Rotary Embeddings to both Q/K pairs
        cos, sin = cos_sin
        q1, k1 = apply_rotary_emb(q1, cos, sin), apply_rotary_emb(k1, cos, sin)
        q2, k2 = apply_rotary_emb(q2, cos, sin), apply_rotary_emb(k2, cos, sin)
        
        # QK norm for both pairs
        q1, k1 = norm(q1), norm(k1)
        q2, k2 = norm(q2), norm(k2)
        
        # Transpose to head-first format
        q1, k1, v = q1.transpose(1, 2), k1.transpose(1, 2), v.transpose(1, 2)
        q2, k2 = q2.transpose(1, 2), k2.transpose(1, 2)

        # Apply KV cache (only to first set for simplicity)
        if kv_cache is not None:
            k1, v = kv_cache.insert_kv(self.layer_idx, k1, v)
            # For k2, we need to match the cached length
            k2_cached_len = k1.size(2) - k2.size(2)
            if k2_cached_len > 0:
                k2 = torch.cat([k2[:, :, :k2_cached_len], k2], dim=2)
        
        Tq = q1.size(2)
        Tk = k1.size(2)
        
        # Compute differential attention with learnable temperature
        base_scale = 1.0 / math.sqrt(self.head_dim)
        temp_scale = torch.sigmoid(self.temperature).view(1, -1, 1, 1)  # Per-head temperature in [0,1]
        scale = base_scale * (0.5 + temp_scale)  # Scale range [0.5, 1.5] * base_scale
        
        # First attention pattern (signal)
        attn_scores1 = torch.matmul(q1, k1.transpose(-2, -1)) * scale
        if kv_cache is None or Tq == Tk:
            causal_mask = torch.tril(torch.ones(Tq, Tk, device=q1.device, dtype=torch.bool))
            attn_scores1 = attn_scores1.masked_fill(~causal_mask, float('-inf'))
        attn1 = F.softmax(attn_scores1, dim=-1)
        
        # Second 
...
```

## Next Steps

1. Review the evolved code for correctness
2. Run tests to verify behavior
3. Benchmark performance against original
4. Compare model outputs for equivalence
5. Integrate improvements back to main codebase

## Files

- Best Program: `/Users/manpreet/git/evolve-nanochat/output/nanochat-loss-v2/best_evolved.py`
- Configuration: `config/nanochat-loss-v2.yaml`
- Evaluator: `src/evaluators/nanochat_loss_evaluator_v2.py`

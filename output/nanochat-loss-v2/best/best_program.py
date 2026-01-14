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
        
        # Second attention pattern (noise)
        attn_scores2 = torch.matmul(q2, k2.transpose(-2, -1)) * scale
        if kv_cache is None or Tq == Tk:
            attn_scores2 = attn_scores2.masked_fill(~causal_mask, float('-inf'))
        attn2 = F.softmax(attn_scores2, dim=-1)
        
        # Differential attention: λ₁ * attn1 - λ₂ * attn2
        lambda1 = torch.exp(self.lambda_q1.view(1, -1, 1, 1) * self.lambda_k1.mean())
        lambda2 = torch.exp(self.lambda_q2.view(1, -1, 1, 1) * self.lambda_k2.mean())
        
        diff_attn = lambda1 * attn1 - lambda2 * attn2
        
        # Apply to values
        y = torch.matmul(diff_attn, v)
        
        # Re-assemble and project
        y = y.transpose(1, 2).contiguous().view(B, T, -1)
        y = self.c_proj(y)
        return y


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        hidden_dim = int(4 * config.n_embd * 2 / 3)
        self.c_gate = nn.Linear(config.n_embd, hidden_dim, bias=False)
        self.c_up = nn.Linear(config.n_embd, hidden_dim, bias=False)
        self.c_proj = nn.Linear(hidden_dim, config.n_embd, bias=False)

    def forward(self, x):
        return self.c_proj(F.silu(self.c_gate(x)) * self.c_up(x))


class Block(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.attn = CausalSelfAttention(config, layer_idx)
        self.mlp = MLP(config)
        
        # Layer-position aware adaptive residual scaling
        base_scale = 1.0 / math.sqrt(config.n_layer)
        layer_pos = (layer_idx + 1) / config.n_layer  # Position in [0, 1]
        
        # Earlier layers: more conservative, later layers: more aggressive
        attn_init = base_scale * (0.8 + 0.4 * layer_pos)  # [0.8, 1.2] * base_scale
        mlp_init = base_scale * (0.9 + 0.2 * layer_pos)   # [0.9, 1.1] * base_scale
        
        self.attn_scale = nn.Parameter(torch.tensor(attn_init))
        self.mlp_scale = nn.Parameter(torch.tensor(mlp_init))

    def forward(self, x, cos_sin, kv_cache):
        # Apply residual connections with gradient clipping for stability
        attn_out = self.attn(norm(x), cos_sin, kv_cache)
        attn_out = torch.clamp(attn_out, min=-3.0, max=3.0)  # Prevent explosion
        x = x + self.attn_scale * attn_out
        
        mlp_out = self.mlp(norm(x))
        mlp_out = torch.clamp(mlp_out, min=-3.0, max=3.0)  # Prevent explosion
        x = x + self.mlp_scale * mlp_out
        return x


class GPT(nn.Module):
    def __init__(self, config, pad_vocab_size_to=64):
        super().__init__()
        self.config = config
        # For DDP, we want vocab_size divisible by world_size. Also, there are potential performance benefits, see:
        # https://huggingface.co/docs/transformers/main_classes/model#transformers.PreTrainedModel.resize_token_embeddings
        padded_vocab_size = ((config.vocab_size + pad_vocab_size_to - 1) // pad_vocab_size_to) * pad_vocab_size_to
        if padded_vocab_size != config.vocab_size:
            print0(f"Padding vocab_size from {config.vocab_size} to {padded_vocab_size} to be divisible by {pad_vocab_size_to}")
        self.transformer = nn.ModuleDict({
            "wte": nn.Embedding(padded_vocab_size, config.n_embd),
            "h": nn.ModuleList([Block(config, layer_idx) for layer_idx in range(config.n_layer)]),
        })
        self.lm_head = nn.Linear(config.n_embd, padded_vocab_size, bias=False)
        # To support meta device initialization, we init the rotary embeddings here, but it's just "fake" meta tensors only.
        # As for rotary_seq_len, these rotary embeddings are pretty small/cheap in memory,
        # so let's just over-compute them by 10X, but assert fail if we ever reach that amount.
        # In the future we can dynamically grow the cache, for now it's fine.
        self.rotary_seq_len = config.sequence_len * 10 # 10X over-compute should be enough, TODO make nicer?
        head_dim = config.n_embd // config.n_head
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)
        self.register_buffer("cos", cos, persistent=False) # persistent=False means it's not saved to the checkpoint
        self.register_buffer("sin", sin, persistent=False)

    def init_weights(self):
        """
        Initialize the full model in this one function for maximum clarity.

        wte (embedding):     normal, std=1.0
        lm_head:             normal, std=0.001
        for each block:
            attn.c_q:        uniform, std=1/sqrt(n_embd)
            attn.c_k:        uniform, std=1/sqrt(n_embd)
            attn.c_v:        uniform, std=1/sqrt(n_embd)
            attn.c_proj:     zeros
            mlp.c_fc:        uniform, std=1/sqrt(n_embd)
            mlp.c_proj:      zeros
        """

        # Embedding and unembedding
        torch.nn.init.normal_(self.transformer.wte.weight, mean=0.0, std=1.0)
        torch.nn.init.normal_(self.lm_head.weight, mean=0.0, std=0.001)

        # Transformer blocks: frequency-aware orthogonal init for attention, uniform for MLP
        n_embd = self.config.n_embd
        s = 3**0.5 * n_embd**-0.5 # sqrt(3) multiplier makes sure Uniform achieves the same std as Normal
        
        def frequency_aware_init(weight, freq_scale=0.25):
            """Initialize with controlled frequency spectrum for smoother learning"""
            torch.nn.init.orthogonal_(weight)
            # Apply frequency-based scaling using SVD with better numerical stability
            u, s_vals, v = torch.svd(weight)
            # Emphasize lower frequencies with gentler decay
            freq_indices = torch.arange(len(s_vals), dtype=s_vals.dtype, device=s_vals.device)
            freq_weights = torch.exp(-freq_scale * freq_indices / len(s_vals))  # Normalize by length
            s_scaled = s_vals * freq_weights
            # Add small regularization to prevent singular values from becoming too small
            s_scaled = torch.clamp(s_scaled, min=0.01)
            weight.data = u @ torch.diag(s_scaled) @ v.t()
        
        for block in self.transformer.h:
            # Frequency-aware orthogonal initialization for attention weights
            frequency_aware_init(block.attn.c_q.weight)
            frequency_aware_init(block.attn.c_k.weight) 
            torch.nn.init.orthogonal_(block.attn.c_v.weight, gain=1.0)
            torch.nn.init.orthogonal_(block.attn.c_proj.weight) # orthogonal init preserves gradient norm
            # Keep uniform for MLP (works well with gated activations)
            torch.nn.init.uniform_(block.mlp.c_gate.weight, -s, s)
            torch.nn.init.uniform_(block.mlp.c_up.weight, -s, s)
            torch.nn.init.normal_(block.mlp.c_proj.weight, mean=0.0, std=0.001) # small init for gradual learning

        # Rotary embeddings
        head_dim = self.config.n_embd // self.config.n_head
        cos, sin = self._precompute_rotary_embeddings(self.rotary_seq_len, head_dim)
        self.cos, self.sin = cos, sin

        # Cast token embeddings to bf16: optimizer can tolerate it and it saves memory
        if self.transformer.wte.weight.device.type == "cuda":
            self.transformer.wte.to(dtype=torch.bfloat16)

    def _precompute_rotary_embeddings(self, seq_len, head_dim, base=10000, device=None):
        # TODO: bump base theta more? e.g. 100K is more common more recently
        # autodetect the device from model embeddings
        if device is None:
            device = self.transformer.wte.weight.device
        # stride the channels
        channel_range = torch.arange(0, head_dim, 2, dtype=torch.float32, device=device)
        inv_freq = 1.0 / (base ** (channel_range / head_dim))
        # stride the time steps
        t = torch.arange(seq_len, dtype=torch.float32, device=device)
        # calculate the rotation frequencies at each (time, channel) pair
        freqs = torch.outer(t, inv_freq)
        cos, sin = freqs.cos(), freqs.sin()
        cos, sin = cos.bfloat16(), sin.bfloat16() # keep them in bfloat16
        cos, sin = cos[None, :, None, :], sin[None, :, None, :] # add batch and head dims for later broadcasting
        return cos, sin

    def get_device(self):
        return self.transformer.wte.weight.device

    def estimate_flops(self):
        """
        Return the estimated FLOPs per token for the model (forward + backward).
        Each matmul weight parameter contributes 2 FLOPs (multiply *, accumulate +) in forward, and 2X that in backward => 2+4=6.
        Cleanest explanation of this: https://medium.com/@dzmitrybahdanau/the-flops-calculus-of-language-model-training-3b19c1f025e4
        On top of that, the term 12 * l * h * q * t accounts for key @ query matmul flops inside attention.
        Ref: https://arxiv.org/abs/2204.02311 (PaLM paper).
        This is ~1% off from the exact formulas of Chinchilla paper, the difference is:
        - Chinchilla counts the embedding layer as flops (? weird, it's just a lookup => we ignore)
        - Chinchilla counts exp/sum/divide in attention softmax as flops (a little sus and very tiny => we ignore)
        """
        nparams = sum(p.numel() for p in self.parameters())
        nparams_embedding = self.transformer.wte.weight.numel()
        l, h, q, t = self.config.n_layer, self.config.n_head, self.config.n_embd // self.config.n_head, self.config.sequence_len
        num_flops_per_token = 6 * (nparams - nparams_embedding) + 12 * l * h * q * t
        return num_flops_per_token

    def num_scaling_params(self):
        """
        Return all of the parameters, same as Chinchilla paper.
        Kaplan et al. did not include embedding parameters and said that this led to cleaner scaling laws.
        But Kaplan et al. also had a bug in their results (as pointed out by Chinchilla).
        My own experiments in nanochat confirm the Chinchilla approach gives the much cleaner scaling law.
        Ref: https://arxiv.org/abs/2203.15556 (Chinchilla paper <- good).
        Ref: https://arxiv.org/abs/2001.08361 (Kaplan et al. original scaling laws paper <- bad)
        """
        nparams = sum(p.numel() for p in self.parameters())
        return nparams

    def setup_optimizers(self, unembedding_lr=0.004, embedding_lr=0.2, matrix_lr=0.02, weight_decay=0.0, adam_betas=(0.8, 0.95)):
        model_dim = self.config.n_embd
        ddp, rank, local_rank, world_size = get_dist_info()
        # Separate out all parameters into 3 groups (matrix, embedding, lm_head)
        matrix_params = list(self.transformer.h.parameters())
        embedding_params = list(self.transformer.wte.parameters())
        lm_head_params = list(self.lm_head.parameters())
        assert len(list(self.parameters())) == len(matrix_params) + len(embedding_params) + len(lm_head_params)
        # Create the AdamW optimizer for the embedding and lm_head
        # Scale the LR for the AdamW parameters by ∝1/√dmodel (having tuned the LRs for 768 dim model)
        dmodel_lr_scale = (model_dim / 768) ** -0.5
        print0(f"Scaling the LR for the AdamW parameters ∝1/√({model_dim}/768) = {dmodel_lr_scale:.6f}")
        adam_groups = [
            dict(params=lm_head_params, lr=unembedding_lr * dmodel_lr_scale),
            dict(params=embedding_params, lr=embedding_lr * dmodel_lr_scale),
        ]
        adamw_kwargs = dict(betas=adam_betas, eps=1e-10, weight_decay=weight_decay)
        AdamWFactory = DistAdamW if ddp else partial(torch.optim.AdamW, fused=True)
        adamw_optimizer = AdamWFactory(adam_groups, **adamw_kwargs)
        # Create the Muon optimizer for the linear layers
        muon_kwargs = dict(lr=matrix_lr, momentum=0.95)
        MuonFactory = DistMuon if ddp else Muon
        muon_optimizer = MuonFactory(matrix_params, **muon_kwargs)
        # Combine them the two optimizers into one list
        optimizers = [adamw_optimizer, muon_optimizer]
        for opt in optimizers:
            for group in opt.param_groups:
                group["initial_lr"] = group["lr"]
        return optimizers

    def forward(self, idx, targets=None, kv_cache=None, loss_reduction='mean'):
        B, T = idx.size()

        # Grab the rotary embeddings for the current sequence length (they are of shape (1, seq_len, 1, head_dim/2))
        assert T <= self.cos.size(1), f"Sequence length grew beyond the rotary embeddings cache: {T} > {self.cos.size(1)}"
        assert idx.device == self.cos.device, f"Rotary embeddings and idx are on different devices: {idx.device} != {self.cos.device}"
        assert self.cos.dtype == torch.bfloat16, "Rotary embeddings must be in bfloat16"
        # if kv cache exists, we need to offset the rotary embeddings to the current position in the cache
        T0 = 0 if kv_cache is None else kv_cache.get_pos()
        cos_sin = self.cos[:, T0:T0+T], self.sin[:, T0:T0+T] # truncate cache to current sequence length

        # Forward the trunk of the Transformer
        x = self.transformer.wte(idx) * math.sqrt(self.config.n_embd)
        x = norm(x)
        for block in self.transformer.h:
            x = block(x, cos_sin, kv_cache)
        x = norm(x)

        # Forward the lm_head (compute logits)
        softcap = 15 # smoothly cap the logits to the range [-softcap, softcap]
        logits = self.lm_head(x) # (B, T, padded_vocab_size) <- very big tensor, large amount of memory
        logits = logits[..., :self.config.vocab_size] # slice to remove padding
        logits = logits.float() # switch to fp32 for logit softcap and loss computation
        logits = softcap * torch.tanh(logits / softcap) # squash the logits

        if targets is not None:
            # training: given the targets, compute and return the loss
            # TODO experiment with chunked cross-entropy?
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1, reduction=loss_reduction)
            return loss
        else:
            # inference: just return the logits directly
            return logits

    @torch.inference_mode()
    def generate(self, tokens, max_tokens, temperature=1.0, top_k=None, seed=42):
        """
        Naive autoregressive streaming inference.
        To make it super simple, let's assume:
        - batch size is 1
        - ids and the yielded tokens are simple Python lists and ints
        """
        assert isinstance(tokens, list)
        device = self.get_device()
        rng = None
        if temperature > 0:
            rng = torch.Generator(device=device)
            rng.manual_seed(seed)
        ids = torch.tensor([tokens], dtype=torch.long, device=device) # add batch dim
        for _ in range(max_tokens):
            logits = self.forward(ids) # (B, T, vocab_size)
            logits = logits[:, -1, :] # (B, vocab_size)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            if temperature > 0:
                logits = logits / temperature
                probs = F.softmax(logits, dim=-1)
                next_ids = torch.multinomial(probs, num_samples=1, generator=rng)
            else:
                next_ids = torch.argmax(logits, dim=-1, keepdim=True)
            ids = torch.cat((ids, next_ids), dim=1)
            token = next_ids.item()
            yield token

# Evolve Nanochat

Evolutionary optimization of [nanochat](https://github.com/karpathy/nanochat) GPT using LLM-guided mutations (Claude Opus 4) and [OpenEvolve](https://github.com/codelion/openevolve) (DeepMind's AlphaEvolve implementation).

## Results: Evolved vs Original nanochat GPT

| Metric | Original | Best Evolved | Change |
|--------|----------|--------------|--------|
| **Train Loss** | 5.5452 | 5.3613 | **-3.32%** |
| **Val Loss** | 5.5452 | 5.5845 | +0.71% |
| **Throughput** | 25K tok/s | 40.4K tok/s | **+61%** |
| **Parameters** | 852K | 852K | 0% |

**Key Finding**: Architectural changes improved training efficiency but did NOT improve generalization (val_loss). This suggests improving generalization may require data-level changes rather than architectural changes.

![Overfitting Analysis](output/comparison-v5/v5_overfitting_analysis.png)

---

## Discovered Improvements

### 1. Parameter-Matched SwiGLU Activation

```python
class MLP(nn.Module):
    def __init__(self, config):
        # 2/3 hidden size keeps parameter count constant
        hidden_size = int(4 * config.n_embd * 2 / 3)
        self.c_gate = nn.Linear(config.n_embd, hidden_size, bias=False)
        self.c_up = nn.Linear(config.n_embd, hidden_size, bias=False)
        self.c_proj = nn.Linear(hidden_size, config.n_embd, bias=False)

    def forward(self, x):
        return self.c_proj(F.silu(self.c_gate(x)) * self.c_up(x))
```

**Impact**: -2.97% train loss, +61% throughput

### 2. Interleaved Local/Global Attention (Gemma 2)

```python
window_pattern: str = "SL"  # Alternating: Short (local) / Long (global)
```

**Impact**: -0.3% train loss, +2% throughput

### 3. Embedding Scaling

```python
x = self.transformer.wte(idx) * (self.config.n_embd ** 0.5)
```

**Impact**: -0.5% train loss, no throughput cost

### 4. Proper Weight Decay

```python
# Apply only to weight matrices, exclude biases/norms/embeddings
decay_params = [p for n, p in model.named_parameters()
                if 'weight' in n and 'norm' not in n]
```

See [NANOCHAT_IMPROVEMENTS.md](docs/NANOCHAT_IMPROVEMENTS.md) for complete details and code examples.

---

## How It Works

```
evolve-nanochat/
├── lib/openevolve/          # OpenEvolve (AlphaEvolve implementation)
├── src/evaluators/          # Training evaluators
├── config/                  # Evolution configurations
├── targets/nanochat/        # Target codebase (Karpathy's nanochat)
├── output/                  # Evolution results and plots
└── run_evolution.py         # Main entry point
```

### Evolution Process

1. **Initialize**: Start with original nanochat GPT
2. **Evaluate**: Train models, measure train/val loss + throughput
3. **Mutate**: LLM (Claude Opus 4) proposes architectural changes
4. **Select**: MAP-Elites maintains diverse population
5. **Iterate**: Repeat for 60 iterations

---

## Usage

### Prerequisites

```bash
pip install torch pyyaml dacite anthropic matplotlib
```

### Run Evolution

```bash
export ANTHROPIC_API_KEY=your_key_here

# Run evolution (60 iterations, ~$180 API cost with Opus)
python run_evolution.py --target nanochat-loss-v5 --iterations 60

# Or quick demo without evolution
python run_evolution.py --target nanochat-loss-v5 --demo
```

### Compare Models

```bash
python src/compare_models.py \
    targets/nanochat/nanochat/gpt.py \
    output/nanochat-loss-v5/best_evolved.py \
    --steps 1000 --output output/comparison
```

---

## Results

After evolution completes:

- `output/nanochat-loss-v5/best_evolved.py` - Best evolved model
- `output/comparison-v5/v5_comparison_plot.png` - Comparison plots
- `output/comparison-v5/v5_overfitting_analysis.png` - Overfitting analysis

---

## Documentation

- [Discovered Improvements](docs/NANOCHAT_IMPROVEMENTS.md) - Detailed analysis of all improvements
- [Tutorial](docs/TUTORIAL.md) - Step-by-step evolution guide
- [Business Value](docs/BUSINESS_VALUE.md) - ROI analysis

## References

- [OpenEvolve](https://github.com/codelion/openevolve) - Open-source AlphaEvolve
- [nanochat](https://github.com/karpathy/nanochat) - Karpathy's minimal GPT
- [SwiGLU Paper](https://arxiv.org/abs/2002.05202) - GLU Variants Improve Transformer
- [Gemma 2 Technical Report](https://arxiv.org/abs/2408.00118) - Interleaved attention

## License

MIT License

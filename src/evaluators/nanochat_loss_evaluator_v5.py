"""
Loss-Focused Evaluator V5 for Nanochat GPT Evolution

V5 Requirements (from suggestions.md):
1. Focus on BOTH train_loss AND val_loss (generalization is key)
2. Run 1000+ training steps (not 300-350)
3. Parameter-matched SwiGLU (2/3 hidden to keep params constant)
4. Skip embedding scaling (redundant due to RMSNorm)
5. Skip custom init (not enough evidence)
6. MPS compatible locally, GPU compatible for production
7. Track comprehensive metrics for reliable signal

Scoring:
- 35% val_loss improvement (MOST IMPORTANT)
- 25% train_loss improvement
- 25% throughput maintenance
- 15% training stability
"""

import sys
import os
import time
import math
import traceback
import tempfile
import importlib.util
from dataclasses import dataclass
from typing import Dict, Any, Optional, List, Tuple
from types import ModuleType

# Mock nanochat dependencies for loading evolved code
class MockModule(ModuleType):
    def __init__(self, name):
        super().__init__(name)
    def __getattr__(self, name):
        if name.startswith('_'):
            raise AttributeError(name)
        return MockClass

class MockClass:
    def __init__(self, *args, **kwargs):
        pass
    def __call__(self, *args, **kwargs):
        return self
    def __getattr__(self, name):
        return MockClass()

# Setup mock modules
nanochat = MockModule('nanochat')
nanochat.common = MockModule('nanochat.common')
nanochat.muon = MockModule('nanochat.muon')
nanochat.adamw = MockModule('nanochat.adamw')

def get_dist_info():
    return False, 0, 0, 1

def print0(*args, **kwargs):
    pass

def get_base_dir():
    return os.getcwd()

nanochat.common.get_dist_info = get_dist_info
nanochat.common.print0 = print0
nanochat.common.get_base_dir = get_base_dir
nanochat.muon.Muon = MockClass
nanochat.muon.DistMuon = MockClass
nanochat.adamw.DistAdamW = MockClass

sys.modules['nanochat'] = nanochat
sys.modules['nanochat.common'] = nanochat.common
sys.modules['nanochat.muon'] = nanochat.muon
sys.modules['nanochat.adamw'] = nanochat.adamw

# Mock Flash Attention 3 for CPU/MPS testing
class MockFlashAttn:
    @staticmethod
    def flash_attn_func(q, k, v, causal=True, window_size=None):
        import torch
        import torch.nn.functional as F
        B, T, H, D = q.shape
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        scale = 1.0 / math.sqrt(D)
        attn = torch.matmul(q, k.transpose(-2, -1)) * scale
        mask = torch.triu(torch.ones(T, T, device=q.device, dtype=torch.bool), diagonal=1)
        attn = attn.masked_fill(mask, float('-inf'))
        attn = F.softmax(attn, dim=-1)
        out = torch.matmul(attn, v)
        return out.transpose(1, 2)

    @staticmethod
    def flash_attn_with_kvcache(*args, **kwargs):
        raise NotImplementedError("KV cache not supported in mock")

class MockKernels:
    flash_attn_interface = MockFlashAttn()

def get_kernel(name):
    return MockKernels()

kernels_module = MockModule('kernels')
kernels_module.get_kernel = get_kernel
sys.modules['kernels'] = kernels_module


@dataclass
class TrainingConfig:
    """Training configuration for V5 evaluation - longer runs for reliable signal"""
    batch_size: int = 8
    seq_len: int = 128
    vocab_size: int = 256
    n_layer: int = 4
    n_head: int = 4
    n_kv_head: int = 4
    n_embd: int = 128
    training_steps: int = 1000  # 1000+ steps for reliable signal
    val_steps: int = 100  # More validation steps
    val_interval: int = 100  # Validate every 100 steps
    learning_rate: float = 1e-3
    warmup_steps: int = 100
    device: str = "cpu"  # Will auto-detect MPS/CUDA


class LossEvaluatorV5:
    """
    V5 Evaluator focused on GENERALIZATION:
    1. 1000+ training steps for reliable signal
    2. val_loss is primary metric (35% of score)
    3. Parameter-matched comparisons
    4. MPS/CUDA/CPU compatible
    """

    # Baseline metrics from original nanochat (measured at 1000 steps)
    BASELINE_THROUGHPUT = 25000  # tokens/sec (conservative for CPU)
    BASELINE_TRAIN_LOSS = 5.20
    BASELINE_VAL_LOSS = 5.35
    MIN_THROUGHPUT_RATIO = 0.85

    def __init__(self):
        self.torch_available = False
        self.device = "cpu"
        try:
            import torch
            import torch.nn as nn
            import torch.nn.functional as F
            self.torch = torch
            self.nn = nn
            self.F = F
            self.torch_available = True

            # Auto-detect best device
            if torch.cuda.is_available():
                self.device = "cuda"
            elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
                self.device = "mps"
            else:
                self.device = "cpu"
            print(f"V5 Evaluator using device: {self.device}")
        except ImportError:
            pass

    def load_model_from_code(self, code: str) -> Optional[Any]:
        """Load GPT model from code string"""
        if not self.torch_available:
            return None

        try:
            with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
                f.write(code)
                temp_path = f.name

            spec = importlib.util.spec_from_file_location("evolved_gpt_v5", temp_path)
            module = importlib.util.module_from_spec(spec)
            sys.modules["evolved_gpt_v5"] = module
            spec.loader.exec_module(module)

            os.unlink(temp_path)
            return module
        except Exception as e:
            print(f"Failed to load model: {e}")
            traceback.print_exc()
            return None

    def create_model(self, module, config: TrainingConfig):
        """Create model instance from module"""
        try:
            GPTConfig = getattr(module, 'GPTConfig', None)
            GPT = getattr(module, 'GPT', None)

            if GPTConfig is None or GPT is None:
                return None

            model_config = GPTConfig(
                sequence_len=config.seq_len,
                vocab_size=config.vocab_size,
                n_layer=config.n_layer,
                n_head=config.n_head,
                n_embd=config.n_embd,
            )

            if hasattr(model_config, 'n_kv_head'):
                model_config.n_kv_head = config.n_kv_head

            model = GPT(model_config, pad_vocab_size_to=64)

            if hasattr(model, 'init_weights'):
                model.init_weights()

            return model.to(config.device)

        except Exception as e:
            print(f"Failed to create model: {e}")
            traceback.print_exc()
            return None

    def generate_data(self, config: TrainingConfig, seed: int, num_batches: int) -> List[Tuple]:
        """Generate synthetic data with given seed"""
        torch = self.torch
        data = []

        torch.manual_seed(seed)

        for _ in range(num_batches):
            x = torch.randint(0, config.vocab_size, (config.batch_size, config.seq_len))
            y = torch.roll(x, -1, dims=1)
            y[:, -1] = torch.randint(0, config.vocab_size, (config.batch_size,))
            data.append((x, y))

        return data

    def evaluate_loss(self, model, data, config: TrainingConfig, max_batches: int = None) -> float:
        """Compute loss on data"""
        torch = self.torch
        F = self.F

        model.eval()
        total_loss = 0.0
        num_batches = 0
        batches_to_eval = max_batches if max_batches else len(data)

        with torch.no_grad():
            for i, (x, y) in enumerate(data):
                if i >= batches_to_eval:
                    break

                x, y = x.to(config.device), y.to(config.device)

                try:
                    output = model(x, targets=y)

                    if isinstance(output, tuple):
                        loss = output[0]
                    elif hasattr(output, 'loss'):
                        loss = output.loss
                    else:
                        loss = output

                    if loss.dim() > 0 and loss.numel() > 1:
                        logits = loss
                        loss = F.cross_entropy(
                            logits.reshape(-1, logits.size(-1)),
                            y.reshape(-1)
                        )

                    total_loss += loss.item()
                    num_batches += 1

                except Exception as e:
                    continue

        model.train()
        return total_loss / max(num_batches, 1)

    def train_model(self, model, train_data, val_data, config: TrainingConfig) -> Dict[str, Any]:
        """Train model and return comprehensive metrics."""
        torch = self.torch
        F = self.F

        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=0.01)

        def get_lr(step):
            if step < config.warmup_steps:
                return config.learning_rate * (step + 1) / config.warmup_steps
            progress = (step - config.warmup_steps) / (config.training_steps - config.warmup_steps)
            return config.learning_rate * 0.5 * (1 + math.cos(math.pi * progress))

        train_losses = []
        val_losses = []
        val_steps_recorded = []
        step = 0
        data_idx = 0
        total_tokens = 0
        start_time = time.time()

        # Initial losses (at step 0)
        initial_train_loss = self.evaluate_loss(model, train_data, config, max_batches=20)
        initial_val_loss = self.evaluate_loss(model, val_data, config, max_batches=20)
        val_losses.append(initial_val_loss)
        val_steps_recorded.append(0)

        while step < config.training_steps:
            x, y = train_data[data_idx % len(train_data)]
            x, y = x.to(config.device), y.to(config.device)
            data_idx += 1

            lr = get_lr(step)
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr

            optimizer.zero_grad()

            try:
                output = model(x, targets=y)

                if isinstance(output, tuple):
                    loss = output[0]
                elif hasattr(output, 'loss'):
                    loss = output.loss
                else:
                    loss = output

                if loss.dim() > 0 and loss.numel() > 1:
                    logits = loss
                    loss = F.cross_entropy(
                        logits.reshape(-1, logits.size(-1)),
                        y.reshape(-1)
                    )

                train_losses.append(loss.item())
                total_tokens += config.batch_size * config.seq_len

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

                # Periodic validation
                if (step + 1) % config.val_interval == 0:
                    val_loss = self.evaluate_loss(model, val_data, config, max_batches=20)
                    val_losses.append(val_loss)
                    val_steps_recorded.append(step + 1)

            except Exception as e:
                print(f"Training step {step} failed: {e}")
                return {
                    'initial_train_loss': float('inf'),
                    'final_train_loss': float('inf'),
                    'initial_val_loss': float('inf'),
                    'final_val_loss': float('inf'),
                    'train_loss_reduction': 0.0,
                    'val_loss_reduction': 0.0,
                    'train_losses': [],
                    'val_losses': [],
                    'val_steps': [],
                    'throughput': 0.0,
                    'error': str(e)
                }

            step += 1

        elapsed_time = time.time() - start_time
        throughput = total_tokens / elapsed_time if elapsed_time > 0 else 0

        # Final metrics (average last 100 steps)
        final_train_loss = sum(train_losses[-100:]) / min(100, len(train_losses)) if train_losses else float('inf')
        final_val_loss = self.evaluate_loss(model, val_data, config, max_batches=30)
        val_losses.append(final_val_loss)
        val_steps_recorded.append(config.training_steps)

        # Calculate reductions
        if initial_train_loss > 0:
            train_loss_reduction = (initial_train_loss - final_train_loss) / initial_train_loss
        else:
            train_loss_reduction = 0.0

        if initial_val_loss > 0:
            val_loss_reduction = (initial_val_loss - final_val_loss) / initial_val_loss
        else:
            val_loss_reduction = 0.0

        return {
            'initial_train_loss': initial_train_loss,
            'final_train_loss': final_train_loss,
            'initial_val_loss': initial_val_loss,
            'final_val_loss': final_val_loss,
            'train_loss_reduction': train_loss_reduction,
            'val_loss_reduction': val_loss_reduction,
            'train_losses': train_losses,
            'val_losses': val_losses,
            'val_steps': val_steps_recorded,
            'throughput': throughput,
            'elapsed_time': elapsed_time,
            'total_tokens': total_tokens,
            'error': None
        }

    def evaluate(self, code: str) -> Dict[str, Any]:
        """Evaluate code with V5 generalization-focused metrics."""
        result = {
            'score': 0.0,
            'loads': False,
            'trains': False,
            'initial_train_loss': None,
            'final_train_loss': None,
            'initial_val_loss': None,
            'final_val_loss': None,
            'train_loss_reduction': 0.0,
            'val_loss_reduction': 0.0,
            'throughput': 0.0,
            'throughput_ratio': 0.0,
            'details': {},
            'error': None
        }

        if not self.torch_available:
            result['error'] = "PyTorch not available"
            return result

        module = self.load_model_from_code(code)
        if module is None:
            result['error'] = "Failed to load model code"
            return result

        result['loads'] = True
        config = TrainingConfig()
        config.device = self.device

        model = self.create_model(module, config)
        if model is None:
            result['error'] = "Failed to create model instance"
            return result

        param_count = sum(p.numel() for p in model.parameters())
        result['details']['param_count'] = param_count

        # Generate train and val data with DIFFERENT seeds
        train_data = self.generate_data(config, seed=42, num_batches=150)
        val_data = self.generate_data(config, seed=123, num_batches=50)

        # Train and evaluate
        train_result = self.train_model(model, train_data, val_data, config)

        if train_result['error']:
            result['error'] = train_result['error']
            return result

        result['trains'] = True
        result['initial_train_loss'] = train_result['initial_train_loss']
        result['final_train_loss'] = train_result['final_train_loss']
        result['initial_val_loss'] = train_result['initial_val_loss']
        result['final_val_loss'] = train_result['final_val_loss']
        result['train_loss_reduction'] = train_result['train_loss_reduction']
        result['val_loss_reduction'] = train_result['val_loss_reduction']
        result['throughput'] = train_result['throughput']
        result['details']['train_losses'] = train_result['train_losses']
        result['details']['val_losses'] = train_result['val_losses']
        result['details']['val_steps'] = train_result['val_steps']
        result['details']['elapsed_time'] = train_result['elapsed_time']

        # Calculate throughput ratio
        throughput_ratio = train_result['throughput'] / self.BASELINE_THROUGHPUT
        result['throughput_ratio'] = throughput_ratio

        # V5 Composite Score (generalization-focused):
        # 35% val_loss reduction (MOST IMPORTANT)
        # 25% train_loss reduction
        # 25% throughput
        # 15% training stability

        # Val loss score (primary metric)
        val_score = min(2.0, train_result['val_loss_reduction'] * 15)

        # Train loss score
        train_score = min(2.0, train_result['train_loss_reduction'] * 15)

        # Throughput score
        if throughput_ratio >= 1.0:
            throughput_score = 1.0 + (throughput_ratio - 1.0) * 0.3
        elif throughput_ratio >= self.MIN_THROUGHPUT_RATIO:
            throughput_score = throughput_ratio
        else:
            throughput_score = 0.0

        # Stability score (low variance in late training)
        late_losses = train_result['train_losses'][-200:] if len(train_result['train_losses']) >= 200 else train_result['train_losses']
        if late_losses:
            mean_loss = sum(late_losses) / len(late_losses)
            variance = sum((l - mean_loss)**2 for l in late_losses) / len(late_losses)
            stability_score = 1.0 / (1.0 + variance * 50)
        else:
            stability_score = 0.0

        # Composite score
        result['score'] = (
            0.35 * val_score +
            0.25 * train_score +
            0.25 * throughput_score +
            0.15 * stability_score
        )

        # BONUS for improving BOTH train and val loss
        if train_result['val_loss_reduction'] > 0.02 and train_result['train_loss_reduction'] > 0.02:
            result['score'] += 0.20  # Significant bonus for generalization

        # BONUS for val_loss improving more than train_loss (good generalization)
        if train_result['val_loss_reduction'] > train_result['train_loss_reduction']:
            result['score'] += 0.10

        # PENALTY for val_loss regression while train_loss improves (overfitting)
        if train_result['val_loss_reduction'] < 0 and train_result['train_loss_reduction'] > 0:
            result['score'] *= 0.5  # Heavy penalty for overfitting

        # PENALTY for throughput regression
        if throughput_ratio < self.MIN_THROUGHPUT_RATIO:
            result['score'] *= 0.6

        return result


def evaluate(program_path: str) -> Dict[str, Any]:
    """Main evaluation function called by OpenEvolve."""
    if os.path.isfile(program_path):
        with open(program_path, 'r') as f:
            code = f.read()
    else:
        code = program_path

    evaluator = LossEvaluatorV5()
    result = evaluator.evaluate(code)

    return {
        'score': result['score'],
        'metrics': {
            'train_loss_reduction_pct': result.get('train_loss_reduction', 0.0) * 100,
            'val_loss_reduction_pct': result.get('val_loss_reduction', 0.0) * 100,
            'initial_train_loss': result.get('initial_train_loss', 0.0),
            'final_train_loss': result.get('final_train_loss', 0.0),
            'initial_val_loss': result.get('initial_val_loss', 0.0),
            'final_val_loss': result.get('final_val_loss', 0.0),
            'throughput': result.get('throughput', 0.0),
            'throughput_ratio': result.get('throughput_ratio', 0.0),
            'loads': result.get('loads', False),
            'trains': result.get('trains', False),
        },
        'details': result.get('details', {}),
        'error': result.get('error')
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('file', help='Python file to evaluate')
    parser.add_argument('--steps', type=int, default=1000, help='Training steps')
    args = parser.parse_args()

    with open(args.file) as f:
        code = f.read()

    result = evaluate(code)

    print("\n" + "="*70)
    print("V5 GENERALIZATION-FOCUSED EVALUATION RESULTS")
    print("="*70)
    print(f"Composite Score:        {result['score']:.4f}")
    print("-"*70)
    print("Training Metrics:")
    print(f"  Initial Train Loss:   {result['metrics']['initial_train_loss']:.4f}")
    print(f"  Final Train Loss:     {result['metrics']['final_train_loss']:.4f}")
    print(f"  Train Loss Reduction: {result['metrics']['train_loss_reduction_pct']:.2f}%")
    print("-"*70)
    print("Validation Metrics (PRIMARY):")
    print(f"  Initial Val Loss:     {result['metrics']['initial_val_loss']:.4f}")
    print(f"  Final Val Loss:       {result['metrics']['final_val_loss']:.4f}")
    print(f"  Val Loss Reduction:   {result['metrics']['val_loss_reduction_pct']:.2f}%")
    print("-"*70)
    print("Performance:")
    print(f"  Throughput:           {result['metrics']['throughput']:.0f} tok/s")
    print(f"  Throughput Ratio:     {result['metrics']['throughput_ratio']:.2f}x baseline")
    print("-"*70)
    print(f"Loads: {result['metrics']['loads']}")
    print(f"Trains: {result['metrics']['trains']}")
    if result['error']:
        print(f"Error: {result['error']}")
    print("="*70)

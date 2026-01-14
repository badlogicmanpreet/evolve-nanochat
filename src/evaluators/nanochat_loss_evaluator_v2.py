"""
Loss-Focused Evaluator V2 for Nanochat GPT Evolution

Enhanced evaluator with advanced techniques from:
- Sebastian Raschka's LLM Architecture Comparison (2024)
- Novel mathematical discoveries for scientific breakthroughs

V2 Techniques to Discover:
1. Multi-head Latent Attention (MLA) - compressed KV cache
2. Differential Attention - improves signal-to-noise ratio
3. QK LayerNorm - stabilizes attention logits
4. Cross-layer KV sharing - parameter efficiency
5. Adaptive residual scaling - layer-wise learned scaling
6. Frequency-aware initialization - spectral properties
7. Gradient-aware normalization - adaptive norm strength
8. Attention entropy regularization - prevents collapse
"""

import sys
import os
import time
import math
import traceback
import tempfile
import importlib.util
from dataclasses import dataclass
from typing import Dict, Any, Optional
from types import ModuleType

# Mock nanochat dependencies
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

nanochat.common.get_dist_info = get_dist_info
nanochat.common.print0 = print0
nanochat.muon.Muon = MockClass
nanochat.muon.DistMuon = MockClass
nanochat.adamw.DistAdamW = MockClass

sys.modules['nanochat'] = nanochat
sys.modules['nanochat.common'] = nanochat.common
sys.modules['nanochat.muon'] = nanochat.muon
sys.modules['nanochat.adamw'] = nanochat.adamw


@dataclass
class TrainingConfig:
    """Training configuration for V2 evaluation"""
    batch_size: int = 8
    seq_len: int = 128
    vocab_size: int = 256
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    training_steps: int = 250  # More steps for v2 to see differentiation
    learning_rate: float = 1e-3
    warmup_steps: int = 25
    device: str = "cpu"


class LossEvaluatorV2:
    """
    V2 Evaluator with enhanced metrics for advanced architectures.

    Evaluates:
    1. Loss reduction (primary metric)
    2. Loss smoothness (measures training stability)
    3. Gradient flow efficiency (via loss variance)
    4. Convergence speed (steps to 90% final loss)

    Score combines these factors to favor stable, efficient training.
    """

    # Baseline from v1 evolution (best_evolved.py with SwiGLU etc.)
    BASELINE_INITIAL_LOSS = 5.545
    BASELINE_FINAL_LOSS = 5.30
    BASELINE_REDUCTION = 0.044  # ~4.4% baseline

    # V2 target: beat the evolved v1 model
    V1_EVOLVED_REDUCTION = 0.034  # 3.42% from v1 evolved (our target to beat)

    def __init__(self):
        self.torch_available = False
        try:
            import torch
            import torch.nn as nn
            import torch.nn.functional as F
            self.torch = torch
            self.nn = nn
            self.F = F
            self.torch_available = True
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

            spec = importlib.util.spec_from_file_location("evolved_gpt_v2", temp_path)
            module = importlib.util.module_from_spec(spec)
            sys.modules["evolved_gpt_v2"] = module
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
                model_config.n_kv_head = config.n_head

            model = GPT(model_config, pad_vocab_size_to=1)

            if hasattr(model, 'init_weights'):
                model.init_weights()

            return model.to(config.device)

        except Exception as e:
            print(f"Failed to create model: {e}")
            traceback.print_exc()
            return None

    def generate_data(self, config: TrainingConfig, num_batches: int = 60):
        """Generate synthetic training data with learnable patterns"""
        torch = self.torch
        data = []

        torch.manual_seed(42)

        for i in range(num_batches):
            # Create sequences with patterns (shifted data for next-token prediction)
            x = torch.randint(0, config.vocab_size, (config.batch_size, config.seq_len))
            y = torch.roll(x, -1, dims=1)
            y[:, -1] = torch.randint(0, config.vocab_size, (config.batch_size,))
            data.append((x, y))

        return data

    def compute_loss_smoothness(self, losses: list) -> float:
        """
        Compute loss smoothness (lower is better).
        Measures the average relative change between consecutive losses.
        Smooth training = more stable gradients.
        """
        if len(losses) < 2:
            return 1.0

        diffs = []
        for i in range(1, len(losses)):
            if losses[i-1] > 0:
                diff = abs(losses[i] - losses[i-1]) / losses[i-1]
                diffs.append(diff)

        return sum(diffs) / len(diffs) if diffs else 1.0

    def compute_convergence_speed(self, losses: list, final_loss: float) -> int:
        """
        Compute steps to reach 90% of final improvement.
        Faster convergence = better gradient flow.
        """
        if len(losses) < 10 or losses[0] <= final_loss:
            return len(losses)

        target = losses[0] - 0.9 * (losses[0] - final_loss)

        for i, loss in enumerate(losses):
            if loss <= target:
                return i

        return len(losses)

    def train_model(self, model, data, config: TrainingConfig) -> Dict[str, Any]:
        """Train model and return comprehensive loss metrics."""
        torch = self.torch
        F = self.F

        model.train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)

        def get_lr(step):
            if step < config.warmup_steps:
                return config.learning_rate * (step + 1) / config.warmup_steps
            progress = (step - config.warmup_steps) / (config.training_steps - config.warmup_steps)
            return config.learning_rate * 0.5 * (1 + math.cos(math.pi * progress))

        losses = []
        step = 0
        data_idx = 0
        initial_loss = None

        while step < config.training_steps:
            x, y = data[data_idx % len(data)]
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

                if initial_loss is None:
                    initial_loss = loss.item()

                losses.append(loss.item())

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            except Exception as e:
                print(f"Training step {step} failed: {e}")
                return {
                    'initial_loss': float('inf'),
                    'final_loss': float('inf'),
                    'loss_reduction': 0.0,
                    'all_losses': [],
                    'smoothness': 1.0,
                    'convergence_steps': config.training_steps,
                    'error': str(e)
                }

            step += 1

        # Calculate metrics
        final_loss = sum(losses[-25:]) / min(25, len(losses)) if losses else float('inf')

        if initial_loss and initial_loss > 0:
            loss_reduction = (initial_loss - final_loss) / initial_loss
        else:
            loss_reduction = 0.0

        # V2 additional metrics
        smoothness = self.compute_loss_smoothness(losses)
        convergence_steps = self.compute_convergence_speed(losses, final_loss)

        # Loss variance in last 50 steps (stability metric)
        late_losses = losses[-50:] if len(losses) >= 50 else losses
        loss_variance = sum((l - final_loss)**2 for l in late_losses) / len(late_losses)

        return {
            'initial_loss': initial_loss,
            'final_loss': final_loss,
            'loss_reduction': loss_reduction,
            'loss_reduction_pct': loss_reduction * 100,
            'all_losses': losses,
            'smoothness': smoothness,
            'convergence_steps': convergence_steps,
            'loss_variance': loss_variance,
            'error': None
        }

    def evaluate(self, code: str) -> Dict[str, Any]:
        """Evaluate code with V2 comprehensive metrics."""
        result = {
            'score': 0.0,
            'loads': False,
            'trains': False,
            'initial_loss': None,
            'final_loss': None,
            'loss_reduction': 0.0,
            'loss_reduction_pct': 0.0,
            'smoothness': 1.0,
            'convergence_steps': 0,
            'stability_score': 0.0,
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

        model = self.create_model(module, config)
        if model is None:
            result['error'] = "Failed to create model instance"
            return result

        param_count = sum(p.numel() for p in model.parameters())
        result['details']['param_count'] = param_count

        data = self.generate_data(config, num_batches=60)
        train_result = self.train_model(model, data, config)

        if train_result['error']:
            result['error'] = train_result['error']
            return result

        result['trains'] = True
        result['initial_loss'] = train_result['initial_loss']
        result['final_loss'] = train_result['final_loss']
        result['loss_reduction'] = train_result['loss_reduction']
        result['loss_reduction_pct'] = train_result['loss_reduction_pct']
        result['smoothness'] = train_result['smoothness']
        result['convergence_steps'] = train_result['convergence_steps']
        result['details']['all_losses'] = train_result['all_losses']
        result['details']['loss_variance'] = train_result['loss_variance']

        # V2 Composite Score:
        # 60% loss reduction (primary goal)
        # 20% training stability (smoothness + variance)
        # 20% convergence speed

        # Loss reduction score (vs V1 evolved target)
        if self.V1_EVOLVED_REDUCTION > 0:
            reduction_score = train_result['loss_reduction'] / self.V1_EVOLVED_REDUCTION
        else:
            reduction_score = train_result['loss_reduction'] * 20
        reduction_score = min(2.0, reduction_score)

        # Stability score (inverse of smoothness and variance)
        smoothness_score = 1.0 / (1.0 + train_result['smoothness'] * 10)
        variance_score = 1.0 / (1.0 + train_result['loss_variance'] * 100)
        stability_score = (smoothness_score + variance_score) / 2
        result['stability_score'] = stability_score

        # Convergence score (faster = better)
        config = TrainingConfig()
        convergence_ratio = 1.0 - (train_result['convergence_steps'] / config.training_steps)
        convergence_score = max(0, convergence_ratio)

        # Composite score
        result['score'] = (
            0.60 * reduction_score +
            0.20 * stability_score +
            0.20 * convergence_score
        )

        # Bonus for beating V1 evolved significantly
        if train_result['loss_reduction'] > self.V1_EVOLVED_REDUCTION * 1.1:
            result['score'] += 0.15

        # Bonus for very low final loss
        if train_result['final_loss'] < self.BASELINE_FINAL_LOSS * 0.92:
            result['score'] += 0.10

        return result


def evaluate(program_path: str) -> Dict[str, Any]:
    """
    Main evaluation function called by OpenEvolve.

    Args:
        program_path: Either a file path to Python code, or the code string itself
    """
    # Handle both file paths and code strings
    if os.path.isfile(program_path):
        with open(program_path, 'r') as f:
            code = f.read()
    else:
        code = program_path

    evaluator = LossEvaluatorV2()
    result = evaluator.evaluate(code)

    return {
        'score': result['score'],
        'metrics': {
            'loss_reduction_pct': result.get('loss_reduction_pct', 0.0),
            'initial_loss': result.get('initial_loss', 0.0),
            'final_loss': result.get('final_loss', 0.0),
            'smoothness': result.get('smoothness', 1.0),
            'convergence_steps': result.get('convergence_steps', 0),
            'stability_score': result.get('stability_score', 0.0),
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
    parser.add_argument('--steps', type=int, default=250, help='Training steps')
    args = parser.parse_args()

    with open(args.file) as f:
        code = f.read()

    TrainingConfig.training_steps = args.steps

    result = evaluate(code)

    print("\n" + "="*60)
    print("V2 LOSS EVALUATION RESULTS")
    print("="*60)
    print(f"Composite Score: {result['score']:.4f}")
    print(f"Initial Loss: {result['metrics']['initial_loss']:.4f}")
    print(f"Final Loss: {result['metrics']['final_loss']:.4f}")
    print(f"Loss Reduction: {result['metrics']['loss_reduction_pct']:.2f}%")
    print(f"Smoothness: {result['metrics']['smoothness']:.4f}")
    print(f"Convergence Steps: {result['metrics']['convergence_steps']}")
    print(f"Stability Score: {result['metrics']['stability_score']:.4f}")
    print(f"Loads: {result['metrics']['loads']}")
    print(f"Trains: {result['metrics']['trains']}")
    if result['error']:
        print(f"Error: {result['error']}")
    print("="*60)

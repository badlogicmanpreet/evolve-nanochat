"""
Loss-Focused Evaluator for Nanochat GPT Evolution

This evaluator's single goal: minimize training loss.

Techniques that can reduce loss:
1. Initialization: orthogonal init, scaled init, muP-style scaling
2. Normalization: pre-norm vs post-norm positioning, RMSNorm scaling
3. Attention: QK normalization, attention logit scaling, softcapping
4. Activations: GELU, SwiGLU, ReGLU, squared ReLU variants
5. Residual scaling: learnable or fixed residual branch scaling
6. Embedding: scaled embeddings, untied weights, embedding norm
7. Learning dynamics: gradient clipping, weight decay, warmup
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
    """Training configuration for evaluation"""
    batch_size: int = 8
    seq_len: int = 128
    vocab_size: int = 256
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    training_steps: int = 200  # Longer training for better differentiation
    learning_rate: float = 1e-3
    warmup_steps: int = 20
    device: str = "cpu"


class LossEvaluator:
    """
    Evaluates model by actual training loss.

    Score = loss_reduction_ratio (how much loss decreased from initial)
    Higher score = better model (more loss reduction)
    """

    # Baseline: original nanochat loss reduction over 200 steps (measured)
    BASELINE_INITIAL_LOSS = 5.545
    BASELINE_FINAL_LOSS = 5.30
    BASELINE_REDUCTION = 0.044  # ~4.4% reduction baseline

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
            # Write to temp file and import
            with tempfile.NamedTemporaryFile(mode='w', suffix='.py', delete=False) as f:
                f.write(code)
                temp_path = f.name

            spec = importlib.util.spec_from_file_location("evolved_gpt", temp_path)
            module = importlib.util.module_from_spec(spec)
            sys.modules["evolved_gpt"] = module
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

    def generate_data(self, config: TrainingConfig, num_batches: int = 50):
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

    def train_model(self, model, data, config: TrainingConfig) -> Dict[str, Any]:
        """Train model and return loss metrics."""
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
                    'error': str(e)
                }

            step += 1

        # Calculate final loss (average of last 20 steps for stability)
        final_loss = sum(losses[-20:]) / min(20, len(losses)) if losses else float('inf')

        if initial_loss and initial_loss > 0:
            loss_reduction = (initial_loss - final_loss) / initial_loss
        else:
            loss_reduction = 0.0

        return {
            'initial_loss': initial_loss,
            'final_loss': final_loss,
            'loss_reduction': loss_reduction,
            'loss_reduction_pct': loss_reduction * 100,
            'all_losses': losses,
            'error': None
        }

    def evaluate(self, code: str) -> Dict[str, Any]:
        """Evaluate code by training and measuring loss."""
        result = {
            'score': 0.0,
            'loads': False,
            'trains': False,
            'initial_loss': None,
            'final_loss': None,
            'loss_reduction': 0.0,
            'loss_reduction_pct': 0.0,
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

        data = self.generate_data(config, num_batches=50)
        train_result = self.train_model(model, data, config)

        if train_result['error']:
            result['error'] = train_result['error']
            return result

        result['trains'] = True
        result['initial_loss'] = train_result['initial_loss']
        result['final_loss'] = train_result['final_loss']
        result['loss_reduction'] = train_result['loss_reduction']
        result['loss_reduction_pct'] = train_result['loss_reduction_pct']
        result['details']['all_losses'] = train_result['all_losses']

        # Score based on loss reduction vs baseline
        if self.BASELINE_REDUCTION > 0:
            raw_score = train_result['loss_reduction'] / self.BASELINE_REDUCTION
        else:
            raw_score = train_result['loss_reduction'] * 10

        result['score'] = max(0.0, min(2.0, raw_score))

        # Bonus for very low final loss
        if train_result['final_loss'] < self.BASELINE_FINAL_LOSS * 0.95:
            result['score'] += 0.1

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

    evaluator = LossEvaluator()
    result = evaluator.evaluate(code)

    return {
        'score': result['score'],
        'metrics': {
            'loss_reduction_pct': result.get('loss_reduction_pct', 0.0),
            'initial_loss': result.get('initial_loss', 0.0),
            'final_loss': result.get('final_loss', 0.0),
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
    parser.add_argument('--steps', type=int, default=200, help='Training steps')
    args = parser.parse_args()

    with open(args.file) as f:
        code = f.read()

    TrainingConfig.training_steps = args.steps

    result = evaluate(code)

    print("\n" + "="*60)
    print("LOSS EVALUATION RESULTS")
    print("="*60)
    print(f"Score: {result['score']:.4f}")
    print(f"Initial Loss: {result['metrics']['initial_loss']:.4f}")
    print(f"Final Loss: {result['metrics']['final_loss']:.4f}")
    print(f"Loss Reduction: {result['metrics']['loss_reduction_pct']:.2f}%")
    print(f"Loads: {result['metrics']['loads']}")
    print(f"Trains: {result['metrics']['trains']}")
    if result['error']:
        print(f"Error: {result['error']}")
    print("="*60)

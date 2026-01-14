#!/usr/bin/env python3
"""
EvolveQ Engine: Model Comparison Tool

Comprehensive comparison of original vs evolved models with:
- Full training runs
- Loss curve plotting
- Statistical analysis
- Performance metrics
"""

import sys
import os
import math
import time
import argparse
import json
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, Any, List, Tuple, Optional
import tempfile
import importlib.util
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

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class TrainingConfig:
    batch_size: int = 16
    seq_len: int = 128
    vocab_size: int = 256
    n_layer: int = 4
    n_head: int = 4
    n_embd: int = 128
    training_steps: int = 2000
    learning_rate: float = 3e-4
    warmup_steps: int = 100
    device: str = "cpu"
    log_interval: int = 100


def load_model_from_file(path: str):
    """Load GPT model from Python file"""
    spec = importlib.util.spec_from_file_location("gpt_module", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def create_model(module, config: TrainingConfig):
    """Create model instance from module"""
    GPTConfig = getattr(module, 'GPTConfig')
    GPT = getattr(module, 'GPT')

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


def generate_data(config: TrainingConfig, num_batches: int = 200):
    """Generate synthetic training data"""
    torch.manual_seed(42)
    data = []

    for i in range(num_batches):
        x = torch.randint(0, config.vocab_size, (config.batch_size, config.seq_len))
        y = torch.roll(x, -1, dims=1)
        y[:, -1] = torch.randint(0, config.vocab_size, (config.batch_size,))
        data.append((x, y))

    return data


def train_model(model, data, config: TrainingConfig, model_name: str) -> Dict[str, Any]:
    """Train model and return detailed metrics"""
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate)

    def get_lr(step):
        if step < config.warmup_steps:
            return config.learning_rate * (step + 1) / config.warmup_steps
        progress = (step - config.warmup_steps) / (config.training_steps - config.warmup_steps)
        return config.learning_rate * 0.5 * (1 + math.cos(math.pi * progress))

    losses = []
    step_times = []
    step = 0
    data_idx = 0

    print(f"\nTraining {model_name}...")
    print("-" * 70)

    start_time = time.time()

    while step < config.training_steps:
        x, y = data[data_idx % len(data)]
        x, y = x.to(config.device), y.to(config.device)
        data_idx += 1

        lr = get_lr(step)
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        optimizer.zero_grad()

        step_start = time.perf_counter()

        output = model(x, targets=y)

        if isinstance(output, tuple):
            loss = output[0]
        elif hasattr(output, 'loss'):
            loss = output.loss
        else:
            loss = output

        if loss.dim() > 0 and loss.numel() > 1:
            logits = loss
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        elapsed = time.perf_counter() - step_start

        losses.append(loss.item())
        step_times.append(elapsed)

        if step % config.log_interval == 0 or step == config.training_steps - 1:
            tokens_per_sec = config.batch_size * config.seq_len / elapsed
            recent_losses = losses[-config.log_interval:] if len(losses) >= config.log_interval else losses
            avg_loss = sum(recent_losses) / len(recent_losses)
            print(f"  Step {step:5d}: loss={avg_loss:.4f}, {tokens_per_sec:,.0f} tok/s, lr={lr:.2e}")

        step += 1

    total_time = time.time() - start_time
    final_loss = sum(losses[-100:]) / min(100, len(losses))
    initial_loss = losses[0]
    loss_reduction = (initial_loss - final_loss) / initial_loss

    return {
        'losses': losses,
        'step_times': step_times,
        'initial_loss': initial_loss,
        'final_loss': final_loss,
        'loss_reduction': loss_reduction,
        'loss_reduction_pct': loss_reduction * 100,
        'avg_throughput': config.batch_size * config.seq_len / (sum(step_times) / len(step_times)),
        'total_time': total_time,
    }


def smooth_losses(losses: List[float], window: int = 50) -> List[float]:
    """Smooth loss curve with moving average"""
    smoothed = []
    for i in range(len(losses)):
        start = max(0, i - window + 1)
        smoothed.append(sum(losses[start:i+1]) / (i - start + 1))
    return smoothed


def create_plots(original_results: Dict, evolved_results: Dict, output_dir: str):
    """Create comprehensive comparison plots"""
    try:
        import matplotlib.pyplot as plt
        import matplotlib.gridspec as gridspec

        fig = plt.figure(figsize=(16, 12))
        gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.3, wspace=0.3)

        # 1. Raw loss curves
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.plot(original_results['losses'], alpha=0.3, label='Original (raw)', color='blue')
        ax1.plot(evolved_results['losses'], alpha=0.3, label='Evolved (raw)', color='orange')
        ax1.set_xlabel('Training Step')
        ax1.set_ylabel('Loss')
        ax1.set_title('Training Loss - Raw')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # 2. Smoothed loss curves
        ax2 = fig.add_subplot(gs[0, 1])
        orig_smooth = smooth_losses(original_results['losses'], window=50)
        evol_smooth = smooth_losses(evolved_results['losses'], window=50)
        ax2.plot(orig_smooth, label='Original (smoothed)', color='blue', linewidth=2)
        ax2.plot(evol_smooth, label='Evolved (smoothed)', color='orange', linewidth=2)
        ax2.set_xlabel('Training Step')
        ax2.set_ylabel('Loss (smoothed)')
        ax2.set_title('Training Loss - Smoothed (window=50)')
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        # 3. Loss difference over time
        ax3 = fig.add_subplot(gs[1, 0])
        diff = [o - e for o, e in zip(orig_smooth, evol_smooth)]
        colors = ['green' if d > 0 else 'red' for d in diff]
        ax3.fill_between(range(len(diff)), diff, 0, alpha=0.5,
                        where=[d > 0 for d in diff], color='green', label='Evolved better')
        ax3.fill_between(range(len(diff)), diff, 0, alpha=0.5,
                        where=[d <= 0 for d in diff], color='red', label='Original better')
        ax3.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
        ax3.set_xlabel('Training Step')
        ax3.set_ylabel('Loss Difference (Original - Evolved)')
        ax3.set_title('Loss Difference: Positive = Evolved Better')
        ax3.legend()
        ax3.grid(True, alpha=0.3)

        # 4. Summary metrics bar chart
        ax4 = fig.add_subplot(gs[1, 1])
        metrics = ['Final Loss', 'Loss Reduction %', 'Throughput\n(normalized)']
        original_vals = [
            original_results['final_loss'],
            original_results['loss_reduction_pct'],
            1.0  # baseline
        ]
        evolved_vals = [
            evolved_results['final_loss'],
            evolved_results['loss_reduction_pct'],
            evolved_results['avg_throughput'] / original_results['avg_throughput']
        ]

        x = range(len(metrics))
        width = 0.35
        ax4.bar([i - width/2 for i in x], original_vals, width, label='Original', color='blue', alpha=0.7)
        ax4.bar([i + width/2 for i in x], evolved_vals, width, label='Evolved', color='orange', alpha=0.7)
        ax4.set_ylabel('Value')
        ax4.set_title('Summary Metrics Comparison')
        ax4.set_xticks(x)
        ax4.set_xticklabels(metrics)
        ax4.legend()
        ax4.grid(True, alpha=0.3, axis='y')

        # Add text annotations
        for i, (o, e) in enumerate(zip(original_vals, evolved_vals)):
            diff_pct = (e - o) / o * 100 if o != 0 else 0
            color = 'green' if (i == 0 and diff_pct < 0) or (i > 0 and diff_pct > 0) else 'red'
            ax4.annotate(f'{diff_pct:+.1f}%', xy=(i, max(o, e)),
                        ha='center', va='bottom', fontsize=9, color=color, fontweight='bold')

        plt.suptitle('EvolveQ Engine: Original vs Evolved GPT Comparison', fontsize=14, fontweight='bold')

        plot_path = os.path.join(output_dir, 'comparison_plot.png')
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        print(f"\nPlot saved to: {plot_path}")
        plt.close()

        # Create additional convergence analysis plot
        fig2, axes2 = plt.subplots(1, 2, figsize=(14, 5))

        # Early training (first 500 steps)
        early_steps = min(500, len(original_results['losses']))
        axes2[0].plot(orig_smooth[:early_steps], label='Original', color='blue', linewidth=2)
        axes2[0].plot(evol_smooth[:early_steps], label='Evolved', color='orange', linewidth=2)
        axes2[0].set_xlabel('Training Step')
        axes2[0].set_ylabel('Loss')
        axes2[0].set_title('Early Training (First 500 Steps)')
        axes2[0].legend()
        axes2[0].grid(True, alpha=0.3)

        # Final convergence (last 500 steps)
        late_start = max(0, len(original_results['losses']) - 500)
        x_late = range(late_start, len(original_results['losses']))
        axes2[1].plot(x_late, orig_smooth[late_start:], label='Original', color='blue', linewidth=2)
        axes2[1].plot(x_late, evol_smooth[late_start:], label='Evolved', color='orange', linewidth=2)
        axes2[1].set_xlabel('Training Step')
        axes2[1].set_ylabel('Loss')
        axes2[1].set_title('Late Training (Last 500 Steps)')
        axes2[1].legend()
        axes2[1].grid(True, alpha=0.3)

        plt.suptitle('Convergence Analysis: Early vs Late Training', fontsize=12, fontweight='bold')

        convergence_path = os.path.join(output_dir, 'convergence_analysis.png')
        plt.savefig(convergence_path, dpi=150, bbox_inches='tight')
        print(f"Convergence plot saved to: {convergence_path}")
        plt.close()

        return plot_path, convergence_path

    except ImportError:
        print("\nMatplotlib not available, skipping plot generation")
        return None, None


def analyze_where_evolved_wins(original_results: Dict, evolved_results: Dict) -> Dict:
    """Analyze at which training phases evolved model performs better"""
    orig_smooth = smooth_losses(original_results['losses'], window=50)
    evol_smooth = smooth_losses(evolved_results['losses'], window=50)

    total_steps = len(orig_smooth)
    phases = {
        'early': (0, total_steps // 4),
        'mid_early': (total_steps // 4, total_steps // 2),
        'mid_late': (total_steps // 2, 3 * total_steps // 4),
        'late': (3 * total_steps // 4, total_steps)
    }

    analysis = {}
    for phase_name, (start, end) in phases.items():
        orig_phase = orig_smooth[start:end]
        evol_phase = evol_smooth[start:end]

        orig_avg = sum(orig_phase) / len(orig_phase)
        evol_avg = sum(evol_phase) / len(evol_phase)

        # Count steps where evolved is better
        evolved_better_count = sum(1 for o, e in zip(orig_phase, evol_phase) if e < o)
        evolved_better_pct = evolved_better_count / len(orig_phase) * 100

        analysis[phase_name] = {
            'steps': f"{start}-{end}",
            'original_avg_loss': orig_avg,
            'evolved_avg_loss': evol_avg,
            'improvement': (orig_avg - evol_avg) / orig_avg * 100,
            'evolved_better_pct': evolved_better_pct
        }

    return analysis


def main():
    parser = argparse.ArgumentParser(description='Comprehensive model comparison')
    parser.add_argument('original', help='Path to original GPT model')
    parser.add_argument('evolved', help='Path to evolved GPT model')
    parser.add_argument('--steps', type=int, default=2000, help='Training steps')
    parser.add_argument('--batch-size', type=int, default=16, help='Batch size')
    parser.add_argument('--device', default='cpu', choices=['cpu', 'cuda', 'mps'])
    parser.add_argument('--output', default='output/comparison', help='Output directory')
    args = parser.parse_args()

    config = TrainingConfig(
        training_steps=args.steps,
        batch_size=args.batch_size,
        device=args.device,
    )

    os.makedirs(args.output, exist_ok=True)

    print("=" * 70)
    print("EVOLVEQ ENGINE: COMPREHENSIVE MODEL COMPARISON")
    print("=" * 70)
    print(f"\nConfiguration:")
    print(f"  Training steps: {config.training_steps}")
    print(f"  Batch size: {config.batch_size}")
    print(f"  Sequence length: {config.seq_len}")
    print(f"  Device: {config.device}")

    # Load models
    print("\nLoading models...")
    orig_module = load_model_from_file(args.original)
    evol_module = load_model_from_file(args.evolved)

    orig_model = create_model(orig_module, config)
    evol_model = create_model(evol_module, config)

    orig_params = sum(p.numel() for p in orig_model.parameters())
    evol_params = sum(p.numel() for p in evol_model.parameters())

    print(f"  Original: {orig_params:,} parameters")
    print(f"  Evolved:  {evol_params:,} parameters")

    # Generate data
    print("\nGenerating training data...")
    data = generate_data(config, num_batches=200)

    # Train both models
    orig_results = train_model(orig_model, data, config, "Original GPT (Karpathy)")
    evol_results = train_model(evol_model, data, config, "Evolved GPT (EvolveQ)")

    # Results comparison
    print("\n" + "=" * 70)
    print("RESULTS COMPARISON")
    print("=" * 70)

    print(f"\n{'Metric':<30} {'Original':>15} {'Evolved':>15} {'Change':>15}")
    print("-" * 75)

    print(f"{'Parameters':<30} {orig_params:>15,} {evol_params:>15,} {(evol_params-orig_params)/orig_params*100:>+14.1f}%")
    print(f"{'Initial Loss':<30} {orig_results['initial_loss']:>15.4f} {evol_results['initial_loss']:>15.4f} {(evol_results['initial_loss']-orig_results['initial_loss'])/orig_results['initial_loss']*100:>+14.2f}%")
    print(f"{'Final Loss':<30} {orig_results['final_loss']:>15.4f} {evol_results['final_loss']:>15.4f} {(evol_results['final_loss']-orig_results['final_loss'])/orig_results['final_loss']*100:>+14.2f}%")
    print(f"{'Loss Reduction':<30} {orig_results['loss_reduction_pct']:>14.2f}% {evol_results['loss_reduction_pct']:>14.2f}% {evol_results['loss_reduction_pct']-orig_results['loss_reduction_pct']:>+14.2f}pp")
    print(f"{'Throughput (tok/s)':<30} {orig_results['avg_throughput']:>15,.0f} {evol_results['avg_throughput']:>15,.0f} {(evol_results['avg_throughput']-orig_results['avg_throughput'])/orig_results['avg_throughput']*100:>+14.1f}%")
    print(f"{'Training Time (s)':<30} {orig_results['total_time']:>15.1f} {evol_results['total_time']:>15.1f} {(evol_results['total_time']-orig_results['total_time'])/orig_results['total_time']*100:>+14.1f}%")

    # Phase analysis
    print("\n" + "=" * 70)
    print("TRAINING PHASE ANALYSIS")
    print("=" * 70)

    analysis = analyze_where_evolved_wins(orig_results, evol_results)

    print(f"\n{'Phase':<15} {'Steps':<15} {'Orig Loss':>12} {'Evol Loss':>12} {'Improvement':>12} {'Evol Better':>12}")
    print("-" * 80)

    for phase_name, stats in analysis.items():
        imp_str = f"{stats['improvement']:+.2f}%"
        better_str = f"{stats['evolved_better_pct']:.0f}%"
        print(f"{phase_name:<15} {stats['steps']:<15} {stats['original_avg_loss']:>12.4f} {stats['evolved_avg_loss']:>12.4f} {imp_str:>12} {better_str:>12}")

    # Assessment
    print("\n" + "=" * 70)
    print("ASSESSMENT: WHERE EVOLVED MODEL EXCELS")
    print("=" * 70)

    best_phase = max(analysis.items(), key=lambda x: x[1]['improvement'])
    print(f"\n✓ Best improvement in {best_phase[0]} phase: {best_phase[1]['improvement']:+.2f}%")

    if evol_results['final_loss'] < orig_results['final_loss']:
        print(f"✓ Lower final loss: {orig_results['final_loss']:.4f} → {evol_results['final_loss']:.4f}")
    else:
        print(f"✗ Higher final loss: {orig_results['final_loss']:.4f} → {evol_results['final_loss']:.4f}")

    overall_better = sum(1 for o, e in zip(smooth_losses(orig_results['losses']),
                                            smooth_losses(evol_results['losses'])) if e < o)
    overall_pct = overall_better / len(orig_results['losses']) * 100
    print(f"✓ Evolved model better in {overall_pct:.1f}% of training steps")

    print("=" * 70)

    # Create plots
    print("\nGenerating plots...")
    plot_path, convergence_path = create_plots(orig_results, evol_results, args.output)

    # Save results
    results = {
        'config': {
            'steps': config.training_steps,
            'batch_size': config.batch_size,
            'seq_len': config.seq_len,
        },
        'original': {
            'params': orig_params,
            'initial_loss': orig_results['initial_loss'],
            'final_loss': orig_results['final_loss'],
            'loss_reduction_pct': orig_results['loss_reduction_pct'],
            'throughput': orig_results['avg_throughput'],
            'total_time': orig_results['total_time'],
        },
        'evolved': {
            'params': evol_params,
            'initial_loss': evol_results['initial_loss'],
            'final_loss': evol_results['final_loss'],
            'loss_reduction_pct': evol_results['loss_reduction_pct'],
            'throughput': evol_results['avg_throughput'],
            'total_time': evol_results['total_time'],
        },
        'phase_analysis': analysis,
    }

    results_path = os.path.join(args.output, 'comparison_results.json')
    with open(results_path, 'w') as f:
        json.dump(results, f, indent=2)

    # Save loss histories for further analysis
    losses_path = os.path.join(args.output, 'loss_histories.json')
    with open(losses_path, 'w') as f:
        json.dump({
            'original': orig_results['losses'],
            'evolved': evol_results['losses']
        }, f)

    print(f"\nResults saved to: {args.output}")
    print(f"  - comparison_results.json")
    print(f"  - loss_histories.json")
    if plot_path:
        print(f"  - comparison_plot.png")
        print(f"  - convergence_analysis.png")


if __name__ == "__main__":
    main()

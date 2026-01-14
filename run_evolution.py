#!/usr/bin/env python3
"""
Evolve Nanochat - Code Evolution Runner

Orchestrates evolutionary code transformation using OpenEvolve.
Supports evolving any codebase with custom evaluators.

Usage:
    python run_evolution.py [--config CONFIG] [--target TARGET] [--iterations N]

Examples:
    # Evolve nanochat GPT model
    python run_evolution.py --config config/nanochat-gpt.yaml --target nanochat

    # Dry run (single evaluation)
    python run_evolution.py --target nanochat --dry-run

    # Quick demo
    python run_evolution.py --target nanochat --demo
"""

import argparse
import os
import sys
import yaml
import json
from pathlib import Path
from datetime import datetime


def load_dotenv(env_path: Path = None):
    """Load environment variables from .env file"""
    if env_path is None:
        env_path = Path(__file__).parent / ".env"

    if not env_path.exists():
        return

    with open(env_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            if '=' in line:
                key, value = line.split('=', 1)
                key = key.strip()
                value = value.strip()
                # Only set if not already in environment
                if key and value and key not in os.environ:
                    os.environ[key] = value


# Load .env file
load_dotenv()

# Add library paths
PROJECT_ROOT = Path(__file__).parent
sys.path.insert(0, str(PROJECT_ROOT / "lib"))
sys.path.insert(0, str(PROJECT_ROOT / "lib" / "openevolve"))
sys.path.insert(0, str(PROJECT_ROOT / "src" / "evaluators"))
sys.path.insert(0, str(PROJECT_ROOT / "src"))

try:
    from openevolve import run_evolution as openevolve_run
    OPENEVOLVE_AVAILABLE = True
except ImportError as e:
    OPENEVOLVE_AVAILABLE = False
    print(f"Warning: OpenEvolve import failed ({e}). Running in demo mode.")

# Import spec extractor (optional)
try:
    from automation.spec_extractor import SpecExtractor, spec_to_prompt_context
    SPEC_EXTRACTOR_AVAILABLE = True
except ImportError:
    SPEC_EXTRACTOR_AVAILABLE = False


def extract_spec_if_enabled(config: dict, initial_program: Path, output_dir: Path) -> str:
    """Extract spec from initial program if enabled in config.

    Returns spec context string to prepend to prompts, or empty string if disabled.
    """
    spec_config = config.get('spec_extraction', {})

    if not spec_config.get('enabled', False):
        return ""

    if not SPEC_EXTRACTOR_AVAILABLE:
        print("Warning: spec_extraction enabled but automation module not available")
        return ""

    print("\n📋 Extracting behavioral spec from initial program...")

    # Create spec extractor
    use_llm = spec_config.get('use_llm', True)
    model = spec_config.get('model', 'claude-sonnet-4-20250514')

    if use_llm:
        extractor = SpecExtractor(model=model)
    else:
        extractor = SpecExtractor(api_key=None)  # Force quick mode

    # Extract spec
    result = extractor.extract_from_file(str(initial_program))

    if not result.success:
        print(f"Warning: Spec extraction failed: {result.error}")
        return ""

    # Save spec to output directory
    spec_output_dir = output_dir / spec_config.get('output_dir', 'specs')
    spec_file = extractor.save_spec(result, str(spec_output_dir))
    print(f"✅ Spec saved to: {spec_file}")

    # Show analysis
    if 'analysis' in result.spec:
        analysis = result.spec['analysis']
        print(f"   - Classes: {analysis.get('class_count', 0)}")
        print(f"   - Functions: {analysis.get('function_count', 0)}")
        print(f"   - Framework: {analysis.get('framework', 'unknown')}")
        patterns = analysis.get('detected_patterns', [])
        if patterns:
            print(f"   - Patterns: {', '.join(patterns)}")

    # Convert to prompt context if enabled
    if spec_config.get('include_in_prompt', True):
        spec_context = spec_to_prompt_context(result.spec)
        print(f"   - Added {len(spec_context)} chars to prompt context")
        return spec_context

    return ""


# Target configurations
TARGETS = {
    "nanochat-loss": {
        "name": "Nanochat GPT Loss Minimization",
        "description": "GPT optimized to minimize training loss",
        "config": "config/nanochat-loss.yaml",
        "initial": "targets/nanochat/nanochat/gpt.py",
        "evaluator": "src/evaluators/nanochat_loss_evaluator.py",
        "output": "output/nanochat-loss",
    },
    "nanochat-loss-v2": {
        "name": "Nanochat GPT Loss V2 (Advanced)",
        "description": "Advanced evolution with novel techniques to beat V1",
        "config": "config/nanochat-loss-v2.yaml",
        "initial": "output/nanochat-loss/best_evolved.py",  # Start from V1 best
        "evaluator": "src/evaluators/nanochat_loss_evaluator_v2.py",
        "output": "output/nanochat-loss-v2",
    },
    "nanochat-loss-v3": {
        "name": "Nanochat GPT Loss V3 (Production)",
        "description": "Production-ready evolution with real data, val_loss, throughput preservation",
        "config": "config/nanochat-loss-v3.yaml",
        "initial": "targets/nanochat/nanochat/gpt.py",  # Start from latest nanochat
        "evaluator": "src/evaluators/nanochat_loss_evaluator_v3.py",
        "output": "output/nanochat-loss-v3",
    },
    "nanochat-loss-v4": {
        "name": "Nanochat GPT Loss V4 (Cutting-Edge)",
        "description": "Cutting-edge techniques from DeepSeek, Qwen, Gemma 2, Mistral + Opus",
        "config": "config/nanochat-loss-v4.yaml",
        "initial": "targets/nanochat/nanochat/gpt.py",  # Start from latest nanochat
        "evaluator": "src/evaluators/nanochat_loss_evaluator_v4.py",
        "output": "output/nanochat-loss-v4",
    },
    "nanochat-loss-v5": {
        "name": "Nanochat GPT Loss V5 (Generalization)",
        "description": "Focus on BOTH train+val loss, 1000+ steps, parameter-matched SwiGLU",
        "config": "config/nanochat-loss-v5.yaml",
        "initial": "targets/nanochat/nanochat/gpt.py",  # Start from latest nanochat
        "evaluator": "src/evaluators/nanochat_loss_evaluator_v5.py",
        "output": "output/nanochat-loss-v5",
    },
}


def load_config(config_path: str) -> dict:
    """Load configuration from YAML file"""
    with open(config_path) as f:
        return yaml.safe_load(f)


def setup_environment() -> None:
    """Set up environment variables for evolution"""
    if "ANTHROPIC_API_KEY" not in os.environ:
        print("Warning: ANTHROPIC_API_KEY not set. LLM features will be limited.")


def run_demo_evaluation(target: dict) -> dict:
    """Run a demo evaluation without full OpenEvolve"""
    print("\n" + "=" * 60)
    print(f"DEMO MODE: Evaluating {target['name']}")
    print("=" * 60 + "\n")

    # Import the evaluator
    evaluator_path = PROJECT_ROOT / target["evaluator"]
    sys.path.insert(0, str(evaluator_path.parent))

    try:
        from nanochat_evaluator import evaluate
    except ImportError as e:
        print(f"Error importing evaluator: {e}")
        return {}

    initial_program = PROJECT_ROOT / target["initial"]
    if not initial_program.exists():
        print(f"Error: Initial program not found: {initial_program}")
        return {}

    print(f"Evaluating: {initial_program}")
    result = evaluate(str(initial_program))

    print("\nEvaluation Results:")
    print("-" * 60)

    metrics = ["correctness", "performance", "architecture", "quality"]
    for metric in metrics:
        if metric in result:
            score = result[metric]
            bar = "█" * int(score * 20) + "░" * (20 - int(score * 20))
            print(f"  {metric:20} {bar} {score:.2f}")

    print("-" * 60)
    combined = result.get("combined_score", result.get("score", 0))
    bar = "█" * int(combined * 20) + "░" * (20 - int(combined * 20))
    print(f"  {'combined':20} {bar} {combined:.2f}")
    print("=" * 60)

    # Show details if available
    if "details" in result:
        print("\nDetails:")
        for category, details in result["details"].items():
            if isinstance(details, dict):
                for key, value in details.items():
                    if value:
                        print(f"  {category}.{key}: {value}")

    return result


def run_full_evolution(target: dict, iterations: int = None) -> None:
    """Run the full evolutionary optimization using OpenEvolve API"""
    if not OPENEVOLVE_AVAILABLE:
        print("OpenEvolve not available. Running demo instead.")
        return run_demo_evaluation(target)

    config_path = PROJECT_ROOT / target["config"]
    initial_program = PROJECT_ROOT / target["initial"]
    evaluator_path = PROJECT_ROOT / target["evaluator"]
    output_dir = PROJECT_ROOT / target["output"]

    print("\n" + "=" * 60)
    print(f"Evolve Nanochat: {target['name']}")
    print("=" * 60)
    print(f"\nTarget: {target['description']}")
    print(f"Configuration: {config_path}")
    print(f"Initial Program: {initial_program}")
    print(f"Evaluator: {evaluator_path}")
    print(f"Iterations: {iterations or 'from config'}")
    print(f"Output: {output_dir}")

    # Create output directory
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load config to check for spec extraction
    config = load_config(str(config_path))

    # Extract spec if enabled
    spec_context = extract_spec_if_enabled(config, initial_program, output_dir)

    print()
    start_time = datetime.now()

    try:
        # Run evolution using OpenEvolve's high-level API
        # Note: spec_context can be passed to modify prompts if OpenEvolve supports it
        result = openevolve_run(
            initial_program=str(initial_program),
            evaluator=str(evaluator_path),
            config=str(config_path),
            iterations=iterations,
            output_dir=str(output_dir),
            cleanup=False
        )

        end_time = datetime.now()
        duration = end_time - start_time

        # Report results
        print("\n" + "=" * 60)
        print("Evolution Complete!")
        print("=" * 60)
        print(f"\nDuration: {duration}")
        print(f"Best Score: {result.best_score:.4f}")
        print(f"\nBest program saved to: {output_dir}/")

        # Save best program
        ext = initial_program.suffix
        best_path = output_dir / f"best_evolved{ext}"
        with open(best_path, "w") as f:
            f.write(result.best_code)
        print(f"Best code saved to: {best_path}")

        # Generate report
        generate_report(target, output_dir, result.best_code, result.best_score, duration, iterations)

    except Exception as e:
        print(f"\nError during evolution: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


def generate_report(target: dict, output_dir: Path, best_program: str,
                    best_score: float, duration, iterations: int) -> None:
    """Generate a transformation report"""
    report_path = output_dir / "evolution_report.md"

    report = f"""# Evolve Nanochat: Evolution Report

## Target: {target['name']}

{target['description']}

Generated: {datetime.now().isoformat()}
Duration: {duration}

## Summary

| Metric | Value |
|--------|-------|
| Final Score | {best_score:.4f} |
| Iterations | {iterations or 'N/A'} |
| Initial Program | `{target['initial']}` |
| Evaluator | `{target['evaluator']}` |

## Evolution Goals

1. **Performance**: Optimize for training and inference speed
2. **Architecture**: Modern PyTorch patterns (RoPE, GQA, RMSNorm)
3. **Code Quality**: Clean, modular, well-documented code
4. **Correctness**: Maintain numerical equivalence

## Best Evolved Program

```python
{best_program[:5000]}
{"..." if len(best_program) > 5000 else ""}
```

## Next Steps

1. Review the evolved code for correctness
2. Run tests to verify behavior
3. Benchmark performance against original
4. Compare model outputs for equivalence
5. Integrate improvements back to main codebase

## Files

- Best Program: `{output_dir}/best_evolved.py`
- Configuration: `{target['config']}`
- Evaluator: `{target['evaluator']}`
"""

    with open(report_path, "w") as f:
        f.write(report)

    print(f"Report saved to: {report_path}")


def list_targets():
    """List available evolution targets"""
    print("\nAvailable Evolution Targets:")
    print("-" * 60)
    for key, target in TARGETS.items():
        print(f"  {key:25} {target['name']}")
        print(f"  {' ' * 25} {target['description']}")
        print()


def main():
    parser = argparse.ArgumentParser(
        description="Evolve Nanochat - Evolutionary Code Transformation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python run_evolution.py --target nanochat --demo
  python run_evolution.py --target nanochat --iterations 20
  python run_evolution.py --list
        """
    )
    parser.add_argument(
        "--target", "-t",
        choices=list(TARGETS.keys()),
        help="Target codebase to evolve"
    )
    parser.add_argument(
        "--config",
        help="Path to OpenEvolve configuration file (overrides target config)"
    )
    parser.add_argument(
        "--initial",
        help="Path to initial program (overrides target initial)"
    )
    parser.add_argument(
        "--evaluator",
        help="Path to evaluator file (overrides target evaluator)"
    )
    parser.add_argument(
        "--output",
        help="Output directory (overrides target output)"
    )
    parser.add_argument(
        "--iterations", "-i",
        type=int,
        help="Override number of iterations"
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run single evaluation without evolution"
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run in demo mode (evaluates initial program)"
    )
    parser.add_argument(
        "--list", "-l",
        action="store_true",
        help="List available targets"
    )

    args = parser.parse_args()

    if args.list:
        list_targets()
        return

    if not args.target:
        parser.print_help()
        print("\nError: --target is required. Use --list to see available targets.")
        sys.exit(1)

    # Get target configuration
    target = TARGETS[args.target].copy()

    # Apply overrides
    if args.config:
        target["config"] = args.config
    if args.initial:
        target["initial"] = args.initial
    if args.evaluator:
        target["evaluator"] = args.evaluator
    if args.output:
        target["output"] = args.output

    # Verify files exist
    config_path = PROJECT_ROOT / target["config"]
    initial_path = PROJECT_ROOT / target["initial"]
    evaluator_path = PROJECT_ROOT / target["evaluator"]

    if not config_path.exists():
        print(f"Error: Config file not found: {config_path}")
        sys.exit(1)

    if not initial_path.exists():
        print(f"Error: Initial program not found: {initial_path}")
        sys.exit(1)

    if not evaluator_path.exists():
        print(f"Error: Evaluator not found: {evaluator_path}")
        sys.exit(1)

    setup_environment()

    if args.dry_run or args.demo:
        run_demo_evaluation(target)
    else:
        run_full_evolution(target, args.iterations)


if __name__ == "__main__":
    main()

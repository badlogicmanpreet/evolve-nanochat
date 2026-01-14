"""
Spec Extractor - Uses LLM to automatically generate behavioral specs from Python/ML code.

This module analyzes Python classes (especially ML models) and generates YAML specification
files that define the behavioral contracts for evolution.

Usage:
    # Standalone
    python spec_extractor.py model.py --output specs/

    # Programmatic
    extractor = SpecExtractor()
    result = extractor.extract_from_file("model.py")
    if result.success:
        print(result.spec_yaml)
"""

import os
import re
import ast
import yaml
from pathlib import Path
from typing import Optional, Dict, Any, List
from dataclasses import dataclass, field

try:
    import anthropic
except ImportError:
    anthropic = None


@dataclass
class SpecResult:
    """Result of spec extraction."""
    module_name: str
    spec: Dict[str, Any]
    spec_yaml: str
    success: bool
    error: Optional[str] = None


SPEC_EXTRACTION_PROMPT = """You are an expert ML engineer extracting behavioral specifications from Python code.

## Your Goal
Analyze the provided Python code and generate a YAML specification that captures:
1. **Behavior** - What the code MUST do (interfaces, invariants, constraints)
2. **Architecture** - Required patterns and existing implementations
3. **Evolution** - What CAN be changed vs what MUST NOT change
4. **Validation** - How to verify the evolved code works correctly

## Output Format
Return ONLY valid YAML (no markdown, no explanation). Follow this structure:

```yaml
metadata:
  name: <module-name-kebab-case>
  version: "1.0.0"
  source_file: <filename>
  language: python
  framework: <pytorch|tensorflow|jax|none>
  description: <one-line description>

behavior:
  classes:
    - name: <ClassName>
      description: <what this class does>
      must_exist: true

  interfaces:
    - name: <method_name>
      class: <ClassName>
      signature: "<return_type> method(args)"
      description: <what this method does>
      must_preserve: true

  invariants:
    - id: INV-001
      description: <rule that must ALWAYS hold>
      severity: critical
      code_pattern: <regex or code snippet that must exist>

  constraints:
    - id: CON-001
      description: <constraint on behavior>
      type: <interface|performance|correctness>

architecture:
  patterns:
    - name: <pattern-name>
      description: <what this pattern does>
      location: <where in code>
      can_modify: <true|false>

  existing_techniques:
    - name: <technique-name>
      description: <what it does>
      location: <line numbers or method>

  anti_patterns:
    - name: <anti-pattern>
      description: <why to avoid>
      detection: <how to detect>

evolution:
  modifiable:
    - area: <what can be changed>
      suggestions:
        - <suggestion 1>
        - <suggestion 2>
      constraints:
        - <constraint on modifications>

  protected:
    - area: <what must NOT change>
      reason: <why it's protected>

  optimization_targets:
    - metric: <loss|throughput|memory|etc>
      current_value: <if known>
      direction: <minimize|maximize>

validation:
  tests:
    - id: TEST-001
      description: <what to test>
      type: <unit|integration|performance>

  acceptance_criteria:
    - id: AC-001
      given: <precondition>
      when: <action>
      then: <expected result>

  performance:
    throughput_baseline: <if known>
    memory_baseline: <if known>
    must_maintain_ratio: 0.8
```

## Analysis Instructions
1. Identify all classes and their purposes
2. Find public methods that form the API contract
3. Detect ML-specific patterns (attention, normalization, activations, etc.)
4. Note any existing optimizations or techniques
5. Identify what can be safely modified vs what breaks the interface
6. Extract performance constraints if mentioned in comments

Here is the Python code to analyze:

```python
{python_code}
```

Generate the YAML specification:"""


class SpecExtractor:
    """Extracts behavioral specifications from Python/ML code using LLM."""

    def __init__(self, api_key: Optional[str] = None, model: str = "claude-sonnet-4-20250514"):
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        self.model = model
        self.client = None

        if anthropic and self.api_key:
            self.client = anthropic.Anthropic(api_key=self.api_key)

    def extract_spec(self, python_code: str, module_name: str = "Unknown") -> SpecResult:
        """Extract behavioral specification from Python code using LLM."""
        if not self.client:
            # Fallback to quick spec if no API
            spec = self.generate_quick_spec(python_code, module_name)
            return SpecResult(
                module_name=module_name,
                spec=spec,
                spec_yaml=yaml.dump(spec, default_flow_style=False, sort_keys=False),
                success=True,
                error="Used quick extraction (no API key)"
            )

        try:
            prompt = SPEC_EXTRACTION_PROMPT.format(python_code=python_code)

            message = self.client.messages.create(
                model=self.model,
                max_tokens=4096,
                messages=[
                    {"role": "user", "content": prompt}
                ]
            )

            spec_yaml = message.content[0].text.strip()
            spec_yaml = self._clean_yaml_output(spec_yaml)
            spec = yaml.safe_load(spec_yaml)
            spec = self._enrich_spec(spec, python_code)

            return SpecResult(
                module_name=module_name,
                spec=spec,
                spec_yaml=yaml.dump(spec, default_flow_style=False, sort_keys=False),
                success=True
            )

        except yaml.YAMLError as e:
            return SpecResult(
                module_name=module_name,
                spec={},
                spec_yaml="",
                success=False,
                error=f"Invalid YAML generated: {e}"
            )
        except Exception as e:
            return SpecResult(
                module_name=module_name,
                spec={},
                spec_yaml="",
                success=False,
                error=str(e)
            )

    def _clean_yaml_output(self, yaml_str: str) -> str:
        """Remove markdown code blocks if present."""
        yaml_str = re.sub(r'^```(?:yaml)?\s*\n', '', yaml_str)
        yaml_str = re.sub(r'\n```\s*$', '', yaml_str)
        return yaml_str.strip()

    def _enrich_spec(self, spec: Dict[str, Any], python_code: str) -> Dict[str, Any]:
        """Enrich the spec with additional analysis from the code."""
        if 'analysis' not in spec:
            spec['analysis'] = {}

        # Count classes
        classes = re.findall(r'^class\s+(\w+)', python_code, re.MULTILINE)
        spec['analysis']['class_count'] = len(classes)
        spec['analysis']['classes'] = classes

        # Count functions/methods
        functions = re.findall(r'^\s*def\s+(\w+)', python_code, re.MULTILINE)
        spec['analysis']['function_count'] = len(functions)

        # Detect framework
        if 'import torch' in python_code or 'from torch' in python_code:
            spec['analysis']['framework'] = 'pytorch'
        elif 'import tensorflow' in python_code or 'from tensorflow' in python_code:
            spec['analysis']['framework'] = 'tensorflow'
        elif 'import jax' in python_code or 'from jax' in python_code:
            spec['analysis']['framework'] = 'jax'
        else:
            spec['analysis']['framework'] = 'unknown'

        # Detect ML patterns
        patterns = []
        if re.search(r'attention|Attention|ATTENTION', python_code):
            patterns.append('attention')
        if re.search(r'LayerNorm|layer_norm|RMSNorm|rms_norm', python_code):
            patterns.append('normalization')
        if re.search(r'Embedding|embedding', python_code):
            patterns.append('embedding')
        if re.search(r'Linear|linear|Dense|dense', python_code):
            patterns.append('linear_layers')
        if re.search(r'softmax|Softmax', python_code):
            patterns.append('softmax')
        if re.search(r'relu|ReLU|gelu|GELU|silu|SiLU|swiglu|SwiGLU', python_code, re.IGNORECASE):
            patterns.append('activation')
        if re.search(r'dropout|Dropout', python_code):
            patterns.append('dropout')
        if re.search(r'rotary|RoPE|positional', python_code, re.IGNORECASE):
            patterns.append('positional_encoding')

        spec['analysis']['detected_patterns'] = patterns

        # Line count
        spec['analysis']['source_lines'] = len(python_code.splitlines())

        return spec

    def extract_from_file(self, file_path: str) -> SpecResult:
        """Extract spec from a file path."""
        path = Path(file_path)
        if not path.exists():
            return SpecResult(
                module_name=path.stem,
                spec={},
                spec_yaml="",
                success=False,
                error=f"File not found: {file_path}"
            )

        python_code = path.read_text(encoding='utf-8')
        return self.extract_spec(python_code, path.stem)

    def save_spec(self, result: SpecResult, output_dir: str) -> str:
        """Save the generated spec to a YAML file."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        file_name = re.sub(r'(?<!^)(?=[A-Z])', '-', result.module_name).lower()
        file_path = output_path / f"{file_name}.spec.yaml"

        file_path.write_text(result.spec_yaml, encoding='utf-8')
        return str(file_path)

    def generate_quick_spec(self, python_code: str, module_name: str) -> Dict[str, Any]:
        """Generate a quick spec without LLM (AST-based extraction)."""
        spec = {
            'metadata': {
                'name': re.sub(r'(?<!^)(?=[A-Z])', '-', module_name).lower(),
                'version': '1.0.0',
                'source_file': f'{module_name}.py',
                'language': 'python',
            },
            'behavior': {
                'classes': [],
                'interfaces': [],
                'invariants': [],
                'constraints': [],
            },
            'architecture': {
                'patterns': [],
                'existing_techniques': [],
                'anti_patterns': [],
            },
            'evolution': {
                'modifiable': [],
                'protected': [],
                'optimization_targets': [],
            },
            'validation': {
                'tests': [],
                'acceptance_criteria': [],
                'performance': {},
            },
        }

        try:
            tree = ast.parse(python_code)
        except SyntaxError:
            return spec

        # Extract classes
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef):
                class_info = {
                    'name': node.name,
                    'description': ast.get_docstring(node) or f'Class {node.name}',
                    'must_exist': True,
                }
                spec['behavior']['classes'].append(class_info)

                # Extract methods
                for item in node.body:
                    if isinstance(item, ast.FunctionDef):
                        method_info = {
                            'name': item.name,
                            'class': node.name,
                            'signature': self._get_method_signature(item),
                            'must_preserve': item.name in ['__init__', 'forward', '__call__'],
                        }
                        spec['behavior']['interfaces'].append(method_info)

        # Detect framework
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if 'torch' in alias.name:
                        spec['metadata']['framework'] = 'pytorch'
                    elif 'tensorflow' in alias.name:
                        spec['metadata']['framework'] = 'tensorflow'
            elif isinstance(node, ast.ImportFrom):
                if node.module and 'torch' in node.module:
                    spec['metadata']['framework'] = 'pytorch'
                elif node.module and 'tensorflow' in node.module:
                    spec['metadata']['framework'] = 'tensorflow'

        # Add common ML invariants
        if spec['metadata'].get('framework') == 'pytorch':
            spec['behavior']['invariants'].append({
                'id': 'INV-001',
                'description': 'Model must inherit from nn.Module',
                'severity': 'critical',
            })
            spec['behavior']['invariants'].append({
                'id': 'INV-002',
                'description': 'forward() method must be implemented',
                'severity': 'critical',
            })

        # Add optimization targets
        spec['evolution']['optimization_targets'].append({
            'metric': 'loss',
            'direction': 'minimize',
        })

        return spec

    def _get_method_signature(self, func_node: ast.FunctionDef) -> str:
        """Extract method signature from AST node."""
        args = []
        for arg in func_node.args.args:
            args.append(arg.arg)
        return f"def {func_node.name}({', '.join(args)})"


def load_spec_from_file(spec_path: str) -> Optional[Dict[str, Any]]:
    """Load a spec from a YAML file."""
    path = Path(spec_path)
    if not path.exists():
        return None

    with open(path) as f:
        return yaml.safe_load(f)


def spec_to_prompt_context(spec: Dict[str, Any]) -> str:
    """Convert a spec to prompt context for evolution."""
    lines = []

    # Metadata
    if 'metadata' in spec:
        meta = spec['metadata']
        lines.append(f"## Target: {meta.get('name', 'Unknown')}")
        if 'description' in meta:
            lines.append(f"Description: {meta['description']}")
        if 'framework' in meta:
            lines.append(f"Framework: {meta['framework']}")

    # Invariants (things that MUST NOT change)
    if 'behavior' in spec and 'invariants' in spec['behavior']:
        lines.append("\n## INVARIANTS (DO NOT CHANGE)")
        for inv in spec['behavior']['invariants']:
            lines.append(f"- [{inv.get('id', 'INV')}] {inv.get('description', '')}")
            if inv.get('severity') == 'critical':
                lines.append(f"  ⚠️ CRITICAL: Breaking this will fail evaluation")

    # Protected interfaces
    if 'behavior' in spec and 'interfaces' in spec['behavior']:
        protected = [i for i in spec['behavior']['interfaces'] if i.get('must_preserve')]
        if protected:
            lines.append("\n## PROTECTED INTERFACES")
            for iface in protected:
                lines.append(f"- {iface.get('class', '')}.{iface.get('name', '')}: {iface.get('signature', '')}")

    # Existing patterns
    if 'architecture' in spec and 'existing_techniques' in spec['architecture']:
        lines.append("\n## EXISTING TECHNIQUES (already implemented)")
        for tech in spec['architecture']['existing_techniques']:
            lines.append(f"- {tech.get('name', '')}: {tech.get('description', '')}")

    # Modifiable areas
    if 'evolution' in spec and 'modifiable' in spec['evolution']:
        lines.append("\n## MODIFIABLE AREAS")
        for area in spec['evolution']['modifiable']:
            lines.append(f"- {area.get('area', '')}")
            if 'suggestions' in area:
                for sug in area['suggestions']:
                    lines.append(f"  - {sug}")

    # Optimization targets
    if 'evolution' in spec and 'optimization_targets' in spec['evolution']:
        lines.append("\n## OPTIMIZATION TARGETS")
        for target in spec['evolution']['optimization_targets']:
            direction = target.get('direction', 'optimize')
            lines.append(f"- {direction.upper()} {target.get('metric', 'unknown')}")

    # Performance constraints
    if 'validation' in spec and 'performance' in spec['validation']:
        perf = spec['validation']['performance']
        if perf:
            lines.append("\n## PERFORMANCE CONSTRAINTS")
            if 'throughput_baseline' in perf:
                lines.append(f"- Throughput baseline: {perf['throughput_baseline']}")
            if 'must_maintain_ratio' in perf:
                lines.append(f"- Must maintain at least {perf['must_maintain_ratio']*100}% of baseline")

    return '\n'.join(lines)


def main():
    """CLI entry point for spec extraction."""
    import argparse

    parser = argparse.ArgumentParser(description='Extract behavioral specs from Python/ML code')
    parser.add_argument('file', help='Python file to analyze')
    parser.add_argument('--output', '-o', default='./specs/', help='Output directory for specs')
    parser.add_argument('--model', default='claude-sonnet-4-20250514', help='LLM model to use')
    parser.add_argument('--quick', action='store_true', help='Use quick extraction (no LLM)')
    args = parser.parse_args()

    if args.quick:
        extractor = SpecExtractor(api_key=None)  # Force quick mode
    else:
        extractor = SpecExtractor(model=args.model)

    result = extractor.extract_from_file(args.file)

    if result.success:
        output_file = extractor.save_spec(result, args.output)
        print(f"\n✅ Spec extracted successfully!")
        print(f"   Module: {result.module_name}")
        print(f"   Output: {output_file}")

        if 'analysis' in result.spec:
            analysis = result.spec['analysis']
            print(f"\n   Analysis:")
            print(f"   - Source Lines: {analysis.get('source_lines', 'N/A')}")
            print(f"   - Classes: {analysis.get('class_count', 0)}")
            print(f"   - Functions: {analysis.get('function_count', 0)}")
            print(f"   - Framework: {analysis.get('framework', 'unknown')}")
            print(f"   - Patterns: {', '.join(analysis.get('detected_patterns', []))}")

        if result.error:
            print(f"\n   Note: {result.error}")
    else:
        print(f"\n❌ Spec extraction failed: {result.error}")
        return 1

    return 0


if __name__ == "__main__":
    exit(main())

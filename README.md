# toy-models-of-superposition
Notebooks accompanying Anthropic's "Toy Models of Superposition" paper

This fork keeps the official notebook intact and adds scriptable reproductions for
the core figures from the paper.

## Setup

```bash
pip install -r requirements.txt
```

The scripts automatically use CUDA when PyTorch can see a GPU. On CPU, start with
quick mode.

## Run the Core Reproduction

```bash
python -m experiments.run_core --quick --output-dir outputs/quick
```

The full experiment registry, including theory and supplement experiments, is:

```bash
python -m experiments.run_all --quick --output-dir outputs/all_quick --resume --no-progress
```

Paper-size runs use the original notebook-scale dimensions where practical:

```bash
python -m experiments.run_core --output-dir outputs/paper_size
```

For resumable high-fidelity batches on a GPU-visible shell:

```bash
CUDA_VISIBLE_DEVICES=6 python -m experiments.run_all --paper-size --output-dir outputs/paper_runs --resume --only core
CUDA_VISIBLE_DEVICES=6 python -m experiments.run_all --paper-size --output-dir outputs/paper_runs --resume --only phase_theory
```

Individual sections can also be run separately:

```bash
python -m experiments.demonstrating_superposition --quick
python -m experiments.phase_change --quick
python -m experiments.geometry --quick
python -m experiments.run_remaining --quick --output-dir outputs/remaining_quick
```

Generated figures and metrics are written under `outputs/`, which is ignored by
git. See `docs/reproduction_map.md` for the mapping from paper sections to local
scripts and output files.

The remaining paper sections use higher-fidelity defaults and can be long CPU
runs:

```bash
python -m experiments.geometry_variants
python -m experiments.learning_dynamics
python -m experiments.adversarial
python -m experiments.privileged_basis
python -m experiments.computation
```

## Tests

```bash
python -m pytest -q
```

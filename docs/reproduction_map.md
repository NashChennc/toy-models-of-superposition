# Reproduction Map

This fork keeps Anthropic's original `toy_models.ipynb` as the upstream reference and adds scriptable reproductions for the first core milestone.

## Source Priority

1. Local `../Toy Models of Superposition.pdf` and the Transformer Circuits paper text define the target behavior.
2. `toy_models.ipynb` defines the official model, sparse data generator, loss, and the demonstrated feature sweep / geometry code.
3. `keltin13/toy-models-of-superposition` is used as an implementation reference for phase-change sweeps and paper ordering.
4. `zroe1/toy-models-of-superposition` is a comparison reference for introduction, demonstrating superposition, and phase-change results when available.

## Core Figures

| Paper section | Local entrypoint | Outputs |
| --- | --- | --- |
| Background / introduction figure | `python -m experiments.demonstrating_superposition` | `outputs/demonstrating_superposition/intro_vectors.png` |
| Demonstrating Superposition | `python -m experiments.demonstrating_superposition` | `outputs/demonstrating_superposition/sparsity_sweep.png` |
| Superposition as a Phase Change | `python -m experiments.phase_change` | `outputs/phase_change/phase_change_2f1h.png`, `outputs/phase_change/phase_change_3f2h.png` |
| Geometry of Superposition / uniform superposition | `python -m experiments.geometry` | `outputs/geometry/feature_dimensionality.png`, `outputs/geometry/selected_geometry_weights.png` |

## Run Modes

- Quick mode is for CPU smoke reproductions and sanity checks:
  `python -m experiments.run_core --quick --output-dir outputs/quick`
- Paper-size mode keeps the official notebook sizes where practical:
  `python -m experiments.run_core --output-dir outputs/paper_size`

The current environment has PyTorch installed but CUDA is not available, so quick mode is the expected first run.

# Reproduction Map

This fork keeps Anthropic's original `toy_models.ipynb` as the upstream reference and adds scriptable reproductions for the core paper experiments.

## Source Priority

1. Local `Toy Models of Superposition.pdf` and the Transformer Circuits paper text define the target behavior.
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
| Geometry variants / non-uniform and grouped features | `python -m experiments.geometry_variants` | `outputs/geometry_variants/nonuniform_2d_features.png`, grouped feature plots |
| Superposition and Learning Dynamics | `python -m experiments.learning_dynamics` | `outputs/learning_dynamics/dimensionality_over_time.png`, `outputs/learning_dynamics/correlated_3d_trajectory.png` |
| Relationship to Adversarial Robustness | `python -m experiments.adversarial` | `outputs/adversarial/adversarial_vulnerability.png` |
| Superposition in a Privileged Basis | `python -m experiments.privileged_basis` | `outputs/privileged_basis/hidden_relu_sparsity_sweep.png`, hidden/output ReLU comparison plots |
| Computation in Superposition | `python -m experiments.computation` | `outputs/computation/small_abs_w1_w2.png`, `outputs/computation/asymmetric_motif_seed5.png` |
| Phase theory / loss surfaces | `python -m experiments.phase_theory` | `outputs/phase_theory/phase_theory_loss_surfaces.png`, `outputs/phase_theory/phase_theory_minima.png` |
| Polytope classification | `python -m experiments.polytope_geometry` | `outputs/polytope_geometry/polytope_dimensionality.png`, `outputs/polytope_geometry/polytope_classifications.csv` |
| L1 regularization supplement | `python -m experiments.regularization` | `outputs/regularization/l1_regularization_summary.png` |
| Compressed sensing bounds | `python -m experiments.compressed_sensing_bounds` | `outputs/compressed_sensing_bounds/compressed_sensing_bounds.png` |

## Run Modes

- Quick mode is for CPU smoke reproductions and sanity checks:
  `python -m experiments.run_core --quick --output-dir outputs/quick`
- Remaining-section quick mode:
  `python -m experiments.run_remaining --quick --output-dir outputs/remaining_quick`
- Full quick mode:
  `python -m experiments.run_all --quick --output-dir outputs/all_quick --resume --no-progress`
- Paper-size mode keeps the official notebook sizes where practical:
  `python -m experiments.run_core --output-dir outputs/paper_size`
  `python -m experiments.run_remaining --output-dir outputs/remaining_paper_size`
  `CUDA_VISIBLE_DEVICES=6 python -m experiments.run_all --paper-size --output-dir outputs/paper_runs --resume`

The current environment has PyTorch installed but CUDA is not available, so quick mode is the expected first run.

## Higher-Fidelity Defaults

- Non-uniform geometry: `n_features=5`, `n_hidden=2`, `n_instances=41`, `trials=4`, `steps=2000`.
- Correlated geometry: grouped `2x2`, `3x2`, `2x10`, plus sparsity sweep over `S=[0.25, 0.75, 0.85, 0.9, 0.99]`.
- Learning dynamics: 100-feature run with log checkpoints up to 100k steps; correlated 3D run up to 10k steps.
- Adversarial robustness: 20 features, 5 hidden dimensions, 40 sparsity instances, 5 trials of 10k steps for baseline and ReLU models.
- Privileged basis: output-ReLU vs hidden-ReLU comparison, then hidden-ReLU sparsity sweep.
- Computation: untied hidden-ReLU absolute-value task, large sparsity sweep, and the asymmetric motif with fixed `seed=5`.

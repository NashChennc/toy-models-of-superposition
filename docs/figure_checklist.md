# Figure Checklist

This checklist tracks experiment coverage against `Toy Models of Superposition.pdf`.

| Status | Paper target | Local experiment | Notes |
| --- | --- | --- | --- |
| paper-size pass | Demonstrating Superposition | `core` / `experiments.demonstrating_superposition` | ReLU toy model sparsity sweep and intro vectors. |
| paper-size pass | Superposition as a Phase Change | `core` / `experiments.phase_change` | Empirical 2f1h and 3f2h diagrams. |
| paper-size pass | Uniform Geometry | `core` / `experiments.geometry` | Dimensionality and selected weight plots. |
| paper-size pass | Non-uniform / Correlated Geometry | `remaining_empirical` / `experiments.geometry_variants` | Non-uniform, correlated, anticorrelated, grouped feature plots. |
| paper-size pass | Learning Dynamics | `remaining_empirical` / `experiments.learning_dynamics` | Dimensionality over time and 3D trajectory. |
| paper-size pass | Adversarial Robustness | `remaining_empirical` / `experiments.adversarial` | Relative vulnerability and features-per-dimension plots. |
| paper-size pass | Privileged Basis | `remaining_empirical` / `experiments.privileged_basis` | Hidden ReLU comparison and sparsity sweep. |
| paper-size pass | Computation in Superposition | `remaining_empirical` / `experiments.computation` | Absolute-value task and asymmetric motif with `seed=5`. |
| paper-size pass | Phase theory / loss surfaces | `phase_theory` / `experiments.phase_theory` | Numerical expected-loss surfaces and trained-model comparison. |
| paper-size pass | Geometry polytope labels | `polytope_geometry` / `experiments.polytope_geometry` | Classifies dimensionality fractions and feature graph projection. |
| paper-size pass | L1 regularization supplement | `regularization` / `experiments.regularization` | Tests activation regularization as a mitigation direction. |
| paper-size pass | Compressed sensing bound | `compressed_sensing_bounds` / `experiments.compressed_sensing_bounds` | Numerical bound curves from the related-work discussion. |

Run all quick checks:

```bash
python -m experiments.run_all --quick --output-dir outputs/all_quick --resume --no-progress
```

Run paper-size batches on a visible GPU:

```bash
CUDA_VISIBLE_DEVICES=6 python -m experiments.run_all --paper-size --output-dir outputs/paper_runs --resume --only core
CUDA_VISIBLE_DEVICES=6 python -m experiments.run_all --paper-size --output-dir outputs/paper_runs --resume --only phase_theory
CUDA_VISIBLE_DEVICES=6 python -m experiments.run_all --paper-size --output-dir outputs/paper_runs --resume --only geometry
CUDA_VISIBLE_DEVICES=6 python -m experiments.run_all --paper-size --output-dir outputs/paper_runs --resume --only learning
CUDA_VISIBLE_DEVICES=6 python -m experiments.run_all --paper-size --output-dir outputs/paper_runs --resume --only adversarial
CUDA_VISIBLE_DEVICES=6 python -m experiments.run_all --paper-size --output-dir outputs/paper_runs --resume --only computation
CUDA_VISIBLE_DEVICES=6 python -m experiments.run_all --paper-size --output-dir outputs/paper_runs --resume --only supplement
```

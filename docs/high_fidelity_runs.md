# High Fidelity Runs

CUDA is available when commands are run outside the default sandbox. On 2026-05-22,
`nvidia-smi` showed eight NVIDIA A40 GPUs. GPU 6 initially passed a PyTorch CUDA
smoke check, but was later occupied by a VLLM worker; GPU 5 was used for the
full paper-size run.

Recommended command pattern:

```bash
CUDA_VISIBLE_DEVICES=6 python -m experiments.run_all --paper-size --output-dir outputs/paper_runs --resume --only <section>
```

If GPU 6 becomes busy, choose the least occupied A40 from `nvidia-smi`.

## Run Log

| Date | Section | Command | Status | Notes |
| --- | --- | --- | --- | --- |
| 2026-05-22 | CUDA smoke | `CUDA_VISIBLE_DEVICES=6 python ...` | pass | PyTorch saw one A40 and completed a matrix multiply. |
| 2026-05-22 | all paper-size | `CUDA_VISIBLE_DEVICES=5 python -m experiments.run_all --paper-size --output-dir outputs/paper_runs --resume --no-progress` | pass | All six registered experiments completed; manifest has no missing outputs. |

## 2026-05-22 Paper-Size Manifest

| Experiment | Status | Elapsed |
| --- | --- | ---: |
| `core` | completed | 201.66s |
| `remaining_empirical` | completed | 532.77s |
| `phase_theory` | completed | 27.16s |
| `polytope_geometry` | completed | 54.77s |
| `regularization` | completed | 49.45s |
| `compressed_sensing_bounds` | completed | 0.81s |

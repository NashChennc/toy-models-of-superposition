# High Fidelity Runs

CUDA is available when commands are run outside the default sandbox. On 2026-05-22,
`nvidia-smi` showed eight NVIDIA A40 GPUs. GPU 6 had minimal memory use and passed a
PyTorch CUDA smoke check.

Recommended command pattern:

```bash
CUDA_VISIBLE_DEVICES=6 python -m experiments.run_all --paper-size --output-dir outputs/paper_runs --resume --only <section>
```

If GPU 6 becomes busy, use GPU 1.

## Run Log

| Date | Section | Command | Status | Notes |
| --- | --- | --- | --- | --- |
| 2026-05-22 | CUDA smoke | `CUDA_VISIBLE_DEVICES=6 python ...` | pass | PyTorch saw one A40 and completed a matrix multiply. |

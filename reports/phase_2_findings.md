# Phase 2 Findings: Baseline CNN Sanity, Seed-42 Runs & Measured Compute Plan

- **GPU assigned on Colab:** `NVIDIA L4` (`22.03 GB` VRAM, CUDA `13.0`, PyTorch `2.14.1+cu130`)
- **Artifacts:** `results/domain_a/E1_seed42.json`, `results/domain_a/E0_seed42.json`, `results/run_log.md`

## 1. Phase 2 Seed-42 Validation Results (Domain A)

| Run | Train N | Epochs (Best) | Sec / Epoch | Total Time (s) | Peak VRAM (MB) | Train Macro-F1 | Val Macro-F1 | Val Bal-Acc | Val Acc | Val ECE |
|-----|--------:|--------------:|------------:|---------------:|---------------:|---------------:|-------------:|------------:|--------:|--------:|
| `E1` (B-25, 25% raw) | 1104 | 33 (23) | 1.166 | 38.67 | 857.6 | 0.6233 | 0.6196 | 0.6421 | 0.6646 | 0.0995 |
| `E0` (B-100, 100% raw) | 4415 | 40 (33) | 3.105 | 124.40 | 857.6 | 0.6949 | 0.7242 | 0.7224 | 0.7625 | 0.0949 |

### Per-Class Validation F1 & Confusion Matrices (Seed 42)

| Run | NORMAL F1 | BACTERIA F1 | VIRUS F1 | Val Confusion Matrix (rows=true NORMAL/BACTERIA/VIRUS) |
|-----|----------:|------------:|---------:|----------------------------------------------------------|
| `E1` | 0.7455 | 0.7403 | 0.3732 | `[[164, 10, 14], [49, 315, 67], [39, 95, 64]]` |
| `E0` | 0.8426 | 0.8126 | 0.5174 | `[[166, 17, 5], [24, 375, 32], [16, 100, 82]]` |

## 2. Measured Compute Throughput & Phase 3 Estimate

- **Measured baseline throughput on `NVIDIA L4`:** `E1` (1104 imgs) = `1.166 s/epoch` (`38.67 s` total), `E0` (4415 imgs) = `3.105 s/epoch` (`124.40 s` total).
- **Phase 3 job budget:** Each 25% CNN fine-tune / SSL run executes on the same VM with AMP (`batch_size=32..64`), and foundation-model feature extraction (`rad_dino`, `dinov2_base`, `biomedclip`, `densenet121_in`) runs once per backbone+preprocess mode before fast CPU/GPU linear probing (`X1`, `X2`).
- Exact per-run timings for all Phase 3 jobs are logged dynamically in `results/run_log.md` and each result JSON.

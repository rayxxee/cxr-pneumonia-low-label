# Paired Bootstrap Test Comparisons (`reports/tables_paired_bootstrap.md`)

Computed on identical bootstrap resamples (`n_resamples=2000`, `seed=42`) over pooled 3-seed test predictions (and seed 42).

| Comparison (B vs A) | Scope | Macro-F1 (A) | Macro-F1 (B) | Diff (B - A) | 95% Bootstrap CI | Two-Sided p |
|---------------------|-------|-------------:|-------------:|-------------:|------------------|------------:|
| `E7` vs `E1` | pooled (3 seeds) | 0.5897 | 0.8308 | +0.2411 | [+0.2153, +0.2682] | 0.0000 |
| `X1_rad_dino_trim` vs `E1` | pooled (3 seeds) | 0.5897 | 0.8916 | +0.3019 | [+0.2758, +0.3284] | 0.0000 |
| `X1_rad_dino_trim` vs `E7` | pooled (3 seeds) | 0.8308 | 0.8916 | +0.0608 | [+0.0430, +0.0786] | 0.0000 |
| `A4_lora_raddino` vs `E7` | pooled (3 seeds) | 0.8308 | 0.8914 | +0.0606 | [+0.0417, +0.0778] | 0.0000 |
| `X3_freematch_da` vs `E7` | pooled (3 seeds) | 0.8308 | 0.8501 | +0.0193 | [+0.0128, +0.0264] | 0.0000 |
| `X3_freematch_da` vs `E8_fm` | pooled (3 seeds) | 0.8610 | 0.8501 | -0.0108 | [-0.0168, -0.0047] | 0.0000 |
| `X2_rad_dino` vs `X1_rad_dino` | pooled (3 seeds) | 0.8926 | 0.8983 | +0.0057 | [-0.0040, +0.0154] | 0.2600 |
| `X2_rad_dino_trim` vs `X1_rad_dino_trim` | pooled (3 seeds) | 0.8916 | 0.8927 | +0.0011 | [-0.0072, +0.0096] | 0.8130 |

# S1 De-duplicated Test Sensitivity Check (`reports/tables_dedup_sensitivity.md`)

Post-hoc sensitivity on saved `--final` predictions removing test images matching train/val/prior-test by SHA-256 or `pHash <= 2` (`kept=606 / 624`, `removed=18`).

| Exp | Domain | Official Test Macro-F1 (N=624) | Dedup Test Macro-F1 | Delta |
|-----|--------|-------------------------------:|--------------------:|------:|
| `E1` | `domain_a` | 0.5878 ± 0.0186 | 0.5850 ± 0.0182 | -0.0027 |
| `E0` | `domain_a` | 0.6912 ± 0.0205 | 0.6896 ± 0.0215 | -0.0016 |
| `E7` | `domain_a` | 0.8311 ± 0.0328 | 0.8311 ± 0.0337 | +0.0001 |
| `A4_lora_raddino` | `domain_a` | 0.8913 ± 0.0051 | 0.8907 ± 0.0054 | -0.0006 |
| `X1_rad_dino` | `domain_a` | 0.8926 ± 0.0095 | 0.8944 ± 0.0094 | +0.0018 |
| `X1_rad_dino_trim` | `domain_a` | 0.8916 ± 0.0083 | 0.8935 ± 0.0088 | +0.0020 |
| `X1_biomedclip` | `domain_a` | 0.8548 ± 0.0140 | 0.8552 ± 0.0142 | +0.0003 |
| `X2_rad_dino` | `domain_b` | 0.8983 ± 0.0018 | 0.8986 ± 0.0019 | +0.0003 |
| `X2_rad_dino_trim` | `domain_b` | 0.8927 ± 0.0069 | 0.8959 ± 0.0063 | +0.0032 |
| `E8_fm` | `domain_b` | 0.8611 ± 0.0178 | 0.8604 ± 0.0183 | -0.0007 |
| `X3_freematch_da` | `domain_b` | 0.8503 ± 0.0215 | 0.8499 ± 0.0225 | -0.0004 |

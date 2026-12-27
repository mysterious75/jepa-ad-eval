# LSTM-AE DIAGNOSTICS (FD002)

Date: 2026-12-20. Model: fair LSTM-AE v2 checkpoints (val-AUROC selected, 5 seeds), FD002 locked test split (40 engines, 4310 windows). Regimes assigned from the locked 6-regime centers (`condition_stats` in `data/processed_fd002/metadata.json`).

## Measurements (5-seed means)

| Diagnostic | Value |
|---|---|
| Spearman(error, RUL) within engine - median | -0.261 |
| Spearman(error, RUL) within engine - mean | -0.241 |
| Fraction of engines with negative Spearman | 69% |
| Spearman IQR | [-0.788, +0.128] |
| Mean error per regime (6 regimes) | 0.833 - 0.847 (flat) |
| Macro one-vs-rest AUROC of error for regime membership | 0.497 |
| AUROC of flipped score (-error), strict clear set | 0.496 |
| AUROC of normal score (error), strict clear set | 0.504 |

## Honest explanation of the 0.49

The LSTM-AE is not detecting something inverted, and it is not being confused by operating regimes: flipping the score does not help (0.496), the error carries no regime information (0.497), and mean error is essentially identical across all six regimes (0.833-0.847). What the numbers show is a model whose reconstruction error is almost pure noise with respect to health: within an engine the error does tend to rise as RUL falls (69% of engines have negative Spearman, median -0.26), but the effect is weak and inconsistent (a quarter of engines are below -0.79, a quarter above +0.13), so pooled across engines it cancels out to chance-level AUROC. The architecture explains why: an 80x20 window is squeezed into a 32-dim vector taken from the encoder's last hidden state only, so the decoder reconstructs a smoothed average window and its error is dominated by window-to-window noise rather than by degradation. In short, the LSTM-AE underfits to a near-constant reconstruction; the 0.49 is a genuine model-capacity failure, not an evaluation artifact - which is why symmetric val-based checkpoint selection did not rescue it (best val AUROC per seed was only 0.509-0.523).

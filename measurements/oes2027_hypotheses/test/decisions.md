# H1-H8 (test)

> 2026-10-22 00:14 に `python -m cgm_ml.eval.hypotheses`（設定 `hypotheses_test.yaml`、B = 10,000）で作成。

- H1（主）：通った（QWK の差 +0.545、「明確」に当たる）
- H2（主）：通らなかった（SUR の比 0.480、非劣性 type_accuracy 否・degree_qwk 可・false_alarm_rate 可）

| 族 | 仮説 | 検定 | 推定 | p | 補正後の p | 向き | 判定 |
|---|---|---|---|---|---|---|---|
| 主（Holm） | H1 | degree_qwk | +0.545 | 0.0000 | 0.0000 | higher | 有意 |
| 主（Holm） | H1 | type_macro_f1 | +0.433 | 0.0000 | 0.0000 | higher | 有意 |
| 主（Holm） | H2 | sur_ratio_below_0.8 | -0.320 | 0.0000 | 0.0000 | lower | 有意 |
| 副（BH） | H3 | E14-E7 | -0.049 | 0.0000 | 0.0000 | lower | 有意 |
| 副（BH） | H3 | E14-E11 | -0.015 | 0.0000 | 0.0000 | either | 有意 |
| 副（BH） | H3 | E14-E12 | -0.015 | 0.0000 | 0.0000 | either | 有意 |
| 副（BH） | H4 | fa_at_sur | +0.003 | 0.0074 | — | either | 判定しない |
| 副（BH） | H4 | greedy_sur | +0.010 | 0.0006 | 0.0007 | either | 有意 |
| 副（BH） | H6 | ood:qwk | +0.276 | 0.0000 | 0.0000 | higher | 有意 |
| 副（BH） | H6 | ood:macro_f1 | +0.194 | 0.0000 | 0.0000 | higher | 有意 |
| 副（BH） | H6 | ood:sur_cut | +0.045 | 0.0037 | 0.0040 | higher | 有意 |
| 副（BH） | H6 | temporal:qwk | +0.290 | 0.0000 | 0.0000 | higher | 有意 |
| 副（BH） | H6 | temporal:macro_f1 | +0.209 | 0.0000 | 0.0000 | higher | 有意 |
| 副（BH） | H6 | temporal:sur_cut | +0.060 | 0.0000 | 0.0000 | higher | 有意 |
| 副（BH） | H8 | sur | -0.072 | 0.0000 | 0.0000 | lower | 有意 |
| 副（BH） | H8 | qwk | +0.102 | 0.0000 | 0.0000 | higher | 有意 |
| 副（BH） | H5 | judge_overall_win_rate | -0.116 | 1.0000 | 1.0000 | higher | 有意でない |

推定は B − A（B が後に名を挙げた系。E14-E7 なら E14 − E7）。H2 だけは SUR の比 − 0.8（負なら比が 0.8 より小さい）、H6 は（その split での向上）−（ID での向上の半分）。

- 感度分析（train との dHash が 8 ビット以下の写真を除く、16,649 / 16,826 枚）：H1 の QWK の差 +0.542（p 0.0000）、H2 の SUR の比 0.479（p 0.0000）
- H5：from its own analysis。H7：exploratory, from its own analysis。

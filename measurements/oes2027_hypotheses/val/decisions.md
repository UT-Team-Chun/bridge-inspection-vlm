# H1-H8 (val, dry run of the test analysis)

> 2026-10-21 21:27 に `python -m cgm_ml.eval.hypotheses`（設定 `hypotheses_val.yaml`、B = 10,000）で作成。

> val の通し：OOD と temporal は val の流用で、その値に意味はない（コードが最後まで動くことの確認）

- H1（主）：通った（QWK の差 +0.518、「明確」に当たる）
- H2（主）：通った（SUR の比 0.403、非劣性 type_accuracy 可・degree_qwk 可・false_alarm_rate 可）

| 族 | 仮説 | 検定 | 推定 | p | 補正後の p | 向き | 判定 |
|---|---|---|---|---|---|---|---|
| 主（Holm） | H1 | degree_qwk | +0.518 | 0.0000 | 0.0000 | higher | 有意 |
| 主（Holm） | H1 | type_macro_f1 | +0.431 | 0.0000 | 0.0000 | higher | 有意 |
| 主（Holm） | H2 | sur_ratio_below_0.8 | -0.397 | 0.0000 | 0.0000 | lower | 有意 |
| 副（BH） | H3 | E14-E7 | -0.056 | 0.0000 | 0.0000 | lower | 有意 |
| 副（BH） | H3 | E14-E11 | -0.013 | 0.0000 | 0.0000 | either | 有意 |
| 副（BH） | H3 | E14-E12 | -0.019 | 0.0000 | 0.0000 | either | 有意 |
| 副（BH） | H4 | fa_at_sur | +0.003 | 0.0410 | 0.0441 | either | 有意 |
| 副（BH） | H4 | greedy_sur | +0.020 | 0.0000 | 0.0000 | either | 有意 |
| 副（BH） | H6 | ood:qwk | +0.259 | 0.0000 | 0.0000 | higher | 有意 |
| 副（BH） | H6 | ood:macro_f1 | +0.216 | 0.0000 | 0.0000 | higher | 有意 |
| 副（BH） | H6 | ood:sur_cut | +0.083 | 0.0013 | 0.0015 | higher | 有意 |
| 副（BH） | H6 | temporal:qwk | +0.259 | 0.0000 | 0.0000 | higher | 有意 |
| 副（BH） | H6 | temporal:macro_f1 | +0.216 | 0.0000 | 0.0000 | higher | 有意 |
| 副（BH） | H6 | temporal:sur_cut | +0.083 | 0.0013 | 0.0015 | higher | 有意 |
| 副（BH） | H8 | sur | -0.086 | 0.0000 | 0.0000 | lower | 有意 |
| 副（BH） | H8 | qwk | +0.129 | 0.0000 | 0.0000 | higher | 有意 |
| 副（BH） | H5 | judge_overall_win_rate | -0.074 | 0.9987 | 0.9987 | higher | 有意でない |

推定は B − A（B が後に名を挙げた系。E14-E7 なら E14 − E7）。H2 だけは SUR の比 − 0.8（負なら比が 0.8 より小さい）、H6 は（その split での向上）−（ID での向上の半分）。

- 感度分析（train との dHash が 8 ビット以下の写真を除く、4,829 / 4,867 枚）：H1 の QWK の差 +0.512（p 0.0000）、H2 の SUR の比 0.403（p 0.0000）
- H5：from its own analysis。H7：exploratory, from its own analysis。

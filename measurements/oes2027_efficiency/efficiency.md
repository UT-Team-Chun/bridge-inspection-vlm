# 計算と電力量（ジョブの gpu_1hz.csv から）

## 推論

| 系 | GPU | 写真 | GPU 時間 | kWh | 1,000 枚あたり Wh | 枚/秒 |
|---|---|---|---|---|---|---|
| E1 zero-shot, BF16, greedy (test-ID) | GH200 (H100 96 GB) | 16826 | 0.9 | 0.5 | 29.7 | 5.18 |
| E7 SFT, BF16, greedy (test-ID) | GH200 (H100 96 GB) | 16826 | 0.76 | 0.42 | 24.9 | 6.18 |
| E14 RL, BF16, greedy (test-ID) | GH200 (H100 96 GB) | 16826 | 0.76 | 0.43 | 25.3 | 6.14 |
| E7 SFT, BF16, 8 samples (test-ID) | GH200 (H100 96 GB) | 16826 | 2.78 | 1.69 | 100.7 | 1.68 |
| E14 RL, BF16, 8 samples (test-ID) | GH200 (H100 96 GB) | 16826 | 2.76 | 1.67 | 99.2 | 1.69 |
| E2 zero-shot + the manual's guide, BF16, greedy (test-ID) | GH200 (H100 96 GB) | 16826 | 0.9 | 0.51 | 30.4 | 5.18 |
| E3 zero-shot + thinking (up to 2,048 tokens), BF16 (test-ID) | GH200 (H100 96 GB) | 16826 | 3.97 | 2.25 | 133.8 | 1.18 |
| E14 RL, FP8 (Triton), greedy (test-ID) | GH200 (H100 96 GB) | 16826 | 1.03 | 0.55 | 32.6 | 4.54 |
| E14 RL, FP8 (Triton), greedy (test-ID) | RTX PRO 5000 (48 GB) | 16826 | 1.92 | 0.55 | 32.8 | 2.44 |
| E7 SFT, FP8 (Triton), greedy (test-ID) | RTX PRO 5000 (48 GB) | 16826 | 1.94 | 0.55 | 32.9 | 2.42 |
| E1 zero-shot, FP8 (Triton), greedy (test-ID) | RTX PRO 5000 (48 GB) | 16826 | 2.28 | 0.66 | 38.9 | 2.05 |
| E14 RL, FP8 (Triton), 8 samples (test-ID) | RTX PRO 5000 (48 GB) | 16826 | 7.09 | 2.1 | 124.8 | 0.66 |
| E7 SFT, FP8 (Triton), 8 samples (test-ID) | RTX PRO 5000 (48 GB) | 16826 | 7.16 | 2.13 | 126.4 | 0.65 |

## 学習

| 系 | GPU | step | GPU 時間 | kWh | 最大メモリ（GiB） |
|---|---|---|---|---|---|
| SFT by E7's recipe with seed 2 (E18), the whole run on GH200 | GH200 (H100 96 GB) | 1358 | 18.61 | 11.82 | 65.7 |
| GRPO by E14's recipe with seed 2 (E18), the whole run on GH200 (two jobs) | GH200 (H100 96 GB) | 600 | 26.03 | 14.39 | 75.8 |
| E7 SFT, the part on GH200 (269 of 1,358 steps; the rest on Azure's H100 NVL) | GH200 (H100 96 GB) | 269 | 3.74 | 2.35 | 69.2 |

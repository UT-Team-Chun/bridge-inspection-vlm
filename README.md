# Teaching a Vision-Language Model the Bridge Inspection Manual

Code, pre-registration, verifiable-reward implementation, and aggregate evaluation results for the OES 2027 paper:

> **Teaching a Vision-Language Model the Bridge Inspection Manual: Verifiable Rewards and Risk-Aware Selection from Official Inspection Records**
> Ryota Okauchi and Pang-jo Chun (The University of Tokyo)

## Overview

Periodic close-range bridge inspections in Japan record each damage photograph with one of 26 damage types, a condition grade (`a` to `e`), and a short finding written to the Ministry of Land, Infrastructure, Transport and Tourism (MLIT) manual. This repository contains the program-checked manual verifier, post-training pipelines, calibrated sample-selection rule, pre-registration documents, and aggregate test results from our evaluation on 141,430 photographs of 692 national road bridges.

What is included:

- **Manual taxonomy and verifiable reward (`alg/alg/core/inspection_record/`)**: Defines the 25 visual damage types plus `no damage`, 11 damage families, allowed grade scales per type, the severe-damage table (`taxonomy.py`), hard manual rules (`guideline.py`), finding-to-label consistency checks (`consistency.py`), site-unit clustering (`splits.py`), and the composite reward $R(y)$ (`scoring.py`, Eq. 1 in the paper).
- **Training, inference, and risk-aware selection (`ml/src/cgm_ml/`)**:
  - LoRA supervised fine-tuning (`train/sft.py`, `train/sft_hf.py`), offline DPO (`train/dpo.py`) and rejection-sampling fine-tuning (`train/preference.py`), and online GRPO (`train/grpo.py`, `train/grpo_hf.py`, `train/grpo_core.py`).
  - Calibrated $k$-of-8 severe-damage sample selection (`eval/sample_select.py`), piecewise-linear false-alarm comparison at matched severe under-call rate (`eval/matched.py`), paired site-cluster bootstrap and Holm/Benjamini-Hochberg decisions (`eval/statistics.py`, `eval/compare.py`, `eval/hypotheses.py`), conformal risk control (`eval/conformal.py`), text-only LLM judge validation (`eval/judge_meta.py`, `eval/h5.py`), and blind four-engineer evaluation analysis (`expert/`).
- **Pre-registration (`protocol/`)**: The Japanese protocol frozen before any test-split inference (`21cf111`) together with its complete English translation and post-gate protocol log (full `H1`--`H8` hypothesis table in `measurements/oes2027_hypotheses/test/decisions.md`).
- **Aggregate measurements and macro verification (`measurements/`, `paper/`)**: All aggregate JSON outputs from validation, calibration, in-distribution test, temporal (2025), and unseen-office splits, plus the exact scripts generating every number macro and plot in the paper.

## Quick Start

Requires Python 3.12 and [`uv`](https://docs.astral.sh/uv/).

1. **Run the synthetic unit-test suite** (verifies the manual rules, severe-damage table, reward $R(y)$, selection monotonicity, cluster bootstrap, hypothesis tests, and expert-study statistics without needing real photographs):

   ```bash
   make test
   ```

2. **Reproduce every LaTeX number macro and Figure 2 from the aggregate JSON reports** and verify byte-for-byte parity with `paper/generated/*.tex`:

   ```bash
   make verify-paper
   ```

## Repository Structure

```text
.
├── alg/alg/core/
│   ├── inspection_record/   # Manual taxonomy, severe-damage table, rules, reward R(y), site splits
│   └── training/enums.py    # Expert rating and error-reason enumerations
├── ml/
│   ├── configs/             # Frozen evaluation YAML configurations
│   ├── src/cgm_ml/          # Training (SFT/DPO/RFT/GRPO), inference, selection, and evaluation
│   └── tests/               # Synthetic unit tests for alg and cgm_ml
├── protocol/
│   ├── 2026-10-22_oes2027_preregistration_en.md
│   └── 2026-10-22_oes2027_preregistration_ja.md
├── measurements/            # Aggregate JSON and Markdown reports across all splits and ablations
└── paper/
    ├── figures/             # Vector PDF figures and TikZ source for Figure 1
    ├── generated/           # Generated LaTeX macro files included by the manuscript
    └── scripts/             # Macro and figure generators verified by `make verify-paper`
```

## Data Availability

The inspection photographs, bridge names and coordinates, raw MLIT inspection databases, and free-text rater comments cannot be distributed publicly under the research data-sharing agreement with the Kanto Regional Development Bureau of MLIT. All code, pre-registration records, severe-damage definitions, synthetic test fixtures, and aggregate evaluation statistics needed to audit the paper's tables and figures are provided here.

## License

Released under the [MIT License](LICENSE). See [CITATION.cff](CITATION.cff) for citation metadata.

# 2026-10-22 — OES 2027 Pre-registration (Hypotheses, Decision Rules, and Analysis Plan)

> English translation of [`2026-10-22_oes2027_preregistration.md`](../2026-10-22_oes2027_preregistration.md) (finalized before any test inference at commit `21cf111`; current file with post-registration change log through `d0fd83b`, sha256 `e59a45bfc09fc55a24e21a3b0fc4998ca175ff2f2de2ce53628c21b5f204f383`). Translated on 2026-12-07 for readers who do not read Japanese. The Japanese document is the registered version; where the two differ, the Japanese governs. Labels (hypothesis IDs H1–H8, J1–J5, system IDs E0–E24), numbers, hashes, file paths, and code identifiers are kept as in the original. For privacy and operational security in the public release, the two named regional offices in §2 (`11`, `12`) appear as `[office-11]` and `[office-12]`, and the internal on-premises cluster and its 48 GB GPU node appear as `[on-prem-cluster]` and `[on-prem-48GB-node]`.

> Entry type: `analysis` (pre-registration)
> Status: **Finalized** (2026-10-13, user approved). Drafted on 2026-10-09, revised on 2026-10-13 after inspecting validation results, and finalized before a single inference had been run on any test split (advancing gate G1b from its planned 10/23 date). Any change after finalization is appended to the Change Log with its reason; original text is never deleted.
> Pinned commits: evaluation definitions in `5ac1d77` (`taxonomy.py`, `scoring.py`), `da67f98` (`score.py`), and `bc1f4d0` (`sample_select.py`, `matched.py`, `compare.py`, `statistics.py`). The commit SHA freezing this document (`21cf111`) is recorded in the paper and in `NOTES.md` on Miyabi.
> Target paper: OES 2027 (and its CACIE journal extension). Master plan: `oes2027_plan.md`.
> Test-split manifest hash: `f1e58a4108dd31125d0bb00599b4dc47b2ab88e2055c595820edb3f55a4f1268` (sha256 of `docs/research/measurements/20261023_inspection_vlm_dataset_v1/split_manifest.sha256`, committed in `a7b4f07`, matching the copy on Miyabi).

## 1. Research Questions

Using official periodic bridge inspection records from the Kanto Regional Development Bureau of MLIT (693 bridges in the raw corpus, 692 with usable photographs: photograph, member, damage type, condition grade a–e, and short finding), we compare an open vision–language model (Qwen3.8-27B) across three stages:

1. Zero-shot
2. Supervised fine-tuning (SFT with LoRA)
3. Reinforcement learning (RL) on top of SFT using verifiable rewards grounded in the national inspection manual (GRPO in a DAPO-style configuration)

We also evaluate every model paired with the same eight-sample risk-aware selection rule (§4.1).

We ask four questions:
- How much does record accuracy (damage type and condition grade) improve?
- How much do severe under-calls decrease, and how much do false alarms increase or decrease at the same time?
- How much do hard violations of the inspection manual decrease?
- How much of each gain holds in unseen regional offices and in the next inspection year?

## 2. Dataset and Splits (Fixed at Dataset v1 Freeze)

| Split | Contents |
|---|---|
| `train` / `val` / `calib` / `test-ID` | 2024 inspections from offices 01–10, split 75 / 5 / 5 / 15% by site group |
| `test-temporal` | All 2025 inspections from offices 01–10 |
| `test-OOD-office` | All inspections from `11` (`[office-11]`) and `12` (`[office-12]`) |

- The five deep-gold bridges from Paper 1 are fixed in `test-ID`.
- **Unit of splitting**: site groups (bridges within one office sharing a name stem or lying within 300 m in ledger coordinates) merged across duplicate-photograph clusters. Two photographs count as duplicates when they share the same SHA-1 or match on both horizontal and vertical dHash (single-linkage clustering at $\le 5$ dHash bits collapses 655 bridges and 19,241 photographs into one component and is therefore not used).
- **Assignment order**: units containing deep-gold bridges go to `test-ID`; units touching offices 11 or 12 go to `test-OOD`; remaining units containing any 2025 inspection go to `test-temporal`. The rest are split in two steps:
  1. Within each unit's primary office, units are ordered by salted hash and assigned whole by their photograph midpoint into 75% `train` and 25% held-out (stratified by office).
  2. Held-out photographs are divided by salted hash into `val` / `calib` / `test-ID` = 1 : 1 : 3 (moving duplicate-photograph clusters together). Deep-gold units stay entirely in `test-ID` and never enter `val` or `calib`.
  - Reason: site units are coarse; cutting 5% bands at unit granularity skewed `val` (only 4 offices) and `calib` (56% from one office). `calib` must be exchangeable with `test-ID` for conformal risk control, and `val` governs gates G2 and G3.
  - Consequently, `val`, `calib`, and `test-ID` share site units with one another, while none overlaps with `train`.
- **Mixed inspection years**: because any unit with both 2024 and 2025 inspections enters `test-temporal` whole, `test-temporal` contains some 2024 photographs. **Primary `test-temporal` metrics are computed on the `meta.inspection_year == 2025` subset**, with full-split numbers reported alongside. `test-ID` is used as is.
- **Near-duplicate sensitivity check**: we repeat H1 and H2 excluding test photographs whose horizontal + vertical dHash distance to the nearest training photograph (`meta.train_nn_dhash_bits`) is $\le 8$ bits, verifying whether direction and statistical significance hold.
- **Rows without a finding** (damaged records with empty finding text, `has_finding=False`) enter label metrics (type, grade, SUR) only and are excluded from text metrics (fact extraction, LLM judge).
- **Role of `calib`**: selects the threshold $k$ for eight-sample selection (§4.1) and calibrates conformal risk control (H7).
- **Previous-record (`PMR`) rows**: for photographs whose previous inspection grade is known, `rows_pmr.jsonl` is generated with the same `build_row` function as the main export (`PM`, 4,347 / 4,867 photographs = 89% on `val`). Rebuilding `PM` through the same code path is verified to match `rows.jsonl` row for row.
- **SFT training set**: records with a finding; undamaged photographs thinned to 25% (retaining hard negatives); member line dropped in 20% of prompts (setting `P`); previous record appended in 30% of rows that have one (setting `PMR`); records violating hard manual rules (G1–G5) excluded from SFT targets.
- **`eval-core`**: 3,000 `test-ID`, 1,000 `OOD`, and 1,000 `temporal` photographs stratified by (type $\times$ grade) and capped at 60 photographs per bridge (used for LLM judge and human expert evaluation). The 1,000 `temporal` photographs are drawn strictly from 2025 inspections.
- **Image resolution**: capped at 1,024 visual tokens per image (`IMAGE_MAX_TOKEN_NUM=1024`, ~1 MP) in both training and inference, fixed before viewing `val`, with no resolution sweep. Exact visual-token parity between training (`ms-swift`) and inference (`vLLM`) was verified (972 tokens at $1280\times 960$, commit `4a02598`).
- Normalization rules (damage-type codes, allowed grades per type, 11 damage families, severe-damage table, and member classes) are pinned at `alg/core/inspection_record/taxonomy.py` commit `5ac1d77`.

## 3. Systems Compared

| System | Description |
|---|---|
| `E0` | Per-member prior distribution, template finding, and previous-grade copy baselines |
| `E1` | Zero-shot Qwen3.8-27B (reasoning mode off) |
| `E7` | SFT (LoRA on Qwen3.8-27B) |
| `E11` | Offline DPO on top of `E7`, trained on best-vs-worst pairs (reward gap $\ge 0.3$) among eight `E7` samples scored by the verifiable reward |
| `E12` | Offline RFT on top of `E7`, fine-tuned on the highest-reward answer (reward $\ge 0.8$) among the same eight `E7` samples |
| `E14` | Online RL (GRPO, full verifiable reward, 600 steps) on top of `E7` |
| `E15` | `RL-A` reward ablation (format + type + symmetric grade only; removing grade asymmetry and the severe-miss penalty), 300 steps |
| `+ selection` | Decoding/selection rule (§4.1) applied to any model's greedy + 8 sampled answers (corresponding to `E8` in the initial plan) |

- Primary comparisons use the **final checkpoint**; best-on-validation checkpoints are secondary.
- Main tables report BF16 (Miyabi) runs; FP8 (`[on-prem-cluster]`) runs are reported for deployment efficiency and quantization parity.
- `E14` moved at step 200 from Miyabi-G (GH200) to an Azure H100 NVL due to host memory limits on Miyabi-G, resuming from its checkpoint under identical library versions; this is disclosed in the paper.
- Dropped from the initial draft plan (see Change Log): `E9` (rule-constrained decoding), `E10` (verifier reranking), `E16` (`RL-B`), and `E17` (`RL-C`).
- If compute had not permitted `E15`, it would have been deferred to CACIE and noted as unrun (it was completed before G4).

## 4. Primary Metrics

Definitions pinned at commits `5ac1d77` (`scoring.py`), `da67f98` (`score.py`), and `bc1f4d0` (`sample_select.py`, `matched.py`, `compare.py`, `statistics.py`).

- Cluster unit for all confidence intervals and hypothesis tests: site group (`meta.cluster`).
- **Grade QWK** (end-to-end quadratic weighted kappa, treating predicted `no damage` or invalid JSON as grade `a`).
- **Damage-type macro-F1** (over types with at least 50 test photographs).
- **SUR (severe under-call rate)**: fraction of severely damaged photographs whose prediction falls outside the recorded family or below the severe grade range.
- Additional metrics: damage-type accuracy, expected misgrading cost (EMC), hard manual-rule violation rate, finding–label inconsistency rate, and false-alarm rate (FA) on undamaged photographs.

### 4.1 Risk-Aware Selection from Eight Samples and Its Operating Point

- **Generation**: for each photograph, generate 1 greedy answer (temperature 0) and 8 sampled answers (temperature 1.0, top-$p$ 1.0) under identical prompt, 256-token limit, reasoning off, image token cap, and vLLM seed 0 (`cgm_ml.infer.batch`).
- **Selection rule** (`cgm_ml.eval.sample_select.select`):
  - If the greedy answer is already severe (by its own predicted type and grade, never consulting the reference), keep the greedy answer.
  - Otherwise, if at least $k$ of the 8 sampled answers are severe, replace the greedy answer with the first sample having the most frequent severe `(type, grade)` pair (ties broken by first appearance).
  - $k = 9$ reduces identically to greedy decoding.
  - Lowering $k$ is photograph-wise monotonic: severe misses can only decrease and false alarms can only increase.
- **Calibrated operating point**: for each model, pick on `calib` (`PM` setting) the largest $k$ (fewest replacements) achieving $\text{SUR} \le \alpha = 0.15$ (`choose_k`), falling back to $k = 1$ if no $k$ reaches $\alpha$.
  - That fixed $k$ is applied unchanged to `test-ID`, `test-temporal`, and `test-OOD` without re-tuning.
  - $\alpha = 0.15$ (roughly half of `E7`'s validation greedy SUR of 0.279) is fixed before viewing any test data; full $k = 9,\dots,1$ trade-off curves are plotted on test as well.
- **False alarms at matched SUR** (`cgm_ml.eval.matched`, used in H3 and H4):
  - Read FA at $\text{SUR} = 0.15$ by piecewise-linear interpolation along each model's $(k = 9 \to 1)$ curve (attainable by randomizing between adjacent thresholds).
  - If greedy SUR is already $\le 0.15$, use greedy FA.
  - Bootstrap replicates whose curve never reaches $\text{SUR} = 0.15$ are excluded and their share reported; if $> 5\%$ of replicates fail to reach 0.15, that comparison is left **undecided**.
- Inference overhead of generating 8 samples (with shared prompt prefill) is reported in the efficiency analysis.

## 5. Hypotheses and Decision Criteria

| ID | Hypothesis | Decision Rule |
|---|---|---|
| **H1** (primary) | `E7` exceeds `E1` on `test-ID` grade QWK and damage-type macro-F1 | Paired site-cluster bootstrap ($B = 10{,}000$); Holm correction across the primary family; "clear improvement" requires $\Delta\text{QWK} \ge +0.10$ |
| **H2** (primary) | **`E14` + selection (at calibrated $k$) lowers `test-ID` SUR by at least 20% relative to `E7` greedy**, while remaining non-inferior on type accuracy, QWK, and false alarms | SUR ratio (`E14` / `E7`) $< 0.80$ via one-sided bootstrap $p$ (Holm-adjusted in the primary family) **and** 95% CI bounds satisfying $\Delta\text{type acc lo} > -0.01$, $\Delta\text{QWK lo} > -0.01$, and $\Delta\text{FA hi} < +0.01$. All four conditions must hold |
| **H3** (secondary) | At matched $\text{SUR} = 0.15$, `E14` has lower FA than `E7` (isolating RL's effect), and is also compared against `E11` (DPO) and `E12` (RFT) | Two-sided paired cluster bootstrap $p$ on matched-SUR FA differences; 3 comparisons in the secondary family under Benjamini–Hochberg (BH) |
| **H4** (secondary) | Reward ablation: `E15` (`RL-A`, 300 steps) vs `E14` (300 steps) on matched-SUR FA and greedy SUR | Two-sided (direction unspecified); secondary family (BH) |
| **H5** (secondary) | `E14` improves fact precision / finding–label consistency and achieves $> 50\%$ win rate under a validated LLM judge | One-sided win rate $> 0.5$ on discordant `eval-core` records under validated primary judge; secondary family (BH) |
| **H6** (secondary) | Gains from H1 (QWK, macro-F1 over `E1`) and H2 (SUR reduction over `E7` greedy) retain at least 50% of their `test-ID` magnitude on both `test-OOD` and `test-temporal` | Independent site-cluster bootstrap of $(\Delta_{\text{split}} - 0.5\,\Delta_{\text{ID}})$, one-sided $p$ across 6 tests in the secondary family (BH), using the `calib`-fixed $k$ |
| **H7** (exploratory) | Fraction of records automatically accepted by conformal risk control is larger for `E14` than `E7` | Exploratory description at target risk $\alpha = 0.5\%$ (plus $0.25\%, 1\%, 2\%$) |
| **H8** (secondary) | Supplying the previous record (`E7 PMR` vs `E7 PM` on `test-ID` photographs with a previous grade) lowers SUR and raises QWK | Two-sided paired cluster bootstrap on 2 metrics in the secondary family (BH); `E14 PMR` + selection is reported descriptively |

- **Why H2 compares against `E7` greedy**: tests whether the deployed risk-aware pipeline outperforms standard greedy deployment of SFT without degrading overall accuracy; H3 separately isolates RL's own contribution at matched SUR.
- **Note on H8**: inspectors retain the previous grade on ~87% of validation records; agreement with official records therefore reflects temporal carry-over as well as visual evidence, which must be stated explicitly.
- Secondary family (BH): H3 (3 tests), H4 (2 tests), H5 (1 test if judge passes validation), H6 (6 tests), and H8 (2 tests).

## 6. Instrument Validation Before Test Scoring

- **Fact extractor**: checked against structured columns on inspector findings; requires $P \ge 0.95, R \ge 0.90$ on damage type and member (dimensions falling short are treated as exploratory only).
- **LLM judge** (`cgm_ml.eval.judge_meta`): validated on `val` using up to 1,000 `E6` (pilot SFT) outputs whose type and grade match the reference, against 7 planted corruptions (2 type, 1 grade, 1 member, 2 progression, 1 hallucinated damage) plus meaning-preserving neutral paraphrases:
  - Pairwise preference must choose the uncorrupted record in $\ge 90\%$ of cases in both presentation orders with $\ge 90\%$ order consistency.
  - Rubric scoring (1–5) must score the uncorrupted record strictly higher in $\ge 90\%$ of cases.
  - Neutral controls must shift preference or score in $\le 10\%$ of cases ($n \ge 30$ per check). Only dimensions passing every corruption and control are eligible; `overall` must pass all checks.
- **Human consistency reference**: estimated from previous-cycle inspector grades (stating carry-over and symmetric-noise caveats).
- **Blind human expert evaluation**: Excel workbooks reporting pairwise preference, usability, inter-/intra-rater reliability, and agreement with automatic metrics (Kendall's $\tau$, Cohen's $\kappa$).

## 7. Operational Rules and Gate G4

- At RL step 50, raising sampling temperature to 1.2 was pre-authorized only if $> 70\%$ of groups had zero reward variance (not triggered).
- Reward-hacking stop triggers: rising reward accompanied by falling held-out extractor/judge quality, collapsed grade distribution, or sudden entropy collapse.
- **Gate G3 (recorded 2026-10-13 on `val`)**: `E14` at 300 steps reduced greedy SUR by 4% ($0.279 \to 0.267$), short of the 10% greedy gate that would have promoted offline `E12`. Because `E14` + selection halved SUR ($-50\%$ at $k = 2$) and achieved lower matched-SUR false alarms than both `E11` and `E12` ($p \le 0.01$), we kept online `E14` as the primary RL candidate to 600 steps while retaining `E11` and `E12` in all tables, recording this as an explicit gate deviation to disclose in the paper.
- **Test sealing and Gate G4**: test inference outputs may be generated ahead of time if sealed by SHA-256 without scoring. Gate G4 opens the test split once all six conditions are committed (`infra/repro/g4_check.py`):
  1. Sealed test outputs exist with verified prompt parity for every registered system.
  2. Calibrated thresholds $k$ are recorded on `calib`.
  3. Extractor and LLM judge validation results are committed on `val`.
  4. All test evaluation, multiple-testing, non-inferiority, and figure/table scripts are committed and verified end-to-end on `val`.
  5. All adjustable parameters (conformal $\alpha$ grid, subset definitions) are fixed in writing.
  6. Contingency reporting rules (§8) are reviewed against the final system list.

## 8. Pre-Specified Contingency Rules

1. **If H2 fails for online RL (`E14` + selection) and offline DPO (`E11`) or RFT (`E12`) passes H2, promote the passing offline system as the primary recommended system.**
2. If selection alone works and RL adds nothing, present calibrated selection as the practical contribution and report RL honestly as a null/negative result.
3. If SFT already reaches $\ge 90\%$ of the human consistency ceiling, discuss label noise as a ceiling on further gains.
4. *(Added 2026-10-21 before G4)* If H2 fails (either SUR ratio $\ge 0.80$ or any non-inferiority bound misses) while H3 (`E14` vs `E7` at matched SUR) passes: frame RL's contribution strictly as **false-alarm reduction at a matched severe under-call rate**, never claiming "20% fewer misses at no cost," and report H2's failure in full.
5. If H1 is statistically significant but $\Delta\text{QWK} < +0.10$, describe SFT's gain as statistically significant rather than large.
6. If any zero-shot proprietary frontier model matches or exceeds `E7` or `E14` + selection on test, make no superiority claim on accuracy and note on-premises privacy and cost as the open-model advantages.
7. If H6 fails on `OOD` or `temporal`, state as a limitation that less than half the gain transferred and recommend per-office/per-year re-calibration before deployment.
8. *(JSCE companion paper rules for J1, J2, J4)* Report equivalence only for models passing TOST within $\pm 0.02$; keep J2 descriptive if its $\Delta\kappa$ 95% CI spans 0.
9. For H7, report the full $\alpha \in \{0.25\%, 0.5\%, 1\%, 2\%\}$ grid alongside primary $\alpha = 0.5\%$ because model ordering reverses across risk levels.

## Change Log

- **2026-10-09**: Initial draft created; two-stage held-out split (`val` / `calib` / `test-ID`), 2025-only `eval-core` temporal draw, image token cap (`1024`), site-unit clustering, hard-rule filtering for SFT, and LLM judge validation thresholds ($\le 0.10$ neutral-control shift, set before running any judge) added.
- **2026-10-13**: Revised after `val` inspection (`2026-10-12_oes2027_e14_g3.md`), prior to any test inference:
  - Separated H2 (deployed `E14` + selection vs `E7` greedy) from H3 (matched-SUR false alarms isolating RL).
  - Finalized v2 selection rule (§4.1: count `(type, grade)` pairs and preserve severe greedy answers, ensuring monotonicity), $\alpha = 0.15$, and calibration rule on `calib`.
  - Replaced original H4 (manual-violation ablation, moot because `E7` already achieved 0.000 violations) with reward-asymmetry ablation `E15` (`RL-A`) vs `E14`; dropped `E9`, `E10`, `E16`, `E17`.
  - Added H8 (previous-record `PMR` comparison), split `E11` (DPO) and `E12` (RFT), and logged the G3 deviation and `E14`'s checkpoint resume on Azure H100 NVL.
  - **Finalized (`21cf111`)** with user approval, pinned evaluation commits, and recorded `split_manifest.sha256` (`f1e58a41...`).
- **2026-10-13 (post-finalization, before G4)**: Added zero-shot proprietary model baseline (initially GPT-5.6-sol on `val`, updated to **GPT-6.1 Sol** on `val`, `test-ID`, and `eval-core` OOD/temporal; outputs sealed until G4; descriptive only, outside H1–H8).
- **2026-10-15 (before G4)**:
  - Registered exploratory **four-base-model comparison**: Gemma 4 31B (`E22`), Qwen3.5-9B (`E23`), and LLM-jp-4-VL-9B (`E24`) evaluated zero-shot, after SFT, and after 300 GRPO steps + selection using the exact same recipe and `calib` $k$ rule (outside H1–H8; sealed until G4).
  - Scheduled the blind human expert evaluation after G4 because `eval-core` items come from `test-ID` (one 200-item study for OES 2027; detailed follow-up deferred to CACIE).
  - Fixed a 1-token newline discrepancy between `ms-swift` training prompts and inference prompts (`0664741`), added automated `prompt_parity` checks to every evaluation job, regenerated all `val`, `calib`, and sealed `test` outputs with exact token parity (zero test outputs viewed).
- **2026-10-19 (before G4)**: Implemented exact-formula GRPO in Hugging Face Transformers (`cgm_ml.train.grpo_hf`, `grpo_core`, commit `65a72f7`) so LLM-jp-4-VL-9B (`E24`) runs 300 GRPO steps under identical DAPO/advantage settings, and removed HF's default `top_k=50` when sampling 8 completions so all models use unrestricted `top_p=1.0, T=1.0` (resealed before G4).
- **2026-10-20 (before G4)**: Registered exploratory analyses `J1`–`J5` for the companion Japanese JSCE paper (cross-architecture equivalence TOST, error-overlap $\kappa$, per-damage breakdown, data-scaling curve on Qwen3.5-9B, and compute cost; outside H1–H8).
- **2026-10-21 (before G4)**:
  - Replaced calendar-date G4 with the six objective readiness conditions in §7 (`g4_check.py`).
  - Expanded descriptive zero-shot proprietary baselines to five frontier models at high reasoning effort: **GPT-6.1 Sol, GPT-6 Astra, Claude Opus 5.5, Claude Fable 5.1, and Gemini 4 Argon** (all five run to completion and sealed before G4).
  - Pinned exact multiple-testing families (Holm over 3 primary tests; BH over secondary tests), H6 bootstrap difference formula, H7 conformal risk grid (`0.25%, 0.5%, 1%, 2%`), and contingency items §8.4–8.9.
  - Completed `val` meta-validation of LLM judges (`h5_val.yaml`): **Claude Opus 5.5** passed type, grade, member, faithfulness, and overall (0% pairwise shift on neutral paraphrases), with **GPT-6 Astra** as secondary descriptive judge; fact extractor precision on `val` (`0.896`, `0.946`) fell below `0.95`, so fact metrics became descriptive per §6; added greedy-vs-greedy judge comparison alongside deployed-vs-greedy to separate RL's writing style from selection's severity shift.
  - **2026-10-21 22:15 — Passed Gate G4 (`3f54f93`)**: `g4_check.py` verified 29/29 sealed systems before any test result had been viewed; test scoring executed once via `infra/repro/run_test_analyses.sh`.
- **2026-10-22 to 2026-10-23 (post-G4 exploratory additions, stated as post-test in the paper; H1–H8 decisions `c6b76e9` unchanged)**:
  - `E18`: second random seed for SFT and 600-step GRPO on Miyabi GH200 (plus FP8 parity on `[on-prem-48GB-node]`).
  - `E2`, `E3`, `E4` zero-shot prompt variants on Qwen3.8-27B (manual grading table, 2,048-token reasoning budget, and 8-nearest SigLIP 2 training-record exemplars), Claude Opus 5.5 with the manual grading table, and a non-VLM **8-nearest-neighbor retrieval majority vote** baseline.
  - **FP8 deployment evaluation**: `fp8_per_block` ($128\times 128$) with the shared Triton linear backend across Miyabi H100 and `[on-prem-48GB-node]` (48 GB GPU) on `E1`, `E7`, and `E14-600`.
  - **Inspection-blackboard exclusion check**: zero-shot VLM detection of visible chalkboards/whiteboards and damage/grade text, re-evaluating main metrics after excluding blackboard photographs.
  - **Calibration & efficiency**: 10-bin ECE, Brier score, AURC, and GPU Wh / throughput from 1 Hz telemetry (`gpu_1hz.csv`).
- **2026-10-24 to 2026-10-25 (post-G4 exploratory additions)**:
  - JSCE companion analyses (`shared_errors`, `main_damages`, non-`a` human grade-retention statistics).
  - **Paired per-base-model RL vs own-SFT comparison** ($B = 10{,}000$ site-cluster bootstrap on greedy metrics and matched-SUR FA across all four base models) and **type-preserving sample selection** (`--keep-type`, counting only severe samples matching the greedy damage type).
- **2026-11-19 to 2026-11-20 (post-G4, before distributing or receiving any main-study expert ratings)**:
  - Completed a 10-item `val` pilot with one engineer (`R1`), refined the workbook quick-reference sheet with verbatim manual boundaries (coating deterioration vs corrosion, leakage types) and clarifying that findings are photograph captions rather than bridge-level diagnoses, added `missing_location` and `missing_quantity` to Q4, and implemented `cgm_ml.expert.reveal` (held back until all workbooks return).
  - Built the frozen 4-rater blind study (`cgm_ml.expert.study build --raters R1 R2 R3 R4`, config sha256 `8eb1b52f...`, key sha256 `72363d76...`): 268 rows across 12 workbooks (200 unique discordant `eval-core` `test-ID` items, 40 inter-rater overlaps, 16 swapped intra-rater duplicates, 12 attention checks; 3 workbooks of 23/23/21 rows per rater). Pre-specified sensitivity analyses excluding pilot rater `R1` (`--without-rater R1`) and excluding any bridge marked familiar (`見覚えあり`).
- **2026-12-02 (post-G4, recorded before computation)**:
  - Following a three-reviewer audit of the draft against this pre-registration, applied **§8 item 1** (which had been overlooked at G4): ran H2's exact $B = 10{,}000$ cluster-bootstrap procedure on offline `E11` + selection ($k = 1$) and `E12` + selection ($k = 2$) vs `E7` greedy (`cgm_ml.eval.oes_review`), promoting any offline method meeting all four H2 deployment criteria as the paper's recommended deployed system while reporting `E14` + selection's H2 failure, H3 matched-SUR false-alarm reduction, the G3 gate deviation, and the step-200 GH200 $\to$ Azure H100 NVL move in full.
  - Pre-specified four diagnostic breakdowns before computing them: (a) damaged vs undamaged accuracy and "no damage" under-call rates, (b) a two-sided $(k, m)$ selection control on `E7`/`E11`/`E12`/`E14` samples calibrated on `calib`, (c) absolute `test-temporal` (2025) and `test-OOD` metrics and target-$\alpha$ compliance, and (d) exact site-cluster counts per split.
  - Pre-registered and ran `E12` (SFT + RFT, the recommended system under §8.1) greedy and 8-sample inference on `test-temporal` (24,505 photographs) and `test-OOD` (15,578 photographs) using its `calib` $k = 2$ (`cgm_ml.eval.oes_e12_splits`), hashing outputs prior to scoring and reporting all metrics and kept-gain shares descriptively alongside H6.

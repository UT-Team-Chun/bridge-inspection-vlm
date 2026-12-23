# Reproducibility targets for Bridge Inspection VLM (OES 2027)
#
#   make test          -- run synthetic unit tests for the manual taxonomy, verifiable reward,
#                         risk-aware selection, site-cluster bootstrap, and expert evaluation
#   make verify-paper  -- regenerate all paper LaTeX macros and Figure 2 from measurements/
#                         and verify exact match against paper/generated/*.tex

SPLIT ?= test_id
M = measurements

.PHONY: test verify-paper

test:
	cd ml && uv run --group dev --group analysis --group report pytest

verify-paper:
	@mkdir -p tmp_verify/figures
	PYTHONPATH=alg python3 paper/scripts/overview_rewards.py tmp_verify/overview_rewards.tex
	python3 paper/scripts/make_macros.py $(M)/oes2027_progress/$(SPLIT)/metrics.json $(SPLIT) tmp_verify/results_$(SPLIT).tex \
		--hypotheses $(M)/oes2027_hypotheses/test/decisions.json \
		--h5 $(M)/oes2027_h5/test/h5.json \
		--conformal $(M)/oes2027_conformal/test/conformal.json \
		--rl-models $(M)/oes2027_rl_models/rl_models.json
	python3 paper/scripts/make_macros.py $(M)/oes2027_post_g4/test_id/metrics.json postg4 tmp_verify/postg4.tex \
		--calibration $(M)/oes2027_calibration/calibration.json \
		--efficiency $(M)/oes2027_efficiency/efficiency.json \
		--same $(M)/oes2027_fp8/same_answers.json
	python3 paper/scripts/make_macros.py $(M)/oes2027_fp8/test_id/metrics.json fp8 tmp_verify/fp8.tex
	python3 paper/scripts/make_macros.py $(M)/oes2027_seed/test_id/metrics.json seed tmp_verify/seed.tex
	python3 paper/scripts/make_review_macros.py $(M)/oes2027_review/review.json tmp_verify/review.tex \
		$(M)/oes2027_hypotheses/test/decisions.json \
		$(M)/oes2027_rl_models/rl_models.json \
		$(M)/oes2027_review/e12_splits.json
	python3 paper/scripts/make_expert_macros.py $(M)/oes2027_expert/analysis.json tmp_verify/expert.tex $(M)/oes2027_expert/rft_overlap.json
	cd ml && uv run --group report python ../paper/scripts/make_figures.py \
		../$(M)/oes2027_progress/$(SPLIT)/metrics.json ../tmp_verify/figures \
		--systems E7 E11 E12 E14-600 \
		--base-models ../$(M)/oes2027_base_models/$(SPLIT)/metrics.json --height 1.6
	@for f in overview_rewards.tex results_test_id.tex postg4.tex fp8.tex seed.tex review.tex expert.tex; do \
		diff -u paper/generated/$$f tmp_verify/$$f || exit 1; \
	done
	@rm -rf tmp_verify
	@echo "OK: all 7 generated LaTeX macro files and fig_curves.pdf reproduced identically from measurements/."

"""Tests for cgm_ml.train.grpo_hf's tensors and loss (CPU; skipped without torch/transformers)."""

import json
import re
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("peft")

from alg.core.inspection_record.scoring import GoldRecord, gold_to_json  # noqa: E402
from cgm_ml.rewards import PRESETS, FormatAlarm  # noqa: E402
from cgm_ml.train.grpo_hf import (  # noqa: E402
    QWEN_LORA_TARGETS,
    REWARD_NAMES,
    Group,
    answer_text,
    completion_mask,
    dapo_loss,
    group_batch,
    policy_logps,
    score_groups,
    step_metrics,
    stop_ids_for,
    token_logps,
)

PAD = 0


def _group(completions: list[list[int]], stopped: list[bool]) -> Group:
    return Group(
        row={"gold": "", "setting": "PM"},
        prompt_ids=torch.tensor([10, 11, 12]),
        images={"pixel_values": torch.zeros((2, 3, 4, 4))},
        completions=completions,
        stopped=stopped,
        texts=[""] * len(completions),
    )


def test_group_batch_right_pads_prompt_and_completions() -> None:
    group = _group([[1, 2, 99], [3, 99], [4, 5, 6]], [True, True, False])
    inputs, ids, width = group_batch(group, PAD)
    assert width == 3
    assert inputs["input_ids"].tolist() == [
        [10, 11, 12, 1, 2, 99],
        [10, 11, 12, 3, 99, PAD],
        [10, 11, 12, 4, 5, 6],
    ]
    assert inputs["attention_mask"].tolist() == [[1] * 6, [1] * 5 + [0], [1] * 6]
    assert ids.tolist() == [[1, 2, 99], [3, 99, PAD], [4, 5, 6]]
    assert inputs["pixel_values"].shape == (6, 3, 4, 4)  # 2 tiles per row, 3 rows
    assert inputs["image_flags"].shape == (6, 1)
    assert "mm_token_type_ids" not in inputs  # LLM-jp has no modality ids
    mask = completion_mask(group, width)
    assert mask.tolist() == [[True] * 3, [True, True, False], [False] * 3]  # overlong filter
    assert completion_mask(group, width, overlong_filter=False)[2].tolist() == [True] * 3


def test_group_batch_repeats_a_qwen_photograph_for_each_completion() -> None:
    group = _group([[1, 99], [2, 99]], [True, True])
    group.images = {
        "pixel_values": torch.arange(12.0).reshape(6, 2),  # 6 patches of one photograph
        "image_grid_thw": torch.tensor([[1, 2, 3]]),
    }
    group.prompt_types = torch.tensor([0, 1, 0])  # the middle prompt token is the image
    inputs, _, _ = group_batch(group, PAD, "qwen")
    assert inputs["mm_token_type_ids"].tolist() == [[0, 1, 0, 0, 0], [0, 1, 0, 0, 0]]
    assert (
        inputs["pixel_values"].shape == (12, 2) and inputs["pixel_values"].dtype == torch.bfloat16
    )
    assert torch.equal(inputs["pixel_values"][6:].float(), group.images["pixel_values"])
    assert inputs["image_grid_thw"].tolist() == [[1, 2, 3], [1, 2, 3]]
    assert "image_flags" not in inputs


def test_qwen_lora_covers_the_language_model_only_as_e23() -> None:
    def adapted(name: str) -> bool:
        return re.fullmatch(QWEN_LORA_TARGETS, name) is not None  # peft matches a string in full

    for module in ("linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj",
                   "self_attn.q_proj", "self_attn.o_proj", "mlp.down_proj"):  # fmt: skip
        assert adapted(f"model.language_model.layers.3.{module}"), module
    assert not adapted("model.visual.blocks.0.attn.qkv")
    assert not adapted("model.visual.merger.linear_fc1")
    assert not adapted("lm_head")


def test_qwen_stops_at_the_turn_end_and_reads_the_answer_without_it() -> None:
    vocab = {"<|im_end|>": 7, "<|endoftext|>": 8}

    class Tokenizer:
        def convert_tokens_to_ids(self, token: str) -> int:
            return vocab[token]

        def decode(self, ids: list[int], *, skip_special_tokens: bool) -> str:
            words = {1: '{"a": 1}', 7: "<|im_end|>"}
            return "".join(words[i] for i in ids if not (skip_special_tokens and i in (7, 8)))

    assert stop_ids_for(Tokenizer(), "qwen") == [7, 8]
    assert answer_text(Tokenizer(), [1, 7], "qwen") == '{"a": 1}'


def test_token_logps_is_log_softmax_at_the_ids() -> None:
    logits = torch.randn(2, 3, 7, dtype=torch.bfloat16)
    ids = torch.tensor([[1, 6, 0], [2, 2, 5]])
    expected = torch.log_softmax(logits.float(), -1).gather(-1, ids.unsqueeze(-1)).squeeze(-1)
    assert torch.allclose(token_logps(logits, ids), expected, atol=1e-6)


def test_policy_logps_reads_the_logits_before_each_completion_token() -> None:
    """A model that puts all mass on the next input token: every completion token gets ~log 1."""
    vocab = 120

    def model(**kw: torch.Tensor) -> SimpleNamespace:
        ids, keep = kw["input_ids"], kw["logits_to_keep"]
        logits = torch.full((*ids.shape, vocab), -30.0)
        logits[:, :-1, :].scatter_(-1, ids[:, 1:].unsqueeze(-1), 30.0)  # position t predicts t+1
        return SimpleNamespace(logits=logits[:, -keep:, :])

    group = _group([[1, 2, 99], [3, 99]], [True, True])
    inputs, ids, width = group_batch(group, PAD)
    logps = policy_logps(model, inputs, ids, width)
    mask = completion_mask(group, width)
    assert logps.shape == (2, 3)
    assert torch.all(logps[mask] > -1e-6)  # an off-by-one would read the wrong position


def test_dapo_loss_is_the_token_sum_over_the_generation_batch() -> None:
    logps = torch.tensor([[-1.0, -2.0], [-0.5, -0.1]], requires_grad=True)
    adv = torch.tensor([1.5, -0.5])
    mask = torch.tensor([[True, True], [True, False]])
    loss, counts = dapo_loss(logps, logps.detach(), adv, mask, normalizer=10.0, micro_batches=4)
    # r = 1: the loss is -sum(A over kept tokens) / normalizer / micro-batches
    assert loss.item() == pytest.approx(-(1.5 + 1.5 - 0.5) / 10 / 4)
    loss.backward()
    assert logps.grad.flatten().tolist() == pytest.approx([-1.5 / 40, -1.5 / 40, 0.5 / 40, 0.0])
    assert counts == {"low": 0.0, "high": 0.0, "tokens": 3.0}


def test_dapo_loss_clips_the_ratio_like_ms_swift() -> None:
    old = torch.zeros(1, 3)
    logps = torch.log(torch.tensor([[1.5, 1.1, 0.7]])).requires_grad_()  # r = 1.5, 1.1, 0.7
    loss, counts = dapo_loss(
        logps, old, torch.tensor([1.0]), torch.ones(1, 3, dtype=torch.bool), 3.0, 1
    )
    loss.backward()
    # A > 0: r above 1.28 is clipped (no gradient), r below 0.8 is not (min keeps r A)
    assert logps.grad[0, 0].item() == 0.0
    assert logps.grad[0, 1].item() == pytest.approx(-1.1 / 3)
    assert logps.grad[0, 2].item() == pytest.approx(-0.7 / 3)
    assert counts["high"] == 1.0 and counts["low"] == 0.0


def test_score_groups_sums_the_weighted_terms() -> None:
    gold = gold_to_json(GoldRecord("腐食", "d", input_text="部材: 主桁"))
    good = json.dumps(
        {
            "finding": "主桁に腐食が見られる。",
            "damage_type": "腐食",
            "degree": "d",
            "secondary": [],
        },
        ensure_ascii=False,
    )
    group = _group([[1, 99], [2, 99]], [True, True])
    group.row = {"gold": gold, "setting": "PM"}
    group.texts = [good, "not json"]
    alarm = FormatAlarm(limit=2)
    score_groups([group], PRESETS["full"], alarm)
    assert set(group.terms) == set(REWARD_NAMES)
    assert group.rewards[1] == -1.0  # the format gate
    assert group.rewards[0] == pytest.approx(sum(group.terms[t][0] for t in group.terms))
    assert group.rewards[0] > 0.5 and alarm.passed == 1
    metrics = step_metrics([group], resampled=0, fell_back=False, clip={"tokens": 4.0})
    assert metrics["reward"] == pytest.approx(sum(group.rewards) / 2)
    assert metrics["frac_reward_zero_std"] == 0.0
    assert "rewards/InspectionRecordReward_format/mean" in metrics

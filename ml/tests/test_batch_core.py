"""Tests for engine-independent batch inference under the job contract (CPU only)."""

import json
from pathlib import Path
from typing import Any

import pytest

from cgm_ml.contract.config import parse_contract_args
from cgm_ml.contract.job_contract import JobContract
from cgm_ml.infer.batch_core import (
    GEMMA4,
    LLMJPVL,
    QWEN,
    image_bounds,
    images_per_prompt,
    load_rows,
    model_family,
    run_batch,
    TEMPLATE_IMAGE,
    to_template_messages,
)


def _rows(n: int) -> list[dict[str, Any]]:
    return [
        {
            "id": f"item-{i}",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "<image>\n部材: 主桁"},
                {"role": "assistant", "content": "target"},
            ],
            "images": [],
        }
        for i in range(n)
    ]


class FakeEngine:
    def __init__(self) -> None:
        self.seen: list[str] = []

    def __call__(self, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        self.seen.extend(row["id"] for row in rows)
        return [
            {"id": row["id"], "completions": ["{}"], "prompt_tokens": 10, "output_tokens": [3]}
            for row in rows
        ]


def _cfg(tmp_path: Path, work: int, env: dict[str, str] | None = None) -> Any:  # noqa: ANN401
    tokens = [
        "--job-id", "batch-test", "--kind", "batch_item", "--work-units", str(work),
        "--chunk-units", "4", "--checkpoint-dir", str(tmp_path / "ckpt"),
        "--resume-from", str(tmp_path / "ckpt"), "--resume-policy", "if-present",
        "--status-file", str(tmp_path / "status.json"), "--attempt", "a1",
    ]  # fmt: skip
    return parse_contract_args(tokens, env=env or {})


def _outputs(out: Path) -> list[str]:
    lines = (out / "outputs.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line)["id"] for line in lines]


def test_full_run_writes_ordered_outputs_and_summary(tmp_path: Path) -> None:
    engine = FakeEngine()
    cfg = _cfg(tmp_path, 10)
    code = run_batch(cfg, _rows(10), engine, tmp_path / "out",
                     contract=JobContract(cfg, install_signals=False))  # fmt: skip
    assert code == 0
    assert _outputs(tmp_path / "out") == [f"item-{i}" for i in range(10)]
    summary = json.loads((tmp_path / "out" / "summary.json").read_text())
    assert summary == {"items": 10, "completions": 10, "prompt_tokens": 100, "output_tokens": 30}


def test_stop_and_resume_never_repeats_an_item(tmp_path: Path) -> None:
    first = FakeEngine()
    cfg_stop = _cfg(tmp_path, 10, env={"CGM_FORCE_STOP_AT": "4"})
    code = run_batch(cfg_stop, _rows(10), first, tmp_path / "out",
                     contract=JobContract(cfg_stop, install_signals=False))  # fmt: skip
    assert code == 0
    assert not (tmp_path / "out" / "outputs.jsonl").exists()
    stray = tmp_path / "out" / "parts" / "part-000000008-000000012.jsonl"
    stray.write_text("{}\n", encoding="utf-8")  # a chunk finished after the checkpoint
    second = FakeEngine()
    cfg = _cfg(tmp_path, 10)
    code = run_batch(cfg, _rows(10), second, tmp_path / "out",
                     contract=JobContract(cfg, install_signals=False))  # fmt: skip
    assert code == 0
    assert not stray.exists()
    assert set(first.seen).isdisjoint(second.seen)
    assert _outputs(tmp_path / "out") == [f"item-{i}" for i in range(10)]


def test_tampered_part_refuses_resume(tmp_path: Path) -> None:
    cfg_stop = _cfg(tmp_path, 10, env={"CGM_FORCE_STOP_AT": "4"})
    run_batch(cfg_stop, _rows(10), FakeEngine(), tmp_path / "out",
              contract=JobContract(cfg_stop, install_signals=False))  # fmt: skip
    part = next((tmp_path / "out" / "parts").glob("part-*.jsonl"))
    part.write_text("tampered\n", encoding="utf-8")
    cfg = _cfg(tmp_path, 10)
    code = run_batch(cfg, _rows(10), FakeEngine(), tmp_path / "out",
                     contract=JobContract(cfg, install_signals=False))  # fmt: skip
    assert code != 0


def test_wrong_result_count_fails_the_job(tmp_path: Path) -> None:
    cfg = _cfg(tmp_path, 4)
    code = run_batch(cfg, _rows(4), lambda rows: rows[:1], tmp_path / "out",
                     contract=JobContract(cfg, install_signals=False))  # fmt: skip
    assert code != 0


def test_more_work_than_items_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="exceed"):
        run_batch(_cfg(tmp_path, 5), _rows(3), FakeEngine(), tmp_path / "out")


def test_load_rows_assigns_ids_limits_and_resolves_images(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_text(
        '{"a": 1, "images": ["images/p.jpg", "/abs/q.jpg"]}\n{"id": "x"}\n{"a": 3}\n',
        encoding="utf-8",
    )
    rows = load_rows(path, limit=2)
    assert [row["id"] for row in rows] == ["0", "x"]
    assert rows[0]["images"] == [str((tmp_path / "images" / "p.jpg").resolve()), "/abs/q.jpg"]


def test_the_image_limit_follows_the_rows() -> None:
    one = _rows(2)
    for row in one:
        row["images"] = ["p.jpg"]
    assert images_per_prompt(one) == 1
    assert images_per_prompt([*one, {"images": ["prev.jpg", "cur.jpg"]}]) == 2  # PMRP
    assert images_per_prompt([{"id": "text only"}]) == 1


def test_template_messages_keep_the_newline_after_the_image_and_drop_the_target() -> None:
    messages = _rows(1)[0]["messages"]
    assert to_template_messages(messages, QWEN) == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "<|vision_start|><|image_pad|><|vision_end|>\n部材: 主桁"},
    ]
    assert to_template_messages(messages, GEMMA4)[1] == {
        "role": "user",
        "content": "<|image|>\n部材: 主桁",  # as ms-swift's gemma4 template writes it
    }
    assert set(TEMPLATE_IMAGE) == {QWEN, GEMMA4}  # LLM-jp-4-VL renders in cgm_ml.infer.harmony


def test_image_bounds_follow_ms_swift() -> None:
    assert image_bounds(16, {"IMAGE_MAX_TOKEN_NUM": "1024"}) == {
        "max_pixels": 1024 * 32 * 32,
        "min_pixels": 4 * 32 * 32,
    }
    assert image_bounds(16, {}) == {"max_pixels": 16384 * 1024, "min_pixels": 4 * 1024}
    assert image_bounds(14, {"IMAGE_MIN_TOKEN_NUM": "256", "IMAGE_MAX_TOKEN_NUM": ""}) == {
        "max_pixels": 16384 * 28 * 28,
        "min_pixels": 256 * 28 * 28,
    }


def test_the_model_family_comes_from_the_checkpoint_config(tmp_path: Path) -> None:
    gemma = tmp_path / "gemma"
    gemma.mkdir()
    (gemma / "config.json").write_text(json.dumps({"model_type": "gemma4"}))
    qwen = tmp_path / "qwen"
    qwen.mkdir()
    (qwen / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}))
    llmjp = tmp_path / "llmjp"
    llmjp.mkdir()
    (llmjp / "config.json").write_text(json.dumps({"model_type": "llmjpvl"}))
    assert model_family(gemma) == GEMMA4
    assert model_family(qwen) == QWEN
    assert model_family(llmjp) == LLMJPVL
    assert model_family(tmp_path / "missing") == QWEN  # the Qwen path stays the default

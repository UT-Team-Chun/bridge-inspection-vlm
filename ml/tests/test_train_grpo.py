"""Tests for the GRPO entry point: the swift command, its agreement with grpo.pbs, the rows."""

import json
import re
import shlex
from pathlib import Path

import pytest

from cgm_ml.rewards import PRESET_ENV
from cgm_ml.train.grpo import (
    CONTRACT_ENV,
    DEEPSPEED_CONFIG,
    MOVE_MODEL_BATCHES,
    PLUGIN_PATH,
    REWARD_FUNCS,
    ZERO3_PARAM_OFFLOAD,
    child_env,
    default_rows,
    main,
    parse_args,
)

PBS = Path(__file__).resolve().parents[2] / "infra" / "miyabi" / "pbs" / "grpo.pbs"


def _contract_tokens(tmp_path: Path, work: int = 600) -> list[str]:
    return [
        "--job-id", "grpo-test", "--kind", "training_step", "--work-units", str(work),
        "--checkpoint-dir", str(tmp_path / "ckpt"), "--resume-from", str(tmp_path / "ckpt"),
        "--status-file", str(tmp_path / "status.json"),
        "--resume-policy", "if-present", "--attempt", "a1",
    ]  # fmt: skip


def _rows(tmp_path: Path) -> Path:
    path = tmp_path / "export" / "train" / "rows.jsonl"
    path.parent.mkdir(parents=True)
    row = {"messages": [], "images": ["images/x.jpg"], "gold": "{}", "setting": "PM"}
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    return path


def _command(capsys: pytest.CaptureFixture[str]) -> list[str]:
    line = next(x for x in capsys.readouterr().out.splitlines() if x.startswith("exec: "))
    return shlex.split(line.removeprefix("exec: "))


def _flags(tokens: list[str]) -> dict[str, list[str]]:
    flags: dict[str, list[str]] = {}
    current = None
    for token in tokens:
        if token.startswith("--"):
            current = token
            flags[current] = []
        elif current is not None:
            flags[current].append(token)
    return flags


def _pbs_flags() -> dict[str, list[str]]:
    """The flags of grpo.pbs's `swift rlhf` command, shell expansions left as text."""
    text = PBS.read_text(encoding="utf-8")
    launch = '\n"${BIND[@]}" swift rlhf --rlhf_type grpo'  # the command (numactl), not a comment
    start = text.index(launch) + len('\n"${BIND[@]}" ')
    block = text[start : text.index('> "$RUN/grpo.log"', start)].replace("\\\n", " ")
    block = re.sub(r"\$\{(RESUME|EXTRA)[^}]*\}", "", block)  # optional pieces
    return _flags(shlex.split(block)[2:])


# What grpo.pbs's shell defaults expand to (MODEL, EXP, WT, NAME are per run).
PBS_DEFAULTS = {
    "--model_type": ["qwen3_5"],
    "--template": ["qwen3_8"],
    "--lora_rank": ["16"],
    "--lora_alpha": ["32"],
    "--num_generations": ["8"],
    "--per_device_train_batch_size": ["8"],
    "--gradient_accumulation_steps": ["16"],
    "--max_completion_length": ["256"],
    "--temperature": ["1.0"],
    "--learning_rate": ["5e-6"],
    "--max_steps": ["600"],
    "--save_steps": ["25"],
    "--seed": ["42"],
    "--data_seed": ["42"],
}
PER_RUN = {
    "--model",
    "--dataset",
    "--external_plugins",
    "--output_dir",
    "--run_name",
    "--report_to",
}


def test_the_command_is_the_miyabi_jobs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    environ = {CONTRACT_ENV: shlex.join(_contract_tokens(tmp_path)), "CGM_MODEL_DIR": "/m"}
    assert main(["--dataset", str(_rows(tmp_path))], environ) == 0
    command = _command(capsys)
    assert command[:4] == ["swift", "rlhf", "--rlhf_type", "grpo"]
    ours, pbs = _flags(command[2:]), _pbs_flags()
    assert set(ours) == set(pbs)
    for flag, values in pbs.items():
        if flag in PER_RUN:
            continue
        expected = PBS_DEFAULTS.get(flag, values)
        assert not any("$" in v for v in expected), (flag, values)
        assert ours[flag] == expected, flag
    assert ours["--model"] == ["/m"]
    assert ours["--external_plugins"] == [str(PLUGIN_PATH)]
    assert ours["--output_dir"] == [str(tmp_path / "ckpt")]
    assert ours["--reward_funcs"] == list(REWARD_FUNCS)
    assert "--resume_from_checkpoint" not in ours


def test_rows_get_absolute_image_paths(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    source = _rows(tmp_path)
    environ = {
        CONTRACT_ENV: shlex.join(_contract_tokens(tmp_path, work=2)),
        "CGM_MODEL_DIR": "/m",
        "CGM_OUT_DIR": str(tmp_path / "out"),
    }
    argv = ["--dataset", str(source), "--prompts", "4", "--max_resample_times", "0"]
    assert main(argv, environ) == 0
    command = _command(capsys)
    resolved = Path(command[command.index("--dataset") + 1])
    assert resolved == tmp_path / "out" / "resolved-rows.jsonl"
    row = json.loads(resolved.read_text(encoding="utf-8"))
    assert row["images"] == [str((source.parent / "images" / "x.jpg").resolve())]
    assert command[command.index("--gradient_accumulation_steps") + 1] == "4"
    assert command[command.index("--max_steps") + 1] == "2"
    assert command[-2:] == ["--max_resample_times", "0"]  # a later flag wins in argparse


def test_profile_mode_never_saves(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    tokens = [*_contract_tokens(tmp_path), "--profile-mode"]
    environ = {CONTRACT_ENV: shlex.join(tokens), "CGM_MODEL_DIR": "/m"}
    assert main(["--dataset", str(_rows(tmp_path))], environ) == 0
    command = _command(capsys)
    assert command[command.index("--save_strategy") + 1] == "no"
    assert "--save_steps" not in command and "--resume_from_checkpoint" not in command


def test_preset_and_wandb_grouping(tmp_path: Path) -> None:
    environ = {CONTRACT_ENV: shlex.join(_contract_tokens(tmp_path)), "CGM_MODEL_DIR": "/m"}
    ours, cfg, _, _ = parse_args(["--preset", "B", "--group", "E15"], environ)
    assert child_env(ours, cfg) == {
        PRESET_ENV: "B",
        "WANDB_RUN_GROUP": "E15",
        "WANDB_JOB_TYPE": "grpo",
        "WANDB_TAGS": "grpo,B",
    }
    ours, cfg, _, _ = parse_args([], {**environ, PRESET_ENV: "C"})
    assert child_env(ours, cfg)[PRESET_ENV] == "C"
    assert child_env(ours, cfg)["WANDB_RUN_GROUP"] == "grpo-test"
    with pytest.raises(SystemExit):
        parse_args(["--preset", "Z"], environ)


def test_missing_model_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="no model"):
        main(["--dataset", "/d.jsonl", *_contract_tokens(tmp_path)], {})


def test_two_gpus_train_the_same_batch_over_two_ranks(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    environ = {
        CONTRACT_ENV: shlex.join(_contract_tokens(tmp_path)),
        "CGM_MODEL_DIR": "/m",
        "CGM_OUT_DIR": str(tmp_path / "out"),
    }
    rows = str(_rows(tmp_path))
    assert main(["--dataset", rows], environ) == 0
    one = _flags(_command(capsys)[2:])
    assert main(["--dataset", rows, "--gpus", "2"], environ) == 0
    two = _flags(_command(capsys)[2:])
    deepspeed = tmp_path / "out" / DEEPSPEED_CONFIG
    assert two.pop("--deepspeed") == [str(deepspeed)]
    assert two.pop("--vllm_tensor_parallel_size") == ["2"]
    assert two.pop("--move_model_batches") == [str(MOVE_MODEL_BATCHES)]
    assert two.pop("--ddp_timeout") == ["3600"]
    assert json.loads(two.pop("--gradient_checkpointing_kwargs")[0]) == {"use_reentrant": False}
    changed = {"--offload_model", "--offload_optimizer", "--per_device_train_batch_size"}
    assert {f: v for f, v in two.items() if f not in changed} == {
        f: v for f, v in one.items() if f not in changed
    }
    assert two["--offload_model"] == two["--offload_optimizer"] == ["false"]
    # the same accumulation as on one GPU, so the same gradient scale: 4 x 16 x 2 ranks = 16 x 8
    assert two["--gradient_accumulation_steps"] == one["--gradient_accumulation_steps"] == ["16"]
    assert one["--per_device_train_batch_size"] == ["8"]
    assert two["--per_device_train_batch_size"] == ["4"]
    config = json.loads(deepspeed.read_text(encoding="utf-8"))
    assert config == json.loads(json.dumps(ZERO3_PARAM_OFFLOAD))
    zero = config["zero_optimization"]
    assert zero["stage"] == 3  # noqa: PLR2004
    # pageable since gpu48-node's host-wide OOM (2026-10-11)
    assert zero["offload_param"] == {"device": "cpu", "pin_memory": False}
    assert "offload_optimizer" not in zero


def test_gpus_and_micro_batch_from_the_job(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    environ = {
        CONTRACT_ENV: shlex.join(_contract_tokens(tmp_path)),
        "CGM_MODEL_DIR": "/m",
        "CGM_OUT_DIR": str(tmp_path / "out"),
        "CGM_GPUS": "2",
    }
    assert main(["--dataset", str(_rows(tmp_path)), "--per-device", "2"], environ) == 0
    flags = _flags(_command(capsys)[2:])
    assert flags["--vllm_tensor_parallel_size"] == ["2"]
    assert flags["--per_device_train_batch_size"] == ["2"]
    assert flags["--gradient_accumulation_steps"] == ["32"]  # still 128 completions a step
    with pytest.raises(SystemExit, match="do not split"):
        parse_args(["--per-device", "3"], environ)
    with pytest.raises(SystemExit):
        parse_args(["--gpus", "3"], environ)


def test_rows_default_to_the_unpacked_inputs(tmp_path: Path) -> None:
    inputs = tmp_path / "in"
    assert default_rows(inputs) == inputs / "rows.jsonl"
    (inputs / "extracted").mkdir(parents=True)
    (inputs / "extracted" / "rows.jsonl").write_text("{}\n", encoding="utf-8")
    assert default_rows(inputs) == inputs / "extracted" / "rows.jsonl"

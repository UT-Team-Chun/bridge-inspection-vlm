"""Tests for the DPO entry point (the swift rlhf command, resume, profile mode; CPU only)."""

import json
import shlex
from pathlib import Path

import pytest

from cgm_ml.contract.config import parse_contract_args
from cgm_ml.contract.job_contract import JobContract
from cgm_ml.train.dpo import DPO_ARGS, main
from cgm_ml.train.sft import CONTRACT_ENV, PLUGIN_PATH, SFT_OPTIM_ARGS, SHARED_ARGS


def _contract_tokens(tmp_path: Path, work: int = 12) -> list[str]:
    return [
        "--job-id", "dpo-test", "--kind", "training_step", "--work-units", str(work),
        "--checkpoint-dir", str(tmp_path / "ckpt"), "--resume-from", str(tmp_path / "ckpt"),
        "--status-file", str(tmp_path / "status.json"),
        "--resume-policy", "if-present", "--attempt", "a1",
    ]  # fmt: skip


def _pairs(tmp_path: Path) -> Path:
    path = tmp_path / "pref" / "dpo.jsonl"
    path.parent.mkdir(parents=True)
    row = {
        "id": "r1",
        "messages": [
            {"role": "system", "content": "s"},
            {"role": "user", "content": "<image>u"},
            {"role": "assistant", "content": "chosen"},
        ],
        "rejected_response": "rejected",
        "images": ["images/x.jpg"],
    }
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    return path


def _command(capsys: pytest.CaptureFixture[str]) -> list[str]:
    line = next(x for x in capsys.readouterr().out.splitlines() if x.startswith("exec: "))
    return shlex.split(line.removeprefix("exec: "))


def _value(command: list[str], flag: str) -> str:
    return command[command.index(flag) + 1]


def test_dpo_command_on_the_merged_sft_model(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = _pairs(tmp_path)
    argv = ["--recipe", "lora-bf16", "--model", "/runs/e7/merged", "--dataset", str(source)]
    argv += _contract_tokens(tmp_path, work=40)
    env = {"CGM_OUT_DIR": str(tmp_path / "out"), "WANDB_MODE": "disabled"}
    assert main(argv, env) == 0
    command = _command(capsys)
    assert command[:2] == ["swift", "rlhf"]
    assert _value(command, "--rlhf_type") == "dpo"
    assert _value(command, "--beta") == "0.1" and _value(command, "--rpo_alpha") == "1.0"
    assert _value(command, "--model") == "/runs/e7/merged"
    assert _value(command, "--template") == "qwen3_8"
    assert _value(command, "--add_non_thinking_prefix") == "true"  # encoded as the SFT targets
    assert _value(command, "--learning_rate") == "5e-6"  # not SFT's 1e-4
    assert command.count("--learning_rate") == 1
    assert _value(command, "--lora_rank") == "16"
    assert _value(command, "--max_steps") == "40" and _value(command, "--save_steps") == "10"
    assert _value(command, "--output_dir") == str(tmp_path / "ckpt")
    assert _value(command, "--external_plugins") == str(PLUGIN_PATH)
    assert _value(command, "--callbacks") == "cgm_contract"
    assert _value(command, "--report_to") == "tensorboard"
    assert "--quant_bits" not in command and "--resume_from_checkpoint" not in command
    resolved = Path(_value(command, "--dataset"))
    assert resolved == tmp_path / "out" / "resolved-dpo.jsonl"
    row = json.loads(resolved.read_text(encoding="utf-8"))
    assert row["images"] == [str((source.parent / "images" / "x.jpg").resolve())]
    assert row["rejected_response"] == "rejected"


def test_shared_flags_are_sfts_without_its_optimizer() -> None:
    assert not set(SFT_OPTIM_ARGS[::2]) & set(SHARED_ARGS[::2])
    assert set(SFT_OPTIM_ARGS[::2]) <= set(DPO_ARGS[::2])  # DPO sets its own schedule


def test_qlora_recipe_on_one_48gb_card(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    argv = ["--model", "/m", "--dataset", str(_pairs(tmp_path)), *_contract_tokens(tmp_path)]
    assert main(argv, {"CGM_OUT_DIR": str(tmp_path / "out"), "WANDB_MODE": "disabled"}) == 0
    command = _command(capsys)
    assert _value(command, "--quant_bits") == "4"
    assert _value(command, "--per_device_train_batch_size") == "1"


def test_verified_checkpoint_is_resumed_and_profile_mode_never_saves(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    tokens = _contract_tokens(tmp_path)
    contract = JobContract(parse_contract_args(tokens, env={}), install_signals=False)
    contract.begin()
    target = contract.new_checkpoint_dir(5)
    target.mkdir(parents=True, exist_ok=True)
    (target / "adapter_model.safetensors").write_bytes(b"weights")
    contract.commit_checkpoint(target, 5)
    contract.close()
    pairs = _pairs(tmp_path)
    environ = {CONTRACT_ENV: shlex.join(tokens), "CGM_MODEL_DIR": "/m", "WANDB_MODE": "disabled"}
    assert main(["--dataset", str(pairs)], environ) == 0
    assert _value(_command(capsys), "--resume_from_checkpoint") == str(target)
    environ[CONTRACT_ENV] = shlex.join([*tokens, "--profile-mode"])
    assert main(["--dataset", str(pairs)], environ) == 0
    command = _command(capsys)
    assert _value(command, "--save_strategy") == "no"
    assert "--resume_from_checkpoint" not in command


def test_missing_dataset_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="no dataset"):
        main(["--model", "/m", *_contract_tokens(tmp_path)], {})

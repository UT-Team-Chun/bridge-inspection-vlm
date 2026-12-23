"""Tests for the SFT entry point (argv handling, resume resolution, the swift command)."""

import json
import shlex
from pathlib import Path

import pytest

from cgm_ml.contract.config import parse_contract_args
from cgm_ml.contract.job_contract import JobContract
from cgm_ml.datasets.rows import keep_fraction
from cgm_ml.train.sft import (
    CONTRACT_ENV,
    PLUGIN_PATH,
    main,
    parse_args,
    report_to,
    run_name,
    wandb_env,
)


def _contract_tokens(tmp_path: Path, work: int = 12) -> list[str]:
    return [
        "--job-id", "sft-test", "--kind", "training_step", "--work-units", str(work),
        "--checkpoint-dir", str(tmp_path / "ckpt"), "--resume-from", str(tmp_path / "ckpt"),
        "--status-file", str(tmp_path / "status.json"),
        "--resume-policy", "if-present", "--attempt", "a1",
    ]  # fmt: skip


def _dataset(tmp_path: Path) -> Path:
    path = tmp_path / "export" / "train" / "rows.jsonl"
    path.parent.mkdir(parents=True)
    row = {"messages": [], "images": ["images/x.jpg"], "gold": "{}", "setting": "PM"}
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    return path


def _command(capsys: pytest.CaptureFixture[str]) -> list[str]:
    line = next(x for x in capsys.readouterr().out.splitlines() if x.startswith("exec: "))
    return shlex.split(line.removeprefix("exec: "))


def test_env_contract_extras_and_synthetic_data(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    tokens = _contract_tokens(tmp_path)
    environ = {CONTRACT_ENV: shlex.join(tokens), "CGM_MODEL_DIR": "/models/bf16"}
    argv = ["--recipe", "qlora48", "--synthetic", "4", *tokens, "--num_train_epochs", "1"]
    assert main(argv, environ) == 0
    command = _command(capsys)
    assert command[:2] == ["swift", "sft"]
    assert command[command.index("--model") + 1] == "/models/bf16"
    assert command[command.index("--model_type") + 1] == "qwen3_5"
    assert command[command.index("--template") + 1] == "qwen3_8"
    assert command[command.index("--quant_bits") + 1] == "4"
    assert command[command.index("--max_steps") + 1] == "12"
    assert command[command.index("--save_steps") + 1] == "3"
    assert command[command.index("--output_dir") + 1] == str(tmp_path / "ckpt")
    assert command[command.index("--external_plugins") + 1] == str(PLUGIN_PATH)
    assert "--resume_from_checkpoint" not in command
    assert command[-2:] == ["--num_train_epochs", "1"]
    dataset = Path(command[command.index("--dataset") + 1])
    lines = dataset.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4
    assert all(Path(json.loads(line)["images"][0]).is_absolute() for line in lines)


def test_argv_contract_and_bf16_recipe(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    source = _dataset(tmp_path)
    argv = ["--recipe", "lora-bf16", "--dataset", str(source), "--save-steps", "5"]
    argv += _contract_tokens(tmp_path, work=20)
    assert main(argv, {"CGM_BASE_BF16": "/models/base", "CGM_OUT_DIR": str(tmp_path / "out")}) == 0
    command = _command(capsys)
    assert command[command.index("--lora_rank") + 1] == "64"
    assert command[command.index("--save_steps") + 1] == "5"
    resolved = Path(command[command.index("--dataset") + 1])
    assert resolved == tmp_path / "out" / "resolved-rows.jsonl"
    row = json.loads(resolved.read_text(encoding="utf-8"))
    assert row["images"] == [str((source.parent / "images" / "x.jpg").resolve())]
    assert "--quant_bits" not in command


def test_verified_checkpoint_is_resumed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    tokens = _contract_tokens(tmp_path)
    cfg = parse_contract_args(tokens, env={})
    contract = JobContract(cfg, install_signals=False)
    contract.begin()
    target = contract.new_checkpoint_dir(5)
    target.mkdir(parents=True, exist_ok=True)
    (target / "adapter_model.safetensors").write_bytes(b"weights")
    contract.commit_checkpoint(target, 5)
    contract.close()
    environ = {CONTRACT_ENV: shlex.join(tokens), "CGM_MODEL_DIR": "/m"}
    assert main(["--dataset", str(_dataset(tmp_path))], environ) == 0
    command = _command(capsys)
    assert command[command.index("--resume_from_checkpoint") + 1] == str(target)


def test_argv_contract_flags_override_the_environment(tmp_path: Path) -> None:
    environ = {CONTRACT_ENV: shlex.join(_contract_tokens(tmp_path)), "CGM_MODEL_DIR": "/m"}
    point = tmp_path / "sweep" / "point-1"  # what a cap sweep rewrites, in the argv only
    argv = ["--dataset", "/d.jsonl", "--status-file", str(point / "status.json")]
    argv += ["--checkpoint-dir", str(point), "--num_train_epochs", "1"]
    _, cfg, tokens, extra = parse_args(argv, environ)
    assert cfg.status_file == point / "status.json" and cfg.checkpoint_dir == point
    assert cfg.resume_from == tmp_path / "ckpt"  # not rewritten: the environment's value stays
    assert extra == ["--num_train_epochs", "1"]
    assert parse_contract_args(tokens, env={}).status_file == point / "status.json"  # exported
    argv_only = parse_args([*_contract_tokens(tmp_path), "--lr", "1e-4"], {"CGM_MODEL_DIR": "/m"})
    assert argv_only[1].job_id == "sft-test" and argv_only[3] == ["--lr", "1e-4"]


def test_profile_mode_never_saves_nor_resumes(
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
    environ = {CONTRACT_ENV: shlex.join([*tokens, "--profile-mode"]), "CGM_MODEL_DIR": "/m"}
    assert main(["--dataset", str(_dataset(tmp_path))], environ) == 0
    command = _command(capsys)
    assert command[command.index("--save_strategy") + 1] == "no"
    assert "--save_steps" not in command
    assert "--resume_from_checkpoint" not in command


def test_missing_model_is_refused(tmp_path: Path) -> None:
    with pytest.raises(SystemExit, match="no model"):
        main(["--dataset", "/d.jsonl", *_contract_tokens(tmp_path)], {})


def test_fraction_trains_on_the_seeded_subset(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    src = tmp_path / "export" / "train" / "sft.jsonl"
    src.parent.mkdir(parents=True)
    rows = [{"id": f"r{i}", "messages": [], "images": [f"images/{i}.jpg"]} for i in range(100)]
    src.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    environ = {CONTRACT_ENV: shlex.join(_contract_tokens(tmp_path)), "CGM_MODEL_DIR": "/m"}
    assert main(["--dataset", str(src), "--fraction", "0.2", "--fraction-seed", "4"], environ) == 0
    command = _command(capsys)
    dataset = Path(command[command.index("--dataset") + 1])
    kept = [json.loads(line)["id"] for line in dataset.read_text(encoding="utf-8").splitlines()]
    assert kept == [r["id"] for r in rows if keep_fraction(r["id"], 0.2, 4)]
    assert 10 < len(kept) < 30


def test_wandb_reporting_and_run_naming(tmp_path: Path) -> None:
    assert report_to({}, wandb_installed=True) == ["tensorboard", "wandb"]
    assert report_to({"WANDB_MODE": "offline"}, wandb_installed=True) == ["tensorboard", "wandb"]
    assert report_to({"WANDB_MODE": "disabled"}, wandb_installed=True) == ["tensorboard"]
    assert report_to({}, wandb_installed=False) == ["tensorboard"]
    environ = {CONTRACT_ENV: shlex.join(_contract_tokens(tmp_path)), "CGM_MODEL_DIR": "/m"}
    ours, cfg, _, _ = parse_args(["--fraction", "0.2"], environ)
    assert run_name(cfg) == "sft-test-a1"
    assert run_name(cfg.replace(attempt=None)) == "sft-test"
    assert wandb_env(ours, cfg) == {
        "WANDB_RUN_GROUP": "sft-test",
        "WANDB_JOB_TYPE": "sft",
        "WANDB_TAGS": "sft,qlora48,fraction=0.2",
    }


def test_the_command_names_the_run_and_its_reporters(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    environ = {
        CONTRACT_ENV: shlex.join(_contract_tokens(tmp_path)),
        "CGM_MODEL_DIR": "/m",
        "WANDB_MODE": "disabled",
    }
    assert main(["--dataset", str(_dataset(tmp_path))], environ) == 0
    command = _command(capsys)
    assert command[command.index("--run_name") + 1] == "sft-test-a1"
    assert command[command.index("--report_to") + 1 :][:2] == ["tensorboard", "--run_name"]

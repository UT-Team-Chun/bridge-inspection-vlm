"""The command line: Runner's flag names, the contract's own, and the environment."""

from __future__ import annotations

import shlex
import socket
from pathlib import Path

import pytest

from cgm_ml.contract.config import (
    ContractConfig,
    build_arg_parser,
    config_from_env,
    config_from_namespace,
    digest_config,
    parse_contract_args,
    resolve_attempt,
)

# What runner_research.runners.k8s.job_manifest passes to runner_research.workloads.train,
# plus the two flags m5_profile_sweep.workload_job appends for a profiling Job.
RUNNER_ARGV = [
    "--job-id",
    "w-ft-1",
    "--kind",
    "training_step",
    "--work-units",
    "400.0",
    "--chunk-units",
    "1",
    "--status-file",
    "/mnt/nas/grid-compute/status/w-ft-1.json",
    "--checkpoint-dir",
    "/mnt/nas/grid-compute/ckpt/w-ft-1",
    "--status-interval-s",
    "1.0",
    "--require-cuda",
    "--resume-from",
    "/mnt/nas/grid-compute/ckpt/w-ft-1",
    "--attempt",
    "tz-w-ft-1-a2",
    "--checkpoint-every-s",
    "0",
    "--val-every",
    "1000000000",
]


def test_runner_train_argv_parses_unchanged() -> None:
    cfg = parse_contract_args(RUNNER_ARGV, env={})
    assert cfg.job_id == "w-ft-1" and cfg.work_units == 400.0 and cfg.chunk_units == 1.0
    assert cfg.unit_definition == "optimizer_step"  # what m5_profile_sweep.py accepts
    assert cfg.status_file == Path("/mnt/nas/grid-compute/status/w-ft-1.json")
    assert cfg.resume_from == cfg.checkpoint_dir == Path("/mnt/nas/grid-compute/ckpt/w-ft-1")
    assert cfg.attempt == "tz-w-ft-1-a2" and cfg.require_cuda
    assert not cfg.periodic_saves and cfg.val_every == 10**9
    assert cfg.resume_policy == "strict"  # runner_research.workloads.train's rule by default
    assert cfg.site == "unknown" and cfg.deadline_epoch is None and cfg.force_stop_at is None


def test_the_sites_progress_file_flag_is_an_alias() -> None:
    cfg = parse_contract_args(
        ["--job-id=j", "--work-units=1", "--progress-file=/p/j.json", "--checkpoint-dir=/c"],
        env={},
    )
    assert cfg.status_file == Path("/p/j.json") and cfg.unit_definition == "batch_item"


def test_attempt_comes_from_the_flag_then_the_pod_then_pbs_never_the_hostname() -> None:
    assert resolve_attempt("tz-a1", {"POD_NAME": "pod", "PBS_JOBID": "1.opbs"}) == "tz-a1"
    assert resolve_attempt(None, {"POD_NAME": "pod-x", "PBS_JOBID": "1.opbs"}) == "pod-x"
    assert resolve_attempt(None, {"POD_NAME": " ", "PBS_JOBID": "123.opbs"}) == "123.opbs"
    assert resolve_attempt(None, {"HOSTNAME": socket.gethostname()}) is None
    base = ["--job-id=j", "--work-units=1", "--status-file=/s", "--checkpoint-dir=/c"]
    assert parse_contract_args(base, env={"PBS_JOBID": "77.opbs"}).attempt == "77.opbs"


def test_deadline_from_the_environment_unless_the_flag_says_otherwise() -> None:
    base = ["--job-id=j", "--work-units=1", "--status-file=/s", "--checkpoint-dir=/c"]
    env = {"CGM_DEADLINE_EPOCH": "1790000000", "CGM_FORCE_STOP_AT": "12", "RUNNER_SITE": "B"}
    cfg = parse_contract_args(base, env=env)
    assert cfg.deadline_epoch == 1_790_000_000.0 and cfg.force_stop_at == 12.0 and cfg.site == "B"
    cfg = parse_contract_args([*base, "--deadline-epoch=1800000000", "--site=A"], env=env)
    assert cfg.deadline_epoch == 1_800_000_000.0 and cfg.site == "A"


def test_a_malformed_environment_value_is_a_usage_error() -> None:
    base = ["--job-id=j", "--work-units=1", "--status-file=/s", "--checkpoint-dir=/c"]
    with pytest.raises(SystemExit) as info:
        parse_contract_args(base, env={"CGM_DEADLINE_EPOCH": "tomorrow"})
    assert info.value.code == 2


def test_own_flags_and_a_jobs_own_parser() -> None:
    parser = build_arg_parser(default_kind="training_step")
    parser.add_argument("--model", required=True)  # a job adds its flags beside the contract's
    ns = parser.parse_args(
        [
            "--job-id=j",
            "--work-units=1200",
            "--status-file=/s",
            "--checkpoint-dir=/c",
            "--model=qwen",
            "--profile-mode",
            "--resume-policy=if-present",
            "--keep-checkpoints=3",
            "--est-save-s=40",
            "--config-digest=abc",
            "--workload-id=cgm-qlora",
        ]
    )
    cfg = config_from_namespace(ns, env={})
    assert ns.model == "qwen" and cfg.kind == "training_step"
    assert cfg.profile_mode and not cfg.periodic_saves
    assert (cfg.resume_policy, cfg.keep_checkpoints, cfg.est_save_s) == ("if-present", 3, 40.0)
    assert cfg.config_digest == "abc" and cfg.workload_id == "cgm-qlora"


def test_config_from_one_environment_variable() -> None:
    flags = ["--job-id=j k", "--work-units=5", "--status-file=/s/j.json", "--checkpoint-dir=/c"]
    cfg = config_from_env(env={"CGM_CONTRACT_ARGS": shlex.join(flags), "POD_NAME": "p"})
    assert cfg.job_id == "j k" and cfg.attempt == "p" and cfg.kind == "training_step"
    with pytest.raises(RuntimeError):
        config_from_env(env={})


def test_invalid_values_are_refused() -> None:
    with pytest.raises(ValueError):
        ContractConfig(
            job_id="j", work_units=1, status_file="/s", checkpoint_dir="/c", chunk_units=0
        )
    with pytest.raises(ValueError):
        ContractConfig(
            job_id="j", work_units=1, status_file="/s", checkpoint_dir="/c", keep_checkpoints=0
        )


def test_digest_is_stable_and_order_free() -> None:
    assert digest_config({"lr": 1e-4, "r": 64}) == digest_config({"r": 64, "lr": 1e-4})
    assert digest_config({"lr": 1e-4}) != digest_config({"lr": 2e-4})
    assert len(digest_config({})) == 16

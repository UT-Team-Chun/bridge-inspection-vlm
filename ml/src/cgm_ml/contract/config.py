"""The job's command line and its parsed form.

Flag names are those of ``runner_research.workloads.train`` (and ``run.py``), so an argument
list written for the Runner workloads -- including the research K8s runner's ``job_manifest`` --
parses here unchanged. The contract's own flags (soft deadline, profile mode, resume policy, ...)
default to Runner's behaviour.

Environment:

* ``CGM_DEADLINE_EPOCH`` -- soft deadline in Unix seconds (``--deadline-epoch`` wins). A PBS
  script sets it from the walltime minus a margin.
* ``CGM_FORCE_STOP_AT`` -- test hook: behave as if SIGTERM arrived once this many units are done.
* ``POD_NAME`` then ``PBS_JOBID`` -- the attempt id when ``--attempt`` is absent.
* ``RUNNER_SITE`` -- ``--site`` default (as in Runner).
* ``CGM_CONTRACT_ARGS`` -- the whole flag list, for code that has no command line of its own
  (an ms-swift plugin): ``config_from_env()``.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import shlex
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ENV_DEADLINE_EPOCH = "CGM_DEADLINE_EPOCH"
ENV_FORCE_STOP_AT = "CGM_FORCE_STOP_AT"
ENV_CONTRACT_ARGS = "CGM_CONTRACT_ARGS"
ENV_SITE = "RUNNER_SITE"
# Where the attempt id comes from when --attempt is absent: the pod name (downward API) on onprem-k8s and
# under the Site, the PBS job id on Miyabi. Never the hostname: a pod's hostname is its name only by
# default, and the Site's promise is that a job does not depend on pod names (workloads.md).
ATTEMPT_ENV_VARS = ("POD_NAME", "PBS_JOBID")

# --kind (Runner WorkUnitKind) -> the status record's unit_definition. "optimizer_step" is what
# runner_research.workloads.train publishes and what m5_profile_sweep.py accepts as real training
# work.
KIND_TO_UNIT = {
    "training_step": "optimizer_step",
    "batch_item": "batch_item",
    "inference_request": "inference_request",
}
# strict: --resume-from that restores nothing exits 4 (runner_research.workloads.train).
# if-present: an empty checkpoint root with no recorded checkpointed progress starts from zero
# (the Site's "無ければ最初から"; a PBS chain's first job); anything that exists but does not
# verify still exits 4.
RESUME_POLICIES = ("strict", "if-present")


@dataclass(frozen=True)
class ContractConfig:
    job_id: str
    work_units: float
    status_file: Path
    checkpoint_dir: Path
    kind: str = "batch_item"
    chunk_units: float = 1.0
    resume_from: Path | None = None
    resume_policy: str = "strict"
    site: str = "unknown"
    attempt: str | None = None
    status_interval_s: float = 1.0
    checkpoint_every_s: float = 300.0
    require_cuda: bool = False
    val_every: int | None = None  # accepted for compatibility; the contract does not validate
    deadline_epoch: float | None = None
    force_stop_at: float | None = None
    profile_mode: bool = False
    keep_checkpoints: int = 2
    est_save_s: float = 30.0
    config_digest: str | None = None
    workload_id: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "status_file", Path(self.status_file))
        object.__setattr__(self, "checkpoint_dir", Path(self.checkpoint_dir))
        if self.resume_from is not None:
            object.__setattr__(self, "resume_from", Path(self.resume_from))
        if not self.job_id:
            raise ValueError("job_id is empty")
        if self.work_units < 0:
            raise ValueError(f"work_units must be >= 0, got {self.work_units}")
        if self.chunk_units <= 0:
            raise ValueError(f"chunk_units must be > 0, got {self.chunk_units}")
        if self.status_interval_s <= 0:
            raise ValueError(f"status_interval_s must be > 0, got {self.status_interval_s}")
        if self.keep_checkpoints < 1:
            raise ValueError(f"keep_checkpoints must be >= 1, got {self.keep_checkpoints}")
        if self.resume_policy not in RESUME_POLICIES:
            raise ValueError(f"resume_policy must be one of {RESUME_POLICIES}")

    @property
    def unit_definition(self) -> str:
        return KIND_TO_UNIT.get(self.kind, self.kind)

    @property
    def periodic_saves(self) -> bool:
        """Profile mode never saves on a timer: a cap sweep measures the compute rate."""
        return not self.profile_mode and self.checkpoint_every_s > 0

    def replace(self, **changes: Any) -> ContractConfig:
        return dataclasses.replace(self, **changes)


def digest_config(obj: Any) -> str:
    """What a checkpoint must match to be resumed from (Runner's ``TrainConfig.digest``)."""
    raw = json.dumps(obj, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def resolve_attempt(explicit: str | None, env: Mapping[str, str]) -> str | None:
    if explicit:
        return explicit
    for name in ATTEMPT_ENV_VARS:
        value = env.get(name, "").strip()
        if value:
            return value
    return None


def _env_float(env: Mapping[str, str], name: str) -> float | None:
    raw = env.get(name, "").strip()
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        raise ValueError(f"${name}={raw!r} is not a number") from None


def add_contract_args(
    parser: argparse.ArgumentParser, *, default_kind: str = "batch_item"
) -> argparse.ArgumentParser:
    """Add the contract's flags to ``parser`` (a job's own parser, or ``build_arg_parser``)."""
    tz = parser.add_argument_group("job contract (runner_research.workloads.train flags)")
    tz.add_argument("--job-id", required=True)
    tz.add_argument("--kind", default=default_kind, help="training_step | batch_item | ...")
    tz.add_argument("--work-units", type=float, required=True, help="total work, in units")
    tz.add_argument("--chunk-units", type=float, default=1.0, help="stop granularity, in units")
    tz.add_argument(
        "--status-file",
        "--progress-file",
        dest="status_file",
        required=True,
        help="status record; doubles as the Site's runner.io/progress-file",
    )
    tz.add_argument("--checkpoint-dir", required=True, help="checkpoint root")
    tz.add_argument("--resume-from", default=None, help="checkpoint root to resume from")
    tz.add_argument("--site", default=None, help=f"default: ${ENV_SITE} or 'unknown'")
    tz.add_argument("--attempt", default=None, help="default: $POD_NAME, then $PBS_JOBID")
    tz.add_argument("--status-interval-s", type=float, default=1.0)
    tz.add_argument(
        "--checkpoint-every-s", type=float, default=300.0, help="periodic save; 0 disables"
    )
    tz.add_argument("--require-cuda", action="store_true", help="exit 3 without a CUDA device")
    tz.add_argument("--val-every", type=int, default=None, help="accepted for compatibility")
    own = parser.add_argument_group("job contract (cgm_ml)")
    own.add_argument(
        "--deadline-epoch",
        type=float,
        default=None,
        help=f"soft deadline in Unix seconds; default ${ENV_DEADLINE_EPOCH}",
    )
    own.add_argument(
        "--profile-mode", action="store_true", help="a cap-sweep point: start fresh, never save"
    )
    own.add_argument("--resume-policy", choices=RESUME_POLICIES, default="strict")
    own.add_argument("--keep-checkpoints", type=int, default=2, help="verified saves kept")
    own.add_argument(
        "--est-save-s", type=float, default=30.0, help="save time assumed until one is measured"
    )
    own.add_argument("--config-digest", default=None, help="checkpoints must match it to resume")
    own.add_argument("--workload-id", default=None, help="e.g. the Site profile name")
    return parser


def build_arg_parser(
    description: str | None = None, *, default_kind: str = "batch_item"
) -> argparse.ArgumentParser:
    # no abbreviations: sft.py passes unknown flags through to swift, and a swift flag must never
    # be read as the prefix of a contract flag
    return add_contract_args(
        argparse.ArgumentParser(description=description, allow_abbrev=False),
        default_kind=default_kind,
    )


def config_from_namespace(
    ns: argparse.Namespace, env: Mapping[str, str] | None = None
) -> ContractConfig:
    """Parsed flags plus the environment -> ``ContractConfig``. Raises ``ValueError``."""
    env = os.environ if env is None else env
    deadline = ns.deadline_epoch
    if deadline is None:
        deadline = _env_float(env, ENV_DEADLINE_EPOCH)
    return ContractConfig(
        job_id=ns.job_id,
        work_units=ns.work_units,
        status_file=Path(ns.status_file),
        checkpoint_dir=Path(ns.checkpoint_dir),
        kind=ns.kind,
        chunk_units=ns.chunk_units,
        resume_from=Path(ns.resume_from) if ns.resume_from else None,
        resume_policy=ns.resume_policy,
        site=ns.site or env.get(ENV_SITE) or "unknown",
        attempt=resolve_attempt(ns.attempt, env),
        status_interval_s=ns.status_interval_s,
        checkpoint_every_s=ns.checkpoint_every_s,
        require_cuda=ns.require_cuda,
        val_every=ns.val_every,
        deadline_epoch=deadline,
        force_stop_at=_env_float(env, ENV_FORCE_STOP_AT),
        profile_mode=ns.profile_mode,
        keep_checkpoints=ns.keep_checkpoints,
        est_save_s=ns.est_save_s,
        config_digest=ns.config_digest,
        workload_id=ns.workload_id,
    )


def parse_contract_args(
    argv: Sequence[str] | None = None,
    *,
    env: Mapping[str, str] | None = None,
    description: str | None = None,
    default_kind: str = "batch_item",
) -> ContractConfig:
    parser = build_arg_parser(description, default_kind=default_kind)
    ns = parser.parse_args(argv)
    try:
        return config_from_namespace(ns, env)
    except ValueError as exc:
        parser.error(str(exc))
        raise  # unreachable: parser.error exits


def config_from_env(
    var: str = ENV_CONTRACT_ARGS,
    *,
    env: Mapping[str, str] | None = None,
    default_kind: str = "training_step",
) -> ContractConfig:
    """The contract flags from one environment variable (shell-quoted), for in-process plugins."""
    env = os.environ if env is None else env
    raw = env.get(var)
    if not raw:
        raise RuntimeError(f"${var} is not set; it must hold the job contract flags")
    return parse_contract_args(shlex.split(raw), env=env, default_kind=default_kind)

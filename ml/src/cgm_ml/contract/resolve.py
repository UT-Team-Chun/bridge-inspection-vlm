"""Resolve the resume point before a launcher starts a trainer it cannot reach into.

``python -m cgm_ml.contract.resolve [contract flags]`` (flags from ``$CGM_CONTRACT_ARGS`` when none
are given) verifies the checkpoints exactly as the job will, prints the directory to resume from --
nothing for a fresh start -- and exits 0; a refused resume is published (``failed``,
``failure.resume_refused``, no progress fields) and exits 4::

    RESUME=$(python -m cgm_ml.contract.resolve) || exit $?
    swift sft ... --callbacks cgm_contract ${RESUME:+--resume_from_checkpoint "$RESUME"}

ms-swift loads a LoRA adapter from ``--resume_from_checkpoint`` while preparing the model, before
any callback runs, so the path has to be decided here; ``ContractCallback`` then refuses a trainer
that resumes from anything else. ``--require-cuda`` is left to the trainer's own check.
"""

from __future__ import annotations

import sys
from collections.abc import Sequence

from cgm_ml.contract.config import config_from_env, parse_contract_args
from cgm_ml.contract.job_contract import ContractExit, JobContract


def main(argv: Sequence[str] | None = None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if args:
        cfg = parse_contract_args(args, default_kind="training_step")
    else:
        cfg = config_from_env()
    contract = JobContract(cfg.replace(require_cuda=False), install_signals=False)
    try:
        start = contract.begin()
    except ContractExit as exc:
        return exc.code
    contract.close()
    print(start.path if start.path is not None else "")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

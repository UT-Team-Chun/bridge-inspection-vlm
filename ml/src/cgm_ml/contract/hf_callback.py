"""Put an HF ``Trainer`` -- and ms-swift, which trains through it -- under the job contract.

One work unit = one optimizer step (``state.global_step``): ``--work-units`` is ``max_steps`` and
``--checkpoint-dir`` is the Trainer's ``output_dir`` (ms-swift: ``--add_version false``).

ms-swift (4.5.x) builds callbacks by name, ``callbacks_map[name](args, trainer)``, so the
constructor takes ``(args, trainer)`` first. Registered as ``callbacks_map["cgm_contract"] =
ContractCallback`` and enabled with ``--callbacks cgm_contract``, it builds its own contract from
``$CGM_CONTRACT_ARGS`` (the contract flags, shell-quoted) and begins it at once: exit 3/4 there
are ``SystemExit(3|4)``. The launcher must pass the checkpoint the contract verified, because
ms-swift loads a LoRA adapter from ``--resume_from_checkpoint`` while preparing the model, before
any callback exists::

    RESUME=$(python -m cgm_ml.contract.resolve) || exit $?      # reads $CGM_CONTRACT_ARGS
    swift sft ... --callbacks cgm_contract ${RESUME:+--resume_from_checkpoint "$RESUME"}

The callback refuses (exit 4, ``failure.resume_refused``) a trainer that would resume from
anything else, and checks again at ``on_train_begin`` that ``state.global_step`` is the verified
checkpoint's step. Do not use ``--resume_only_model``: it restarts the step count.

A plain HF entry point passes its own contract (already begun or not)::

    contract = JobContract(cfg, cuda_probe=torch.cuda.is_available, writer=rank == 0,
                           reduce_max=all_reduce_max)
    start = contract.begin()
    trainer.add_callback(ContractCallback(contract=contract, barrier=dist.barrier))
    trainer.train(resume_from_checkpoint=str(start.path) if start.path else None)
    raise SystemExit(contract.exit_code)

At every step end the contract decides (a collective in multi-process runs: MAX over the
ranks); a stop sets ``control.should_save`` and ``control.should_training_stop``, so the Trainer
saves at this step and leaves its loop (in profile mode it leaves without saving). Every save (scheduled, timed or the stop's) is committed
in ``on_save``, after a barrier, since each rank writes its own ``rng_state_<rank>.pth``. Set the
Trainer's ``save_total_limit`` to None (or at least ``--keep-checkpoints``): the contract prunes.

ms-swift's ``graceful_exit`` callback is not needed (this one covers SIGTERM with the same MAX
reduction, plus the soft deadline). Enabled as well, it does not conflict: whichever handler holds
SIGTERM, the save is committed here, and a training that ends before ``max_steps`` without this
callback's stop is published as ``checkpointed`` with ``stop_reason: external``.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from transformers import TrainerCallback

from cgm_ml.contract.config import config_from_env
from cgm_ml.contract.job_contract import (
    EXIT_RESUME_REFUSED,
    ContractExit,
    JobContract,
    ResumePoint,
)

CHECKPOINT_PREFIX = "checkpoint"  # transformers.trainer_utils.PREFIX_CHECKPOINT_DIR
UNITS_EPS = 1e-9


def _process_index(args: Any) -> int:
    value = getattr(args, "process_index", None) if args is not None else None
    if isinstance(value, int):
        return value
    try:
        return int(os.environ.get("RANK", "0"))
    except ValueError:
        return 0


def _num_processes(trainer: Any) -> tuple[Any, int]:
    accelerator = getattr(trainer, "accelerator", None)  # created after the callbacks
    return accelerator, int(getattr(accelerator, "num_processes", 1) or 1)


def trainer_reduce_max(trainer: Any) -> Callable[[bool], bool]:
    """MAX of a flag over the trainer's processes, through its Accelerator (gather, then max)."""

    def reduce_max(flag: bool) -> bool:
        accelerator, n = _num_processes(trainer)
        if n <= 1:
            return flag
        probe = next(trainer.model.parameters())  # a tensor factory without importing torch
        mine = probe.new_tensor([1.0 if flag else 0.0], device=accelerator.device).float()
        return bool(accelerator.gather(mine).max().item())

    return reduce_max


def trainer_barrier(trainer: Any) -> Callable[[], None]:
    def barrier() -> None:
        accelerator, n = _num_processes(trainer)
        if n > 1:
            accelerator.wait_for_everyone()

    return barrier


def _args_device_is_cuda(args: Any) -> bool:
    device = getattr(args, "device", None)
    return getattr(device, "type", None) == "cuda"


def align_state_dtypes(optimizer: Any) -> int:
    """Cast the optimizer's floating state (not ``step``) to its parameter's dtype; count the casts.

    A resumed LoRA run can reach its first optimizer step with bf16 adapter weights while the
    moments loaded from the checkpoint are in another dtype. The fused AdamW then refuses the mix
    ("Mixed-precision fused AdamW requires float32 params, got BFloat16": E14's resume, job
    3532911, 2026-10-12). A run that never stopped creates its moments at the first step in the
    parameters' dtype, which is what this restores.
    """
    if optimizer is None:
        return 0
    changed = 0
    for group in getattr(optimizer, "param_groups", []):
        for param in group.get("params", []):
            state = optimizer.state.get(param)
            if not state:
                continue
            for key, value in list(state.items()):
                if key == "step" or not hasattr(value, "is_floating_point"):
                    continue
                if value.is_floating_point() and value.dtype != param.dtype:
                    state[key] = value.to(dtype=param.dtype)
                    changed += 1
    return changed


def _same_checkpoint(requested: Any, verified: Path | None) -> bool:
    if not requested:
        return verified is None
    if verified is None or not isinstance(requested, (str, os.PathLike)):
        return False  # e.g. resume_from_checkpoint=True: "the last one", whatever verifies
    return Path(requested).resolve() == verified.resolve()


class ContractCallback(TrainerCallback):
    def __init__(
        self,
        args: Any = None,
        trainer: Any = None,
        contract: JobContract | None = None,
        *,
        barrier: Callable[[], None] | None = None,
        time_based_saves: bool = True,
        finish_on_train_end: bool = True,
    ) -> None:
        """``(args, trainer)`` as ms-swift passes them; ``contract`` from an HF entry point.

        Without ``contract`` one is built from ``$CGM_CONTRACT_ARGS``: rank from
        ``args.process_index``, the CUDA probe from ``args.device``, the MAX reduction and the
        barrier through ``trainer.accelerator``. ``time_based_saves``: also save every
        ``--checkpoint-every-s`` (never in profile mode). ``finish_on_train_end``: publish
        ``completed``/``checkpointed`` when training ends; pass False if the entry point does more
        work after ``train()`` and finishes the contract itself.
        """
        self.args = args
        self.trainer = trainer
        if contract is None:
            contract = JobContract(
                config_from_env(),
                writer=_process_index(args) == 0,
                reduce_max=trainer_reduce_max(trainer) if trainer is not None else None,
                cuda_probe=(lambda: _args_device_is_cuda(args)) if args is not None else None,
            )
        if barrier is None and trainer is not None:
            barrier = trainer_barrier(trainer)
        self.contract = contract
        self._barrier = barrier
        self._time_based_saves = time_based_saves
        self._finish_on_train_end = finish_on_train_end
        self._t_last: float | None = None
        self._t_save_requested: float | None = None
        self.stopping = False
        if contract.resume_point is not None:
            self.start: ResumePoint = contract.resume_point
        else:
            try:
                self.start = contract.begin()
            except ContractExit as exc:  # already published as "failed"
                raise SystemExit(exc.code) from None
        if args is not None and contract.config.resume_from is not None:
            requested = getattr(args, "resume_from_checkpoint", None)
            if not _same_checkpoint(requested, self.start.path):
                self._refuse(
                    f"the trainer would resume from {requested or 'scratch'}, but the newest "
                    f"verified checkpoint is {self.start.path or 'none (a fresh start)'}; pass "
                    "--resume_from_checkpoint as `python -m cgm_ml.contract.resolve` prints it"
                )

    def _refuse(self, why: str) -> None:
        code = self.contract.fail(
            code=EXIT_RESUME_REFUSED, failure={"resume_refused": [{"why": why}]}
        )
        raise SystemExit(code)

    def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        c = self.contract
        if abs(float(state.global_step) - self.start.units) > UNITS_EPS:
            self._refuse(
                f"the trainer resumed at step {state.global_step}, "
                f"the contract verified {self.start.units:g}"
            )
        out = Path(args.output_dir)
        if out.resolve() != c.config.checkpoint_dir.resolve():
            print(
                f"[cgm-contract] output_dir {out} is not the checkpoint root "
                f"{c.config.checkpoint_dir}: saves are committed but never pruned or resumed",
                file=sys.stderr,
            )
        max_steps = getattr(state, "max_steps", None)
        if max_steps and abs(float(max_steps) - c.config.work_units) > UNITS_EPS:
            print(
                f"[cgm-contract] max_steps {max_steps} != --work-units {c.config.work_units:g}",
                file=sys.stderr,
            )
        c.set_phase("running")
        self._t_last = c.clock()
        return control

    def on_step_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        c = self.contract
        now = c.clock()
        seconds = None if self._t_last is None else now - self._t_last
        self._t_last = now
        c.chunk_done(state.global_step, seconds=seconds)
        if c.should_stop():  # collective: every rank, every step
            keep = not c.config.profile_mode  # a sweep point stops without a checkpoint
            if not self.stopping:
                self.stopping = True
                if keep:
                    c.set_phase("saving")
            if keep:
                control.should_save = True
            control.should_training_stop = True
        elif self._time_based_saves and c.periodic_save_due():  # collective as well
            control.should_save = True
        if control.should_save:
            self._t_save_requested = now
        return control

    def on_pre_optimizer_step(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        optimizer = kwargs.get("optimizer")
        changed = align_state_dtypes(getattr(optimizer, "optimizer", optimizer))
        if changed:
            print(
                f"[cgm-contract] step {state.global_step}: cast {changed} optimizer state tensors "
                "to their parameters' dtype (resumed run)",
                file=sys.stderr,
            )
        return control

    def on_save(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        c = self.contract
        if self._barrier is not None:
            self._barrier()  # every rank's files are in the directory before rank 0 hashes it
        ckpt = Path(args.output_dir) / f"{CHECKPOINT_PREFIX}-{state.global_step}"
        save_s = None
        if self._t_save_requested is not None:
            save_s = c.clock() - self._t_save_requested
        self._t_save_requested = None
        c.commit_checkpoint(ckpt, state.global_step, save_s=save_s)
        self._t_last = c.clock()  # the save is not part of the next step's time
        return control

    def on_evaluate(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        self._t_last = self.contract.clock()
        return control

    def on_train_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        if not self._finish_on_train_end or self.contract.closed:
            return control
        c = self.contract
        max_steps = getattr(state, "max_steps", None)
        if max_steps and state.global_step >= max_steps:
            c.finish_completed(state.global_step)
        else:
            if not self.stopping:
                # ended early without our decision: ms-swift's graceful_exit took the signal,
                # or another callback stopped training
                c.stop.request_stop("external")
            c.finish_checkpointed()
        return control

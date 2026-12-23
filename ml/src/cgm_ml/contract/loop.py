"""A chunked work loop under the job contract (batch inference: one unit = one item).

    def do_chunk(start: float, end: float) -> None: ...    # items [start, end)
    def save(units: float) -> list[Path]:                   # files of a new checkpoint
        d = contract.new_checkpoint_dir(units)
        ...write the state needed to continue at `units`...
        return [d / "state.json", ...]

    raise SystemExit(run_chunks(cfg.work_units, cfg.chunk_units, do_chunk, save,
                                contract=JobContract(cfg), on_start=load_state))

Chunk boundaries are multiples of ``chunk_units`` (Runner ``run.py``), so a resumed run meets
the same boundaries as an uninterrupted one. The stop decision is taken only between chunks.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from pathlib import Path

from cgm_ml.contract.job_contract import JobContract, ResumePoint, run_job

UNITS_EPS = 1e-9

SaveFn = Callable[[float], Path | Sequence[Path]]


def next_boundary(units: float, chunk_units: float, total_units: float) -> float:
    """The first multiple of ``chunk_units`` above ``units``, capped at ``total_units``."""
    boundary = (math.floor(units / chunk_units + UNITS_EPS) + 1) * chunk_units
    return float(min(total_units, boundary))


def _save_and_commit(contract: JobContract, save: SaveFn, units: float) -> None:
    t0 = contract.clock()
    try:
        target = save(units)
    except OSError as exc:  # storage trouble: report it, keep the GPU busy (Runner)
        contract.note_checkpoint_error(f"save at {units:g} failed: {exc}")
        return
    contract.commit_checkpoint(target, units, save_s=contract.clock() - t0)


def run_chunks(
    total_units: float,
    chunk_units: float,
    do_chunk: Callable[[float, float], object],
    save: SaveFn,
    *,
    contract: JobContract,
    on_start: Callable[[ResumePoint], object] | None = None,
) -> int:
    """Run ``do_chunk`` over ``[resume point, total_units)`` chunk by chunk; return the exit code.

    At each boundary, in order: done -> final save, ``completed``; stop decided -> save (unless
    nothing is new since the last checkpoint), ``checkpointed``; timed save due -> save, keep
    going. ``on_start`` receives the resume point (load the state from ``point.path``). In
    profile mode nothing is saved, not even at the end: the run only measures the rate.
    """
    if chunk_units <= 0:
        raise ValueError(f"chunk_units must be > 0, got {chunk_units}")

    def body(c: JobContract) -> None:
        start = c.begin()
        if on_start is not None:
            on_start(start)
        c.set_phase("running")
        keep = not c.config.profile_mode
        units = float(start.units)
        while True:
            if units >= total_units - UNITS_EPS:
                if keep and c.any_rank(units > c.checkpointed_units + UNITS_EPS):
                    _save_and_commit(c, save, units)
                c.finish_completed(units)
                return
            if c.should_stop():
                if keep and c.any_rank(units > c.checkpointed_units + UNITS_EPS):
                    c.set_phase("saving")
                    _save_and_commit(c, save, units)
                c.finish_checkpointed()
                return
            if c.periodic_save_due():
                _save_and_commit(c, save, units)
            end = next_boundary(units, chunk_units, total_units)
            t0 = c.clock()
            do_chunk(units, end)
            c.chunk_done(end, seconds=c.clock() - t0)
            units = end

    return run_job(contract, body)

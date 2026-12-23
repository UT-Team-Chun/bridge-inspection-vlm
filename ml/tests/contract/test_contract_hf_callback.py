"""ContractCallback driven the way the HF Trainer (and ms-swift) drives it. Needs transformers."""

from __future__ import annotations

import importlib
import json
import os
import shlex
import signal
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from cgm_ml.contract.checkpoint import find_resumable

transformers = pytest.importorskip("transformers")
hf_callback = importlib.import_module("cgm_ml.contract.hf_callback")
ContractCallback = hf_callback.ContractCallback


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text())


@pytest.fixture
def callbacks() -> Iterator[list[Any]]:
    """Callbacks built here own their contracts (as under ms-swift): closed whatever happens."""
    made: list[Any] = []
    yield made
    for cb in made:
        cb.contract.close()


def write_hf_checkpoint(output_dir: Path, step: int) -> Path:
    d = output_dir / f"checkpoint-{step}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "adapter_model.safetensors").write_bytes(os.urandom(2048))
    (d / "rng_state.pth").write_bytes(os.urandom(64))
    (d / "trainer_state.json").write_text(json.dumps({"global_step": step}))
    return d


def drive(
    cb: Any,
    output_dir: Path,
    *,
    max_steps: int,
    first_step: int = 1,
    save_steps: int = 0,
    signal_after: int | None = None,
) -> Any:
    """The slice of Trainer._inner_training_loop the callback sees."""
    args = SimpleNamespace(output_dir=str(output_dir))
    state = transformers.TrainerState()
    state.max_steps = max_steps
    state.global_step = first_step - 1
    control = transformers.TrainerControl()
    control = cb.on_train_begin(args, state, control) or control
    for step in range(first_step, max_steps + 1):
        state.global_step = step
        if save_steps and step % save_steps == 0:
            control.should_save = True  # DefaultFlowCallback's save_steps
        if step >= max_steps:
            control.should_training_stop = True
            control.should_save = True  # the save at the end of training
        control = cb.on_step_end(args, state, control) or control
        if control.should_save:
            write_hf_checkpoint(output_dir, step)
            control = cb.on_save(args, state, control) or control
            control.should_save = False
        if signal_after is not None and step == signal_after:
            os.kill(os.getpid(), signal.SIGTERM)  # arrives during the next step
            end = time.monotonic() + 5.0
            while not cb.contract.stop.stop_requested and time.monotonic() < end:
                time.sleep(0.001)
        if control.should_training_stop:
            break
    cb.on_train_end(args, state, control)
    return state


def test_sigterm_saves_at_the_next_step_and_commits_it(
    make_config: Any, make_contract: Any, tmp_path: Path
) -> None:
    out = tmp_path / "out"
    cfg = make_config(kind="training_step", work_units=10.0, chunk_units=1.0, checkpoint_dir=out)
    contract = make_contract(cfg)
    cb = ContractCallback(contract=contract)  # begins it
    state = drive(cb, out, max_steps=10, save_steps=2, signal_after=3)
    assert state.global_step == 4  # finished step 4, saved, left the loop
    rec = read_json(cfg.status_file)
    assert rec["phase"] == "checkpointed" and rec["stop_reason"] == "signal:SIGTERM"
    assert rec["executed_units"] == rec["checkpointed_units"] == 4.0
    assert rec["unit_definition"] == "optimizer_step"
    scan = find_resumable(out, config_digest="cfg-1")
    assert scan.chosen is not None and scan.chosen.path.name == "checkpoint-4"
    assert sorted(scan.chosen.manifest["files"]) == [
        "adapter_model.safetensors",
        "rng_state.pth",
        "trainer_state.json",
    ]


def contract_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, *extra: str) -> Path:
    out = tmp_path / "out"
    flags = [
        "--job-id=ft-1",
        "--work-units=6",
        f"--status-file={tmp_path / 'status' / 'ft-1.json'}",
        f"--checkpoint-dir={out}",
        f"--resume-from={out}",
        "--resume-policy=if-present",
        "--checkpoint-every-s=0",
        "--attempt=tz-ft-1-a1",
        *extra,
    ]
    monkeypatch.setenv("CGM_CONTRACT_ARGS", shlex.join(flags))
    return out


def swift_args(out: Path, resume: Path | None = None) -> SimpleNamespace:
    """What ms-swift hands a callback: its TrainingArguments (the parts the callback reads)."""
    return SimpleNamespace(
        output_dir=str(out),
        process_index=0,
        resume_from_checkpoint=str(resume) if resume else None,
        device=SimpleNamespace(type="cpu"),
    )


def test_built_by_ms_swift_from_the_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, callbacks: list[Any]
) -> None:
    out = contract_env(monkeypatch, tmp_path)
    cb = ContractCallback(swift_args(out), SimpleNamespace(accelerator=None))  # callbacks_map[...]
    callbacks.append(cb)
    assert cb.contract.phase == "loading" and cb.start.units == 0.0
    drive(cb, out, max_steps=6, save_steps=2)
    rec = read_json(tmp_path / "status" / "ft-1.json")
    assert rec["phase"] == "completed" and rec["checkpointed_units"] == 6.0
    assert rec["resume"]["fresh_start"] is True and rec["device"] == "cpu"
    assert sorted(p.name for p in out.iterdir()) == ["checkpoint-4", "checkpoint-6"]  # pruned


def test_a_trainer_resuming_from_anything_but_the_verified_checkpoint_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, callbacks: list[Any]
) -> None:
    out = contract_env(monkeypatch, tmp_path)
    first = ContractCallback(swift_args(out), SimpleNamespace(accelerator=None))
    callbacks.append(first)
    drive(first, out, max_steps=6, save_steps=2, signal_after=3)  # stops at 4
    trainer = SimpleNamespace(accelerator=None)
    with pytest.raises(SystemExit) as info:
        ContractCallback(swift_args(out, resume=None), trainer)  # launcher forgot the resume
    assert info.value.code == 4
    rec = read_json(tmp_path / "status" / "ft-1.json")
    assert rec["phase"] == "failed"
    assert "newest verified" in rec["failure"]["resume_refused"][0]["why"]
    assert rec["checkpointed_units"] == 4.0  # the verified progress, not a reset

    cb = ContractCallback(swift_args(out, resume=out / "checkpoint-4"), trainer)
    callbacks.append(cb)
    assert cb.start.units == 4.0
    with pytest.raises(SystemExit):  # the Trainer restored another step than the contract
        drive(cb, out, max_steps=6, first_step=3)


def test_a_stop_by_another_callback_is_published_as_checkpointed(
    make_config: Any, make_contract: Any, tmp_path: Path
) -> None:
    out = tmp_path / "out"
    cfg = make_config(kind="training_step", work_units=10.0, chunk_units=1.0, checkpoint_dir=out)
    cb = ContractCallback(contract=make_contract(cfg))
    args = SimpleNamespace(output_dir=str(out))
    state = transformers.TrainerState()
    state.max_steps = 10
    control = transformers.TrainerControl()
    cb.on_train_begin(args, state, control)
    state.global_step = 1
    cb.on_step_end(args, state, control)
    control.should_save = True  # ms-swift's graceful_exit took the SIGTERM
    write_hf_checkpoint(out, 1)
    cb.on_save(args, state, control)
    cb.on_train_end(args, state, control)
    rec = read_json(cfg.status_file)
    assert rec["phase"] == "checkpointed" and rec["stop_reason"] == "external"
    assert rec["checkpointed_units"] == 1.0


def test_profile_mode_stops_without_a_checkpoint(
    make_config: Any, make_contract: Any, tmp_path: Path
) -> None:
    out = tmp_path / "out"
    cfg = make_config(
        kind="training_step",
        work_units=10.0,
        chunk_units=1.0,
        checkpoint_dir=out,
        profile_mode=True,
    )
    contract = make_contract(cfg)
    cb = ContractCallback(contract=contract)
    state = drive(cb, out, max_steps=10, signal_after=3)
    assert state.global_step == 4  # left the loop at the next step, without asking for a save
    rec = read_json(cfg.status_file)
    assert rec["phase"] == "checkpointed" and rec["stop_reason"] == "signal:SIGTERM"
    assert rec["executed_units"] == 4.0 and rec["checkpointed_units"] == 0.0
    assert not out.exists()


class _Tensor:
    """Just enough of a tensor for the optimizer-state alignment: dtype, floatness, ``.to``."""

    def __init__(self, dtype: str, floating: bool = True) -> None:
        self.dtype = dtype
        self.floating = floating

    def is_floating_point(self) -> bool:
        return self.floating

    def to(self, dtype: str) -> _Tensor:
        return _Tensor(dtype, self.floating)


def _optimizer(states: dict[Any, dict[str, Any]]) -> SimpleNamespace:
    return SimpleNamespace(param_groups=[{"params": list(states)}], state=states)


def test_align_state_dtypes_casts_moments_but_not_the_step() -> None:
    from cgm_ml.contract.hf_callback import align_state_dtypes

    lora = _Tensor("bf16")
    done = _Tensor("bf16")
    fresh = _Tensor("bf16")  # no state yet: a run's first step creates it
    states = {
        lora: {"step": _Tensor("fp32"), "exp_avg": _Tensor("fp32"), "exp_avg_sq": _Tensor("fp32")},
        done: {"step": _Tensor("fp32"), "exp_avg": _Tensor("bf16"), "exp_avg_sq": _Tensor("bf16")},
        fresh: {},
    }
    optimizer = _optimizer(states)
    assert align_state_dtypes(optimizer) == 2
    assert states[lora]["exp_avg"].dtype == "bf16" and states[lora]["exp_avg_sq"].dtype == "bf16"
    assert states[lora]["step"].dtype == "fp32"  # the fused kernel keeps its step counts in fp32
    assert align_state_dtypes(optimizer) == 0  # once aligned, nothing more to do
    assert align_state_dtypes(None) == 0


def test_pre_optimizer_step_hook_unwraps_the_accelerate_optimizer(
    capsys: pytest.CaptureFixture[str],
) -> None:
    from cgm_ml.contract.hf_callback import ContractCallback

    param = _Tensor("bf16")
    inner = _optimizer({param: {"exp_avg": _Tensor("fp32")}})
    wrapped = SimpleNamespace(optimizer=inner)  # accelerate's AcceleratedOptimizer
    state = SimpleNamespace(global_step=150)
    control = SimpleNamespace()
    hook = ContractCallback.on_pre_optimizer_step
    assert hook(SimpleNamespace(), None, state, control, optimizer=wrapped) is control
    assert inner.state[param]["exp_avg"].dtype == "bf16"
    assert "cast 1 optimizer state tensors" in capsys.readouterr().err

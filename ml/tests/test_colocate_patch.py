"""The offload-first rollout and the exact-size host copy: call order, fall-through, version check,
and when they apply."""

import hashlib
import inspect
import mmap
import os
import signal
from contextlib import contextmanager
from types import SimpleNamespace
from typing import Any

import pytest

from cgm_ml.colocate_patch import (
    HostMirror,
    apply,
    apply_exact_offload,
    dontfork_memory,
    exact_size_offload_model,
    offload_first_fast_infer,
    wants_offload_first,
)


class Engine:
    def __init__(self, calls: list[str]) -> None:
        self.calls = calls

    def wake_up(self, tags: list[str] | None = None) -> None:
        self.calls.append(f"wake:{','.join(tags or [])}")


class Trainer:
    """The attributes of ms-swift's GRPO trainer that _fast_infer touches."""

    def __init__(self, calls: list[str], *, mode: str = "colocate", offload: bool = True) -> None:
        self.calls = calls
        self.args = SimpleNamespace(sleep_level=2)
        self.vllm_mode = mode
        self.enable_offload = offload
        self.state = SimpleNamespace(global_step=3)
        self._last_loaded_step = 2
        self.request_config = None
        self.executor = SimpleNamespace(is_sleeping=True)
        self.engine = SimpleNamespace(engine=Engine(calls), inner_model_executor=self.executor)

    @contextmanager
    def offload_context(self):  # type: ignore[no-untyped-def]
        self.calls.append("offload")
        try:
            yield
        finally:
            self.calls.append("reload")

    def _move_model_to_vllm(self) -> None:
        self.calls.append("sync")

    @contextmanager
    def multi_turn_completion_length_context(self):  # type: ignore[no-untyped-def]
        yield

    def _infer_single_or_multi_turn(self, samples: list[str], config: Any) -> list[str]:  # noqa: ANN401
        self.calls.append("generate")
        if samples == ["boom"]:
            raise RuntimeError("rollout failed")
        return [s.upper() for s in samples]


def helpers(calls: list[str]) -> SimpleNamespace:
    def sleep(engine: Any, level: int, suppress_errors: bool) -> None:  # noqa: ANN401
        calls.append(f"sleep:{level}:{suppress_errors}")

    return SimpleNamespace(
        aggressive_empty_cache=lambda: calls.append("empty"),
        set_expandable_segments=lambda on: calls.append(f"expandable:{on}"),
        sleep_vllm_engine=sleep,
        gather_object=lambda x: x,
    )


def original(self: Any, samples: list[str]) -> list[str]:  # noqa: ANN401
    self.calls.append("original")
    return samples


def test_the_trainer_leaves_the_gpu_before_vllm_wakes() -> None:
    calls: list[str] = []
    fast_infer = offload_first_fast_infer(helpers(calls), original)
    trainer = Trainer(calls)
    assert fast_infer(trainer, ["a", "b"]) == ["A", "B"]
    assert calls == [
        "offload",
        "empty",
        "wake:weights",
        "sync",
        "empty",
        "expandable:False",
        "wake:kv_cache",
        "generate",
        "sleep:2:False",
        "reload",
    ]
    assert trainer._last_loaded_step == 3


def test_a_failed_rollout_still_sleeps_vllm_before_the_reload() -> None:
    calls: list[str] = []
    fast_infer = offload_first_fast_infer(helpers(calls), original)
    with pytest.raises(RuntimeError, match="rollout failed"):
        fast_infer(Trainer(calls), ["boom"])
    assert calls[-2:] == ["sleep:2:True", "reload"]


def test_other_modes_fall_through_to_ms_swift() -> None:
    for trainer_kwargs in ({"mode": "server"}, {"offload": False}):
        calls: list[str] = []
        fast_infer = offload_first_fast_infer(helpers(calls), original)
        assert fast_infer(Trainer(calls, **trainer_kwargs), ["x"]) == ["x"]
        assert calls == ["original"]


def test_async_generation_takes_this_ranks_share() -> None:
    calls: list[str] = []
    trainer = Trainer(calls)
    trainer.executor.is_sleeping = False  # already awake: no wake calls
    trainer.async_generate = True
    trainer.async_generate_rollout = lambda inputs: calls.append("async")
    trainer._queue = SimpleNamespace(get=lambda: SimpleNamespace(results=[1, 2, 3, 4]))
    trainer.accelerator = SimpleNamespace(num_processes=2, process_index=1)
    trainer._last_loaded_step = 3
    trainer.args.sleep_level = 1
    fast_infer = offload_first_fast_infer(helpers(calls), original)
    assert fast_infer(trainer, ["p"]) == [3, 4]
    assert calls == ["offload", "async", "sleep:1:False", "reload"]


def test_apply_only_patches_the_reviewed_source() -> None:
    class Mixin:
        def _fast_infer(self, samples: list[str]) -> list[str]:
            return samples

    reviewed = hashlib.sha256(inspect.getsource(Mixin._fast_infer).encode()).hexdigest()
    with pytest.warns(UserWarning, match="NOT applied"):
        assert apply(Mixin, helpers([]), expected="0" * 64) is False
    assert not hasattr(Mixin, "cgm_offload_first")
    assert apply(Mixin, helpers([]), expected=reviewed) is True
    assert Mixin.cgm_offload_first is True  # type: ignore[attr-defined]


def test_only_grpo_processes_are_patched() -> None:
    assert wants_offload_first(["rlhf.py", "--rlhf_type", "grpo", "--model", "m"], {})
    assert wants_offload_first(["rlhf.py", "--rlhf_type=grpo"], {})
    assert not wants_offload_first(["rlhf.py", "--rlhf_type", "dpo"], {})
    assert not wants_offload_first(["sft.py", "--model", "m"], {})
    assert not wants_offload_first(
        ["rlhf.py", "--rlhf_type", "grpo"], {"CGM_COLOCATE_OFFLOAD_FIRST": "0"}
    )


class FakeTensor:
    def __init__(self, device: str, moves: list[tuple[str, dict[str, Any]]]) -> None:
        self.device = SimpleNamespace(type=device)
        self.moves = moves

    @property
    def data(self) -> "FakeTensor":
        return self

    @data.setter
    def data(self, other: "FakeTensor") -> None:
        self.device = other.device

    def to(self, device: str, **kwargs: Any) -> "FakeTensor":  # noqa: ANN401
        self.moves.append((device, kwargs))
        return FakeTensor(device, self.moves)


class FakeModel:
    def __init__(self, moves: list[tuple[str, dict[str, Any]]]) -> None:
        self.params = [SimpleNamespace(data=FakeTensor("cuda", moves)) for _ in range(3)]
        self.bufs = [FakeTensor("cuda", moves), FakeTensor("cpu", moves), None]

    def parameters(self) -> list[SimpleNamespace]:
        return self.params

    def buffers(self) -> list[Any]:
        return self.bufs


def torch_helpers(calls: list[str], *, deepspeed: bool = False) -> SimpleNamespace:
    @contextmanager
    def no_grad():  # type: ignore[no-untyped-def]
        calls.append("no_grad")
        yield

    torch = SimpleNamespace(
        no_grad=no_grad, cuda=SimpleNamespace(empty_cache=lambda: calls.append("empty"))
    )
    return SimpleNamespace(torch=torch, is_deepspeed_enabled=lambda: deepspeed)


def original_offload(self: Any, model: Any) -> None:  # noqa: ANN401
    self.calls.append("original")


MIB = 1 << 20
_ptrs = iter(range(0x1000, 1 << 62, 0x1000))


class MirrorTensor:
    """A bf16 tensor with a layout, a storage address and the calls HostMirror makes on it."""

    def __init__(
        self, device: str, nbytes: int, log: list[tuple], shape: tuple | None = None
    ) -> None:
        self.device = SimpleNamespace(type=device)
        self.shape = shape or (nbytes // 2,)
        self.dtype, self.nbytes, self.log = "bf16", nbytes, log
        self.ptr = next(_ptrs)

    @property
    def data(self) -> "MirrorTensor":
        return self

    @data.setter
    def data(self, other: "MirrorTensor") -> None:  # like a tensor: same object, other storage
        self.device, self.shape, self.nbytes, self.ptr = (
            other.device,
            other.shape,
            other.nbytes,
            other.ptr,
        )

    def stride(self) -> tuple[int, ...]:
        return (self.shape[-1], 1)[-len(self.shape) :]

    def numel(self) -> int:
        n = 1
        for size in self.shape:
            n *= size
        return n

    def element_size(self) -> int:
        return 2

    def view(self, dtype: str) -> "MirrorTensor":
        return self

    def as_strided(self, shape: tuple, stride: tuple) -> "MirrorTensor":
        self.shape = tuple(shape)
        return self

    def untyped_storage(self) -> SimpleNamespace:
        return SimpleNamespace(data_ptr=lambda: self.ptr, nbytes=lambda: self.nbytes)

    def zero_(self) -> None:
        self.log.append(("zero", self.ptr))

    def copy_(self, src: "MirrorTensor", *, non_blocking: bool) -> None:
        self.log.append(("copy", self.ptr, src.ptr, non_blocking))


class MirrorParam:
    def __init__(self, data: MirrorTensor) -> None:
        self.data = data

    @property
    def device(self) -> SimpleNamespace:
        return self.data.device


class MirrorModel:
    def __init__(self, log: list[tuple]) -> None:
        self.params = [
            MirrorParam(MirrorTensor("cuda", 2 * MIB, log)),  # pinned
            MirrorParam(MirrorTensor("cuda", 1024, log)),  # too small to pin
            MirrorParam(MirrorTensor("cpu", 2 * MIB, log)),  # already on the host
        ]
        self.bufs = [MirrorTensor("cuda", 2 * MIB, log), None]

    def parameters(self) -> list[MirrorParam]:
        return self.params

    def buffers(self) -> list[Any]:
        return self.bufs

    def reload(self, log: list[tuple], *, reshape: bool = False) -> None:
        """ms-swift's load_model: every tensor gets a new GPU tensor (2-D if ``reshape``)."""
        for t in [*(p.data for p in self.params[:2]), self.bufs[0]]:
            shape = (t.nbytes // 4, 2) if reshape else None
            new = MirrorTensor("cuda", t.nbytes, log, shape)
            if t is self.bufs[0]:
                t.data = new
            else:
                next(p for p in self.params if p.data is t).data = new


def mirror_torch(log: list[tuple], *, register_err: int = 0) -> SimpleNamespace:
    def empty_like(t: MirrorTensor, *, device: str) -> MirrorTensor:
        host = MirrorTensor(device, t.nbytes, log, t.shape)
        log.append(("alloc", host.ptr))
        return host

    def frombuffer(memory: Any, *, dtype: str, count: int) -> MirrorTensor:  # noqa: ANN401
        host = MirrorTensor("cpu", count, log)
        log.append(("alloc", host.ptr))
        return host

    def register(ptr: int, nbytes: int, flags: int) -> int:
        log.append(("register", ptr, nbytes, flags))
        return register_err

    cudart = SimpleNamespace(
        cudaHostRegister=register,
        cudaHostUnregister=lambda ptr: log.append(("unregister", ptr)) or 0,
    )

    @contextmanager
    def no_grad():  # type: ignore[no-untyped-def]
        yield

    cuda = SimpleNamespace(
        synchronize=lambda: log.append(("sync",)),
        empty_cache=lambda: log.append(("empty",)),
        cudart=lambda: cudart,
    )
    return SimpleNamespace(
        empty_like=empty_like, frombuffer=frombuffer, uint8="u8", no_grad=no_grad, cuda=cuda
    )


def fake_allocate(log: list[tuple]) -> Any:  # noqa: ANN401
    def allocate(nbytes: int) -> bytearray:
        log.append(("mmap", nbytes))
        return bytearray(0)

    return allocate


def mirror_offload(log: list[tuple], **kwargs: Any) -> Any:  # noqa: ANN401
    helpers = SimpleNamespace(
        torch=mirror_torch(log, **kwargs), is_deepspeed_enabled=lambda: False
    )
    offload = exact_size_offload_model(helpers, original_offload, allocate=fake_allocate(log))
    return lambda model: offload(SimpleNamespace(_is_fsdp2=False, calls=[]), model)


def test_the_cpu_writes_each_host_copy_before_the_gpu_does() -> None:
    log: list[tuple] = []
    model = MirrorModel(log)
    big, small, on_host = (p.data for p in model.params)
    buf_gpu = model.bufs[0].ptr  # the buffer object stays; its storage moves
    mirror_offload(log)(model)
    copies = [model.params[0].data, model.params[1].data, model.bufs[0]]
    assert [c.device.type for c in copies] == ["cpu"] * 3
    hb, hs, hbuf = (c.ptr for c in copies)
    assert log == [
        ("mmap", 2 * MIB), ("alloc", hb), ("zero", hb), ("register", hb, 2 * MIB, 0),
        ("copy", hb, big.ptr, True),
        ("alloc", hs), ("zero", hs), ("copy", hs, small.ptr, False),  # pageable: blocking copy
        ("mmap", 2 * MIB), ("alloc", hbuf), ("zero", hbuf), ("register", hbuf, 2 * MIB, 0),
        ("copy", hbuf, buf_gpu, True),
        ("sync",),  # every copy has landed before the tensors let go of the GPU memory
        ("empty",),
    ]  # fmt: skip
    assert model.params[2].data is on_host  # untouched


def test_later_offloads_reuse_the_host_copies() -> None:
    log: list[tuple] = []
    model = MirrorModel(log)
    offload = mirror_offload(log)
    offload(model)

    def ptrs() -> list[int]:
        return [model.params[0].data.ptr, model.params[1].data.ptr, model.bufs[0].ptr]

    first = ptrs()
    host_param = model.params[0].data
    model.reload(log)
    gpu = ptrs()
    log.clear()
    offload(model)
    assert ptrs() == first
    assert model.params[0].data is host_param
    assert log == [
        ("copy", first[0], gpu[0], True),
        ("copy", first[1], gpu[1], False),
        ("copy", first[2], gpu[2], True),
        ("sync",),
        ("empty",),
    ]


def test_a_copy_whose_layout_changed_is_remade_and_the_old_one_unpinned() -> None:
    log: list[tuple] = []
    model = MirrorModel(log)
    offload = mirror_offload(log)
    offload(model)
    old = model.params[0].data
    model.reload(log, reshape=True)
    log.clear()
    offload(model)
    new = model.params[0].data
    assert new is not old
    assert log[:4] == [
        ("unregister", old.ptr),
        ("mmap", 2 * MIB),
        ("alloc", new.ptr),
        ("zero", new.ptr),
    ]


def test_a_failed_registration_leaves_the_copy_pageable() -> None:
    log: list[tuple] = []
    model = MirrorModel(log)
    with pytest.warns(UserWarning, match="cudaHostRegister failed"):
        mirror_offload(log, register_err=2)(model)
    assert [entry[3] for entry in log if entry[0] == "copy"] == [False, False, False]


def test_close_unpins_only_the_pinned_copies() -> None:
    log: list[tuple] = []
    model = MirrorModel(log)
    torch = mirror_torch(log)
    mirror = HostMirror(torch)
    mirror.offload([*model.parameters(), *model.buffers()])
    pinned = [model.params[0].data.ptr, model.bufs[0].ptr]
    log.clear()
    mirror.close()
    assert log == [("unregister", p) for p in pinned]
    assert mirror.copies == {}


def test_exact_offload_leaves_fsdp2_and_deepspeed_to_ms_swift() -> None:
    for fsdp2, deepspeed in ((True, False), (False, True)):
        calls: list[str] = []
        moves: list[tuple[str, dict[str, Any]]] = []
        offload = exact_size_offload_model(
            torch_helpers(calls, deepspeed=deepspeed), original_offload
        )
        offload(SimpleNamespace(_is_fsdp2=fsdp2, calls=calls), FakeModel(moves))
        assert calls == ["original"] and moves == []


def test_apply_exact_offload_only_patches_the_reviewed_source() -> None:
    class Mixin:
        def offload_model(self, model: Any) -> None:  # noqa: ANN401
            pass

    reviewed = hashlib.sha256(inspect.getsource(Mixin.offload_model).encode()).hexdigest()
    with pytest.warns(UserWarning, match="NOT applied"):
        assert (
            apply_exact_offload(
                Mixin, torch_helpers([]), expected="0" * 64, environ={"CGM_EXACT_OFFLOAD": "1"}
            )
            is False
        )
    assert apply_exact_offload(Mixin, torch_helpers([]), expected=reviewed) is False  # opt-in
    off = {"CGM_EXACT_OFFLOAD": "0"}
    assert apply_exact_offload(Mixin, torch_helpers([]), expected=reviewed, environ=off) is False
    assert not hasattr(Mixin, "cgm_exact_offload")
    on = {"CGM_EXACT_OFFLOAD": "1"}
    assert apply_exact_offload(Mixin, torch_helpers([]), expected=reviewed, environ=on) is True
    assert Mixin.cgm_exact_offload is True  # type: ignore[attr-defined]


def test_dontfork_memory_is_writable_and_of_the_asked_size() -> None:
    memory = dontfork_memory(3 * MIB + 5)
    memory[0], memory[-1] = 7, 9
    assert len(memory) == 3 * MIB + 5
    assert (memory[0], memory[-1]) == (7, 9)


@pytest.mark.skipif(not hasattr(mmap, "MADV_DONTFORK"), reason="MADV_DONTFORK is Linux-only")
def test_a_forked_child_does_not_get_dontfork_memory() -> None:
    memory = dontfork_memory(MIB)
    memory[0] = 7
    pid = os.fork()
    if pid == 0:  # the mapping is absent here, so reading it faults
        os._exit(memory[0])
    _, status = os.waitpid(pid, 0)
    assert os.WIFSIGNALED(status)
    assert os.WTERMSIG(status) == signal.SIGSEGV

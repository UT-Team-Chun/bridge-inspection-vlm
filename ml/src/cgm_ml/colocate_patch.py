"""Colocated GRPO for a model that fills one GPU: move the trainer off the GPU before vLLM wakes.

ms-swift 4.5.3 (``RolloutTrainerMixin._fast_infer``) wakes vLLM's weights and syncs them while the
trainer's copy is still on the GPU, and enters the offload context only for the generation. With
Qwen3.8-27B in bf16 on one GH200 (96 GB) the two copies (55.6 GB each) do not fit, so the first
rollout ran out of GPU memory in ``wake_up`` (smoke M4, 2026-10-09). The replacement enters the
offload context first (trainer weights and optimizer to host memory, over GH200's NVLink-C2C),
then wakes vLLM's weights, syncs the merged LoRA weights from the host-resident trainer, wakes the
KV cache, generates, puts vLLM back to sleep, and only then reloads the trainer. Everything else
is ms-swift's own code path, kept line for line.

The trainer's host copy is the second fix. ms-swift's ``offload_model`` moves each parameter with
``.to("cpu", non_blocking=True)``; PyTorch allocates the destination of a non-blocking copy from a
GPU in pinned memory, through its caching host allocator, which rounds every block up to a power of
two and keeps it after the trainer reloads. The 55.6 GB model then held 79.6 GB of pinned host
memory for the whole run (2,109 "/dev/zero (deleted)" mappings in E14's training process on Azure,
2026-10-13); with the rest of the process, that is the likely reason E14 twice crossed Miyabi-G's
100 GiB per-job limit.

The first replacement (e2b27bc) copied each tensor with a blocking ``.to("cpu")`` into fresh pageable
memory. Its first real run (E15, job 3543287, 2026-10-13) failed at start: the offload before vLLM's
start-up left 40.2 GB in use on the GPU (ms-swift's own offload leaves 1.8 GB, E14's job 3528368),
so vLLM found 55.8 of the 71.3 GB it needs free. During that offload the GPU's use rose from 53.9 to
84.6 GB while the process gained 59 GiB of anonymous memory: the "host" copies were being written
into the GPU's memory. Miyabi-G's GH200 nodes online the HBM as NUMA node 1 of the host, next to the
CPU's 120 GB (node 0). On a clean node the same copies land on node 0 (probe 3549493), so E15's node
was most likely short of node-0 memory (page cache of earlier jobs) and the kernel's default policy
took the pages from node 1 instead of reclaiming; grpo.pbs now binds the job to node 0.

``HostMirror`` is the second replacement: one host copy per tensor, of the tensor's own size, made at
the first offload and reused at every later one. The CPU writes each copy first, and copies of 1 MiB
or more are pinned with ``cudaHostRegister``, so the copies are asynchronous like ms-swift's but use
exactly the model's size of host memory. Those large copies live in anonymous mappings marked
``MADV_DONTFORK``: the trainer forks its DataLoader worker after the first offload, and Linux copies
pinned pages into a forked child at once, which put a second 51 GiB in the worker and killed E15's
next run at the 100 GiB limit (job 3549505, 2026-10-14). ms-swift's own pinned blocks come from
``cudaHostAlloc``, whose mappings CUDA keeps out of children the same way.

``apply`` and ``apply_exact_offload`` replace a method only when the installed one is
byte-identical to the version this was written against (sha256 of its source); otherwise nothing
changes and a warning says so. ``wants_offload_first`` limits both to GRPO processes, because
importing the rollout mixin loads vLLM (a minute on Miyabi). ``CGM_COLOCATE_OFFLOAD_FIRST=0`` turns
off the reordering.

**The exact-size host copy is OFF unless ``CGM_EXACT_OFFLOAD=1``**, until a real run has shown that
it leaves the GPU free.
"""

import hashlib
import inspect
import mmap
import warnings
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

EXPECTED_SOURCE_SHA256 = "589bd96d6bd391c580acaf2e06ea80bc3551e31674dde071fe7a91a44583a465"
EXPECTED_OFFLOAD_SHA256 = "f9ad1d46ebcf62c3b665d3a7e75c4c7ec423f518bc52c60c410c1c32cd986038"
ENV_SWITCH = "CGM_COLOCATE_OFFLOAD_FIRST"
EXACT_OFFLOAD_SWITCH = "CGM_EXACT_OFFLOAD"
PIN_MIN_BYTES = 1 << 20  # smaller host copies stay pageable: pinning them would save nothing

FastInfer = Callable[[Any, list[Any]], list[Any]]
OffloadModel = Callable[[Any, Any], None]


def wants_offload_first(argv: Sequence[str], environ: Mapping[str, str]) -> bool:
    """True for a ``swift rlhf --rlhf_type grpo`` process unless switched off."""
    if environ.get(ENV_SWITCH, "1") == "0":
        return False
    args = list(argv)
    if "--rlhf_type=grpo" in args:
        return True
    return any(a == "--rlhf_type" and b == "grpo" for a, b in zip(args, args[1:], strict=False))


def _supports_tags(engine: Any) -> bool:  # noqa: ANN401
    return "tags" in inspect.signature(engine.wake_up).parameters


def offload_first_fast_infer(helpers: Any, original: FastInfer) -> FastInfer:  # noqa: ANN401
    """The replacement for ``_fast_infer``; ``helpers`` is ms-swift's rollout_mixin module."""

    def _fast_infer(self: Any, samples: list[Any]) -> list[Any]:  # noqa: ANN401
        args = self.args
        if not (self.vllm_mode == "colocate" and args.sleep_level > 0 and self.enable_offload):
            return original(self, samples)
        engine = self.engine.engine
        with self.offload_context():  # the trainer leaves the GPU before vLLM's weights return
            if self.engine.inner_model_executor.is_sleeping:
                helpers.aggressive_empty_cache()
                engine.wake_up(**({"tags": ["weights"]} if _supports_tags(engine) else {}))
            if self.state.global_step != self._last_loaded_step or args.sleep_level == 2:  # noqa: PLR2004
                self._move_model_to_vllm()  # merges the LoRA on the host-resident trainer
                self._last_loaded_step = self.state.global_step
            rollout_failed = False
            try:
                if self.engine.inner_model_executor.is_sleeping and _supports_tags(engine):
                    helpers.aggressive_empty_cache()
                    helpers.set_expandable_segments(False)
                    engine.wake_up(tags=["kv_cache"])
                if getattr(self, "async_generate", False):
                    all_inputs = helpers.gather_object(samples)
                    self.async_generate_rollout(all_inputs)
                    data_cache = self._queue.get()
                    all_outputs = helpers.gather_object(data_cache.results)
                    per_device = len(all_outputs) // self.accelerator.num_processes
                    start = self.accelerator.process_index * per_device
                    outputs = all_outputs[start : start + per_device]
                else:
                    with self.multi_turn_completion_length_context():
                        outputs = self._infer_single_or_multi_turn(samples, self.request_config)
            except BaseException:
                rollout_failed = True
                raise
            finally:
                # vLLM releases its memory before the offload context reloads the trainer
                helpers.sleep_vllm_engine(engine, args.sleep_level, suppress_errors=rollout_failed)
        return outputs

    return _fast_infer


def apply(
    mixin: type,
    helpers: Any,
    *,
    expected: str = EXPECTED_SOURCE_SHA256,  # noqa: ANN401
) -> bool:
    """Patch ``mixin._fast_infer`` if its source is the expected one; report what happened."""
    original = mixin._fast_infer  # type: ignore[attr-defined]
    digest = hashlib.sha256(inspect.getsource(original).encode()).hexdigest()
    if digest != expected:
        warnings.warn(
            f"ms-swift's _fast_infer is not the reviewed version (sha256 {digest[:12]}): the "
            "offload-first patch is NOT applied and a 27B colocated rollout may run out of memory",
            stacklevel=2,
        )
        return False
    mixin._fast_infer = offload_first_fast_infer(helpers, original)  # type: ignore[attr-defined]
    mixin.cgm_offload_first = True  # type: ignore[attr-defined]
    return True


def dontfork_memory(nbytes: int) -> mmap.mmap:
    """Anonymous private memory that a forked child does not get (``MADV_DONTFORK``, Linux)."""
    memory = mmap.mmap(-1, nbytes, flags=mmap.MAP_PRIVATE)
    advice = getattr(mmap, "MADV_DONTFORK", None)
    if advice is not None:
        memory.madvise(advice)
    return memory


class HostMirror:
    """Exact-size host copies of one model's GPU tensors, made at its first offload and reused.

    ``allocate`` gives the memory of each pinned copy (default: ``dontfork_memory``); ``None`` takes
    it from ``torch.empty_like``, which a forked child inherits (the probe's comparison)."""

    def __init__(
        self,
        torch: Any,  # noqa: ANN401
        *,
        pin: bool = True,
        allocate: Callable[[int], Any] | None = dontfork_memory,
    ) -> None:
        self.torch = torch
        self.pin = pin
        self.allocate = allocate
        self.copies: dict[int, tuple[Any, Any, bool]] = {}  # id(tensor) -> (tensor, copy, pinned)
        self.unpinned_warned = False

    def host_copy(self, tensor: Any) -> tuple[Any, bool]:  # noqa: ANN401
        """The tensor's host copy and whether it is pinned; made (or remade) if its layout changed."""
        held = self.copies.get(id(tensor))
        if held is not None:
            if _same_layout(held[1], tensor.data):
                return held[1], held[2]
            self._release(held[1], held[2])
        data = tensor.data
        extent = _extent(data)  # elements its strides reach: numel for a dense tensor
        large = self.pin and extent * data.element_size() >= PIN_MIN_BYTES
        if large and self.allocate is not None:
            nbytes = extent * data.element_size()
            memory = self.allocate(nbytes)
            flat = self.torch.frombuffer(memory, dtype=self.torch.uint8, count=nbytes)
            host = flat.view(data.dtype).as_strided(data.shape, data.stride())
        else:
            host = self.torch.empty_like(data, device="cpu")  # its own size: no rounding up
        host.zero_()  # the CPU writes every page first, so the pages are on the CPU's NUMA node
        pinned = large and self._register(host)
        self.copies[id(tensor)] = (tensor, host, pinned)  # holding the tensor keeps its id unique
        return host, pinned

    def offload(self, tensors: Iterable[Any]) -> int:
        """Copy each GPU tensor to its host copy and point the tensor at it; how many moved."""
        moved = []
        for tensor in tensors:
            if tensor is None or tensor.device.type == "cpu":
                continue
            host, pinned = self.host_copy(tensor)
            host.copy_(tensor.data, non_blocking=pinned)
            moved.append((tensor, host))
        self.torch.cuda.synchronize()  # every copy has landed before the GPU memory is let go
        for tensor, host in moved:
            tensor.data = host
        return len(moved)

    def close(self) -> None:
        """Unpin and drop every host copy (the probe; a training run keeps them to its end)."""
        for _, host, pinned in self.copies.values():
            self._release(host, pinned)
        self.copies.clear()

    def _register(self, host: Any) -> bool:  # noqa: ANN401
        storage = host.untyped_storage()
        err = self.torch.cuda.cudart().cudaHostRegister(storage.data_ptr(), storage.nbytes(), 0)
        if int(err) == 0:
            return True
        if not self.unpinned_warned:
            self.unpinned_warned = True
            warnings.warn(
                f"cudaHostRegister failed ({err}): host copies stay pageable and the copies are "
                "synchronous",
                stacklevel=2,
            )
        return False

    def _release(self, host: Any, pinned: bool) -> None:  # noqa: ANN401, FBT001
        if pinned:
            self.torch.cuda.cudart().cudaHostUnregister(host.untyped_storage().data_ptr())


def _extent(tensor: Any) -> int:  # noqa: ANN401
    if tensor.numel() == 0:
        return 0
    return 1 + sum((size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride()))


def _same_layout(host: Any, tensor: Any) -> bool:  # noqa: ANN401
    return bool(
        host.shape == tensor.shape
        and host.dtype == tensor.dtype
        and host.stride() == tensor.stride()
    )


def exact_size_offload_model(
    helpers: Any,  # noqa: ANN401
    original: OffloadModel,
    *,
    allocate: Callable[[int], Any] | None = dontfork_memory,
) -> OffloadModel:
    """The replacement for ``offload_model``; ``helpers`` is ms-swift's rollout_mixin module."""
    mirrors: dict[int, tuple[Any, HostMirror]] = {}  # id(model) -> (model, its host copies)

    def offload_model(self: Any, model: Any) -> None:  # noqa: ANN401
        if self._is_fsdp2 or helpers.is_deepspeed_enabled():
            original(self, model)
            return
        torch = helpers.torch
        if id(model) not in mirrors:
            mirrors[id(model)] = (model, HostMirror(torch, allocate=allocate))
        with torch.no_grad():
            mirrors[id(model)][1].offload([*model.parameters(), *model.buffers()])
        torch.cuda.empty_cache()

    offload_model.mirrors = mirrors  # type: ignore[attr-defined]  # the probe closes them
    return offload_model


def apply_exact_offload(
    mixin: type,
    helpers: Any,  # noqa: ANN401
    *,
    expected: str = EXPECTED_OFFLOAD_SHA256,
    environ: Mapping[str, str] | None = None,
) -> bool:
    """Patch ``mixin.offload_model`` if its source is the expected one; report what happened."""
    if (environ or {}).get(EXACT_OFFLOAD_SWITCH, "0") != "1":  # opt-in: see the module docstring
        return False
    original = mixin.offload_model  # type: ignore[attr-defined]
    digest = hashlib.sha256(inspect.getsource(original).encode()).hexdigest()
    if digest != expected:
        warnings.warn(
            f"ms-swift's offload_model is not the reviewed version (sha256 {digest[:12]}): the "
            "exact-size host copy is NOT applied and the offloaded trainer may hold pinned memory "
            "well beyond its size",
            stacklevel=2,
        )
        return False
    mixin.offload_model = exact_size_offload_model(helpers, original)  # type: ignore[attr-defined]
    mixin.cgm_exact_offload = True  # type: ignore[attr-defined]
    return True

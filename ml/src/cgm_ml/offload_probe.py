"""Where an offloaded trainer's host copy lives on a GH200 node, and what each offload leaves on the GPU.

E15 (job 3543287, 2026-10-13) failed at start: offloading the trainer with blocking copies (e2b27bc)
left 40.2 GB in use on the GPU. Miyabi-G's nodes online the GH200's HBM as a NUMA node of the host,
and the hypothesis (``cgm_ml.colocate_patch``) is that the GPU wrote the fresh pageable pages first,
so the kernel placed them in HBM. ``synthetic`` offloads the same tensors (sizes like the model's
linear layers, not powers of two) in each of these ways and reloads them:

- ``nonblocking``: ms-swift 4.5.3's ``.to("cpu", non_blocking=True)`` (pinned, caching host allocator)
- ``blocking``: e2b27bc's ``.to("cpu")`` into fresh pageable memory, also in a child process under
  ``numactl --membind=0`` and under ``--preferred=0``
- ``mirror``: ``colocate_patch.exact_size_offload_model`` (HostMirror: the CPU writes first, exact size,
  pinned with cudaHostRegister, in memory a forked child does not get)
- ``mirror-shared``: the same in ``torch.empty_like`` memory, which a forked child inherits (E15's
  job 3549505: its DataLoader worker got a second 51 GiB)
- ``mirror-pageable``: HostMirror without cudaHostRegister

and prints one JSON line per offload with the GPU memory in use after ``torch.cuda.empty_cache()``,
where the process's pages are by NUMA node (``/proc/self/numa_maps``), the pinned host memory, the job
cgroup's usage, the copy times both ways, whether the data survived, and what the job's memory does
while a forked child (like a DataLoader worker) is alive. ``model`` offloads the E7
merged model's tensors with the mirror twice and checks that vLLM's 0.75 of the GPU (E15's failure)
can then be allocated.

    python -m cgm_ml.offload_probe synthetic --gib 8 --chunk-mib 170
    python -m cgm_ml.offload_probe model --model runs/e7-azure/merged
"""

import argparse
import contextlib
import gc
import json
import os
import re
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from safetensors import safe_open

from cgm_ml.colocate_patch import HostMirror, dontfork_memory, exact_size_offload_model

GIB = 2**30
VLLM_SHARE = 0.75  # E15's --vllm_gpu_memory_utilization


def gpu_used_gib() -> float:
    free, total = torch.cuda.mem_get_info()
    return (total - free) / GIB


def numa_gib() -> dict[str, float]:
    """This process's resident pages per NUMA node."""
    nodes: dict[str, float] = {}
    for line in Path("/proc/self/numa_maps").read_text().splitlines():
        size = re.search(r"kernelpagesize_kB=(\d+)", line)
        kib = int(size.group(1)) if size else 4
        for node, pages in re.findall(r"\bN(\d+)=(\d+)", line):
            nodes[f"N{node}"] = nodes.get(f"N{node}", 0.0) + int(pages) * kib / 2**20
    return nodes


def cgroup_gib() -> float | None:
    """The job cgroup's memory use (memory+swap on cgroup v1, as PBS limits it)."""
    for line in Path("/proc/self/cgroup").read_text().splitlines():
        hierarchy, controllers, path = line.split(":", 2)
        rel = path.lstrip("/")
        if "memory" in controllers.split(","):
            for name in ("memory.memsw.usage_in_bytes", "memory.usage_in_bytes"):
                f = Path("/sys/fs/cgroup/memory") / rel / name
                if f.exists():
                    return int(f.read_text()) / GIB
        if hierarchy == "0":
            f = Path("/sys/fs/cgroup") / rel / "memory.current"
            if f.exists():
                return int(f.read_text()) / GIB
    return None


def pinned_gib() -> dict[str, float]:
    stats = getattr(torch.cuda, "host_memory_stats", None)
    if stats is None:
        return {}
    return {k: v / GIB for k, v in stats().items() if "bytes" in k and "current" in k}


def snapshot() -> dict[str, Any]:
    torch.cuda.synchronize()
    cg = cgroup_gib()
    return {
        "gpu_used_gib": round(gpu_used_gib(), 2),
        "numa_gib": {k: round(v, 2) for k, v in sorted(numa_gib().items())},
        "pinned_gib": {k: round(v, 2) for k, v in pinned_gib().items()},
        "cgroup_gib": None if cg is None else round(cg, 2),
    }


def checksums(tensors: list[torch.Tensor]) -> list[int]:
    """Exact sums of each tensor's raw bytes, computed where the tensor is."""
    return [int(t.detach().reshape(-1).view(torch.uint8).sum(dtype=torch.int64)) for t in tensors]


def reload(model: torch.nn.Module) -> None:
    """ms-swift 4.5.3's ``load_model``."""
    with torch.no_grad():
        for p in model.parameters():
            p.data = p.data.to("cuda", non_blocking=True)
    torch.cuda.synchronize()


def ms_swift_offload(model: torch.nn.Module) -> None:
    with torch.no_grad():
        for p in model.parameters():
            p.data = p.data.to(torch.device("cpu"), non_blocking=True)
    torch.cuda.empty_cache()


def blocking_offload(model: torch.nn.Module) -> None:
    with torch.no_grad():
        for p in model.parameters():
            p.data = p.data.to("cpu")
    torch.cuda.empty_cache()


Offload = Callable[[torch.nn.Module], None]


def mirror_offload(
    *, pin: bool, allocate: Callable[[int], Any] | None = dontfork_memory
) -> tuple[Offload, Callable[[], None]]:
    if pin:  # the production path (allocate=None: the copies a forked child inherits)
        helpers = SimpleNamespace(torch=torch, is_deepspeed_enabled=lambda: False)
        fn = exact_size_offload_model(helpers, lambda *_: None, allocate=allocate)
        trainer = SimpleNamespace(_is_fsdp2=False)

        def close() -> None:
            for _, mirror in fn.mirrors.values():  # type: ignore[attr-defined]
                mirror.close()
            fn.mirrors.clear()  # type: ignore[attr-defined]  # it holds the model

        return (lambda m: fn(trainer, m)), close
    mirror = HostMirror(torch, pin=False)

    def offload(model: torch.nn.Module) -> None:
        with torch.no_grad():
            mirror.offload(list(model.parameters()))
        torch.cuda.empty_cache()

    return offload, mirror.close


def synthetic_model(gib: float, chunk_mib: int) -> torch.nn.Module:
    model = torch.nn.Module()
    numel = chunk_mib * 2**20 // 2
    for i in range(int(gib * 1024 // chunk_mib)):
        t = torch.empty(numel, dtype=torch.bfloat16, device="cuda").normal_()
        model.register_parameter(f"p{i}", torch.nn.Parameter(t, requires_grad=False))
    return model


def fork_check(model: torch.nn.Module, offload: Offload, seconds: float = 20.0) -> dict[str, Any]:
    """The job cgroup while a forked child (like a DataLoader worker) lives and the parent offloads.

    The child touches nothing; the parent writes its host copies again, as the trainer does at the
    next rollout. Memory the child shares copy-on-write is then duplicated (E15's job 3549505)."""
    before = cgroup_gib()
    pid = os.fork()
    if pid == 0:
        time.sleep(seconds)
        os._exit(0)
    offload(model)
    torch.cuda.synchronize()
    during = cgroup_gib()
    reload(model)
    reaped, status = os.waitpid(pid, os.WNOHANG)
    alive = reaped == 0  # the child outlived the offload
    if alive:
        _, status = os.waitpid(pid, 0)
    after = cgroup_gib()
    end = (
        f"signal {os.WTERMSIG(status)}"
        if os.WIFSIGNALED(status)
        else f"exit {os.WEXITSTATUS(status)}"
    )
    return {
        "child_alive": alive,
        "child_end": end,
        **{k: None if v is None else round(v, 2) for k, v in
           (("before", before), ("during", during), ("after", after))},
    }  # fmt: skip


def try_allocate(gib: float) -> dict[str, Any]:
    """Can vLLM's share of the GPU be allocated now (E15's start-up check)?"""
    before = snapshot()
    try:
        block = torch.empty(int(gib * GIB), dtype=torch.uint8, device="cuda")
        block.fill_(1)  # touch it, so the pages are really there
        during = snapshot()
        del block
        torch.cuda.empty_cache()
        return {"gib": round(gib, 2), "ok": True, "before": before, "during": during}
    except torch.OutOfMemoryError as err:
        torch.cuda.empty_cache()
        return {"gib": round(gib, 2), "ok": False, "before": before, "error": str(err)[:300]}


def run_variant(name: str, gib: float, chunk_mib: int, rounds: int, alloc_gib: float) -> dict:
    gc.collect()
    torch.cuda.empty_cache()
    start = snapshot()
    model = synthetic_model(gib, chunk_mib)
    params = list(model.parameters())
    sums = checksums(params)
    if name == "nonblocking":
        offload, close = ms_swift_offload, (lambda: None)
    elif name == "blocking":
        offload, close = blocking_offload, (lambda: None)
    elif name == "mirror-shared":
        offload, close = mirror_offload(pin=True, allocate=None)
    else:
        offload, close = mirror_offload(pin=name == "mirror")
    out: dict[str, Any] = {"variant": name, "gib": gib, "chunk_mib": chunk_mib, "start": start}
    out["loaded"] = snapshot()
    for r in range(1, rounds + 1):
        t0 = time.perf_counter()
        offload(model)
        torch.cuda.synchronize()
        off_s = time.perf_counter() - t0
        out[f"offloaded_{r}"] = {"s": round(off_s, 2), **snapshot()}
        if alloc_gib > 0:
            out[f"allocate_{r}"] = try_allocate(alloc_gib)
        t0 = time.perf_counter()
        reload(model)
        out[f"reloaded_{r}"] = {"s": round(time.perf_counter() - t0, 2), **snapshot()}
    out["data_ok"] = checksums(params) == sums
    out["fork"] = fork_check(model, offload)  # model on the GPU, host copies held: a worker starts
    out["data_ok_after_fork"] = checksums(params) == sums
    close()
    del model, params
    gc.collect()
    torch.cuda.empty_cache()
    empty_host = getattr(torch._C, "_host_emptyCache", None)  # noqa: SLF001
    if empty_host is not None:
        empty_host()
    out["freed"] = snapshot()
    return out


def synthetic(args: argparse.Namespace) -> None:
    for name in args.variants:
        print(json.dumps(run_variant(name, args.gib, args.chunk_mib, args.rounds, args.alloc_gib)))
        sys.stdout.flush()
    if args.no_children or not shutil.which("numactl"):
        return
    for policy in ("--membind=0", "--preferred=0"):
        cmd = [
            "numactl", policy, sys.executable, "-m", "cgm_ml.offload_probe", "synthetic",
            "--gib", str(args.gib), "--chunk-mib", str(args.chunk_mib), "--rounds", "1",
            "--alloc-gib", str(args.child_alloc_gib), "--variants", "blocking", "--no-children",
        ]  # fmt: skip
        print(json.dumps({"child": policy}))
        sys.stdout.flush()
        subprocess.run(cmd, check=False)  # noqa: S603


def drop_page_cache(path: Path) -> None:
    with contextlib.suppress(OSError), path.open("rb") as f:
        os.posix_fadvise(f.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def model_test(args: argparse.Namespace) -> None:
    model = torch.nn.Module()
    t0 = time.perf_counter()
    i = 0
    for f in sorted(Path(args.model).glob("*.safetensors")):
        with safe_open(str(f), framework="pt", device="cuda:0") as st:
            for key in st.keys():  # noqa: SIM118  (safe_open has no __iter__)
                t = st.get_tensor(key)
                model.register_parameter(f"p{i}", torch.nn.Parameter(t, requires_grad=False))
                i += 1
        drop_page_cache(f)
    params = list(model.parameters())
    sample = params[:: args.every]
    sums = checksums(sample)
    total = sum(p.numel() * p.element_size() for p in params) / GIB
    out: dict[str, Any] = {"model": args.model, "tensors": len(params), "gib": round(total, 2)}
    out["load_s"] = round(time.perf_counter() - t0, 1)
    out["loaded"] = snapshot()
    offload, close = mirror_offload(pin=True)
    total_gpu = torch.cuda.mem_get_info()[1] / GIB
    for r in range(1, args.rounds + 1):
        t0 = time.perf_counter()
        offload(model)
        torch.cuda.synchronize()
        out[f"offloaded_{r}"] = {"s": round(time.perf_counter() - t0, 2), **snapshot()}
        out[f"vllm_{r}"] = try_allocate(VLLM_SHARE * total_gpu)
        t0 = time.perf_counter()
        reload(model)
        out[f"reloaded_{r}"] = {"s": round(time.perf_counter() - t0, 2), **snapshot()}
    out["data_ok"] = checksums(sample) == sums
    out["sampled_tensors"] = len(sample)
    out["fork"] = fork_check(model, offload)
    out["data_ok_after_fork"] = checksums(sample) == sums
    close()
    print(json.dumps(out))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    syn = sub.add_parser("synthetic")
    syn.add_argument("--gib", type=float, default=8.0)
    syn.add_argument("--chunk-mib", type=int, default=170)  # ~ a 5120 x 17408 bf16 matrix
    syn.add_argument("--rounds", type=int, default=2)
    syn.add_argument("--alloc-gib", type=float, default=0.0)
    syn.add_argument("--child-alloc-gib", type=float, default=16.0)
    syn.add_argument(
        "--variants",
        nargs="+",
        default=["nonblocking", "blocking", "mirror-pageable", "mirror-shared", "mirror"],
    )
    syn.add_argument("--no-children", action="store_true")
    mod = sub.add_parser("model")
    mod.add_argument("--model", required=True)
    mod.add_argument("--rounds", type=int, default=2)
    mod.add_argument("--every", type=int, default=37)
    args = parser.parse_args(argv)
    if not torch.cuda.is_available():
        print("no CUDA device", file=sys.stderr)
        return 2
    print(
        json.dumps(
            {"torch": torch.__version__, "cuda": torch.version.cuda, "snapshot": snapshot()}
        )
    )
    if args.cmd == "synthetic":
        synthetic(args)
    else:
        model_test(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())

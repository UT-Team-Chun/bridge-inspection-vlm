"""Batch inference under the job contract, independent of the inference engine (testable on CPU).

One work unit is one item (a row of the ms-swift JSONL). Chunk outputs are written as part files
``<out>/parts/part-<start>-<end>.jsonl`` the moment a chunk finishes; a checkpoint only records
the parts produced so far with their SHA-256 (``state.json``), so the outputs survive any number
of stops. On resume, listed parts are verified and any unlisted part (a chunk finished after the
last checkpoint) is deleted, so no item is ever written twice. On completion the parts are joined
into ``<out>/outputs.jsonl`` (input order) with a ``summary.json``.
"""

import hashlib
import json
import os
from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

from cgm_ml.contract.config import ContractConfig
from cgm_ml.contract.job_contract import JobContract, ResumePoint
from cgm_ml.contract.loop import run_chunks
from cgm_ml.datasets.rows import resolve_row_images

GenerateFn = Callable[[list[dict[str, Any]]], list[dict[str, Any]]]
STATE_FILE = "state.json"
IMAGE_PLACEHOLDER = "<image>"
SPATIAL_MERGE_SIZE = 2  # Qwen-VL vision towers merge 2x2 patches into one token
QWEN, GEMMA4, LLMJPVL = "qwen", "gemma4", "llmjpvl"  # model families whose image path differs
# (``model_family``); LLM-jp-4-VL runs with HF generate (``cgm_ml.infer.batch_hf``), not vLLM
DEFAULT_IMAGE_MAX_TOKENS = 16384  # qwen-vl-utils' defaults, as ms-swift falls back to them
DEFAULT_IMAGE_MIN_TOKENS = 4


def image_bounds(patch_size: int, environ: Mapping[str, str] | None = None) -> dict[str, int]:
    """The pixel bounds ms-swift's Qwen template resizes every image to.

    ms-swift copies ``IMAGE_MAX_TOKEN_NUM`` / ``IMAGE_MIN_TOKEN_NUM`` into qwen-vl-utils and resizes
    with ``fetch_image`` (multiples of patch x merge pixels); vLLM is then told not to resize again.
    Inference must resize the same way, or a fine-tuned model sees larger images than it was
    trained on (a 1280 x 960 photo: about 1,200 image tokens instead of 1,024).
    """
    env = os.environ if environ is None else environ
    factor = patch_size * SPATIAL_MERGE_SIZE
    max_tokens = int(env.get("IMAGE_MAX_TOKEN_NUM") or DEFAULT_IMAGE_MAX_TOKENS)
    min_tokens = int(env.get("IMAGE_MIN_TOKEN_NUM") or DEFAULT_IMAGE_MIN_TOKENS)
    return {"max_pixels": max_tokens * factor**2, "min_pixels": min_tokens * factor**2}


def model_family(model_dir: str | Path) -> str:
    """Which image path a checkpoint needs: ``gemma4``, ``llmjpvl`` or else ``qwen``.

    Qwen-VL photographs are resized here exactly as ms-swift's Qwen template resizes them for
    training, and vLLM is told not to resize again. Gemma 4's processor resizes to its own budget
    (``max_soft_tokens`` in the model's processor config, see ``cgm_ml.model_view``) both in
    training and in vLLM, so its photographs are passed as they are. LLM-jp-4-VL's processor
    tiles them (``max_dynamic_patch``), in ``cgm_ml.infer.batch_hf``.
    """
    try:
        config = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return QWEN
    return {"gemma4": GEMMA4, "llmjpvl": LLMJPVL}.get(str(config.get("model_type")), QWEN)


def images_per_prompt(rows: Sequence[Mapping[str, Any]]) -> int:
    """vLLM's per-prompt image limit for these rows: the most images a row has, at least one.

    The history setting (PMRP, plan P1 S3) shows two photographs; every other setting one, so its
    runs keep the limit of 1 they always had."""
    return max([1, *(len(row.get("images", [])) for row in rows)])


def load_rows(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    """Read JSONL rows: ``id`` defaults to the line index, image paths resolve against the file."""
    rows: list[dict[str, Any]] = []
    base = path.resolve().parent
    with path.open(encoding="utf-8") as f:
        for index, line in enumerate(f):
            if limit is not None and index >= limit:
                break
            row = resolve_row_images(json.loads(line), base)
            row.setdefault("id", str(index))
            rows.append(row)
    return rows


# The image placeholder each chat template writes, as ms-swift's templates write it in training.
TEMPLATE_IMAGE = {QWEN: "<|vision_start|><|image_pad|><|vision_end|>", GEMMA4: "<|image|>"}


def to_template_messages(messages: Sequence[dict[str, Any]], family: str) -> list[dict[str, Any]]:
    """ms-swift rows as chat-template messages whose text is kept exactly as in training.

    ms-swift replaces each ``<image>`` of a row with the model's image placeholder and keeps the
    text around it as it is; our rows put a newline after the image (``<image>\n部材: …``). The HF
    chat templates render string content the same way (trimming only its ends). Content split
    into image and text items loses that newline: the former conversion stripped it, and Gemma 4's
    template trims every text item. The evaluation prompt was then one token off the training
    sequence (prompt parity, 2026-10-15), so the content stays one string, with the family's
    placeholder, which vLLM expands like the one the template writes for an image item. Trailing
    assistant turns (SFT targets) are dropped: the model must generate them.
    """
    placeholder = TEMPLATE_IMAGE[family]
    turns = list(messages)
    while turns and turns[-1]["role"] == "assistant":
        turns.pop()
    return [
        {
            "role": turn["role"],
            "content": str(turn["content"]).replace(IMAGE_PLACEHOLDER, placeholder),
        }
        for turn in turns
    ]


def cut_at_stop(ids: Sequence[int], stop_ids: Collection[int]) -> tuple[list[int], bool]:
    """Generated ids up to and including the first stop token, and whether there was one.

    HF generate pads a batch after each row's stop token; a row without one ran into the token
    limit (finish reason ``length``) and keeps every id.
    """
    for j, token in enumerate(ids):
        if token in stop_ids:
            return list(ids[: j + 1]), True
    return list(ids), False


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def _part_name(start: int, end: int) -> str:
    return f"part-{start:09d}-{end:09d}.jsonl"


class BatchRun:
    """State of one batch run: produced parts and the contract callbacks."""

    def __init__(self, rows: list[dict[str, Any]], generate: GenerateFn, out_dir: Path) -> None:
        self.rows = rows
        self.generate = generate
        self.out_dir = out_dir
        self.parts_dir = out_dir / "parts"
        self.parts: list[str] = []

    def on_start(self, point: ResumePoint) -> None:
        """Restore the part list of the resume checkpoint and delete unlisted parts."""
        self.parts = []
        if point.path is not None:
            state = json.loads((point.path / STATE_FILE).read_text(encoding="utf-8"))
            for name, digest in state["parts"]:
                if _sha256(self.parts_dir / name) != digest:
                    msg = f"part {name} does not match the checkpoint"
                    raise RuntimeError(msg)
                self.parts.append(name)
        self.parts_dir.mkdir(parents=True, exist_ok=True)
        for leftover in self.parts_dir.glob("part-*.jsonl"):
            if leftover.name not in self.parts:
                leftover.unlink()

    def do_chunk(self, start: float, end: float) -> None:
        """Generate items ``[start, end)`` and write them as one part file."""
        first, last = round(start), round(end)
        results = self.generate(self.rows[first:last])
        if len(results) != last - first:
            msg = f"generator returned {len(results)} results for {last - first} items"
            raise RuntimeError(msg)
        name = _part_name(first, last)
        _write_atomic(
            self.parts_dir / name,
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in results),
        )
        self.parts.append(name)

    def save(self, contract: JobContract, units: float) -> list[Path]:
        """Write the checkpoint state (parts so far, with their SHA-256)."""
        target = contract.new_checkpoint_dir(units)
        target.mkdir(parents=True, exist_ok=True)
        state = {
            "units": units,
            "parts": [[name, _sha256(self.parts_dir / name)] for name in self.parts],
        }
        _write_atomic(target / STATE_FILE, json.dumps(state, ensure_ascii=False))
        return [target / STATE_FILE]

    def finalize(self) -> dict[str, Any]:
        """Join the parts into ``outputs.jsonl`` and write ``summary.json``."""
        lines: list[str] = []
        for name in sorted(self.parts):
            lines.extend((self.parts_dir / name).read_text(encoding="utf-8").splitlines())
        records = [json.loads(line) for line in lines]
        _write_atomic(self.out_dir / "outputs.jsonl", "".join(line + "\n" for line in lines))
        summary = {
            "items": len(records),
            "completions": sum(len(r.get("completions", [])) for r in records),
            "prompt_tokens": sum(int(r.get("prompt_tokens", 0)) for r in records),
            "output_tokens": sum(sum(r.get("output_tokens", [])) for r in records),
        }
        _write_atomic(self.out_dir / "summary.json", json.dumps(summary, indent=2))
        return summary


def run_batch(
    cfg: ContractConfig,
    rows: list[dict[str, Any]],
    generate: GenerateFn,
    out_dir: Path,
    *,
    contract: JobContract | None = None,
) -> int:
    """Run the batch under the contract; return the exit code (finalizes on completion)."""
    if cfg.work_units > len(rows):
        msg = f"work units {cfg.work_units:g} exceed the {len(rows)} items given"
        raise ValueError(msg)
    job = contract or JobContract(cfg)
    run = BatchRun(rows, generate, out_dir)
    code = run_chunks(
        cfg.work_units,
        cfg.chunk_units,
        run.do_chunk,
        lambda units: run.save(job, units),
        contract=job,
        on_start=run.on_start,
    )
    if code == 0 and job.checkpointed_units >= cfg.work_units:
        run.finalize()
    return code

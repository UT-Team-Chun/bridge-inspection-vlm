"""Zero-shot inspection records from a closed vision model (OpenAI, Anthropic or Google), as a
closed-model baseline.

    python -m cgm_ml.infer.openai_vlm --items val/rows.jsonl --model gpt-6.1-sol \
        --out-dir runs/gpt-6.1-sol-val --i-have-approval-to-send-photos [--workers 16] [--limit N] \
        [--price-in 2 --price-out 10 --max-usd 150] [--provider openai|anthropic|gemini]

``--provider`` picks the API (key from ``OPENAI_API_KEY``, ``ANTHROPIC_API_KEY`` or
``GOOGLE_API_KEY``): OpenAI's Chat Completions, Anthropic's Messages, Google's Gemini
generateContent. The request carries the same system text, user text and photo; replies, token
counts (in OpenAI's names: thinking counted as output, as each vendor bills it) and the stop reason
(``length`` when the output cap cut it) are read into the same records. Anthropic and Google keep
the model's defaults (temperature, thinking) as OpenAI does.

With ``--max-usd`` (and the model's prices in USD per million tokens) the run stops once the
replies it paid for cost that much, counting every input token at the full price; an empty
balance (HTTP 429 insufficient_quota) stops it at once. Either way nothing is written and the
cached replies stay, so a rerun resumes without paying twice.

THIS SENDS INSPECTION PHOTOS TO THE PROVIDER. The MLIT photos leave Miyabi / onprem-k8s / the Mac only
with the approval recorded in docs/research (plan: confirmation item 1; Anthropic and Google on
2026-10-21); the flag states it. OpenAI requests carry ``store: false``; Anthropic's API and
Google's paid Gemini API do not train on API data. The messages are the open models' own: the row's system text and user
text with its photo (the cached JPEG of at most 1280 px, ``detail: high``). No structured-output
constraint is used, so the format rate is comparable; the temperature is the model's default
(gpt-5.x accepts no other). Each reply is cached under a hash of the request without the key
(model, prompt, image bytes, settings), so a rerun resumes and never pays twice. ``outputs.jsonl``
has the batch-inference format that ``cgm_ml.eval.score`` reads; ``summary.json`` adds the token
usage.
"""

import argparse
import base64
import hashlib
import json
import os
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cgm_ml.eval.judge import (
    JudgeCache,
    QuotaExhausted,
    TransientError,
    Transport,
    urllib_transport,
)
from cgm_ml.infer.batch_core import IMAGE_PLACEHOLDER, load_rows

API_URL = "https://api.openai.com/v1/chat/completions"
KEY_ENV = "OPENAI_API_KEY"
ANTHROPIC_URL = "https://api.anthropic.com/v1/messages"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
MAX_ATTEMPTS = 6


class BudgetReached(RuntimeError):
    """The replies paid for in this run reached ``--max-usd``."""


@dataclass(frozen=True)
class Budget:
    """Prices in USD per million tokens and the most this run may spend."""

    price_in: float
    price_out: float
    max_usd: float

    def spent(self, prompt_tokens: int, completion_tokens: int) -> float:
        return (prompt_tokens * self.price_in + completion_tokens * self.price_out) / 1e6


@dataclass(frozen=True)
class Settings:
    model: str
    detail: str = "high"
    reasoning_effort: str | None = None  # None: the model's default
    max_completion_tokens: int = 4096  # reasoning tokens count against it
    prompt_cache: bool = False  # Anthropic: cache the system text (E2's long manual guide)


def _message_text(row: Mapping[str, Any], role: str) -> str:
    return next(str(m["content"]) for m in row["messages"] if m["role"] == role)


def request_body(row: Mapping[str, Any], settings: Settings) -> dict[str, Any]:
    """The Chat Completions request for one row: its system and user text, its photo."""
    images = row.get("images") or []
    if len(images) != 1:
        raise ValueError(f"row {row.get('id')}: expected one image, got {len(images)}")
    photo = base64.b64encode(Path(images[0]).read_bytes()).decode("ascii")
    text = _message_text(row, "user").replace(IMAGE_PLACEHOLDER, "").strip()
    body: dict[str, Any] = {
        "model": settings.model,
        "store": False,
        "max_completion_tokens": settings.max_completion_tokens,
        "messages": [
            {"role": "system", "content": _message_text(row, "system")},
            {
                "role": "user",
                "content": [
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": f"data:image/jpeg;base64,{photo}",
                            "detail": settings.detail,
                        },
                    },
                    {"type": "text", "text": text},
                ],
            },
        ],
    }
    if settings.reasoning_effort:
        body["reasoning_effort"] = settings.reasoning_effort
    return body


def request_key(body: Mapping[str, Any]) -> str:
    canonical = json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _photo_and_text(row: Mapping[str, Any]) -> tuple[str, str, str]:
    """The row's photo (base64 JPEG), system text and user text without the image placeholder."""
    images = row.get("images") or []
    if len(images) != 1:
        raise ValueError(f"row {row.get('id')}: expected one image, got {len(images)}")
    photo = base64.b64encode(Path(images[0]).read_bytes()).decode("ascii")
    text = _message_text(row, "user").replace(IMAGE_PLACEHOLDER, "").strip()
    return photo, _message_text(row, "system"), text


def anthropic_body(row: Mapping[str, Any], settings: Settings) -> dict[str, Any]:
    photo, system, text = _photo_and_text(row)
    system_field: str | list[dict[str, Any]] = system
    if (
        settings.prompt_cache
    ):  # a block with cache_control; off by default, so old requests keep their keys
        system_field = [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
    body: dict[str, Any] = {
        "model": settings.model,
        "max_tokens": settings.max_completion_tokens,
        "system": system_field,
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": "image/jpeg", "data": photo},
                    },
                    {"type": "text", "text": text},
                ],
            }
        ],
    }
    if settings.reasoning_effort:  # low ... max; unset keeps the model's default
        body["output_config"] = {"effort": settings.reasoning_effort}
    return body


def gemini_body(row: Mapping[str, Any], settings: Settings) -> dict[str, Any]:
    photo, system, text = _photo_and_text(row)
    body: dict[str, Any] = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [
            {
                "role": "user",
                "parts": [
                    {"inlineData": {"mimeType": "image/jpeg", "data": photo}},
                    {"text": text},
                ],
            }
        ],
        "generationConfig": {"maxOutputTokens": settings.max_completion_tokens},
    }
    if settings.reasoning_effort:  # low, medium, high; unset keeps the model's default
        body["generationConfig"]["thinkingConfig"] = {"thinkingLevel": settings.reasoning_effort}
    return body


Reply = tuple[str, str | None, dict[str, Any]]  # content, stop reason, usage in OpenAI's names


def openai_reply(reply: Mapping[str, Any]) -> Reply:
    choice = reply["choices"][0]
    return (str(choice["message"].get("content") or ""), choice.get("finish_reason"),
            dict(reply.get("usage") or {}))  # fmt: skip


def anthropic_reply(reply: Mapping[str, Any]) -> Reply:
    content = "".join(
        b.get("text", "") for b in reply.get("content") or [] if b.get("type") == "text"
    )
    raw = dict(reply.get("usage") or {})
    prompt = sum(int(raw.get(k) or 0) for k in
                 ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))  # fmt: skip
    usage = {"prompt_tokens": prompt, "completion_tokens": int(raw.get("output_tokens") or 0),
             "provider_usage": raw}  # fmt: skip
    stop = reply.get("stop_reason")
    return content, "length" if stop == "max_tokens" else stop, usage


def gemini_reply(reply: Mapping[str, Any]) -> Reply:
    raw = dict(reply.get("usageMetadata") or {})
    thoughts = int(raw.get("thoughtsTokenCount") or 0)
    usage = {"prompt_tokens": int(raw.get("promptTokenCount") or 0),
             "completion_tokens": int(raw.get("candidatesTokenCount") or 0) + thoughts,
             "completion_tokens_details": {"reasoning_tokens": thoughts},
             "provider_usage": raw}  # fmt: skip
    candidates = reply.get("candidates") or []
    if not candidates:  # blocked before answering
        reason = (reply.get("promptFeedback") or {}).get("blockReason", "no candidate")
        return "", f"blocked: {reason}", usage
    first = candidates[0]
    parts = (first.get("content") or {}).get("parts") or []
    content = "".join(p.get("text", "") for p in parts if not p.get("thought"))
    stop = first.get("finishReason")
    return content, {"MAX_TOKENS": "length", "STOP": "stop"}.get(str(stop), stop), usage


def _anthropic_error(exc: RuntimeError) -> RuntimeError:
    """An empty Anthropic balance is HTTP 400 (stop the run); 529 Overloaded is worth a retry."""
    text = str(exc)
    if "credit balance is too low" in text:
        return QuotaExhausted(f"Anthropic: {text[:200]}")
    if text.startswith("HTTP 529"):
        return TransientError("HTTP 529 overloaded")
    return exc


def _as_is(exc: RuntimeError) -> RuntimeError:
    return exc


@dataclass(frozen=True)
class Provider:
    """How one vendor's API is called: endpoint, auth, request, reply, and its errors."""

    name: str
    key_env: str
    url: Callable[[Settings], str]
    headers: Callable[[str], dict[str, str]]
    body: Callable[[Mapping[str, Any], Settings], dict[str, Any]]
    reply: Callable[[Mapping[str, Any]], Reply]
    error: Callable[[RuntimeError], RuntimeError] = _as_is
    model_in_body: bool = True  # else the model goes into the cache key (it is in the URL)


PROVIDERS = {
    "openai": Provider("openai", KEY_ENV, lambda s: API_URL,
                       lambda key: {"Authorization": f"Bearer {key}"},
                       lambda row, s: request_body(row, s), openai_reply),
    "anthropic": Provider("anthropic", "ANTHROPIC_API_KEY", lambda s: ANTHROPIC_URL,
                          lambda key: {"x-api-key": key, "anthropic-version": "2023-06-01"},
                          anthropic_body, anthropic_reply, _anthropic_error),
    "gemini": Provider("gemini", "GOOGLE_API_KEY", lambda s: GEMINI_URL.format(model=s.model),
                       lambda key: {"x-goog-api-key": key}, gemini_body, gemini_reply,
                       model_in_body=False),
}  # fmt: skip


class Client:
    """Cached, retried calls; counts what was sent and what came from the cache."""

    def __init__(
        self,
        key: str,
        cache: JudgeCache,
        *,
        provider: Provider | None = None,
        transport: Transport = urllib_transport,
        sleep: Callable[[float], None] = time.sleep,
        timeout_s: float = 300.0,
    ) -> None:
        self.provider = provider or PROVIDERS["openai"]
        self._headers = self.provider.headers(key)
        self.cache = cache
        self._transport = transport
        self._sleep = sleep
        self._timeout_s = timeout_s
        self._lock = threading.Lock()
        self.sent = 0
        self.hits = 0
        self.prompt_tokens = 0  # of the replies paid for in this run (not the cached ones)
        self.completion_tokens = 0

    def complete(self, row: Mapping[str, Any], settings: Settings) -> dict[str, Any]:
        body = self.provider.body(row, settings)
        key = request_key(body if self.provider.model_in_body else
                          {"provider": self.provider.name, "model": settings.model, "body": body})  # fmt: skip
        cached = self.cache.get(key)
        if cached is not None:
            with self._lock:
                self.hits += 1
            return cached
        record = {"id": str(row["id"]), "model": settings.model, **self._call(body, settings)}
        if record.get("error") is None:
            self.cache.put(key, record)  # failures are retried on the next run
        return record

    def _call(self, body: Mapping[str, Any], settings: Settings) -> dict[str, Any]:
        url = self.provider.url(settings)
        for attempt in range(1, MAX_ATTEMPTS + 1):
            with self._lock:
                self.sent += 1
            try:
                try:
                    reply = self._transport(url, self._headers, body, self._timeout_s)
                except (TransientError, QuotaExhausted):
                    raise
                except RuntimeError as exc:
                    raise self.provider.error(exc) from None
            except TransientError as exc:
                if attempt == MAX_ATTEMPTS:
                    return {"content": "", "error": f"transient: {exc}"}
                self._sleep(min(60.0, 2.0 * 2 ** (attempt - 1)))
                continue
            except QuotaExhausted:
                raise  # no credit left: stop the whole run (see run)
            except RuntimeError as exc:  # 4xx other than rate limits: not worth retrying
                return {"content": "", "error": str(exc)[:300]}
            content, finish, usage = self.provider.reply(reply)
            with self._lock:
                self.prompt_tokens += int(usage.get("prompt_tokens") or 0)
                self.completion_tokens += int(usage.get("completion_tokens") or 0)
            return {
                "content": content,
                "finish_reason": finish,
                "usage": usage if self.provider.name != "openai" else reply.get("usage"),
                "error": None,
            }
        raise AssertionError("unreachable")  # pragma: no cover - the loop always returns


def run(
    rows: Sequence[Mapping[str, Any]],
    client: Client,
    settings: Settings,
    out_dir: Path,
    *,
    workers: int = 16,
    log: Callable[[str], None] = print,
    budget: Budget | None = None,
) -> dict[str, Any]:
    """Every row's record (cached or new), in input order; writes outputs.jsonl and summary.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    done = 0
    lock = threading.Lock()
    stopped: list[RuntimeError] = []  # the first quota or budget stop: queued rows send nothing

    def spent() -> float:
        return budget.spent(client.prompt_tokens, client.completion_tokens) if budget else 0.0

    def one(row: Mapping[str, Any]) -> dict[str, Any]:
        nonlocal done
        if stopped:
            raise type(stopped[0])(f"stopped after: {stopped[0]}")
        try:
            record = client.complete(row, settings)
        except QuotaExhausted as exc:
            stopped.append(exc)
            raise
        if budget is not None and spent() >= budget.max_usd:
            stopped.append(BudgetReached(f"spent about ${spent():.2f} of ${budget.max_usd:.2f}"))
            raise stopped[0]
        with lock:
            done += 1
            if done % 100 == 0 or done == len(rows):
                cost = f", about ${spent():.2f}" if budget else ""
                log(f"{done}/{len(rows)} (sent {client.sent}, cached {client.hits}{cost})")
        return record

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        records = list(pool.map(one, rows))
    with (out_dir / "outputs.jsonl").open("w", encoding="utf-8") as f:
        for row, rec in zip(rows, records, strict=True):
            line = {
                "id": str(row["id"]),
                "completions": [rec.get("content", "")],
                "finish_reasons": [rec.get("finish_reason")],
                "usage": rec.get("usage"),
                "error": rec.get("error"),
            }
            f.write(json.dumps(line, ensure_ascii=False) + "\n")
    totals: dict[str, int] = {}
    for rec in records:
        usage = rec.get("usage") or {}
        for name in ("prompt_tokens", "completion_tokens"):
            totals[name] = totals.get(name, 0) + int(usage.get(name) or 0)
        details = usage.get("completion_tokens_details") or {}
        totals["reasoning_tokens"] = totals.get("reasoning_tokens", 0) + int(
            details.get("reasoning_tokens") or 0
        )
    summary = {
        "model": settings.model,
        "settings": settings.__dict__,
        "items": len(rows),
        "errors": sum(rec.get("error") is not None for rec in records),
        "truncated": sum(rec.get("finish_reason") == "length" for rec in records),
        "tokens": totals,
        "requests_sent": client.sent,
        "cache_hits": client.hits,
    }
    if budget is not None:
        summary["usd_paid_this_run_estimate"] = round(spent(), 2)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: Sequence[str] | None = None, environ: Mapping[str, str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--items", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=None, help="default: <out-dir>/cache")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--detail", default="high")
    parser.add_argument("--reasoning-effort", default=None)
    parser.add_argument("--max-completion-tokens", type=int, default=4096)
    parser.add_argument(
        "--prompt-cache", action="store_true", help="Anthropic: cache the system text"
    )
    parser.add_argument("--provider", choices=sorted(PROVIDERS), default="openai")
    parser.add_argument("--i-have-approval-to-send-photos", action="store_true")
    parser.add_argument("--price-in", type=float, help="USD per million input tokens")
    parser.add_argument("--price-out", type=float, help="USD per million output tokens")
    parser.add_argument(
        "--max-usd", type=float, help="stop once this run's replies cost this much"
    )
    args = parser.parse_args(argv)
    env = os.environ if environ is None else environ
    provider = PROVIDERS[args.provider]
    if not args.i_have_approval_to_send_photos:
        print(
            f"REFUSED: this sends MLIT inspection photos to {provider.name}; pass "
            "--i-have-approval-to-send-photos only with the recorded approval",
            file=sys.stderr,
        )
        return 2
    key = env.get(provider.key_env, "")
    if not key:
        print(f"REFUSED: ${provider.key_env} is not set", file=sys.stderr)
        return 2
    budget = None
    if args.max_usd is not None:
        if args.price_in is None or args.price_out is None:
            print("REFUSED: --max-usd needs --price-in and --price-out", file=sys.stderr)
            return 2
        budget = Budget(args.price_in, args.price_out, args.max_usd)
    settings = Settings(
        model=args.model,
        detail=args.detail,
        reasoning_effort=args.reasoning_effort,
        max_completion_tokens=args.max_completion_tokens,
        prompt_cache=args.prompt_cache,
    )
    rows = load_rows(args.items, limit=args.limit)
    client = Client(key, JudgeCache(args.cache or args.out_dir / "cache"), provider=provider)
    try:
        summary = run(rows, client, settings, args.out_dir, workers=args.workers, budget=budget)
    except (QuotaExhausted, BudgetReached) as exc:
        print(
            f"STOPPED: {exc}. Nothing was written; the {client.sent} requests sent so far "
            "and every reply already cached are kept, so a rerun after topping up resumes.",
            file=sys.stderr,
        )
        return 3 if isinstance(exc, QuotaExhausted) else 4
    print(json.dumps(summary, indent=2))
    return 1 if summary["errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())

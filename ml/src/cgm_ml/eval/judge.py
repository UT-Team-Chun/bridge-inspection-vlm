"""Text-only LLM judge over an OpenAI-compatible chat API, with an on-disk cache.

docs/paper/oes2027_plan.md R-4 (e). J1 is the local judge on cpu-node (the local-llm service's
OpenAI-compatible endpoint). J2, an external API, waits for Prof. Chun's approval, so an endpoint
outside the cluster or a private network is refused unless ``allow_external`` is set. The judge
sees text only (the context given to the model, the inspector's record as the reference, the
candidate records), never a photo.

Two protocols, both against the reference:

* pairwise: per dimension, which of A and B is the better record, or ``tie``. ``pairwise_both``
  asks both orders and maps the answers back to the two candidates; a choice counts only when the
  two orders agree (position bias);
* rubric: 1-5 per dimension for one candidate (``progression`` may be null).

Requests are deterministic (temperature 0, fixed seed) and cached under a hash of the request
body, which holds neither the endpoint nor the key, so a rerun never pays twice. The key comes
from ``$CGM_JUDGE_API_KEY`` and is never cached or logged. Bump JUDGE_PROMPT_VERSION whenever the
wording changes.

``provider`` picks the API: ``openai`` for OpenAI-compatible chat completions (the local vLLM
service: temperature 0, a seed, thinking off), ``openai-api`` for OpenAI's own API and its
reasoning models (base URL ``https://api.openai.com/v1``, key from ``$OPENAI_API_KEY``; no
temperature or seed, ``reasoning_effort``, ``store: false``; the H5 second judge, GPT-6 Astra) or
``anthropic`` for Anthropic's Messages API (base URL
``https://api.anthropic.com/v1``, key from ``$ANTHROPIC_API_KEY``; the system message goes to
``system``; no seed, no extended thinking and no temperature, which Claude Opus 5.5 refuses as
deprecated, so its verdicts come from the cache on a rerun). The H5 judge and fact extractor are
Claude Opus 5.5 there (user, 2026-10-21: the most accurate closed model on val). With prices set,
``max_usd`` caps what one run pays (the cached replies are kept, so a rerun resumes).
"""

import argparse
import hashlib
import ipaddress
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

JUDGE_PROMPT_VERSION = "judge-v1-20261009"
API_KEY_ENV = "CGM_JUDGE_API_KEY"
PROVIDER_KEY_ENV = {
    "openai": API_KEY_ENV,
    "openai-api": "OPENAI_API_KEY",
    "anthropic": "ANTHROPIC_API_KEY",
}
ANTHROPIC_VERSION = "2023-06-01"
DIMENSIONS: tuple[str, ...] = (
    "type",
    "degree",
    "member",
    "progression",
    "faithfulness",
    "overall",
)
PAIR_CHOICES = frozenset({"A", "B", "tie"})
RUBRIC_MIN, RUBRIC_MAX = 1, 5
TRANSIENT_STATUS = frozenset({408, 409, 425, 429, 500, 502, 503, 504, 529})  # 529: overloaded
MAX_BACKOFF_S = 60.0

_DIMENSION_TEXT: dict[str, str] = {
    "type": "損傷の種類が参照の記録と合っているか",
    "degree": "損傷程度（a〜e）が参照の記録と合っているか",
    "member": "部材と位置の記述が参照の記録と合っているか",
    "progression": "前回点検からの変化の扱いが参照の記録と合っているか（前回の記録が無ければ差なし）",
    "faithfulness": "参照の記録に無い損傷や事実を書いていないか",
    "overall": "点検記録として総合的に適切か",
}
SYSTEM_PROMPT = (
    "あなたは国土交通省の橋梁定期点検要領に詳しい審査員です。"
    "点検員が書いた公式の記録を正解（参照）として、候補の点検記録を審査します。"
    "写真は見られないので、参照と文脈だけで判断してください。"
    "文の長さ、丁寧さ、書式の違いでは判断しないでください。"
)
_PRIVATE_SUFFIXES = (".svc", ".cluster.local", ".local")
_JSON_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


class JudgeParseError(ValueError):
    """The judge's reply is not the JSON that was asked for."""


class TransientError(RuntimeError):
    """A failure worth retrying: a timeout, a dropped connection, HTTP 408/409/425/429/5xx."""


class QuotaExhausted(RuntimeError):
    """HTTP 429 because the account has no credit or quota left: retrying cannot help."""


class BudgetReached(RuntimeError):
    """The run's spend estimate reached ``max_usd``; the replies cached so far are kept."""


QUOTA_CODES = frozenset(
    {"insufficient_quota", "credit_balance_exhausted", "billing_hard_limit_reached"}
)


def http_error(code: int, body: bytes) -> RuntimeError:
    """The exception for an HTTP error reply: an exhausted quota, a transient failure, or else."""
    if code == 400 and b"credit balance is too low" in body:  # Anthropic's empty balance
        return QuotaExhausted("HTTP 400 credit balance is too low")
    if code == 429:  # also sent for an empty balance, which no wait will fix
        try:
            error = json.loads(body).get("error") or {}
        except (ValueError, AttributeError):
            error = {}
        if {str(error.get("type")), str(error.get("code"))} & QUOTA_CODES:
            reason = error.get("code") or error.get("type")
            return QuotaExhausted(f"HTTP 429 {reason}: {str(error.get('message', ''))[:200]}")
    if code in TRANSIENT_STATUS:
        return TransientError(f"HTTP {code}")
    return RuntimeError(f"HTTP {code}: {body[:300]!r}")


Transport = Callable[[str, Mapping[str, str], Mapping[str, Any], float], dict[str, Any]]


# ---------------------------------------------------------------------------------- prompts
def _section(title: str, body: str) -> str:
    return f"## {title}\n{body.strip() or '（なし）'}"


def _dimension_lines() -> str:
    return "\n".join(f"- {d}: {_DIMENSION_TEXT[d]}" for d in DIMENSIONS)


def pairwise_messages(context: str, reference: str, a: str, b: str) -> list[dict[str, str]]:
    """Ask which of A and B is the better record, per dimension."""
    template = ", ".join(f'"{d}": "A|B|tie"' for d in DIMENSIONS)
    user = "\n\n".join(
        [
            _section("文脈（記録を書いたモデルに与えた情報）", context),
            _section("参照（点検員の記録）", reference),
            _section("候補 A", a),
            _section("候補 B", b),
            "次の観点ごとに、参照に照らしてより適切なのが A か B かを答えてください。"
            f"差が無ければ tie としてください。\n{_dimension_lines()}\n"
            f"JSON 1 つだけで答えてください: {{{template}}}",
        ]
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def rubric_messages(context: str, reference: str, candidate: str) -> list[dict[str, str]]:
    """Ask for a 1-5 score per dimension of one candidate."""
    template = ", ".join(f'"{d}": 1-5' for d in DIMENSIONS)
    user = "\n\n".join(
        [
            _section("文脈（記録を書いたモデルに与えた情報）", context),
            _section("参照（点検員の記録）", reference),
            _section("候補", candidate),
            "次の観点ごとに、参照に照らして 1〜5 で採点してください"
            "（5 = 参照と整合している、1 = 重大な誤りがある）。"
            f"前回の記録が無ければ progression は null としてください。\n{_dimension_lines()}\n"
            f"JSON 1 つだけで答えてください: {{{template}}}",
        ]
    )
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


# ---------------------------------------------------------------------------------- parsing
def json_object(text: str) -> dict[str, Any]:
    """The reply's first ``{...}`` span, parsed; JudgeParseError otherwise."""
    match = _JSON_OBJECT.search(text)
    if match is None:
        raise JudgeParseError(f"no JSON object in {text[:200]!r}")
    try:  # the match starts with "{" and ends with "}": it parses to an object or not at all
        value: dict[str, Any] = json.loads(match.group(0))
    except json.JSONDecodeError as exc:
        raise JudgeParseError(f"invalid JSON: {exc}") from None
    return value


def parse_pairwise(text: str) -> dict[str, str]:
    """``{dimension: "A" | "B" | "tie"}``; JudgeParseError if any dimension is missing."""
    value = json_object(text)
    verdict: dict[str, str] = {}
    for dimension in DIMENSIONS:
        choice = str(value.get(dimension, "")).strip()
        choice = "tie" if choice.lower() == "tie" else choice.upper()
        if choice not in PAIR_CHOICES:
            raise JudgeParseError(f"{dimension}: {value.get(dimension)!r} is not A, B or tie")
        verdict[dimension] = choice
    return verdict


def parse_rubric(text: str) -> dict[str, int | None]:
    """``{dimension: 1..5}`` (``progression`` may be None); JudgeParseError otherwise."""
    value = json_object(text)
    scores: dict[str, int | None] = {}
    for dimension in DIMENSIONS:
        raw = value.get(dimension)
        if raw is None and dimension == "progression":
            scores[dimension] = None
            continue
        if (
            isinstance(raw, bool)
            or not isinstance(raw, int | float)
            or raw != int(raw)
            or not RUBRIC_MIN <= raw <= RUBRIC_MAX
        ):
            raise JudgeParseError(f"{dimension}: {raw!r} is not an integer 1-5")
        scores[dimension] = int(raw)
    return scores


# ---------------------------------------------------------------------------------- transport
def is_private_endpoint(url: str) -> bool:
    """Loopback, private or other non-global addresses and cluster-internal names (no DNS)."""
    host = urlparse(url).hostname or ""
    if not host:
        return False
    try:
        address = ipaddress.ip_address(host)
    except ValueError:
        return host == "localhost" or "." not in host or host.endswith(_PRIVATE_SUFFIXES)
    return not address.is_global


def urllib_transport(
    url: str, headers: Mapping[str, str], body: Mapping[str, Any], timeout_s: float
) -> dict[str, Any]:
    """POST JSON, return the JSON reply; TransientError for what is worth retrying."""
    request = urllib.request.Request(  # noqa: S310 - the scheme is checked in Judge
        url,
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={**headers, "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:  # noqa: S310
            reply: dict[str, Any] = json.loads(response.read())
            return reply
    except urllib.error.HTTPError as exc:
        raise http_error(exc.code, exc.read()) from None
    except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
        raise TransientError(str(exc)) from None


# ---------------------------------------------------------------------------------- cache
def request_key(body: Mapping[str, Any]) -> str:
    """SHA-256 of the canonical request body (no endpoint, no key)."""
    canonical = json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class JudgeCache:
    """One JSON file per request, ``<root>/<2 hex>/<sha256>.json``, written atomically."""

    def __init__(self, root: Path) -> None:
        self.root = Path(root)

    def path(self, key: str) -> Path:
        return self.root / key[:2] / f"{key}.json"

    def get(self, key: str) -> dict[str, Any] | None:
        try:
            record: dict[str, Any] = json.loads(self.path(key).read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return None
        return record

    def put(self, key: str, record: Mapping[str, Any]) -> None:
        path = self.path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
        os.replace(tmp, path)


# ---------------------------------------------------------------------------------- the judge
def _no_thinking() -> dict[str, Any]:
    return {"chat_template_kwargs": {"enable_thinking": False}}


@dataclass(frozen=True)
class JudgeConfig:
    """Where the judge runs and how it samples."""

    base_url: str  # e.g. http://<service>.<namespace>.svc:8000/v1
    model: str
    max_tokens: int = 256
    seed: int = 0
    timeout_s: float = 120.0
    max_attempts: int = 6
    backoff_s: float = 2.0
    allow_external: bool = False  # J2: only after Prof. Chun approves sending the texts out
    extra_body: Mapping[str, Any] = field(default_factory=_no_thinking)  # openai only
    provider: str = "openai"  # or "anthropic" (Messages API)
    price_in: float = 0.0  # USD per million input tokens, for the spend estimate
    price_out: float = 0.0  # USD per million output tokens
    max_usd: float | None = None  # stop the run (BudgetReached) once the estimate reaches it
    effort: str | None = None  # anthropic / openai-api: low ... max (None: the API's default)


@dataclass(frozen=True)
class BothOrders:
    """A pair judged in both orders, mapped back to the candidates: ``"x"``, ``"y"`` or
    ``"tie"`` per dimension (None when that order's reply could not be parsed)."""

    x_first: dict[str, str] | None
    y_first: dict[str, str] | None
    errors: tuple[str, ...] = ()

    def agreed(self, dimension: str) -> str | None:
        """The choice both orders made, ``"inconsistent"`` if they differ, None if one failed."""
        if self.x_first is None or self.y_first is None:
            return None
        first, second = self.x_first[dimension], self.y_first[dimension]
        return first if first == second else "inconsistent"


def _reply_text_and_usage(reply: Mapping[str, Any], provider: str) -> tuple[str, tuple[int, int]]:
    """The reply's text and its (input, output) tokens."""
    usage = reply.get("usage") or {}
    if provider == "anthropic":
        text = "".join(
            b.get("text", "") for b in reply.get("content") or [] if b.get("type") == "text"
        )
        tokens = sum(int(usage.get(k) or 0) for k in
                     ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))  # fmt: skip
        return text, (tokens, int(usage.get("output_tokens") or 0))
    text = str(reply["choices"][0]["message"].get("content") or "")
    return text, (int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0))


def _to_xy(choice: str, x_is_a: bool) -> str:
    if choice == "tie":
        return "tie"
    return "x" if (choice == "A") == x_is_a else "y"


def _check_text_only(messages: Sequence[Mapping[str, Any]]) -> None:
    for message in messages:
        if not isinstance(message.get("content"), str):
            raise ValueError("the judge is text-only: every message content must be a string")


class Judge:
    """Cached, retried, text-only chat completions and the two judging protocols."""

    def __init__(
        self,
        config: JudgeConfig,
        *,
        cache: JudgeCache | None = None,
        transport: Transport = urllib_transport,
        environ: Mapping[str, str] | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if config.provider not in PROVIDER_KEY_ENV:
            raise ValueError(f"unknown provider {config.provider!r}: {sorted(PROVIDER_KEY_ENV)}")
        if urlparse(config.base_url).scheme not in ("http", "https"):
            raise ValueError(f"not an http(s) endpoint: {config.base_url}")
        if not config.allow_external and not is_private_endpoint(config.base_url):
            raise ValueError(
                f"{config.base_url} is outside the cluster and private networks; sending the "
                "records there needs approval first (JudgeConfig.allow_external)"
            )
        self.config = config
        self.cache = cache
        self._transport = transport
        self._key = (os.environ if environ is None else environ).get(
            PROVIDER_KEY_ENV[config.provider], ""
        )
        self._sleep = sleep
        self._lock = threading.Lock()
        self.sent = 0  # HTTP attempts, retries included
        self.hits = 0  # replies served from the cache
        self.input_tokens = 0  # of the replies paid for in this run
        self.output_tokens = 0

    def spent(self) -> float:
        """The spend estimate of this run's paid replies (USD; 0 without prices)."""
        return (self.input_tokens * self.config.price_in
                + self.output_tokens * self.config.price_out) / 1e6  # fmt: skip

    def request_body(self, messages: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        _check_text_only(messages)
        if self.config.provider == "anthropic":
            system = "\n".join(str(m["content"]) for m in messages if m["role"] == "system")
            body: dict[str, Any] = {
                "model": self.config.model,
                "max_tokens": self.config.max_tokens,
                "messages": [dict(m) for m in messages if m["role"] != "system"],
            }
            if self.config.effort:
                body["output_config"] = {"effort": self.config.effort}
            return body | ({"system": system} if system else {})
        if self.config.provider == "openai-api":
            body = {
                "model": self.config.model,
                "messages": [dict(m) for m in messages],
                "max_completion_tokens": self.config.max_tokens,
                "store": False,
            }
            return body | ({"reasoning_effort": self.config.effort} if self.config.effort else {})
        return {
            "model": self.config.model,
            "messages": [dict(m) for m in messages],
            "temperature": 0.0,
            "max_tokens": self.config.max_tokens,
            "seed": self.config.seed,
            **self.config.extra_body,
        }

    def complete(self, messages: Sequence[Mapping[str, Any]]) -> str:
        """The reply text, from the cache when this exact request was made before."""
        body = self.request_body(messages)
        key = request_key(body)
        if self.cache is not None and (cached := self.cache.get(key)) is not None:
            with self._lock:
                self.hits += 1
            return str(cached["content"])
        if self.config.max_usd is not None and self.spent() >= self.config.max_usd:
            raise BudgetReached(f"spent about ${self.spent():.2f} of ${self.config.max_usd:.2f}")
        reply = self._send(body)
        content, usage = _reply_text_and_usage(reply, self.config.provider)
        with self._lock:
            self.input_tokens += usage[0]
            self.output_tokens += usage[1]
        if self.cache is not None:
            self.cache.put(
                key,
                {
                    "key": key,
                    "prompt_version": JUDGE_PROMPT_VERSION,
                    "request": body,
                    "content": content,
                    "usage": reply.get("usage"),
                    "t": time.time(),
                },
            )
        return content

    def _send(self, body: Mapping[str, Any]) -> dict[str, Any]:
        if self.config.provider == "anthropic":
            url = self.config.base_url.rstrip("/") + "/messages"
            headers = {"x-api-key": self._key, "anthropic-version": ANTHROPIC_VERSION}
        else:
            url = self.config.base_url.rstrip("/") + "/chat/completions"
            headers = {"Authorization": f"Bearer {self._key}"} if self._key else {}
        attempt = 1
        while True:
            with self._lock:
                self.sent += 1
            try:
                return self._transport(url, headers, body, self.config.timeout_s)
            except TransientError:
                if attempt >= self.config.max_attempts:
                    raise
                self._sleep(min(MAX_BACKOFF_S, self.config.backoff_s * 2 ** (attempt - 1)))
                attempt += 1

    def pairwise(self, context: str, reference: str, a: str, b: str) -> dict[str, str]:
        return parse_pairwise(self.complete(pairwise_messages(context, reference, a, b)))

    def pairwise_both(self, context: str, reference: str, x: str, y: str) -> BothOrders:
        """Judge (x, y) and (y, x); each order's answer mapped back to x and y."""
        mapped: list[dict[str, str] | None] = []
        errors: list[str] = []
        for x_is_a in (True, False):
            a, b = (x, y) if x_is_a else (y, x)
            try:
                verdict = self.pairwise(context, reference, a, b)
            except JudgeParseError as exc:
                errors.append(str(exc))
                mapped.append(None)
                continue
            mapped.append({d: _to_xy(choice, x_is_a) for d, choice in verdict.items()})
        return BothOrders(mapped[0], mapped[1], tuple(errors))

    def rubric(self, context: str, reference: str, candidate: str) -> dict[str, int | None]:
        return parse_rubric(self.complete(rubric_messages(context, reference, candidate)))


def add_api_arguments(parser: argparse.ArgumentParser) -> None:
    """The API options shared by the command-line tools (``config_from``)."""
    parser.add_argument("--provider", choices=sorted(PROVIDER_KEY_ENV), default="openai")
    parser.add_argument("--price-in", type=float, default=0.0, help="USD per million input tokens")
    parser.add_argument("--price-out", type=float, default=0.0, help="USD per million output")
    parser.add_argument("--max-usd", type=float, default=None, help="cap on this run's spend")
    parser.add_argument("--effort", default=None, help="thinking effort (low ... max)")
    parser.add_argument(
        "--allow-external", action="store_true", help="only after the texts may leave"
    )


def config_from(args: argparse.Namespace, **overrides: Any) -> JudgeConfig:  # noqa: ANN401
    """A JudgeConfig from ``add_api_arguments``' options plus --base-url and --model."""
    return JudgeConfig(
        base_url=args.base_url,
        model=args.model,
        allow_external=args.allow_external,
        provider=args.provider,
        price_in=args.price_in,
        price_out=args.price_out,
        max_usd=args.max_usd,
        effort=args.effort,
        **overrides,
    )


def spend(judge: "Judge") -> dict[str, Any]:
    """What a run sent and paid, for its report."""
    return {
        "requests_sent": judge.sent,
        "cache_hits": judge.hits,
        "input_tokens": judge.input_tokens,
        "output_tokens": judge.output_tokens,
        "usd_paid_this_run_estimate": round(judge.spent(), 2),
    }


def run_parallel[T, R](fn: Callable[[T], R], items: Sequence[T], workers: int = 8) -> list[R]:
    """``[fn(item) for item in items]`` on a thread pool (the judge is I/O bound), in order."""
    if workers <= 1:
        return [fn(item) for item in items]
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(fn, items))

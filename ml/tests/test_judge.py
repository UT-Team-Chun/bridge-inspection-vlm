"""Tests for the text-only judge client: cache, retries, endpoint guard, parsing, both orders."""

import json
import threading
from collections.abc import Iterator, Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from cgm_ml.eval.judge import (
    API_KEY_ENV,
    DIMENSIONS,
    BudgetReached,
    Judge,
    JudgeCache,
    JudgeConfig,
    JudgeParseError,
    QuotaExhausted,
    TransientError,
    http_error,
    is_private_endpoint,
    pairwise_messages,
    parse_pairwise,
    parse_rubric,
    request_key,
    rubric_messages,
    run_parallel,
    urllib_transport,
)

LOCAL = "http://judge.local-llm.svc:8000/v1"
ALL_A = json.dumps(dict.fromkeys(DIMENSIONS, "A"))


def reply(content: str) -> dict[str, Any]:
    return {"choices": [{"message": {"content": content}}], "usage": {"total_tokens": 7}}


class Scripted:
    """A transport answering from a list (a string, or an exception to raise)."""

    def __init__(self, *answers: str | Exception) -> None:
        self.answers = list(answers)
        self.calls: list[tuple[str, dict[str, str], dict[str, Any]]] = []

    def __call__(
        self, url: str, headers: Mapping[str, str], body: Mapping[str, Any], timeout_s: float
    ) -> dict[str, Any]:
        self.calls.append((url, dict(headers), dict(body)))
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, Exception):
            raise answer
        return reply(answer)


def test_requests_are_cached_without_endpoint_or_key(tmp_path: Path) -> None:
    cache = JudgeCache(tmp_path / "cache")
    transport = Scripted(ALL_A)
    judge = Judge(
        JudgeConfig(LOCAL, "judge-m"),
        cache=cache,
        transport=transport,
        environ={API_KEY_ENV: "sk-secret"},
    )
    messages = pairwise_messages("部材: 主桁", "参照", "候補1", "候補2")
    assert judge.complete(messages) == ALL_A
    assert judge.complete(messages) == ALL_A
    assert len(transport.calls) == 1 and judge.sent == 1 and judge.hits == 1
    url, headers, body = transport.calls[0]
    assert url == f"{LOCAL}/chat/completions"
    assert headers == {"Authorization": "Bearer sk-secret"}
    assert body["temperature"] == 0.0 and body["seed"] == 0
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    stored = list((tmp_path / "cache").rglob("*.json"))
    assert len(stored) == 1 and "sk-secret" not in stored[0].read_text(encoding="utf-8")
    other = Judge(
        JudgeConfig("http://10.1.2.3:8000/v1", "judge-m"), cache=cache, transport=Scripted("x")
    )
    assert other.complete(messages) == ALL_A and other.sent == 0  # same request, other endpoint
    reseeded = Judge(JudgeConfig(LOCAL, "judge-m", seed=1), cache=cache, transport=Scripted("{}"))
    assert reseeded.complete(messages) == "{}" and reseeded.sent == 1
    assert request_key(judge.request_body(messages)) != request_key(
        reseeded.request_body(messages)
    )


def test_a_corrupt_cache_file_is_a_miss(tmp_path: Path) -> None:
    cache = JudgeCache(tmp_path)
    judge = Judge(JudgeConfig(LOCAL, "m"), cache=cache, transport=Scripted("ok"))
    messages = rubric_messages("", "参照", "候補")
    key = request_key(judge.request_body(messages))
    cache.path(key).parent.mkdir(parents=True)
    cache.path(key).write_text("{truncated", encoding="utf-8")
    assert judge.complete(messages) == "ok" and judge.sent == 1
    assert json.loads(cache.path(key).read_text(encoding="utf-8"))["content"] == "ok"


def test_transient_failures_are_retried_with_backoff() -> None:
    slept: list[float] = []
    transport = Scripted(TransientError("503"), TransientError("timeout"), ALL_A)
    judge = Judge(JudgeConfig(LOCAL, "m"), transport=transport, sleep=slept.append)
    assert judge.complete([{"role": "user", "content": "q"}]) == ALL_A
    assert judge.sent == 3 and slept == [2.0, 4.0]
    stubborn = Judge(
        JudgeConfig(LOCAL, "m", max_attempts=2),
        transport=Scripted(TransientError("429")),
        sleep=slept.append,
    )
    with pytest.raises(TransientError):
        stubborn.complete([{"role": "user", "content": "q"}])
    assert stubborn.sent == 2


@pytest.mark.parametrize(
    ("url", "private"),
    [
        ("http://localhost:8000/v1", True),
        ("http://127.0.0.1:8000/v1", True),
        ("http://10.100.100.100:5000/v1", True),
        ("http://100.64.3.4/v1", True),  # shared address space (tailnets)
        ("http://qwen38-api:8000/v1", True),  # k8s short service name
        ("http://qwen38-api.local-llm.svc.cluster.local:8000/v1", True),
        ("http://cpu-node.local:8000/v1", True),
        ("https://api.openai.com/v1", False),
        ("https://8.8.8.8/v1", False),
        ("not a url", False),
    ],
)
def test_private_endpoints(url: str, private: bool) -> None:
    assert is_private_endpoint(url) is private


def test_an_external_endpoint_needs_explicit_permission() -> None:
    with pytest.raises(ValueError, match="needs approval"):
        Judge(JudgeConfig("https://api.example.com/v1", "m"))
    Judge(JudgeConfig("https://api.example.com/v1", "m", allow_external=True))
    with pytest.raises(ValueError, match="not an http"):
        Judge(JudgeConfig("ftp://localhost/v1", "m"))


def test_the_judge_never_sends_an_image() -> None:
    judge = Judge(JudgeConfig(LOCAL, "m"), transport=Scripted("{}"))
    image = [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}}]
    with pytest.raises(ValueError, match="text-only"):
        judge.complete([{"role": "user", "content": image}])
    assert judge.sent == 0


def test_parse_pairwise() -> None:
    fenced = "```json\n" + json.dumps({**dict.fromkeys(DIMENSIONS, "b"), "type": "Tie"}) + "\n```"
    assert parse_pairwise(fenced) == {**dict.fromkeys(DIMENSIONS, "B"), "type": "tie"}
    with pytest.raises(JudgeParseError, match="overall"):
        parse_pairwise(json.dumps(dict.fromkeys(DIMENSIONS[:-1], "A")))
    with pytest.raises(JudgeParseError, match="no JSON"):
        parse_pairwise("A is better")
    with pytest.raises(JudgeParseError, match="invalid JSON"):
        parse_pairwise("{type: A}")


def test_parse_rubric() -> None:
    scores = {**dict.fromkeys(DIMENSIONS, 4), "type": 5.0, "progression": None}
    assert parse_rubric(json.dumps(scores)) == {
        **dict.fromkeys(DIMENSIONS, 4),
        "type": 5,
        "progression": None,
    }
    for bad in (6, 0, 4.5, True, "5", None):
        with pytest.raises(JudgeParseError, match="degree"):
            parse_rubric(json.dumps({**scores, "degree": bad}))


def test_both_orders_are_mapped_back_to_the_candidates() -> None:
    first = {**dict.fromkeys(DIMENSIONS, "tie"), "type": "A", "degree": "A"}
    second = {**dict.fromkeys(DIMENSIONS, "tie"), "type": "B", "degree": "A"}
    transport = Scripted(json.dumps(first), json.dumps(second))
    judge = Judge(JudgeConfig(LOCAL, "m"), transport=transport)
    both = judge.pairwise_both("文脈", "参照", "x の記録", "y の記録")
    assert "候補 A\nx の記録" in transport.calls[0][2]["messages"][1]["content"]
    assert "候補 A\ny の記録" in transport.calls[1][2]["messages"][1]["content"]
    assert both.agreed("type") == "x"  # A in the first order, B in the second: x both times
    assert both.agreed("degree") == "inconsistent"  # always A: position bias
    assert both.agreed("overall") == "tie"
    broken = Judge(JudgeConfig(LOCAL, "m"), transport=Scripted("no idea", json.dumps(first)))
    half = broken.pairwise_both("", "参照", "x", "y")
    assert half.x_first is None and half.y_first is not None
    assert half.agreed("type") is None and len(half.errors) == 1


def test_rubric_protocol() -> None:
    scores = dict.fromkeys(DIMENSIONS, 3)
    judge = Judge(JudgeConfig(LOCAL, "m"), transport=Scripted(json.dumps(scores)))
    assert judge.rubric("", "参照", "候補") == scores


def test_run_parallel_keeps_the_order() -> None:
    items = list(range(50))
    assert run_parallel(lambda i: i * i, items, workers=8) == [i * i for i in items]
    assert run_parallel(lambda i: -i, items, workers=1) == [-i for i in items]


class _Handler(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        status = {"m-503": 503, "m-400": 400}.get(body["model"], 200)
        payload = json.dumps(reply(self.headers.get("Authorization", "none"))).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args: object) -> None:  # keep the test output quiet
        pass


@pytest.fixture
def server() -> Iterator[str]:
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}/v1"
    httpd.shutdown()
    httpd.server_close()


def test_urllib_transport_against_a_local_server(server: str) -> None:
    ok = urllib_transport(
        f"{server}/chat/completions", {"Authorization": "Bearer k"}, {"model": "m"}, 5
    )
    assert ok["choices"][0]["message"]["content"] == "Bearer k"
    with pytest.raises(TransientError, match="503"):
        urllib_transport(f"{server}/chat/completions", {}, {"model": "m-503"}, 5)
    with pytest.raises(RuntimeError, match="HTTP 400"):
        urllib_transport(f"{server}/chat/completions", {}, {"model": "m-400"}, 5)
    with pytest.raises(TransientError):
        urllib_transport("http://127.0.0.1:9/v1/chat/completions", {}, {"model": "m"}, 5)


ANTHROPIC = "https://api.anthropic.com/v1"


class AnthropicScripted:
    """Anthropic's Messages API answering one text, 1,000 input and 100 output tokens a call."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.calls: list[tuple[str, dict[str, str], dict[str, Any]]] = []

    def __call__(
        self, url: str, headers: Mapping[str, str], body: Mapping[str, Any], timeout_s: float
    ) -> dict[str, Any]:
        self.calls.append((url, dict(headers), dict(body)))
        return {
            "content": [{"type": "text", "text": self.text}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 1000, "output_tokens": 100},
        }


def test_anthropic_messages_api_request_and_reply() -> None:
    transport = AnthropicScripted(ALL_A)
    config = JudgeConfig(ANTHROPIC, "claude-opus-5-5", provider="anthropic", allow_external=True)
    judge = Judge(config, transport=transport, environ={"ANTHROPIC_API_KEY": "sk-ant"})
    verdict = judge.pairwise("部材: 主桁（鋼）", "ref", "a", "b")
    assert verdict == dict.fromkeys(DIMENSIONS, "A")
    url, headers, body = transport.calls[0]
    assert url == ANTHROPIC + "/messages"
    assert headers == {"x-api-key": "sk-ant", "anthropic-version": "2023-06-01"}
    assert body["system"].startswith("あなたは国土交通省")
    assert [m["role"] for m in body["messages"]] == ["user"]
    assert not {"seed", "temperature", "chat_template_kwargs"} & set(body)  # Opus 5.5 refuses them
    assert (judge.input_tokens, judge.output_tokens) == (1000, 100)


def test_the_spend_cap_stops_before_the_next_paid_request() -> None:
    config = JudgeConfig(ANTHROPIC, "m", provider="anthropic", allow_external=True,
                         price_in=4.0, price_out=20.0, max_usd=0.005)  # fmt: skip
    judge = Judge(config, transport=AnthropicScripted(ALL_A))
    judge.complete([{"role": "user", "content": "first"}])  # 1000 * 4 + 100 * 20 -> $0.006
    assert judge.spent() == pytest.approx(0.006)
    with pytest.raises(BudgetReached):
        judge.complete([{"role": "user", "content": "second"}])
    assert judge.sent == 1


def test_anthropic_errors_an_empty_balance_and_overload() -> None:
    body = b'{"type":"error","error":{"message":"Your credit balance is too low"}}'
    assert isinstance(http_error(400, body), QuotaExhausted)
    assert isinstance(http_error(529, b"overloaded"), TransientError)
    with pytest.raises(ValueError, match="unknown provider"):
        Judge(JudgeConfig(LOCAL, "m", provider="gemini"))


def test_openai_api_request_for_reasoning_models() -> None:
    transport = Scripted(ALL_A)
    config = JudgeConfig("https://api.openai.com/v1", "gpt-6-astra", provider="openai-api",
                         allow_external=True, effort="high", max_tokens=8192)  # fmt: skip
    judge = Judge(config, transport=transport, environ={"OPENAI_API_KEY": "sk-oa"})
    judge.pairwise("部材: 主桁（鋼）", "ref", "a", "b")
    url, headers, body = transport.calls[0]
    assert url == "https://api.openai.com/v1/chat/completions"
    assert headers == {"Authorization": "Bearer sk-oa"}
    assert body["reasoning_effort"] == "high" and body["max_completion_tokens"] == 8192
    assert body["store"] is False and [m["role"] for m in body["messages"]] == ["system", "user"]
    assert not {"temperature", "seed", "max_tokens", "chat_template_kwargs"} & set(body)

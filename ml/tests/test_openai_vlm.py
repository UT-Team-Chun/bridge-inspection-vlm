"""The closed-model baseline client: request shape, cache, failures, guard, outputs."""

import base64
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from cgm_ml.eval.judge import JudgeCache, QuotaExhausted, TransientError, http_error
from cgm_ml.infer.openai_vlm import (
    PROVIDERS,
    Budget,
    BudgetReached,
    Client,
    Settings,
    anthropic_body,
    gemini_body,
    main,
    request_body,
    run,
)


def make_rows(tmp_path: Path, n: int = 3) -> list[dict[str, Any]]:
    (tmp_path / "images").mkdir(parents=True, exist_ok=True)
    rows = []
    for i in range(n):
        Image.new("RGB", (32, 24), (i, i, i)).save(tmp_path / "images" / f"{i}.jpg")
        rows.append(
            {
                "id": f"r{i}",
                "messages": [
                    {"role": "system", "content": "点検員として答える"},
                    {"role": "user", "content": f"<image>\n部材: 主桁\nJSON で答える {i}"},
                ],
                "images": [str(tmp_path / "images" / f"{i}.jpg")],
            }
        )
    return rows


class Fake:
    def __init__(self, *answers: Any) -> None:  # noqa: ANN401
        self.answers = list(answers)
        self.bodies: list[dict[str, Any]] = []

    def __call__(
        self, url: str, headers: Mapping[str, str], body: Mapping[str, Any], timeout_s: float
    ) -> dict[str, Any]:
        assert url.endswith("/chat/completions") and headers["Authorization"] == "Bearer sk-test"
        self.bodies.append(dict(body))
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, Exception):
            raise answer
        return {
            "choices": [{"message": {"content": answer}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": 900,
                "completion_tokens": 50,
                "completion_tokens_details": {"reasoning_tokens": 20},
            },
        }


def test_request_shape(tmp_path: Path) -> None:
    row = make_rows(tmp_path, 1)[0]
    body = request_body(row, Settings(model="gpt-x", reasoning_effort="low"))
    assert body["store"] is False and "temperature" not in body
    assert body["reasoning_effort"] == "low" and body["max_completion_tokens"] == 4096
    system, user = body["messages"]
    assert system == {"role": "system", "content": "点検員として答える"}
    image, text = user["content"]
    assert image["image_url"]["detail"] == "high"
    data = image["image_url"]["url"].removeprefix("data:image/jpeg;base64,")
    assert base64.b64decode(data) == Path(row["images"][0]).read_bytes()
    assert text == {"type": "text", "text": "部材: 主桁\nJSON で答える 0"}  # placeholder removed
    assert "reasoning_effort" not in request_body(row, Settings(model="gpt-x"))
    with pytest.raises(ValueError, match="one image"):
        request_body({**row, "images": []}, Settings(model="gpt-x"))


def test_run_caches_retries_and_writes_outputs(tmp_path: Path) -> None:
    rows = make_rows(tmp_path)
    slept: list[float] = []
    fake = Fake(TransientError("429"), '{"finding": "a"}', '{"finding": "b"}', '{"finding": "c"}')
    client = Client("sk-test", JudgeCache(tmp_path / "cache"), transport=fake, sleep=slept.append)
    out = tmp_path / "out"
    summary = run(rows, client, Settings(model="gpt-x"), out, workers=1, log=lambda _: None)
    assert summary["errors"] == 0 and summary["requests_sent"] == 4 and slept == [2.0]
    assert summary["tokens"] == {
        "prompt_tokens": 2700,
        "completion_tokens": 150,
        "reasoning_tokens": 60,
    }
    lines = [
        json.loads(x) for x in (out / "outputs.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert [x["id"] for x in lines] == ["r0", "r1", "r2"]
    assert [x["completions"][0] for x in lines] == [
        '{"finding": "a"}',
        '{"finding": "b"}',
        '{"finding": "c"}',
    ]
    again = Client("sk-test", JudgeCache(tmp_path / "cache"), transport=Fake("never"))
    summary2 = run(rows, again, Settings(model="gpt-x"), out, workers=2, log=lambda _: None)
    assert summary2["requests_sent"] == 0 and summary2["cache_hits"] == 3


def test_failures_are_recorded_and_not_cached(tmp_path: Path) -> None:
    rows = make_rows(tmp_path, 2)
    fake = Fake(RuntimeError("HTTP 400: content policy"), '{"finding": "ok"}')
    client = Client(
        "sk-test", JudgeCache(tmp_path / "cache"), transport=fake, sleep=lambda s: None
    )
    summary = run(
        rows, client, Settings(model="gpt-x"), tmp_path / "out", workers=1, log=lambda _: None
    )
    assert summary["errors"] == 1
    first = json.loads(
        (tmp_path / "out" / "outputs.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    assert first["completions"] == [""] and "content policy" in first["error"]
    stubborn = Client(
        "sk-test",
        JudgeCache(tmp_path / "c2"),
        transport=Fake(TransientError("503")),
        sleep=lambda s: None,
    )
    record = stubborn.complete(rows[0], Settings(model="gpt-x"))
    assert record["error"].startswith("transient") and stubborn.sent == 6
    assert list((tmp_path / "c2").rglob("*.json")) == []  # a failure is retried next time


def test_main_needs_the_approval_flag_and_a_key(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = make_rows(tmp_path, 1)
    items = tmp_path / "rows.jsonl"
    items.write_text(json.dumps(rows[0], ensure_ascii=False) + "\n", encoding="utf-8")
    argv = ["--items", str(items), "--model", "gpt-x", "--out-dir", str(tmp_path / "o")]
    assert main(argv, {"OPENAI_API_KEY": "sk-test"}) == 2
    assert "REFUSED" in capsys.readouterr().err
    assert main([*argv, "--i-have-approval-to-send-photos"], {}) == 2


def test_http_error_tells_an_empty_balance_from_a_rate_limit() -> None:
    quota = b'{"error": {"type": "insufficient_quota", "code": "credit_balance_exhausted"}}'
    assert isinstance(http_error(429, quota), QuotaExhausted)
    limit = b'{"error": {"type": "requests", "code": "rate_limit_exceeded"}}'
    assert isinstance(http_error(429, limit), TransientError)
    assert isinstance(http_error(429, b"not json"), TransientError)
    assert isinstance(http_error(503, b""), TransientError)
    permanent = http_error(400, b"bad request")
    assert not isinstance(permanent, (TransientError, QuotaExhausted))


def test_run_stops_at_an_exhausted_quota(tmp_path: Path) -> None:
    rows = make_rows(tmp_path, 5)
    fake = Fake(QuotaExhausted("HTTP 429 credit_balance_exhausted: no credits"))
    client = Client(
        "sk-test", JudgeCache(tmp_path / "cache"), transport=fake, sleep=lambda s: None
    )
    with pytest.raises(QuotaExhausted):
        run(rows, client, Settings(model="gpt-x"), tmp_path / "out", workers=1, log=lambda _: None)
    assert client.sent == 1  # no retries, and the queued rows send nothing
    assert not (tmp_path / "out" / "outputs.jsonl").exists()


def test_run_stops_at_the_budget_and_counts_only_paid_replies(tmp_path: Path) -> None:
    rows = make_rows(tmp_path, 5)
    budget = Budget(price_in=2.0, price_out=10.0, max_usd=0.005)  # one reply costs $0.0023
    client = Client("sk-test", JudgeCache(tmp_path / "cache"), transport=Fake('{"a": 1}'))
    with pytest.raises(BudgetReached, match=r"\$0\.01 of \$0\.01"):
        run(rows, client, Settings(model="gpt-x"), tmp_path / "out", workers=1,
            log=lambda _: None, budget=budget)  # fmt: skip
    assert client.sent == 3 and not (tmp_path / "out" / "outputs.jsonl").exists()
    # the three paid replies are cached: a rerun with a larger budget pays only for the rest
    again = Client("sk-test", JudgeCache(tmp_path / "cache"), transport=Fake('{"a": 1}'))
    summary = run(rows, again, Settings(model="gpt-x"), tmp_path / "out", workers=1,
                  log=lambda _: None, budget=Budget(2.0, 10.0, 1.0))  # fmt: skip
    assert again.hits == 3 and again.sent == 2
    assert summary["usd_paid_this_run_estimate"] == 0.0  # 2 x $0.0023, rounded to cents


def test_main_refuses_a_budget_without_prices(tmp_path: Path) -> None:
    rows = make_rows(tmp_path, 1)
    items = tmp_path / "rows.jsonl"
    items.write_text(json.dumps(rows[0], ensure_ascii=False) + "\n", encoding="utf-8")
    code = main(["--items", str(items), "--model", "gpt-x", "--out-dir", str(tmp_path / "o"),
                 "--i-have-approval-to-send-photos", "--max-usd", "5"],
                environ={"OPENAI_API_KEY": "sk-test"})  # fmt: skip
    assert code == 2


class Recorder:
    """A transport that answers with fixed replies and records each call."""

    def __init__(self, *replies: Any) -> None:  # noqa: ANN401
        self.replies = list(replies)
        self.calls: list[tuple[str, dict[str, str], dict[str, Any]]] = []

    def __call__(
        self, url: str, headers: Mapping[str, str], body: Mapping[str, Any], timeout_s: float
    ) -> dict[str, Any]:
        self.calls.append((url, dict(headers), dict(body)))
        reply = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(reply, Exception):
            raise reply
        return reply


def test_anthropic_request_reply_and_empty_balance(tmp_path: Path) -> None:
    rows = make_rows(tmp_path, 2)
    body = anthropic_body(rows[0], Settings(model="claude-x", max_completion_tokens=8192))
    assert body["model"] == "claude-x" and body["max_tokens"] == 8192
    assert body["system"] == "点検員として答える" and "temperature" not in body
    image, text = body["messages"][0]["content"]
    assert base64.b64decode(image["source"]["data"]) == Path(rows[0]["images"][0]).read_bytes()
    assert image["source"]["media_type"] == "image/jpeg"
    assert text == {"type": "text", "text": "部材: 主桁\nJSON で答える 0"}
    assert "output_config" not in body  # unset keeps the model's default effort
    high = anthropic_body(rows[0], Settings(model="claude-x", reasoning_effort="high"))
    assert high["output_config"] == {"effort": "high"}
    cached = anthropic_body(rows[0], Settings(model="claude-x", prompt_cache=True))
    assert cached["system"] == [
        {"type": "text", "text": "点検員として答える", "cache_control": {"type": "ephemeral"}}
    ]
    assert cached["messages"] == body["messages"]
    reply = {
        "content": [{"type": "thinking", "thinking": "..."}, {"type": "text", "text": '{"a": 1}'}],
        "stop_reason": "max_tokens",
        "usage": {"input_tokens": 1500, "cache_read_input_tokens": 100, "output_tokens": 70},
    }
    fake = Recorder(reply)
    client = Client("ak", JudgeCache(tmp_path / "c"), provider=PROVIDERS["anthropic"],
                    transport=fake)  # fmt: skip
    record = client.complete(rows[0], Settings(model="claude-x"))
    url, headers, _ = fake.calls[0]
    assert url == "https://api.anthropic.com/v1/messages"
    assert headers == {"x-api-key": "ak", "anthropic-version": "2023-06-01"}
    assert record["content"] == '{"a": 1}' and record["finish_reason"] == "length"
    assert record["usage"]["prompt_tokens"] == 1600 and record["usage"]["completion_tokens"] == 70
    broke = Recorder(RuntimeError("HTTP 400: b'... Your credit balance is too low to access ...'"))
    poor = Client("ak", JudgeCache(tmp_path / "c2"), provider=PROVIDERS["anthropic"],
                  transport=broke)  # fmt: skip
    with pytest.raises(QuotaExhausted):
        poor.complete(rows[1], Settings(model="claude-x"))
    slept: list[float] = []
    busy = Recorder(RuntimeError("HTTP 529: b'overloaded'"), reply)
    retry = Client("ak", JudgeCache(tmp_path / "c3"), provider=PROVIDERS["anthropic"],
                   transport=busy, sleep=slept.append)  # fmt: skip
    assert retry.complete(rows[1], Settings(model="claude-x"))["error"] is None and slept == [2.0]


def test_gemini_request_reply_and_the_model_in_the_cache_key(tmp_path: Path) -> None:
    rows = make_rows(tmp_path, 1)
    body = gemini_body(rows[0], Settings(model="gemini-x", max_completion_tokens=8192))
    assert "model" not in body and body["generationConfig"] == {"maxOutputTokens": 8192}
    assert body["systemInstruction"] == {"parts": [{"text": "点検員として答える"}]}
    image, text = body["contents"][0]["parts"]
    assert base64.b64decode(image["inlineData"]["data"]) == Path(rows[0]["images"][0]).read_bytes()
    assert text == {"text": "部材: 主桁\nJSON で答える 0"}
    high = gemini_body(rows[0], Settings(model="gemini-x", reasoning_effort="high"))
    assert high["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "high"}
    reply = {
        "candidates": [{"content": {"parts": [{"text": "thinking...", "thought": True},
                                              {"text": '{"b": 2}'}]},
                        "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 1300, "candidatesTokenCount": 60,
                          "thoughtsTokenCount": 400},
    }  # fmt: skip
    fake = Recorder(reply)
    cache = JudgeCache(tmp_path / "c")
    client = Client("gk", cache, provider=PROVIDERS["gemini"], transport=fake)
    record = client.complete(rows[0], Settings(model="gemini-x"))
    url, headers, _ = fake.calls[0]
    assert url.endswith("/models/gemini-x:generateContent") and headers == {"x-goog-api-key": "gk"}
    assert record["content"] == '{"b": 2}' and record["finish_reason"] == "stop"
    assert record["usage"]["completion_tokens"] == 460  # thinking billed as output
    assert record["usage"]["completion_tokens_details"] == {"reasoning_tokens": 400}
    client.complete(rows[0], Settings(model="gemini-y"))  # another model: not a cache hit
    assert len(fake.calls) == 2 and client.hits == 0
    client.complete(rows[0], Settings(model="gemini-x"))
    assert len(fake.calls) == 2 and client.hits == 1
    blocked = Recorder({"promptFeedback": {"blockReason": "SAFETY"}, "usageMetadata": {}})
    other = Client("gk", JudgeCache(tmp_path / "c2"), provider=PROVIDERS["gemini"],
                   transport=blocked)  # fmt: skip
    record = other.complete(rows[0], Settings(model="gemini-x"))
    assert record["content"] == "" and record["finish_reason"] == "blocked: SAFETY"


def test_main_reads_the_providers_key(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rows = make_rows(tmp_path, 1)
    items = tmp_path / "rows.jsonl"
    items.write_text(json.dumps(rows[0], ensure_ascii=False) + "\n", encoding="utf-8")
    argv = ["--items", str(items), "--model", "claude-x", "--out-dir", str(tmp_path / "o"),
            "--provider", "anthropic", "--i-have-approval-to-send-photos"]  # fmt: skip
    assert main(argv, environ={"OPENAI_API_KEY": "sk"}) == 2
    assert "ANTHROPIC_API_KEY is not set" in capsys.readouterr().err

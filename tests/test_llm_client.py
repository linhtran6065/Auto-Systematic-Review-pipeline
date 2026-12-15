"""Tests for helpers/llm_client.py (the only module that talks to an AI provider).

No test calls a real API: the mock provider is used, or the provider libraries (boto3, urllib, anthropic,
openai) are replaced by fakes that return realistic answers and raise the libraries' real exception classes.
Every log is written into tmp_path. time.sleep is replaced, so the retry waits are recorded, not waited.
"""
import base64
import io
import json
import socket
import threading
import time
import urllib.error
import urllib.request
from types import SimpleNamespace

import anthropic
import httpx2
import openai
import pytest
from anthropic.types import Message
from botocore.exceptions import (ClientError, ConnectionClosedError, EndpointConnectionError, NoCredentialsError,
                                 ReadTimeoutError)
from openai.types.chat import ChatCompletion

import ai_output
import llm_client as lc
import review_settings

SYSTEM = "SYSTEM-PROMPT-MARKER You are a careful reviewer of research papers. Follow the criteria exactly."
USER = ("USER-PROMPT-MARKER Paper R00001. === PAGE 1 === We trained a convolutional network on 12,000 "
        "hyperspectral images of bacterial colonies and report an accuracy of 97.5% on the test set.")
KEY = "sk-ant-api03-TESTKEY-abcdefghijklmnopqrstuvwxyz0123456789"
BEDROCK_KEY = "ABSKQmVkcm9ja0FQSUtleS1URVNUS0VZMTIzNDU2Nzg5MA=="
PNG = b"\x89PNG\r\n\x1a\n" + bytes(range(64))
SETTINGS = {"max_parallel_papers": 4, "api_retries": 3, "retry_wait_seconds": 10, "format_retries": 1,
            "request_timeout_seconds": 900, "max_input_tokens": 200000, "quote_min_chars": 12}
REAL_AI_SETTINGS = lc._ai_settings


# --- fixtures -------------------------------------------------------------------------------------------------------
@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    """Fixed retry settings, no simulated failures from the environment, no keys, no cached clients."""
    monkeypatch.setattr(lc, "_ai_settings", lambda: dict(SETTINGS))
    monkeypatch.delenv("MOCK_FAILURES", raising=False)
    for name in ("TEST_LLM_KEY_A", "TEST_LLM_KEY_B"):
        monkeypatch.delenv(name, raising=False)
    lc.clear_clients()
    yield
    lc.clear_clients()


@pytest.fixture
def log(tmp_path):
    return tmp_path / "logs" / "api_calls.jsonl"


@pytest.fixture
def sleeps(monkeypatch):
    """Replace time.sleep: the waits between retries are recorded instead of waited. The random part of the wait
    (jitter, tested in test_retry_wait_backoff_with_jitter) is set to 0, so the waits are the plain backoff."""
    waited = []
    monkeypatch.setattr(lc.time, "sleep", lambda s: waited.append(s))
    monkeypatch.setattr(lc._JITTER, "random", lambda: 0.0)
    return waited


def reviewer(provider="mock", name="A", **kw):
    r = {"name": name, "label": f"Reviewer {name}", "provider": provider, "model": f"model-{provider}-{name}",
         "api_key_env": f"TEST_LLM_KEY_{name}", "max_tokens": 1000, "extra_request_fields": {}}
    if provider == "bedrock":
        r["region"] = "us-west-2"
    if provider == "mock":
        r["model"] = f"mock-{name}"
    r.update(kw)
    return r


def call(rev=None, log_path=None, **kw):
    kw.setdefault("stage", "fulltext_screening")
    kw.setdefault("paper_id", "R00001")
    if (rev or {}).get("provider", "mock") == "mock":
        kw.setdefault("mock_reply", lambda: '{"decision": "include"}')
    return lc.call_model(rev or reviewer(), kw.pop("system", SYSTEM), kw.pop("user", USER), log_path=log_path, **kw)


def lines(path):
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


# --- fakes: boto3 / Bedrock ----------------------------------------------------------------------------------------
def aws_error(code, status, message="something went wrong"):
    return ClientError({"Error": {"Code": code, "Message": message},
                        "ResponseMetadata": {"HTTPStatusCode": status}}, "Converse")


def converse_answer(text='{"decision": "include"}', stop="end_turn", reasoning=True, inp=1200, out=80):
    content = ([{"reasoningContent": {"reasoningText": {"text": "thinking about it", "signature": "x"}}}]
               if reasoning else [])
    if text is not None:
        content.append({"text": text})
    return {"output": {"message": {"role": "assistant", "content": content}}, "stopReason": stop,
            "usage": {"inputTokens": inp, "outputTokens": out, "totalTokens": inp + out},
            "metrics": {"latencyMs": 900}, "ResponseMetadata": {"HTTPStatusCode": 200}}


class FakeBedrock:
    """Stands in for boto3's bedrock-runtime client: returns or raises the scripted outcomes in order."""

    def __init__(self, *outcomes):
        self.outcomes, self.requests = list(outcomes), []

    def converse(self, **request):
        self.requests.append(request)
        outcome = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


@pytest.fixture
def bedrock(monkeypatch):
    """Install a FakeBedrock for the no-key (boto3) path: bedrock(outcome, ...) -> the fake."""
    def _install(*outcomes):
        fake = FakeBedrock(*outcomes)
        monkeypatch.setattr(lc, "_make_bedrock_client", lambda region, key, timeout: fake)
        return fake
    return _install


# --- fakes: anthropic / openai --------------------------------------------------------------------------------------
_A_REQ = httpx2.Request("POST", "https://api.anthropic.com/v1/messages")
_O_REQ = httpx2.Request("POST", "https://api.openai.com/v1/chat/completions")


def a_error(cls, status, etype, message):
    return cls(f"Error code: {status}", response=httpx2.Response(status, request=_A_REQ),
               body={"type": "error", "error": {"type": etype, "message": message}})


def o_error(cls, status, message, code=None):
    return cls(f"Error code: {status} - {message}", response=httpx2.Response(status, request=_O_REQ),
               body={"message": message, "type": code, "code": code})


def a_message(text='{"decision": "include"}', stop="end_turn", category=None):
    content = [{"type": "thinking", "thinking": "", "signature": "sig"}]
    if text is not None:
        content.append({"type": "text", "text": text})
    return Message.model_validate({
        "id": "msg_01", "type": "message", "role": "assistant", "model": "claude-opus-5-5-20261101",
        "content": content, "stop_reason": stop, "stop_sequence": None,
        "stop_details": {"type": "refusal", "category": category, "explanation": "declined"} if stop == "refusal" else None,
        "usage": {"input_tokens": 1500, "output_tokens": 90, "cache_creation_input_tokens": 0,
                  "cache_read_input_tokens": 0}})


class FakeAnthropic:
    instances = []

    def __init__(self, outcomes, **kwargs):
        self.kwargs, self.outcomes, self.requests = kwargs, outcomes, []
        self.messages = SimpleNamespace(stream=self._stream, create=self._create)
        FakeAnthropic.instances.append(self)

    def _next(self):
        outcome = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome

    def _create(self, **request):
        raise AssertionError("the anthropic provider should stream (messages.stream)")

    def _stream(self, **request):
        self.requests.append(request)
        fake = self

        class Manager:
            def __enter__(self):
                message = fake._next()
                return SimpleNamespace(get_final_message=lambda: message)

            def __exit__(self, *exc):
                return False
        return Manager()


@pytest.fixture
def anth(monkeypatch):
    """Install a fake anthropic.Anthropic; anth(outcome, ...) -> the list of fake clients created."""
    FakeAnthropic.instances = []

    def _install(*outcomes):
        shared = list(outcomes)
        monkeypatch.setattr(anthropic, "Anthropic", lambda **kw: FakeAnthropic(shared, **kw))
        return FakeAnthropic.instances
    return _install


def o_completion(text='{"decision": "exclude"}', finish="stop", refusal=None, choices=True):
    return ChatCompletion.model_validate({
        "id": "chatcmpl-1", "object": "chat.completion", "created": 1, "model": "gpt-6-astra-2026-10-01",
        "choices": [{"index": 0, "finish_reason": finish,
                     "message": {"role": "assistant", "content": text, "refusal": refusal}}] if choices else [],
        "usage": {"prompt_tokens": 1400, "completion_tokens": 70, "total_tokens": 1470}})


class FakeOpenAI:
    instances = []

    def __init__(self, outcomes, **kwargs):
        self.kwargs, self.outcomes, self.requests = kwargs, outcomes, []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        FakeOpenAI.instances.append(self)

    def _create(self, **request):
        self.requests.append(request)
        outcome = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


@pytest.fixture
def oai(monkeypatch):
    FakeOpenAI.instances = []

    def _install(*outcomes):
        shared = list(outcomes)
        monkeypatch.setattr(openai, "OpenAI", lambda **kw: FakeOpenAI(shared, **kw))
        return FakeOpenAI.instances
    return _install


# =====================================================================================================================
# Arguments: the stage whitelist and other programming errors
# =====================================================================================================================
@pytest.mark.parametrize("stage", ["search", "merge", "quality_check", "", None, "FULLTEXT_SCREENING", "extraction "])
def test_only_the_ai_stages_are_allowed(stage, log):
    with pytest.raises(ValueError, match="AI may only be called for the stages"):
        call(stage=stage, log_path=log)
    assert not log.exists()


@pytest.mark.parametrize("stage", lc.AI_STAGES)
def test_every_ai_stage_works(stage, log):
    assert call(stage=stage, log_path=log).ok
    assert lines(log)[0]["stage"] == stage


def test_ai_stages_are_exactly_the_three_of_the_contract():
    assert lc.AI_STAGES == ("tiab_screening", "fulltext_screening", "extraction")


@pytest.mark.parametrize("change, error", [
    ({"purpose": "retry"}, ValueError), ({"paper_id": ""}, ValueError), ({"paper_id": None}, ValueError),
    ({"images": ["not bytes"]}, TypeError), ({"system": None}, TypeError), ({"mock_reply": None}, ValueError)])
def test_programming_errors_raise(change, error, log):
    with pytest.raises(error):
        call(log_path=log, **change)
    assert not log.exists()


def test_unknown_provider_and_missing_settings_raise(log):
    with pytest.raises(ValueError, match="Unknown provider 'gemini'"):
        call(reviewer(provider="gemini"), log_path=log)
    with pytest.raises(ValueError, match="needs a region"):
        call(reviewer(provider="bedrock", region=""), log_path=log)
    bad = reviewer()
    del bad["max_tokens"]
    with pytest.raises(ValueError, match="max_tokens"):
        call(bad, log_path=log)
    with pytest.raises(TypeError):
        lc.call_model(["not", "a", "dict"], SYSTEM, USER, stage="extraction", paper_id="R1", log_path=log)


def test_settings_are_read_from_config():
    # the autouse fixture replaces _ai_settings; the real function reads [ai_calls]
    assert REAL_AI_SETTINGS() == review_settings.section("ai_calls")


# =====================================================================================================================
# Mock provider
# =====================================================================================================================
def test_mock_call_returns_the_reply(log):
    t0 = time.monotonic()
    r = call(log_path=log, mock_reply=lambda: '{"decision": "exclude"}')
    assert r.ok and r.text == '{"decision": "exclude"}' and r.error == ""
    assert (r.provider, r.model, r.model_reported, r.stop_reason) == ("mock", "mock-A", "mock-A", "end_turn")
    assert r.attempts == 1 and r.output_tokens == len(r.text) // 4
    assert r.input_tokens == (len(SYSTEM) + len(USER)) // 4
    assert time.monotonic() - t0 >= lc.MOCK_LATENCY_S * 0.9 and r.latency_s >= lc.MOCK_LATENCY_S * 0.9
    assert r.started_at <= r.finished_at and r.started_at.endswith("+00:00")
    assert set(r.to_dict()) == {f for f in lc.CallResult.__dataclass_fields__}


def test_mock_reply_must_return_text(log):
    with pytest.raises(TypeError, match="must return a text"):
        call(log_path=log, mock_reply=lambda: {"decision": "include"})


def test_mock_malformed_every_attempt(monkeypatch, log):
    monkeypatch.setenv("MOCK_FAILURES", "R00001:A:malformed")
    for purpose in ("initial", "format_retry"):
        r = call(log_path=log, purpose=purpose)
        assert r.ok and r.text == lc.MOCK_MALFORMED_TEXT == "Sorry, here is my answer: {not json"
        with pytest.raises(ValueError):
            ai_output.extract_json(r.text)


def test_mock_malformed_once(monkeypatch, log):
    monkeypatch.setenv("MOCK_FAILURES", "R00001:A:malformed_once")
    assert call(log_path=log, purpose="initial").text == lc.MOCK_MALFORMED_TEXT
    assert call(log_path=log, purpose="format_retry").text == '{"decision": "include"}'


def test_mock_api_error_is_retried_without_waiting(monkeypatch, log, sleeps):
    monkeypatch.setenv("MOCK_FAILURES", "R00001:A:api_error")
    replies = []
    r = call(log_path=log, mock_reply=lambda: replies.append(1) or "x")
    assert not r.ok and r.text == "" and r.attempts == SETTINGS["api_retries"] + 1
    assert r.error == f"temporary API error, gave up after 4 attempts: {lc.MOCK_API_ERROR}"
    assert sleeps == [] and replies == []
    logged = lines(log)
    assert [l["attempt"] for l in logged] == [1, 2, 3, 4] and not any(l["ok"] for l in logged)
    assert all(l["error"] == lc.MOCK_API_ERROR for l in logged)


def test_mock_api_error_with_no_retries(monkeypatch, log):
    monkeypatch.setattr(lc, "_ai_settings", lambda: {**SETTINGS, "api_retries": 0})
    monkeypatch.setenv("MOCK_FAILURES", "R00001:A:api_error")
    r = call(log_path=log)
    assert not r.ok and r.attempts == 1 and "gave up after 1 attempt:" in r.error


def test_mock_refusal(monkeypatch, log):
    monkeypatch.setenv("MOCK_FAILURES", "R00001:A:refusal")
    replies = []
    r = call(log_path=log, mock_reply=lambda: replies.append(1) or "x")
    assert not r.ok and r.error == "the model refused to answer (simulated)" and r.stop_reason == "refusal"
    assert r.attempts == 1 and r.text == "" and replies == []
    assert lines(log)[0]["stop_reason"] == "refusal"


def test_mock_failure_applies_to_one_paper_and_one_reviewer_only(monkeypatch, log):
    monkeypatch.setenv("MOCK_FAILURES", "R00002:B:refusal; R00003:A:api_error")
    assert call(reviewer(name="A"), log_path=log, paper_id="R00002").ok
    assert not call(reviewer(name="B"), log_path=log, paper_id="R00002").ok
    assert call(reviewer(name="B"), log_path=log, paper_id="R00003").ok
    assert call(reviewer(name="A"), log_path=log, paper_id="R00001").ok


def test_mock_failures_from_config_unless_the_environment_sets_them(monkeypatch, log):
    real_section = review_settings.section
    monkeypatch.setattr(lc.review_settings, "section",
                        lambda name, *a: {"mock_failures": "R00001:A:refusal"} if name == "mock" else real_section(name, *a))
    assert call(log_path=log).error == lc.MOCK_REFUSAL_ERROR          # from [mock] mock_failures
    monkeypatch.setenv("MOCK_FAILURES", "")                           # set (even empty) -> replaces the config value
    assert call(log_path=log).ok
    monkeypatch.setenv("MOCK_FAILURES", "R00001:A:malformed")
    assert call(log_path=log).text == lc.MOCK_MALFORMED_TEXT


def test_parse_mock_failures():
    assert lc.parse_mock_failures("") == {} and lc.parse_mock_failures(" ; ;") == {}
    assert lc.parse_mock_failures(" R1:A:malformed ;R2 : B : api_error;R1:A:malformed") == {
        ("R1", "A"): "malformed", ("R2", "B"): "api_error"}
    assert lc.parse_mock_failures("10.1/x:y:A:refusal") == {("10.1/x:y", "A"): "refusal"}   # ':' inside an ID
    for bad, message in [("R1:A", "should look like"), ("R1:C:malformed", "reviewer must be"),
                         ("R1:A:crash", "kind must be"), ("R1:A:malformed; R1:A:refusal", "two different kinds"),
                         (":A:refusal", "should look like")]:
        with pytest.raises(ValueError, match=message):
            lc.parse_mock_failures(bad)


def test_mock_failure_kinds_are_the_documented_ones():
    assert lc.MOCK_FAILURE_KINDS == ("malformed", "malformed_once", "api_error", "refusal")


def test_mock_images_are_counted(log):
    call(log_path=log, images=[PNG, bytearray(PNG)])
    assert lines(log)[0]["n_images"] == 2


# =====================================================================================================================
# Logging: one line per attempt, nothing secret, thread-safe
# =====================================================================================================================
def test_log_line_has_exactly_the_contract_fields(log):
    call(log_path=log, paper_id="R00042", stage="extraction", purpose="format_retry", images=[PNG])
    (line,) = lines(log)
    assert tuple(line) == lc.LOG_FIELDS
    assert set(line) == {"time_start", "time_end", "stage", "reviewer", "paper_id", "provider", "model", "purpose",
                         "attempt", "ok", "error", "input_tokens", "output_tokens", "latency_s", "stop_reason",
                         "prompt_sha256", "n_images", "cache_read_tokens", "cache_write_tokens"}
    assert (line["stage"], line["reviewer"], line["paper_id"], line["provider"], line["model"], line["purpose"]) == (
        "extraction", "A", "R00042", "mock", "mock-A", "format_retry")
    assert line["attempt"] == 1 and line["ok"] is True and line["error"] == "" and line["n_images"] == 1
    assert line["prompt_sha256"] == review_settings.prompt_sha256(SYSTEM, USER)
    assert line["time_start"] <= line["time_end"] and line["latency_s"] >= 0


def test_log_appends_and_creates_the_folder(tmp_path):
    log = tmp_path / "a" / "b" / "api.jsonl"
    call(log_path=log)
    call(log_path=log, paper_id="R00002")
    assert [l["paper_id"] for l in lines(log)] == ["R00001", "R00002"]


def test_default_log_path_is_the_run_api_log(monkeypatch, tmp_path):
    target = tmp_path / "default" / "api_calls.jsonl"
    monkeypatch.setattr(lc.review_settings, "run_paths", lambda out_root=None: SimpleNamespace(api_log=target))
    call()
    assert len(lines(target)) == 1


def test_identical_prompts_have_identical_fingerprints(log):
    call(reviewer(name="A"), log_path=log)
    call(reviewer(name="B"), log_path=log)
    call(reviewer(name="B"), log_path=log, user=USER + " changed")
    a, b, c = lines(log)
    assert a["prompt_sha256"] == b["prompt_sha256"] != c["prompt_sha256"]


def test_no_prompt_text_or_key_in_log_or_result(monkeypatch, log, anth, sleeps):
    monkeypatch.setenv("TEST_LLM_KEY_A", KEY)
    echo = (f"Invalid request. headers: {{'x-api-key': '{KEY}', 'authorization': 'Bearer {KEY}'}} "
            f"body: {USER[:120]}")
    anth(a_error(anthropic.AuthenticationError, 401, "authentication_error", echo))
    bad = call(reviewer(provider="anthropic"), log_path=log)
    good = call(log_path=log)
    text = log.read_text(encoding="utf-8") + repr(bad) + repr(good) + json.dumps(bad.to_dict())
    assert not bad.ok and "AuthenticationError (HTTP 401)" in bad.error
    for secret in (KEY, "TESTKEY", "SYSTEM-PROMPT-MARKER", "USER-PROMPT", "hyperspectral", "convolutional"):
        assert secret not in text, secret
    assert "TEST_LLM_KEY_A" not in log.read_text(encoding="utf-8")   # not even the variable name is needed in the log


def test_logging_is_thread_safe(monkeypatch, log):
    monkeypatch.setattr(lc, "MOCK_LATENCY_S", 0.001)
    monkeypatch.setenv("MOCK_FAILURES", "P003:A:api_error")
    n_threads, per_thread = 8, 30
    errors = []

    def work(t):
        try:
            for i in range(per_thread):
                rev = reviewer(name="AB"[t % 2])
                call(rev, log_path=log, paper_id=f"P{t * per_thread + i:03d}", mock_reply=lambda: "x" * 500)
        except Exception as e:   # pragma: no cover - reported below
            errors.append(e)
    threads = [threading.Thread(target=work, args=(t,)) for t in range(n_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    logged = lines(log)   # every line is complete JSON
    assert len(logged) == n_threads * per_thread + SETTINGS["api_retries"]   # P003 (thread 0, reviewer A) has 4 lines
    assert {l["paper_id"] for l in logged} == {f"P{k:03d}" for k in range(n_threads * per_thread)}


def test_mock_calls_run_in_parallel(monkeypatch, log):
    monkeypatch.setattr(lc, "MOCK_LATENCY_S", 0.2)
    threads = [threading.Thread(target=call, kwargs={"log_path": log, "paper_id": f"P{i}"}) for i in range(10)]
    t0 = time.monotonic()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert time.monotonic() - t0 < 1.5   # one after the other would take 2 s
    assert len(lines(log)) == 10


def test_count_calls(monkeypatch, log, tmp_path):
    assert list(lc.count_calls(tmp_path / "none.jsonl").columns) == [
        "stage", "reviewer", "provider", "ok", "calls", "papers", "input_tokens", "output_tokens"]
    assert lc.count_calls(tmp_path / "none.jsonl").empty
    monkeypatch.setenv("MOCK_FAILURES", "R2:B:api_error")
    for pid in ("R1", "R2", "R3"):
        call(reviewer(name="A"), log_path=log, paper_id=pid)
        call(reviewer(name="B"), log_path=log, paper_id=pid)
    call(reviewer(name="A"), log_path=log, paper_id="R1", stage="extraction")
    with open(log, "a", encoding="utf-8") as f:
        f.write('{"broken line\n\n')
    df = lc.count_calls(log)
    rows = {(r.stage, r.reviewer, r.ok): (r.calls, r.papers) for r in df.itertuples()}
    assert rows == {("extraction", "A", True): (1, 1), ("fulltext_screening", "A", True): (3, 3),
                    ("fulltext_screening", "B", True): (2, 2), ("fulltext_screening", "B", False): (4, 1)}
    assert df["ok"].dtype == bool and (df["provider"] == "mock").all()
    assert len(lc.read_call_log(log)) == 10


# =====================================================================================================================
# Bedrock (boto3, machine credentials)
# =====================================================================================================================
def test_bedrock_request_shape_and_answer(log, bedrock):
    fake = bedrock(converse_answer(text='```json\n{"decision": "include"}\n```'))
    rev = reviewer(provider="bedrock", model="us.anthropic.claude-opus-5-5",
                   extra_request_fields={"output_config": {"effort": "medium"}})
    r = call(rev, log_path=log, images=[PNG, PNG + b"2"])
    (req,) = fake.requests
    assert req["modelId"] == "us.anthropic.claude-opus-5-5"
    assert req["system"] == [{"text": SYSTEM}]
    assert req["messages"] == [{"role": "user", "content": [
        {"image": {"format": "png", "source": {"bytes": PNG}}},
        {"image": {"format": "png", "source": {"bytes": PNG + b"2"}}}, {"text": USER}]}]
    assert req["inferenceConfig"] == {"maxTokens": 1000}                       # no temperature unless set
    assert req["additionalModelRequestFields"] == {"output_config": {"effort": "medium"}}
    assert r.ok and r.text == '```json\n{"decision": "include"}\n```'          # the stage strips the fences
    assert ai_output.extract_json(r.text) == {"decision": "include"}
    assert (r.input_tokens, r.output_tokens, r.stop_reason, r.model_reported) == (1200, 80, "end_turn", "")


def test_bedrock_optional_fields(log, bedrock):
    fake = bedrock(converse_answer())
    call(reviewer(provider="bedrock", temperature=0.0), log_path=log, system="")
    req = fake.requests[0]
    assert req["inferenceConfig"] == {"maxTokens": 1000, "temperature": 0.0}
    assert "system" not in req and "additionalModelRequestFields" not in req


def test_bedrock_text_is_joined_and_reasoning_skipped(log, bedrock):
    answer = converse_answer(text="{\"a\": ")
    answer["output"]["message"]["content"].append({"text": "1}"})
    answer["output"]["message"]["content"].append({"reasoningContent": {"reasoningText": {"text": "NOT THIS"}}})
    bedrock(answer)
    assert call(reviewer(provider="bedrock"), log_path=log).text == '{"a": 1}'


def test_bedrock_throttling_then_success(log, bedrock, sleeps):
    fake = bedrock(aws_error("ThrottlingException", 429, "Too many requests, please wait before trying again."),
                   converse_answer())
    r = call(reviewer(provider="bedrock"), log_path=log)
    assert r.ok and r.attempts == 2 and sleeps == [10] and len(fake.requests) == 2
    first, second = lines(log)
    assert first["ok"] is False and first["error"].startswith("ThrottlingException (HTTP 429): Too many requests")
    assert second["ok"] is True and second["attempt"] == 2 and second["error"] == ""


def test_bedrock_gives_up_after_the_retries_with_doubling_waits(log, bedrock, sleeps):
    bedrock(aws_error("ServiceUnavailableException", 503, "Service is unavailable"))
    r = call(reviewer(provider="bedrock"), log_path=log)
    assert not r.ok and r.attempts == 4 and sleeps == [10, 20, 40]
    assert r.error == ("temporary API error, gave up after 4 attempts: "
                       "ServiceUnavailableException (HTTP 503): Service is unavailable")
    assert r.text == "" and r.input_tokens is None and len(lines(log)) == 4


def test_retry_wait_setting_is_used(monkeypatch, log, bedrock, sleeps):
    monkeypatch.setattr(lc, "_ai_settings", lambda: {**SETTINGS, "api_retries": 2, "retry_wait_seconds": 1.5})
    bedrock(aws_error("ThrottlingException", 429))
    assert call(reviewer(provider="bedrock"), log_path=log).attempts == 3 and sleeps == [1.5, 3.0]


def test_validation_error_is_not_retried(log, bedrock, sleeps):
    fake = bedrock(aws_error("ValidationException", 400, "The model returned the following errors: "
                                                         "temperature: Extra inputs are not permitted"))
    r = call(reviewer(provider="bedrock", temperature=0.2), log_path=log)
    assert not r.ok and r.attempts == 1 and sleeps == [] and len(fake.requests) == 1
    assert r.error == ("API error (not retried): ValidationException (HTTP 400): The model returned the following "
                       "errors: temperature: Extra inputs are not permitted")


@pytest.mark.parametrize("code, status", [("ThrottlingException", 429), ("ServiceUnavailableException", 503),
                                          ("InternalServerException", 500), ("ModelTimeoutException", 408),
                                          ("ModelNotReadyException", 429), ("ModelErrorException", 424),
                                          ("SomethingNew", 502)])
def test_temporary_bedrock_errors_are_retried(code, status, log, bedrock, sleeps):
    bedrock(aws_error(code, status), converse_answer())
    r = call(reviewer(provider="bedrock"), log_path=log)
    assert r.ok and r.attempts == 2


@pytest.mark.parametrize("code, status", [("ValidationException", 400), ("AccessDeniedException", 403),
                                          ("ResourceNotFoundException", 404), ("UnrecognizedClientException", 403),
                                          ("ExpiredTokenException", 400)])
def test_permanent_bedrock_errors_are_not_retried(code, status, log, bedrock, sleeps):
    bedrock(aws_error(code, status), converse_answer())
    r = call(reviewer(provider="bedrock"), log_path=log)
    assert not r.ok and r.attempts == 1 and sleeps == [] and code in r.error


@pytest.mark.parametrize("exc", [ReadTimeoutError(endpoint_url="https://bedrock-runtime.us-west-2.amazonaws.com"),
                                 EndpointConnectionError(endpoint_url="https://bedrock-runtime.us-west-2.amazonaws.com"),
                                 ConnectionClosedError(endpoint_url="https://bedrock-runtime.us-west-2.amazonaws.com"),
                                 TimeoutError("timed out"), ConnectionResetError("reset by peer")])
def test_connection_problems_are_retried(exc, log, bedrock, sleeps):
    bedrock(exc, converse_answer())
    r = call(reviewer(provider="bedrock"), log_path=log)
    assert r.ok and r.attempts == 2 and sleeps == [10]
    assert lines(log)[0]["error"].startswith(("the request timed out", "connection problem"))


def test_missing_aws_credentials_are_not_retried(log, bedrock, sleeps):
    bedrock(NoCredentialsError())
    r = call(reviewer(provider="bedrock"), log_path=log)
    assert not r.ok and r.attempts == 1 and "no usable AWS credentials" in r.error


def test_unexpected_library_error_does_not_stop_the_run(log, bedrock, sleeps):
    bedrock(RuntimeError("something odd"))
    r = call(reviewer(provider="bedrock"), log_path=log)
    assert not r.ok and r.attempts == 1 and "RuntimeError: something odd" in r.error


def test_max_tokens_is_ok_but_marked(log, bedrock):
    bedrock(converse_answer(text='{"decision": "incl', stop="max_tokens"))
    r = call(reviewer(provider="bedrock"), log_path=log)
    assert r.ok and r.stop_reason == "max_tokens" and r.text == '{"decision": "incl'


@pytest.mark.parametrize("text, stop, message", [
    ("", "end_turn", "the model returned an empty answer (stop reason: end_turn)"),
    ("  \n ", "end_turn", "empty answer"),
    (None, "max_tokens", "token limit (max_tokens = 1000) was used up before any answer text"),
    ("partial", "content_filtered", "content filter blocked the answer"),
    ("partial", "guardrail_intervened", "guardrail blocked the answer"),
    ("", "model_context_window_exceeded", "longer than the model's context window"),
    ("I can't help with that.", "refusal", "the model refused to answer (stop reason: refusal)")])
def test_unusable_answers_are_not_ok_and_not_retried(text, stop, message, log, bedrock, sleeps):
    fake = bedrock(converse_answer(text=text, stop=stop))
    r = call(reviewer(provider="bedrock"), log_path=log)
    assert not r.ok and message in r.error and r.text == "" and r.stop_reason == stop
    assert r.attempts == 1 and len(fake.requests) == 1 and sleeps == []
    assert r.input_tokens == 1200   # the tokens were used (and billed) all the same


def test_boto3_client_settings(monkeypatch):
    import boto3
    monkeypatch.delenv("AWS_PROFILE", raising=False)          # a profile named on the machine must not matter here
    monkeypatch.setenv("AWS_ACCESS_KEY_ID", "AKIDTESTONLY")     # so boto3 does not look for the machine's credentials
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "test-only")
    client = lc._make_bedrock_client("us-west-2", None, 900)
    cfg = client.meta.config
    assert client.meta.region_name == "us-west-2" and client.meta.service_model.service_name == "bedrock-runtime"
    assert cfg.read_timeout == 900 and cfg.connect_timeout == lc.CONNECT_TIMEOUT_S == 30
    assert cfg.retries["total_max_attempts"] == 1   # boto3 never retries by itself
    made = []
    monkeypatch.setattr(boto3, "client", lambda *a, **kw: made.append((a, kw)) or FakeBedrock(converse_answer()))
    lc._make_bedrock_client("eu-central-1", None, 42)
    (args, kw), = made
    assert args == ("bedrock-runtime",) and kw["region_name"] == "eu-central-1" and kw["config"].read_timeout == 42


def test_bedrock_client_is_created_once_across_threads(monkeypatch, log):
    made = []

    def slow_factory(region, key, timeout):
        time.sleep(0.05)
        made.append(region)
        return FakeBedrock(converse_answer())
    monkeypatch.setattr(lc, "_make_bedrock_client", slow_factory)
    results = []
    threads = [threading.Thread(target=lambda: results.append(call(reviewer(provider="bedrock"), log_path=log)))
               for _ in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert made == ["us-west-2"] and len(results) == 12 and all(r.ok for r in results)


# =====================================================================================================================
# Bedrock with a Bedrock API key (HTTPS, bearer token, standard library)
# =====================================================================================================================
def event_frame(headers, payload):
    """One AWS event-stream message (prelude, string headers, payload, CRC32s), as Bedrock sends them."""
    import binascii
    import struct
    head = b"".join(bytes([len(k)]) + k.encode() + b"\x07" + struct.pack(">H", len(v)) + v.encode()
                    for k, v in headers.items())
    total = 12 + len(head) + len(payload) + 4
    prelude = struct.pack(">II", total, len(head))
    prelude += struct.pack(">I", binascii.crc32(prelude))
    body = prelude + head + payload
    return body + struct.pack(">I", binascii.crc32(body))


def event_stream(answer):
    """A Converse answer (converse_answer()) as the event stream of /converse-stream: messageStart, one delta per
    text block (reasoning blocks are sent as reasoning deltas), messageStop and metadata."""
    ev = lambda kind, body: event_frame({":event-type": kind, ":content-type": "application/json",   # noqa: E731
                                         ":message-type": "event"}, json.dumps(body).encode())
    out = [ev("messageStart", {"role": "assistant"})]
    for i, block in enumerate(answer["output"]["message"]["content"]):
        if "text" in block:
            out.append(ev("contentBlockDelta", {"contentBlockIndex": i, "delta": {"text": block["text"]}}))
        else:
            out.append(ev("contentBlockDelta", {"contentBlockIndex": i,
                                                "delta": {"reasoningContent": {"text": "thinking"}}}))
        out.append(ev("contentBlockStop", {"contentBlockIndex": i}))
    out.append(ev("messageStop", {"stopReason": answer["stopReason"]}))
    out.append(ev("metadata", {"usage": answer["usage"], "metrics": answer.get("metrics", {})}))
    return b"".join(out)


class FakeHTTPResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False


def http_error(url, status, code, message, extra=""):
    headers = {"x-amzn-ErrorType": f"{code}:http://internal.amazon.com/coral/com.amazon.bedrock/"} if code else {}
    body = json.dumps({"message": message + extra}).encode()
    return urllib.error.HTTPError(url, status, "error", headers, io.BytesIO(body))


@pytest.fixture
def https(monkeypatch):
    """Replace urllib.request.urlopen; https(outcome, ...) -> list of (Request, timeout) sent."""
    sent = []

    def _install(*outcomes):
        queue = list(outcomes)

        def fake_urlopen(req, timeout=None):
            sent.append((req, timeout))
            outcome = queue.pop(0) if len(queue) > 1 else queue[0]
            if callable(outcome) and not isinstance(outcome, (dict, bytes)):
                outcome = outcome(req.full_url)
            if isinstance(outcome, BaseException):
                raise outcome
            if isinstance(outcome, bytes):
                return FakeHTTPResponse(outcome)
            stream = req.full_url.endswith("/converse-stream")   # answers are streamed; /converse gets plain JSON
            return FakeHTTPResponse(event_stream(outcome) if stream else json.dumps(outcome).encode())
        monkeypatch.setattr(lc.urllib.request, "urlopen", fake_urlopen)
        return sent
    return _install


def test_bearer_request_url_headers_and_body(monkeypatch, log, https):
    monkeypatch.setenv("TEST_LLM_KEY_B", BEDROCK_KEY)
    sent = https(converse_answer(text='{"decision": "unsure"}', reasoning=False))
    rev = reviewer(provider="bedrock", name="B", model="global.openai.gpt-6-astra",
                   extra_request_fields={"reasoning": {"effort": "medium"}})
    r = call(rev, log_path=log, images=[PNG])
    (req, timeout), = sent
    assert req.full_url == ("https://bedrock-runtime.us-west-2.amazonaws.com/model/global.openai.gpt-6-astra/"
                            "converse-stream")
    assert req.get_method() == "POST" and timeout == SETTINGS["request_timeout_seconds"]
    headers = {k.lower(): v for k, v in req.header_items()}
    assert headers["authorization"] == f"Bearer {BEDROCK_KEY}" and headers["content-type"] == "application/json"
    body = json.loads(req.data)
    assert "modelId" not in body and body["system"] == [{"text": SYSTEM}]
    image, text = body["messages"][0]["content"]
    assert base64.b64decode(image["image"]["source"]["bytes"]) == PNG and image["image"]["format"] == "png"
    assert text == {"text": USER} and body["messages"][0]["role"] == "user"
    assert body["inferenceConfig"] == {"maxTokens": 1000}
    assert body["additionalModelRequestFields"] == {"reasoning": {"effort": "medium"}}
    assert r.ok and r.text == '{"decision": "unsure"}' and r.output_tokens == 80
    assert BEDROCK_KEY not in log.read_text(encoding="utf-8") and BEDROCK_KEY not in repr(r)


def test_bearer_model_id_is_url_quoted(monkeypatch, log, https):
    monkeypatch.setenv("TEST_LLM_KEY_A", BEDROCK_KEY)
    sent = https(converse_answer())
    arn = "arn:aws:bedrock:us-west-2:123456789012:inference-profile/us.anthropic.claude-opus-5-5"
    call(reviewer(provider="bedrock", model=arn), log_path=log)
    assert sent[0][0].full_url == ("https://bedrock-runtime.us-west-2.amazonaws.com/model/arn%3Aaws%3Abedrock%3A"
                                   "us-west-2%3A123456789012%3Ainference-profile%2Fus.anthropic.claude-opus-5-5/"
                                   "converse-stream")


def test_bearer_throttling_then_success(monkeypatch, log, https, sleeps):
    monkeypatch.setenv("TEST_LLM_KEY_A", BEDROCK_KEY)
    sent = https(lambda url: http_error(url, 429, "ThrottlingException", "Too many tokens"), converse_answer())
    r = call(reviewer(provider="bedrock"), log_path=log)
    assert r.ok and r.attempts == 2 and sleeps == [10] and len(sent) == 2
    assert lines(log)[0]["error"] == "ThrottlingException (HTTP 429): Too many tokens"


def test_bearer_validation_error_and_key_echo(monkeypatch, log, https, sleeps):
    monkeypatch.setenv("TEST_LLM_KEY_A", BEDROCK_KEY)
    https(lambda url: http_error(url, 400, "ValidationException", "temperature is not supported",
                                 extra=f" (request header Authorization: Bearer {BEDROCK_KEY})"))
    r = call(reviewer(provider="bedrock", temperature=0.5), log_path=log)
    assert not r.ok and r.attempts == 1 and sleeps == []
    assert r.error.startswith("API error (not retried): ValidationException (HTTP 400): temperature is not supported")
    assert BEDROCK_KEY not in r.error and BEDROCK_KEY not in log.read_text(encoding="utf-8")


def test_bearer_error_without_type_header(monkeypatch, log, https, sleeps):
    monkeypatch.setenv("TEST_LLM_KEY_A", BEDROCK_KEY)
    https(lambda url: http_error(url, 503, "", "busy"), converse_answer())
    assert call(reviewer(provider="bedrock"), log_path=log).attempts == 2
    https(lambda url: http_error(url, 403, "", "Authentication failed"))
    r = call(reviewer(provider="bedrock"), log_path=log)
    assert not r.ok and r.attempts == 1 and "HTTP 403" in r.error and "Authentication failed" in r.error


@pytest.mark.parametrize("exc", [urllib.error.URLError(socket.timeout("timed out")),
                                 urllib.error.URLError(ConnectionRefusedError("refused")), TimeoutError("read timed out")])
def test_bearer_network_problems_are_retried(exc, monkeypatch, log, https, sleeps):
    monkeypatch.setenv("TEST_LLM_KEY_A", BEDROCK_KEY)
    https(exc, converse_answer())
    assert call(reviewer(provider="bedrock"), log_path=log).attempts == 2


def test_bearer_unreadable_answer_is_temporary(monkeypatch, log, https, sleeps):
    monkeypatch.setenv("TEST_LLM_KEY_A", BEDROCK_KEY)
    https(b"<html>gateway</html>", converse_answer())
    r = call(reviewer(provider="bedrock"), log_path=log)
    assert r.ok and r.attempts == 2 and "could not be read" in lines(log)[0]["error"]


def test_blank_key_means_machine_credentials(monkeypatch, log, bedrock):
    fake = bedrock(converse_answer())
    monkeypatch.setenv("TEST_LLM_KEY_A", "   ")             # blank = not set -> machine credentials (boto3)
    assert call(reviewer(provider="bedrock"), log_path=log).ok and len(fake.requests) == 1


def test_a_key_means_the_https_client():
    client = lc._make_bedrock_client("us-west-2", BEDROCK_KEY, 900)
    assert isinstance(client, lc.BedrockKeyClient) and BEDROCK_KEY not in repr(client)
    assert client.timeout == 900 and client.region == "us-west-2"


def test_clients_are_cached_per_key(monkeypatch, log, https):
    https(converse_answer())
    monkeypatch.setenv("TEST_LLM_KEY_A", BEDROCK_KEY)
    monkeypatch.setenv("TEST_LLM_KEY_B", BEDROCK_KEY + "OTHER")
    call(reviewer(provider="bedrock", name="A"), log_path=log)
    call(reviewer(provider="bedrock", name="A"), log_path=log)
    call(reviewer(provider="bedrock", name="B"), log_path=log)
    clients = [c for c in lc._CLIENTS.values() if isinstance(c, lc.BedrockKeyClient)]
    assert len(clients) == 2   # one per key: reviewer B never uses reviewer A's key
    for key in lc._CLIENTS:
        assert BEDROCK_KEY not in repr(key)


# =====================================================================================================================
# Anthropic API (official SDK, faked)
# =====================================================================================================================
def test_anthropic_request_and_answer(monkeypatch, log, anth):
    monkeypatch.setenv("TEST_LLM_KEY_A", KEY)
    clients = anth(a_message(text='{"decision": "include"}'))
    rev = reviewer(provider="anthropic", model="claude-opus-5-5", extra_request_fields={"output_config": {"effort": "medium"}})
    r = call(rev, log_path=log, images=[PNG])
    (client,) = clients
    assert client.kwargs == {"api_key": KEY, "max_retries": 0, "timeout": 900}
    (req,) = client.requests
    assert req["model"] == "claude-opus-5-5" and req["max_tokens"] == 1000 and req["system"] == SYSTEM
    image, text = req["messages"][0]["content"]
    assert image == {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                                 "data": base64.b64encode(PNG).decode()}}
    assert text == {"type": "text", "text": USER}
    assert req["extra_body"] == {"output_config": {"effort": "medium"}} and "temperature" not in req
    assert r.ok and r.text == '{"decision": "include"}' and r.model_reported == "claude-opus-5-5-20261101"
    assert (r.input_tokens, r.output_tokens, r.stop_reason) == (1500, 90, "end_turn")


def test_anthropic_temperature_goes_into_the_body(monkeypatch, log, anth):
    monkeypatch.setenv("TEST_LLM_KEY_A", KEY)
    clients = anth(a_message())
    call(reviewer(provider="anthropic", temperature=0.0), log_path=log, system="")
    req = clients[0].requests[0]
    assert req["extra_body"] == {"temperature": 0.0} and "system" not in req


def test_anthropic_rate_limit_then_success(monkeypatch, log, anth, sleeps):
    monkeypatch.setenv("TEST_LLM_KEY_A", KEY)
    anth(a_error(anthropic.RateLimitError, 429, "rate_limit_error", "Number of request tokens has exceeded your "
                                                                     "per-minute rate limit"), a_message())
    r = call(reviewer(provider="anthropic"), log_path=log)
    assert r.ok and r.attempts == 2 and sleeps == [10]
    assert lines(log)[0]["error"].startswith("RateLimitError (HTTP 429): Number of request tokens")


@pytest.mark.parametrize("exc, retried", [
    (a_error(anthropic.InternalServerError, 500, "api_error", "Internal server error"), True),
    (a_error(anthropic.OverloadedError, 529, "overloaded_error", "Overloaded"), True),
    (a_error(anthropic.APIStatusError, 200, "overloaded_error", "Overloaded"), True),   # error inside a streamed answer
    (a_error(anthropic.RequestTimeoutError, 408, "timeout_error", "Request timeout"), True),
    (anthropic.APIConnectionError(request=_A_REQ), True),
    (anthropic.APITimeoutError(request=_A_REQ), True),
    (a_error(anthropic.AuthenticationError, 401, "authentication_error", "invalid x-api-key"), False),
    (a_error(anthropic.PermissionDeniedError, 403, "permission_error", "no access"), False),
    (a_error(anthropic.BadRequestError, 400, "invalid_request_error", "temperature: not supported"), False),
    (a_error(anthropic.NotFoundError, 404, "not_found_error", "model: claude-x"), False)])
def test_anthropic_error_classification(exc, retried, monkeypatch, log, anth, sleeps):
    monkeypatch.setenv("TEST_LLM_KEY_A", KEY)
    anth(exc, a_message())
    r = call(reviewer(provider="anthropic"), log_path=log)
    assert r.ok is retried and r.attempts == (2 if retried else 1)
    if not retried:
        assert r.error.startswith(f"API error (not retried): {type(exc).__name__}")


def test_anthropic_refusal(monkeypatch, log, anth, sleeps):
    monkeypatch.setenv("TEST_LLM_KEY_A", KEY)
    anth(a_message(text="", stop="refusal", category="bio"))
    r = call(reviewer(provider="anthropic"), log_path=log)
    assert not r.ok and r.error == "the model refused to answer (category: bio)" and r.attempts == 1
    assert r.stop_reason == "refusal" and r.text == ""


def test_anthropic_max_tokens_and_empty(monkeypatch, log, anth):
    monkeypatch.setenv("TEST_LLM_KEY_A", KEY)
    anth(a_message(text='{"decision": ', stop="max_tokens"))
    r = call(reviewer(provider="anthropic"), log_path=log)
    assert r.ok and r.stop_reason == "max_tokens"
    lc.clear_clients()
    anth(a_message(text=None, stop="max_tokens"))
    assert "token limit" in call(reviewer(provider="anthropic"), log_path=log).error


def test_anthropic_without_key(log, anth):
    clients = anth(a_message())
    r = call(reviewer(provider="anthropic"), log_path=log)
    assert not r.ok and r.attempts == 1 and clients == []
    assert "TEST_LLM_KEY_A is empty" in r.error and ".env" in r.error


# =====================================================================================================================
# OpenAI API (official SDK, faked)
# =====================================================================================================================
def test_openai_request_and_answer(monkeypatch, log, oai):
    monkeypatch.setenv("TEST_LLM_KEY_B", "sk-proj-TESTKEY0123456789")
    clients = oai(o_completion())
    rev = reviewer(provider="openai", name="B", model="gpt-6-astra", extra_request_fields={"reasoning_effort": "medium"})
    r = call(rev, log_path=log, images=[PNG])
    (client,) = clients
    assert client.kwargs == {"api_key": "sk-proj-TESTKEY0123456789", "max_retries": 0, "timeout": 900}
    (req,) = client.requests
    assert req["model"] == "gpt-6-astra" and req["max_completion_tokens"] == 1000
    system, user = req["messages"]
    assert system == {"role": "system", "content": SYSTEM}
    assert user["content"] == [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(PNG).decode()}},
                               {"type": "text", "text": USER}]
    assert req["extra_body"] == {"reasoning_effort": "medium"} and "temperature" not in req
    assert r.ok and r.text == '{"decision": "exclude"}' and r.stop_reason == "end_turn"
    assert (r.input_tokens, r.output_tokens, r.model_reported) == (1400, 70, "gpt-6-astra-2026-10-01")


@pytest.mark.parametrize("completion, ok, stop, message", [
    (o_completion(text='{"x": ', finish="length"), True, "max_tokens", ""),
    (o_completion(text="", finish="content_filter"), False, "content_filtered", "content filter"),
    (o_completion(text=None, refusal="I can't assist with that."), False, "refusal",
     "the model refused to answer: I can't assist with that."),
    (o_completion(choices=False), False, "", "empty answer")])
def test_openai_stop_reasons(completion, ok, stop, message, monkeypatch, log, oai):
    monkeypatch.setenv("TEST_LLM_KEY_B", "sk-proj-TESTKEY0123456789")
    oai(completion)
    r = call(reviewer(provider="openai", name="B"), log_path=log)
    assert r.ok is ok and r.stop_reason == stop and message in r.error and r.attempts == 1


@pytest.mark.parametrize("exc, retried", [
    (o_error(openai.RateLimitError, 429, "Rate limit reached for requests", code="rate_limit_exceeded"), True),
    (o_error(openai.RateLimitError, 429, "You exceeded your current quota", code="insufficient_quota"), False),
    (o_error(openai.InternalServerError, 500, "The server had an error"), True),
    (openai.APITimeoutError(request=_O_REQ), True),
    (openai.APIConnectionError(request=_O_REQ), True),
    (o_error(openai.BadRequestError, 400, "Unsupported parameter: 'temperature'"), False),
    (o_error(openai.AuthenticationError, 401, "Incorrect API key provided: sk-proj-****6789"), False)])
def test_openai_error_classification(exc, retried, monkeypatch, log, oai, sleeps):
    monkeypatch.setenv("TEST_LLM_KEY_B", "sk-proj-TESTKEY0123456789")
    oai(exc, o_completion())
    r = call(reviewer(provider="openai", name="B"), log_path=log)
    assert r.ok is retried and r.attempts == (2 if retried else 1)
    assert sleeps == ([10] if retried else [])


def test_openai_without_key(log, oai):
    clients = oai(o_completion())
    r = call(reviewer(provider="openai", name="B"), log_path=log)
    assert not r.ok and clients == [] and "TEST_LLM_KEY_B is empty" in r.error


# =====================================================================================================================
# Scrubbing error messages
# =====================================================================================================================
@pytest.mark.parametrize("secret", ["Bearer abcdefghijklmnop.qrstuv-123", "sk-ant-api03-abcdefghijklmnop",
                                    "sk-proj-abcdefghijklmnop", BEDROCK_KEY, "bedrock-api-key-YmVkcm9jay5hbWF6b25hd3MuY29t",
                                    "AKIAIOSFODNN7EXAMPLE", "x-api-key: zzzzzzzzzzzzzzzz", "api_key='qqqqqqqqqqqq'"])
def test_scrub_removes_things_that_look_like_keys(secret):
    out = lc.scrub(f"request failed with {secret} in the headers")
    assert secret not in out and "[removed]" in out and out.startswith("request failed with")


def test_scrub_removes_the_given_key_prompt_echoes_and_cuts_long_messages():
    assert lc.scrub("the key was plainkey123", key="plainkey123") == "the key was [key removed]"
    echoed = lc.scrub(f"Bad request: could not parse {USER[20:160]} end", prompts=(SYSTEM, USER))
    assert "hyperspectral" not in echoed and "[…prompt text removed…]" in echoed and echoed.startswith("Bad request")
    assert len(lc.scrub("x" * 5000)) == lc.MAX_ERROR_CHARS
    assert lc.scrub("two\nlines\t here") == "two lines here"


# =====================================================================================================================
# Saved requests and replay (reproducibility)
# =====================================================================================================================
import hashlib  # noqa: E402
import os  # noqa: E402
import re  # noqa: E402

PNG2 = b"\x89PNG\r\n\x1a\n" + bytes(range(64, 160))
INFO = [{"pdf": "input/pdfs/R00001.pdf", "page": 3, "dpi": 110}, {"pdf": "input/pdfs/R00001.pdf", "page": 5, "dpi": 110}]


def placeholder(image, info):
    return {"sha256": hashlib.sha256(image).hexdigest(), "n_bytes": len(image), **info}


def wire(provider, received, images, infos):
    """What the fake client received, turned into the saved form independently of llm_client's own code."""
    import copy
    if provider == "bedrock":
        body = copy.deepcopy(received)
        blocks = [b for b in body["messages"][0]["content"] if "image" in b]
        for block, image, info in zip(blocks, images, infos):
            assert block["image"]["source"]["bytes"] == image
            block["image"]["source"]["bytes"] = placeholder(image, info)
    else:
        body = {k: v for k, v in copy.deepcopy(received).items() if k != "extra_body"}
        body.update(copy.deepcopy(received.get("extra_body") or {}))
        content = body["messages"][-1]["content"]
        if provider == "anthropic":
            body["stream"] = True                      # the SDK's messages.stream sends "stream": true
            blocks = [(b["source"], "data") for b in content if b["type"] == "image"]
        else:
            blocks = [(b["image_url"], "url") for b in content if b["type"] == "image_url"]
        for (holder, field), image, info in zip(blocks, images, infos):
            data = holder[field].split("base64,")[-1]
            assert base64.b64decode(data) == image
            holder[field] = placeholder(image, info)
    return json.loads(json.dumps(body))


PROVIDER_SETUP = {
    "bedrock": dict(model="us.anthropic.claude-opus-5-5", extra_request_fields={"output_config": {"effort": "medium"}}),
    "anthropic": dict(model="claude-opus-5-5", extra_request_fields={"output_config": {"effort": "medium"}}),
    "openai": dict(model="gpt-6-astra", extra_request_fields={"reasoning_effort": "medium"}, temperature=0.0),
}


@pytest.fixture
def provider_fake(monkeypatch, bedrock, anth, oai):
    """provider_fake(provider) -> (reviewer, function returning the kwargs the fake client received, in order)."""
    def _make(provider, **kw):
        rev = reviewer(provider=provider, **{**PROVIDER_SETUP[provider], **kw})
        if provider == "bedrock":
            fake = bedrock(converse_answer())
            return rev, lambda: fake.requests
        monkeypatch.setenv("TEST_LLM_KEY_A", KEY)
        if provider == "anthropic":
            clients = anth(a_message())
        else:
            clients = oai(o_completion())
        return rev, lambda: [r for c in clients for r in c.requests]
    return _make


@pytest.mark.parametrize("provider", ["bedrock", "anthropic", "openai"])
def test_saved_request_is_exactly_what_the_provider_received(provider, tmp_path, log, provider_fake):
    rev, received = provider_fake(provider)
    path = tmp_path / "requests" / "A" / "R00001.initial.json"
    r = call(rev, log_path=log, images=[PNG, PNG2], request_path=path, image_info=INFO, stage="extraction")
    assert r.ok
    doc = json.loads(path.read_text(encoding="utf-8"))
    (sent,) = received()
    assert doc["request"] == wire(provider, sent, [PNG, PNG2], INFO)
    assert doc["request"] == lc.request_for(rev, SYSTEM, USER, [PNG, PNG2], INFO)
    assert (doc["format"], doc["stage"], doc["paper_id"], doc["reviewer"], doc["purpose"]) == (
        lc.REQUEST_FORMAT, "extraction", "R00001", "A", "initial")
    assert (doc["provider"], doc["model"]) == (provider, rev["model"])
    assert doc["region"] == rev.get("region", "")
    assert doc["prompt_sha256"] == review_settings.prompt_sha256(SYSTEM, USER) == lines(log)[0]["prompt_sha256"]
    assert set(doc["libraries"]) == {"boto3", "botocore", "anthropic", "openai"}
    assert doc["libraries"]["anthropic"] == anthropic.__version__ and doc["libraries"]["openai"] == openai.__version__
    expected_settings = {"provider": provider, "model": rev["model"], "region": rev.get("region", ""),
                         "api_key_env": "TEST_LLM_KEY_A", "max_tokens": 1000,
                         "extra_request_fields": PROVIDER_SETUP[provider]["extra_request_fields"]}
    if "temperature" in rev:
        expected_settings["temperature"] = rev["temperature"]
    assert doc["reviewer_settings"] == expected_settings
    assert doc["saved_at"].endswith("+00:00")
    for image in (PNG, PNG2):   # the images themselves are not stored
        assert base64.b64encode(image).decode() not in path.read_text(encoding="utf-8")


def test_mock_request_and_replay(tmp_path, log):
    path = tmp_path / "mock.json"
    call(log_path=log, request_path=path, paper_id="R7")
    doc = lc.load_request(path)
    assert doc["request"] == {"provider": "mock", "system": SYSTEM, "user": USER}
    assert (doc["system"], doc["user"]) == (SYSTEM, USER)
    with pytest.raises(ValueError, match="needs mock_reply"):
        lc.replay_request(path, log_path=log)
    r = lc.replay_request(path, log_path=log, mock_reply=lambda: '{"again": 1}')
    assert r.ok and r.text == '{"again": 1}'
    last = lines(log)[-1]
    assert (last["purpose"], last["paper_id"], last["stage"]) == ("replay", "R7", "fulltext_screening")


def test_no_key_in_the_saved_file(monkeypatch, tmp_path, log, provider_fake):
    for provider in ("anthropic", "openai"):
        rev, _ = provider_fake(provider)
        path = tmp_path / f"{provider}.json"
        call(rev, log_path=log, request_path=path)
        text = path.read_text(encoding="utf-8")
        assert KEY not in text and "TESTKEY" not in text and "TEST_LLM_KEY_A" in text   # only the variable's name
        lc.clear_clients()
    monkeypatch.setenv("TEST_LLM_KEY_A", BEDROCK_KEY)
    lc.clear_clients()
    monkeypatch.setattr(lc.urllib.request, "urlopen", lambda req, timeout=None: FakeHTTPResponse(event_stream(converse_answer())))
    path = tmp_path / "bedrock_key.json"
    assert call(reviewer(provider="bedrock"), log_path=log, request_path=path).ok
    assert BEDROCK_KEY not in path.read_text(encoding="utf-8")


def test_a_key_inside_the_prompt_is_never_saved(monkeypatch, tmp_path):
    monkeypatch.setenv("TEST_LLM_KEY_A", KEY)
    with pytest.raises(ValueError, match="contains the reviewer's API key"):
        lc.save_request(tmp_path / "x.json", reviewer=reviewer(provider="anthropic"), system=SYSTEM,
                        user=f"oops {KEY}", stage="extraction", paper_id="R1", purpose="initial")
    assert not (tmp_path / "x.json").exists()


def test_request_is_saved_before_the_first_attempt(tmp_path, log, monkeypatch, sleeps):
    path = tmp_path / "req.json"
    seen = []

    class Failing(FakeBedrock):
        def converse(self, **request):
            seen.append(path.is_file())   # the file must already be there when the provider is called
            raise aws_error("ValidationException", 400, "malformed request")
    monkeypatch.setattr(lc, "_make_bedrock_client", lambda region, key, timeout: Failing())
    r = call(reviewer(provider="bedrock"), log_path=log, request_path=path)
    assert not r.ok and seen == [True] and lc.load_request(path)["purpose"] == "initial"


@pytest.mark.parametrize("provider", ["bedrock", "anthropic", "openai"])
def test_replay_sends_an_identical_request(provider, tmp_path, log, provider_fake, monkeypatch):
    rev, received = provider_fake(provider)
    path = tmp_path / "R00001.json"
    call(rev, log_path=log, images=[PNG, PNG2], image_info=INFO, request_path=path, stage="extraction",
         purpose="format_retry", paper_id="R00009")
    if provider != "bedrock":
        monkeypatch.setenv("TEST_LLM_KEY_A", KEY + "-NEW")   # credentials come from the machine at replay time
        lc.clear_clients()
    r = lc.replay_request(path, images=[PNG, PNG2], log_path=log)
    assert r.ok
    first, again = received()
    assert again == first
    replay_line = lines(log)[-1]
    assert (replay_line["purpose"], replay_line["stage"], replay_line["paper_id"], replay_line["n_images"]) == (
        "replay", "extraction", "R00009", 2)
    assert replay_line["prompt_sha256"] == lines(log)[0]["prompt_sha256"]
    if provider == "anthropic":
        assert FakeAnthropic.instances[-1].kwargs["api_key"] == KEY + "-NEW"
    if provider == "openai":
        assert FakeOpenAI.instances[-1].kwargs["api_key"] == KEY + "-NEW"


def edit(path, change):
    doc = json.loads(path.read_text(encoding="utf-8"))
    change(doc)
    path.write_text(json.dumps(doc), encoding="utf-8")


@pytest.mark.parametrize("change, message", [
    (lambda d: d["request"]["inferenceConfig"].update(maxTokens=5), r"request\.inferenceConfig\.maxTokens: saved 5, rebuilt 1000"),
    (lambda d: d["reviewer_settings"].update(max_tokens=99), "maxTokens: saved 1000, rebuilt 99"),
    (lambda d: d["request"].update(temperature=0.7), r"request\.temperature: only in the saved file"),
    (lambda d: d["request"].pop("additionalModelRequestFields"), "missing in the saved file"),
    (lambda d: d["reviewer_settings"]["extra_request_fields"].update(output_config={"effort": "high"}), "effort"),
    (lambda d: d["request"]["system"][0].update(text="Be lenient."), "do not match its prompt_sha256"),
    (lambda d: d["reviewer_settings"].update(model="other-model"), "provider/model"),
])
def test_replay_refuses_a_hand_edited_file(change, message, tmp_path, log, bedrock, sleeps):
    fake = bedrock(converse_answer())
    path = tmp_path / "edited.json"
    call(reviewer(provider="bedrock", extra_request_fields={"output_config": {"effort": "medium"}}),
         log_path=log, request_path=path)
    edit(path, change)
    with pytest.raises(ValueError, match="cannot be rebuilt exactly") as e:
        lc.replay_request(path, log_path=log)
    assert re.search(message, str(e.value)), str(e.value)
    assert len(fake.requests) == 1 and len(lines(log)) == 1   # nothing was sent


def test_replay_checks_the_images(tmp_path, log, bedrock):
    fake = bedrock(converse_answer())
    path = tmp_path / "img.json"
    call(reviewer(provider="bedrock"), log_path=log, images=[PNG, PNG2], image_info=INFO, request_path=path)
    with pytest.raises(ValueError, match=r"2 page image\(s\), which are not stored.*page 3.*page 5"):
        lc.replay_request(path, log_path=log)
    with pytest.raises(ValueError, match="image 2 is not the image that was sent"):
        lc.replay_request(path, images=[PNG, PNG + b"changed"], log_path=log)
    with pytest.raises(ValueError, match="has 2 page image"):
        lc.replay_request(path, images=[PNG], log_path=log)
    with pytest.raises(ValueError, match="image 1 is not"):
        lc.replay_request(path, images=[PNG2, PNG], log_path=log)   # the order matters
    assert len(fake.requests) == 1
    assert lc.replay_request(path, images=[PNG, PNG2], log_path=log).ok and fake.requests[1] == fake.requests[0]
    no_images = tmp_path / "plain.json"
    call(reviewer(provider="bedrock"), log_path=log, request_path=no_images)
    with pytest.raises(ValueError, match="has 0 page image"):
        lc.replay_request(no_images, images=[PNG], log_path=log)


def test_image_placeholders_and_info():
    rev = reviewer(provider="bedrock")
    req = lc.request_for(rev, SYSTEM, USER, [PNG, PNG], [{"page": 1}, {"page": 2}])   # identical images, kept in order
    assert lc.image_placeholders(req, "bedrock") == [placeholder(PNG, {"page": 1}), placeholder(PNG, {"page": 2})]
    assert lc.request_for(rev, SYSTEM, USER, [PNG])["messages"][0]["content"][0]["image"]["source"]["bytes"] == \
        placeholder(PNG, {})
    with pytest.raises(ValueError, match="image_info has 1 entries but there are 2 images"):
        lc.request_for(rev, SYSTEM, USER, [PNG, PNG], [{"page": 1}])
    with pytest.raises(ValueError, match="cannot set"):
        lc.request_for(rev, SYSTEM, USER, [PNG], [{"sha256": "x"}])
    with pytest.raises(TypeError, match="must be a dict"):
        lc.request_for(rev, SYSTEM, USER, [PNG], ["page 1"])


def test_image_info_is_checked_even_without_a_request_file(log):
    with pytest.raises(ValueError, match="image_info has 2 entries"):
        call(log_path=log, images=[PNG], image_info=INFO)


def test_request_for_is_plain_json_and_changes_nothing(tmp_path):
    extra = {"output_config": {"effort": "medium"}, "tags": ("a", "b")}
    rev = reviewer(provider="anthropic", extra_request_fields=extra)
    req = lc.request_for(rev, SYSTEM, USER, [PNG], [{"pdf": tmp_path / "R1.pdf", "page": 2}])
    assert json.loads(json.dumps(req)) == req and req["tags"] == ["a", "b"]
    assert req["messages"][0]["content"][0]["source"]["data"]["pdf"] == str(tmp_path / "R1.pdf")
    assert extra == {"output_config": {"effort": "medium"}, "tags": ("a", "b")}   # the reviewer settings are not changed
    assert req["stream"] is True and req["system"] == SYSTEM and req["output_config"] == {"effort": "medium"}
    with pytest.raises(ValueError, match="Unknown provider"):
        lc.request_for(reviewer(provider="gemini"), SYSTEM, USER)


def test_saved_request_permissions_follow_the_umask(tmp_path, log):
    old = os.umask(0o002)
    try:
        path = tmp_path / "deep" / "folder" / "r.json"
        call(log_path=log, request_path=path)
        assert path.stat().st_mode & 0o777 == 0o664
        os.umask(0o022)
        call(log_path=log, request_path=path)   # replaced atomically
        assert path.stat().st_mode & 0o777 == 0o644
    finally:
        os.umask(old)
    assert sorted(p.name for p in path.parent.iterdir()) == ["r.json"]   # no temporary file left


def test_save_request_checks_stage_and_purpose(tmp_path):
    for kw, message in [({"stage": "merge"}, "AI may only be called"), ({"purpose": "other"}, "purpose must be")]:
        args = {"reviewer": reviewer(), "system": SYSTEM, "user": USER, "stage": "extraction", "paper_id": "R1",
                "purpose": "initial", **kw}
        with pytest.raises(ValueError, match=message):
            lc.save_request(tmp_path / "x.json", **args)
    assert not (tmp_path / "x.json").exists()


def test_replay_and_coverage_retry_are_allowed_purposes(log):
    assert lc.PURPOSES == ("initial", "format_retry", "replay", "coverage_retry")
    assert call(log_path=log, purpose="replay").ok and lines(log)[0]["purpose"] == "replay"
    assert call(log_path=log, purpose="coverage_retry").ok and lines(log)[1]["purpose"] == "coverage_retry"


def test_load_request_errors(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="not valid JSON"):
        lc.load_request(bad)
    bad.write_text(json.dumps({"format": "something-else"}), encoding="utf-8")
    with pytest.raises(ValueError, match="is not a saved AI request"):
        lc.load_request(bad)
    bad.write_text(json.dumps({"format": lc.REQUEST_FORMAT, "stage": "extraction"}), encoding="utf-8")
    with pytest.raises(ValueError, match="is incomplete"):
        lc.load_request(bad)


@pytest.mark.parametrize("provider", ["bedrock", "anthropic", "openai", "mock"])
def test_load_request_gives_back_the_texts(provider, tmp_path):
    path = tmp_path / f"{provider}.json"
    rev = reviewer(provider=provider)
    lc.save_request(path, reviewer=rev, system=SYSTEM, user=USER, stage="tiab_screening", paper_id="R1",
                    purpose="initial", images=[PNG])
    doc = lc.load_request(path)
    assert (doc["system"], doc["user"]) == (SYSTEM, USER)
    path_empty = tmp_path / f"{provider}_nosystem.json"
    lc.save_request(path_empty, reviewer=rev, system="", user=USER, stage="tiab_screening", paper_id="R1",
                    purpose="initial")
    assert (lc.load_request(path_empty)["system"], lc.load_request(path_empty)["user"]) == ("", USER)


def test_describe_request(monkeypatch, tmp_path, log, bedrock):
    monkeypatch.setenv("TEST_LLM_KEY_A", "")   # the machine credentials are used; the name is still shown
    bedrock(converse_answer())
    path = tmp_path / "d.json"
    long_user = USER + " " + "x" * 3000
    call(reviewer(provider="bedrock", extra_request_fields={"output_config": {"effort": "medium"}}), log_path=log,
         request_path=path, images=[PNG], image_info=INFO[:1], user=long_user, paper_id="R00042")
    text = lc.describe_request(path, max_user_chars=200)
    for part in ("asr-request-1", "stage fulltext_screening", "paper R00042", "reviewer A", "purpose initial",
                 "provider bedrock", "model model-bedrock-A", "region us-west-2", "max_tokens 1000",
                 "temperature not set", '{"output_config": {"effort": "medium"}}', "key variable: TEST_LLM_KEY_A",
                 "prompt_sha256 " + review_settings.prompt_sha256(SYSTEM, long_user), "boto3 ",
                 f"user message {len(long_user):,} characters", "1 page image(s)",
                 "image 1: pdf input/pdfs/R00001.pdf, page 3, dpi 110", "=== SYSTEM PROMPT ===\n" + SYSTEM,
                 f"=== USER MESSAGE (first 200 of {len(long_user):,} characters) ===\n" + long_user[:200],
                 f"[… {len(long_user) - 200:,} more characters not shown]"):
        assert part in text, part
    assert lc.describe_request(lc.load_request(path)) == lc.describe_request(path)
    doc = json.loads(path.read_text(encoding="utf-8"))   # a plain dict without the convenience keys works too
    assert "=== USER MESSAGE (first 1,500 of" in lc.describe_request(doc)
    assert "=== USER MESSAGE ===\nshort" in lc.describe_request({**lc.load_request(path), "user": "short"})


def test_the_system_prompt_can_be_marked_for_the_prompt_cache():
    """cache_system_prompt adds the provider's cache marker after the system text; the text itself is unchanged."""
    rev = {"model": "m", "max_tokens": 100, "provider": "bedrock"}
    plain = lc.converse_request(rev, "the rules", "the paper")
    cached = lc.converse_request({**rev, "cache_system_prompt": True}, "the rules", "the paper")
    assert plain["system"] == [{"text": "the rules"}]
    assert cached["system"] == [{"text": "the rules"}, {"cachePoint": {"type": "default"}}]
    assert cached["messages"] == plain["messages"]
    a = lc.anthropic_request({**rev, "provider": "anthropic", "cache_system_prompt": True}, "the rules", "the paper")
    assert a["system"] == [{"type": "text", "text": "the rules", "cache_control": {"type": "ephemeral"}}]


def test_cache_tokens_are_counted_in_the_input_and_shown_apart():
    ans = lc.parse_converse({"output": {"message": {"content": [{"text": "{}"}]}}, "stopReason": "end_turn",
                             "usage": {"inputTokens": 13, "outputTokens": 4, "cacheReadInputTokens": 8411,
                                       "cacheWriteInputTokens": 0}})
    assert ans.input_tokens == 8424 and ans.cache_read_tokens == 8411 and ans.cache_write_tokens == 0


def test_retry_wait_backoff_with_jitter():
    for attempt in (1, 2, 3):
        waits = [lc.retry_wait(2, attempt) for _ in range(200)]
        base = 2 * 2 ** (attempt - 1)
        assert all(base <= w <= base * 1.5 for w in waits)
        assert len(set(waits)) > 1        # not all the same: parallel retries spread out


# --- streamed answers (ConverseStream) -------------------------------------------------------------------------------
class FakeStreamingBedrock(FakeBedrock):
    """A boto3-like client that also has converse_stream: the scripted answers are streamed as events."""

    def converse_stream(self, **request):
        answer = self.converse(**request)

        def events():
            for i, block in enumerate(answer["output"]["message"]["content"]):
                if "text" in block:
                    for k in range(0, len(block["text"]), 7):    # the text arrives in small pieces
                        yield {"contentBlockDelta": {"contentBlockIndex": i, "delta": {"text": block["text"][k:k + 7]}}}
                else:
                    yield {"contentBlockDelta": {"contentBlockIndex": i, "delta": {"reasoningContent": {"text": "x"}}}}
            yield {"messageStop": {"stopReason": answer["stopReason"]}}
            yield {"metadata": {"usage": answer["usage"]}}
        return {"stream": events()}


def test_a_streaming_client_is_used_and_gives_the_same_answer(monkeypatch, log):
    fake = FakeStreamingBedrock(converse_answer(text='{"decision": "exclude", "long": "' + "x" * 50 + '"}', out=321))
    monkeypatch.setattr(lc, "_make_bedrock_client", lambda region, key, timeout: fake)
    r = call(reviewer(provider="bedrock"), log_path=log)
    assert r.ok and r.text == '{"decision": "exclude", "long": "' + "x" * 50 + '"}' and r.output_tokens == 321
    assert len(fake.requests) == 1 and lines(log)[0]["stop_reason"] == "end_turn"


def test_an_error_inside_the_stream_is_classified_and_retried(monkeypatch, log, sleeps):
    from botocore.exceptions import EventStreamError
    err = EventStreamError({"Error": {"Code": "throttlingException", "Message": "Too many tokens"}}, "ConverseStream")
    fake = FakeStreamingBedrock(err, converse_answer())
    monkeypatch.setattr(lc, "_make_bedrock_client", lambda region, key, timeout: fake)
    r = call(reviewer(provider="bedrock"), log_path=log)
    assert r.ok and r.attempts == 2 and lines(log)[0]["error"].startswith("ThrottlingException")


def test_collect_converse_stream_matches_parse_converse():
    answer = converse_answer(text='{"a": 1}', inp=10, out=5)
    events = [{"contentBlockDelta": {"contentBlockIndex": 1, "delta": {"text": '{"a"'}}},
              {"contentBlockDelta": {"contentBlockIndex": 0, "delta": {"reasoningContent": {"text": "hm"}}}},
              {"contentBlockDelta": {"contentBlockIndex": 1, "delta": {"text": ': 1}'}}},
              {"messageStop": {"stopReason": "end_turn"}}, {"metadata": {"usage": answer["usage"]}}]
    a, b = lc.parse_converse(lc.collect_converse_stream(events)), lc.parse_converse(answer)
    assert (a.text, a.input_tokens, a.output_tokens, a.stop_reason) == (b.text, b.input_tokens, b.output_tokens,
                                                                         b.stop_reason)


def test_bearer_stream_exception_event_and_bad_checksum(monkeypatch, log, https, sleeps):
    monkeypatch.setenv("TEST_LLM_KEY_A", BEDROCK_KEY)
    exc = event_frame({":exception-type": "throttlingException", ":content-type": "application/json",
                       ":message-type": "exception"}, b'{"message": "slow down"}')
    good = event_stream(converse_answer())
    broken = good[:-1] + bytes([good[-1] ^ 1])                      # last checksum byte changed
    https(exc, broken, converse_answer())
    r = call(reviewer(provider="bedrock"), log_path=log)
    errors = [x["error"] for x in lines(log)]
    assert r.ok and r.attempts == 3 and errors[0].startswith("ThrottlingException") and "checksum" in errors[1]


def test_scrub_removes_keys_across_the_cut_url_encoded_and_aws_secrets():
    key = "sk-test-FAKE123/+=key"
    long_msg = "x" * 990 + key + " tail"
    assert "FA" not in lc.scrub(long_msg, key).replace("x", "")[:40] and key[:8] not in lc.scrub(long_msg, key)
    encoded = "https://h/?k=" + __import__("urllib.parse").parse.quote(key, safe="")
    assert "FAKE123" not in lc.scrub(encoded, key)
    aws = "aws_secret_access_key=wJalrXUtnFEMI/K7MDENG/bPxRfiCYEXAMPLEKEY and X-Amz-Security-Token: IQoJb3JpZ2luX2VjEXAMPLETOKEN"
    out = lc.scrub(aws)
    assert "wJalrXUtnFEMI" not in out and "IQoJb3JpZ2lu" not in out and "[removed]" in out
    assert "X-Amz-Security-Token=" not in lc.scrub("https://s3/x?X-Amz-Security-Token=abc%2Fdef&y=1") or \
        "abc%2Fdef" not in lc.scrub("https://s3/x?X-Amz-Security-Token=abc%2Fdef&y=1")


def test_credentials_problems_before_any_call(monkeypatch):
    monkeypatch.setenv("TEST_LLM_KEY_A", "")
    monkeypatch.setenv("TEST_LLM_KEY_B", "")
    import boto3
    monkeypatch.setattr(boto3, "Session", lambda: SimpleNamespace(get_credentials=lambda: None))
    revs = {"A": reviewer(provider="bedrock", name="A"), "B": reviewer(provider="anthropic", name="B"),
            "M": reviewer(provider="mock", name="M")}
    problems = lc.credentials_problems(revs)
    assert len(problems) == 2 and problems[0].startswith("reviewer A: no AWS credentials")
    assert problems[1].startswith("reviewer B:") and "is empty" in problems[1]
    monkeypatch.setattr(boto3, "Session", lambda: SimpleNamespace(get_credentials=lambda: object()))
    assert lc.credentials_problems({"A": revs["A"]}) == []                 # the machine's credentials will do
    monkeypatch.setenv("TEST_LLM_KEY_B", "sk-ant-test-123456")
    assert lc.credentials_problems({"B": revs["B"]}) == []


def test_stale_temp_files_are_removed(tmp_path):
    import os as _os
    old, new, keep = tmp_path / "A" / ".R1.initial.json.ab12.tmp", tmp_path / "A" / ".R2.json.cd34.tmp", tmp_path / "A" / "R1.json"
    old.parent.mkdir()
    for f in (old, new, keep):
        f.write_text("{}")
    _os.utime(old, (1, 1))                                    # left by a run killed long ago
    assert lc.remove_stale_temp_files(tmp_path) == 1 and not old.exists() and new.exists() and keep.exists()


def test_a_timeout_while_a_streamed_answer_is_read_is_retried(monkeypatch, log, sleeps):
    from urllib3.exceptions import ReadTimeoutError

    class Stalls(FakeStreamingBedrock):
        calls = 0

        def converse_stream(self, **request):
            Stalls.calls += 1
            if Stalls.calls == 1:
                def events():
                    raise ReadTimeoutError(None, "/converse-stream", "Read timed out.")
                    yield   # noqa: unreachable - makes this a generator
                return {"stream": events()}
            return super().converse_stream(**request)

    fake = Stalls(converse_answer())
    monkeypatch.setattr(lc, "_make_bedrock_client", lambda region, key, timeout: fake)
    r = call(reviewer(provider="bedrock"), log_path=log)
    assert r.ok and r.attempts == 2 and "timed out" in lines(log)[0]["error"]

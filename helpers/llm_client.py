"""The ONLY place in the pipeline that talks to an AI provider.

call_model(reviewer, system, user, stage=..., paper_id=...) sends one request (a system text and one user
message, optionally with page images) to the reviewer's provider and returns a CallResult: the answer text,
token counts, how long it took, how many attempts were needed, and a readable error if it failed.

Rules this module keeps, so the rest of the pipeline does not have to:
- AI is used only for screening and extraction: any other `stage` is refused (ValueError).
- It never stops a run because of the API. Temporary problems (rate limits, server errors, time-outs, a lost
  connection) are retried a few times, waiting longer each time ([ai_calls] api_retries and
  retry_wait_seconds in config.toml). Permanent problems (wrong key, no permission, a request the model does
  not accept, unknown model) are not retried. Either way the result is CallResult(ok=False, error=...).
  It raises only for mistakes in the code or the settings (unknown provider, stage not allowed, ...).
- A refusal, an answer blocked by a content filter, or an empty answer gives ok=False (not retried).
  An answer cut off at max_tokens gives ok=True with stop_reason "max_tokens": the stage treats that JSON as
  invalid and asks again.
- Every attempt is written as one line to the API log (logs/api_calls.jsonl): when, which stage, reviewer,
  paper, provider, model, purpose, attempt number, ok, error, tokens, seconds, stop reason, the prompt's
  fingerprint (prompt_sha256) and the number of images. The prompt text itself and API keys are never
  logged, printed or put into an error message.
- Safe with threads: both reviewers run at the same time, each with several papers at once.

Providers (set per reviewer in config.toml):
  bedrock    AWS Bedrock Runtime, Converse API. If the reviewer's key variable is empty, the machine's normal AWS
             credentials are used (boto3); if it holds a Bedrock API key, that key is sent over HTTPS.
  anthropic  the Anthropic API (official SDK), with an Anthropic API key.
  openai     the OpenAI API (official SDK), with an OpenAI API key.
  mock       no AI at all: the stage gives a function that makes a deterministic fake answer; failures can be
             simulated per paper and reviewer (MOCK_FAILURES or [mock] mock_failures), to test the pipeline.

stop_reason uses the same words for every provider: "end_turn" (finished), "max_tokens" (cut off at the
token limit), "refusal", "content_filtered", ... (OpenAI's "stop"/"length"/"content_filter" are translated).

Reproducing a call
------------------
call_model(..., request_path=<file>.json) first saves the exact request the provider will receive (before the
first attempt, so failed calls can be reproduced too): the model, every request setting, the full system prompt
and user message, the versions of the provider libraries and the prompt's fingerprint. Page images are not
stored: each is replaced by a placeholder with its sha256 and size, plus what the caller gives in image_info (for
example {"pdf": ..., "page": 3, "dpi": 110}) so the image can be rendered again. The file never holds a key.
  describe_request(file)          a readable summary (settings, sizes, the prompts) for the notebook
  replay_request(file, images=..) sends exactly the same request again (logged with purpose "replay"). It first
                                  rebuilds the request from the saved reviewer settings and texts and refuses if
                                  the result differs from the saved request (a hand-edited file) or if the given
                                  images are not the saved ones (sha256). Credentials come from this machine / .env.
The same request does not guarantee the same answer (models are not fully deterministic), but it makes clear that
any difference comes from the model, not from what was sent.
"""
import base64
import hashlib
import http.client
import json
import os
import random
import re
import socket
import tempfile
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from functools import lru_cache
from importlib import metadata
from pathlib import Path

import review_settings
from run_log import append_line, now_iso, read_events

AI_STAGES = ("tiab_screening", "fulltext_screening", "extraction")
PURPOSES = ("initial", "format_retry", "replay", "coverage_retry")   # coverage_retry: step 2 of the extraction
# (main.py) asks once more for the numbers of a table or figure that code found left out
REQUEST_FORMAT = "asr-request-1"
LIBRARIES = ("boto3", "botocore", "anthropic", "openai")
PROVIDERS = ("bedrock", "anthropic", "openai", "mock")

MOCK_FAILURE_KINDS = ("malformed", "malformed_once", "api_error", "refusal")
MOCK_MALFORMED_TEXT = "Sorry, here is my answer: {not json"
MOCK_REFUSAL_ERROR = "the model refused to answer (simulated)"
MOCK_API_ERROR = "simulated temporary API error (mock)"
MOCK_LATENCY_S = 0.05          # each mock answer takes this long, so papers running in parallel can be seen

CONNECT_TIMEOUT_S = 30         # longest wait to open a connection (the answer itself may take request_timeout_seconds)
MAX_ERROR_CHARS = 500          # error texts are cut to this length

LOG_FIELDS = ("time_start", "time_end", "stage", "reviewer", "paper_id", "provider", "model", "purpose", "attempt",
              "ok", "error", "input_tokens", "output_tokens", "latency_s", "stop_reason", "prompt_sha256", "n_images",
              "cache_read_tokens", "cache_write_tokens")

# stop reasons that mean "no usable answer" (ok=False, not retried)
_BLOCKED_STOPS = {"refusal": "the model refused to answer",
                  "content_filtered": "the provider's content filter blocked the answer",
                  "guardrail_intervened": "a Bedrock guardrail blocked the answer",
                  "model_context_window_exceeded": "the prompt is longer than the model's context window"}
# Bedrock / AWS error codes that are worth retrying (besides HTTP 408, 429 and 5xx)
_TEMPORARY_AWS_CODES = {
    "ThrottlingException", "ServiceUnavailableException", "InternalServerException", "ModelTimeoutException",
    "ModelNotReadyException", "ModelErrorException", "ServiceQuotaExceededException", "TooManyRequestsException",
    "RequestTimeout", "RequestTimeoutException", "InternalFailure", "InternalError", "ServiceUnavailable",
    "Throttling", "ThrottledException", "RequestThrottled", "RequestThrottledException", "SlowDown",
    "RequestLimitExceeded", "LimitExceededException", "BandwidthLimitExceeded", "PriorRequestNotComplete",
    "ModelStreamErrorException"}
# error "type" values in Anthropic / OpenAI answers that are temporary (an error inside a streamed answer
# arrives with HTTP status 200, so the status alone does not tell)
_TEMPORARY_ERROR_TYPES = {"overloaded_error", "rate_limit_error", "api_error", "timeout_error", "server_error"}
_OPENAI_STOPS = {"stop": "end_turn", "length": "max_tokens", "content_filter": "content_filtered",
                 "tool_calls": "tool_use", "function_call": "tool_use"}


@dataclass
class CallResult:
    ok: bool              # True = the API returned an answer (text may still be invalid JSON; the stage checks that)
    text: str             # the model's text answer ("" if not ok)
    provider: str
    model: str            # model ID requested
    model_reported: str   # model/version string returned by the API, if any, else ""
    input_tokens: int | None
    output_tokens: int | None
    stop_reason: str      # "end_turn", "max_tokens", "refusal", ...; "" if unknown
    latency_s: float      # seconds spent waiting for the API, summed over all attempts (waits between retries not counted)
    attempts: int         # API attempts made for this call (1 + retries after temporary errors)
    error: str            # "" if ok; else a short readable error (never contains a key)
    started_at: str       # ISO time (UTC) the first attempt started
    finished_at: str      # ISO time (UTC) the last attempt ended

    def to_dict(self):
        return asdict(self)


@dataclass
class _Answer:
    """What one successful API attempt returned."""
    text: str
    model_reported: str = ""
    input_tokens: int | None = None
    output_tokens: int | None = None
    stop_reason: str = ""
    note: str = ""        # a readable reason given with a refusal, if any
    cache_read_tokens: int | None = None    # of input_tokens: read from the provider's prompt cache (cheaper)
    cache_write_tokens: int | None = None   # of input_tokens: written to the prompt cache


class _AttemptError(Exception):
    """One API attempt failed. temporary=True: worth trying again after a wait."""

    def __init__(self, message, temporary):
        super().__init__(message)
        self.message, self.temporary = str(message), bool(temporary)


class _HttpStatusError(Exception):
    """An HTTP error answer from the Bedrock REST endpoint (used with a Bedrock API key)."""

    def __init__(self, status, code, message):
        super().__init__(f"{code} (HTTP {status}): {message}")
        self.status, self.code, self.message = status, code, message


# --- settings ---------------------------------------------------------------------------------------------------
def _ai_settings():
    return review_settings.section("ai_calls")


def _api_key(reviewer):
    """The reviewer's key (never logged or printed), or None. Read only through review_settings.api_key()."""
    if reviewer.get("provider") == "mock" or not reviewer.get("api_key_env"):
        return None
    return review_settings.api_key(reviewer)


def _missing_key(reviewer):
    name = reviewer.get("api_key_env") or "(no api_key_env set for this reviewer)"
    return (f"no API key: the environment variable {name} is empty; put the key in the .env file "
            f"(provider {reviewer.get('provider')})")


def remove_stale_temp_files(*folders, older_than_s=600):
    """Delete the temporary files that a killed run left in the saved-answer and request folders (a file being
    written is renamed into place within a second, so only files older than older_than_s are removed). Returns n."""
    n, now = 0, time.time()
    for folder in folders:
        folder = Path(folder)
        if not folder.is_dir():
            continue
        for f in folder.rglob("*.tmp"):
            try:
                if f.is_file() and now - f.stat().st_mtime > older_than_s:
                    f.unlink()
                    n += 1
            except OSError:
                pass
    return n


def credentials_problems(revs):
    """Before any AI call: 'reviewer A: ...' for each reviewer that cannot call its provider (never the key itself).
    anthropic / openai need their key variable; bedrock needs its key variable or AWS credentials on this machine
    (instance role, ~/.aws, AWS_PROFILE ...), which boto3 is asked for without any call. Mock reviewers need nothing."""
    out = []
    for name, r in revs.items():
        provider = r.get("provider")
        if provider == "mock" or _api_key(r):
            continue
        if provider in ("anthropic", "openai"):
            out.append(f"reviewer {name}: {r.get('api_key_env')} is empty (put the key in .env)")
        elif provider == "bedrock":
            try:
                import boto3
                found = boto3.Session().get_credentials() is not None
            except Exception as e:   # noqa: BLE001 - e.g. ProfileNotFound: a named profile that does not exist
                found, why = False, f" ({type(e).__name__}: {scrub(str(e))})"
            else:
                why = ""
            if not found:
                out.append(f"reviewer {name}: no AWS credentials on this machine{why}, and {r.get('api_key_env')} is "
                           f"empty (put a Bedrock API key in .env, or set up AWS credentials)")
    return out


# --- keeping secrets and prompt text out of error messages -------------------------------------------------------
_SECRET_PATTERNS = [
    (re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]{8,}"), r"\1[removed]"),
    (re.compile(r"(?i)((?:x-api-key|api[_-]?key|authorization|token)[\"']?\s*[:=]\s*[\"']?)[^\s\"',}]{6,}"), r"\1[removed]"),
    (re.compile(r"sk-[A-Za-z0-9_-]{8,}"), "[removed]"),                     # Anthropic / OpenAI keys
    (re.compile(r"ABSK[A-Za-z0-9+/=]{8,}"), "[removed]"),                   # Bedrock long-term API keys
    (re.compile(r"bedrock-api-key-[A-Za-z0-9+/=._%-]{8,}"), "[removed]"),   # Bedrock short-term API keys
    (re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"), "[removed]"),            # AWS access key IDs
    # AWS secret keys and session tokens next to their usual names (aws_secret_access_key=..., X-Amz-Security-Token: ...)
    (re.compile(r"(?i)((?:aws_?secret_?access_?key|secret_?access_?key|secretkey|aws_?session_?token|session_?token|"
                r"x-amz-security-token)[\"']?\s*[:=]\s*[\"']?)[A-Za-z0-9+/=%_-]{16,}"), r"\1[removed]"),
    (re.compile(r"(?i)(x-amz-security-token=)[^&\s\"']+"), r"\1[removed]"),  # in a signed URL
]
_ECHO_WINDOW, _ECHO_STEP = 40, 10


def _drop_prompt_echo(message, prompts):
    """Remove any part of the message that repeats the prompt (some APIs quote the request in an error)."""
    if len(message) < _ECHO_WINDOW:
        return message
    flat = [" ".join(p.split()) for p in prompts if p]

    def in_prompt(piece):
        return any(piece in p for p in flat)
    covered = [False] * len(message)
    for i in range(0, len(message) - _ECHO_WINDOW + 1, _ECHO_STEP):
        if in_prompt(message[i:i + _ECHO_WINDOW]):
            start, end = i, i + _ECHO_WINDOW
            while start > 0 and in_prompt(message[start - 1:end]):    # widen to the whole repeated part
                start -= 1
            while end < len(message) and in_prompt(message[start:end + 1]):
                end += 1
            covered[start:end] = [True] * (end - start)
    if not any(covered):
        return message
    out, i = [], 0
    while i < len(message):
        if covered[i]:
            while i < len(message) and covered[i]:
                i += 1
            out.append("[…prompt text removed…]")
        else:
            out.append(message[i])
            i += 1
    return "".join(out)


def scrub(message, key=None, prompts=()):
    """A safe, one-line, short version of an error message: the key (and anything that looks like a key or an
    authorization header) is removed, and so is any part that repeats the prompt."""
    message = " ".join(str(message).split())
    if key and len(key) >= 4:   # before any cut, so no part of a key that straddles the cut is left
        for form in {key, urllib.parse.quote(key, safe=""), urllib.parse.quote_plus(key)}:
            message = message.replace(form, "[key removed]")
    message = message[: MAX_ERROR_CHARS * 2]
    for pattern, replacement in _SECRET_PATTERNS:
        message = pattern.sub(replacement, message)
    message = _drop_prompt_echo(message, prompts)
    if len(message) > MAX_ERROR_CHARS:
        message = message[: MAX_ERROR_CHARS - 1] + "…"
    return message


# --- clients (one per provider/region/key, created once, shared by all threads) ----------------------------------
_CLIENTS = {}
_CLIENT_LOCK = threading.Lock()


def _fingerprint(key):
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16] if key else None


def _client(cache_key, make):
    with _CLIENT_LOCK:
        client = _CLIENTS.get(cache_key)
        if client is None:
            client = _CLIENTS[cache_key] = make()
        return client


def clear_clients():
    """Forget the cached clients (e.g. after the AWS credentials or a key changed)."""
    with _CLIENT_LOCK:
        _CLIENTS.clear()


# --- bedrock ----------------------------------------------------------------------------------------------------
def converse_request(reviewer, system, user, images=()):
    """The Converse request (boto3 form: images as bytes) for one system text, page images and user text."""
    content = [{"image": {"format": "png", "source": {"bytes": b}}} for b in images] + [{"text": user}]
    request = {"modelId": reviewer["model"], "messages": [{"role": "user", "content": content}],
               "inferenceConfig": {"maxTokens": reviewer["max_tokens"]}}
    if system:
        request["system"] = [{"text": system}]
        if reviewer.get("cache_system_prompt"):   # the same system prompt for every paper: cached by the provider
            request["system"].append({"cachePoint": {"type": "default"}})
    if reviewer.get("temperature") is not None:
        request["inferenceConfig"]["temperature"] = reviewer["temperature"]
    extra = reviewer.get("extra_request_fields") or {}
    if extra:
        request["additionalModelRequestFields"] = dict(extra)
    return request


def _rest_body(request):
    """The Converse request as JSON for the REST endpoint: model ID left out (it is in the URL), image bytes base64."""
    body = {k: v for k, v in request.items() if k != "modelId"}
    messages = []
    for message in body["messages"]:
        content = []
        for block in message["content"]:
            if "image" in block:
                image = block["image"]
                block = {"image": {"format": image["format"],
                                   "source": {"bytes": base64.b64encode(image["source"]["bytes"]).decode("ascii")}}}
            content.append(block)
        messages.append({**message, "content": content})
    body["messages"] = messages
    return body


def collect_converse_stream(events):
    """The answer of a ConverseStream call in the shape of a Converse answer, so parse_converse reads both: the text
    of each content block (reasoning deltas are skipped), the stop reason and the usage. Long answers are streamed
    because a non-streamed Bedrock answer that takes many minutes is never delivered (checked 26 Nov 2026: Claude's
    54k-token extraction answers waited for the whole read timeout without a reply, and arrived in 6 minutes when
    streamed). The text sent is the same either way."""
    blocks, stop, usage, metrics = {}, "", {}, {}
    for event in events:
        if "contentBlockDelta" in event:
            body = event["contentBlockDelta"] or {}
            delta = body.get("delta") or {}
            if isinstance(delta.get("text"), str):
                blocks.setdefault(body.get("contentBlockIndex", 0), []).append(delta["text"])
        elif "messageStop" in event:
            stop = (event["messageStop"] or {}).get("stopReason") or ""
        elif "metadata" in event:
            usage = (event["metadata"] or {}).get("usage") or {}
            metrics = (event["metadata"] or {}).get("metrics") or {}
    content = [{"text": "".join(blocks[i])} for i in sorted(blocks)]
    return {"output": {"message": {"role": "assistant", "content": content}}, "stopReason": stop, "usage": usage,
            "metrics": metrics}


def _event_stream_messages(read):
    """Decode the AWS event-stream framing of a ConverseStream answer (standard library only): yields
    (headers, payload bytes) per message; the prelude and message checksums (CRC32) are checked."""
    import binascii
    import struct
    buffer = b""
    while True:
        chunk = read(65536)
        if chunk:
            buffer += chunk
        while len(buffer) >= 12:
            total, header_len = struct.unpack(">II", buffer[:8])
            if binascii.crc32(buffer[:8]) != struct.unpack(">I", buffer[8:12])[0] or total < 16:
                raise _AttemptError("the Bedrock answer could not be read (not an event stream)", temporary=True)
            if len(buffer) < total:
                break
            message, buffer = buffer[:total], buffer[total:]
            if binascii.crc32(message[:-4]) != struct.unpack(">I", message[-4:])[0]:
                raise _AttemptError("the Bedrock answer could not be read (event-stream checksum)", temporary=True)
            headers, pos, end = {}, 12, 12 + header_len
            while pos < end:
                n = message[pos]
                name = message[pos + 1:pos + 1 + n].decode("utf-8")
                pos += 1 + n
                kind = message[pos]
                pos += 1
                if kind != 7:   # every header of these answers is a string
                    raise _AttemptError("the Bedrock answer could not be read (event-stream header)", temporary=True)
                length = struct.unpack(">H", message[pos:pos + 2])[0]
                headers[name] = message[pos + 2:pos + 2 + length].decode("utf-8")
                pos += 2 + length
            yield headers, message[end:-4]
        if not chunk:
            if buffer:
                raise _AttemptError("the Bedrock answer ended in the middle of a message", temporary=True)
            return


def _aws_code(code):
    """Error codes inside an event stream are camelCase (throttlingException): the usual form (ThrottlingException)."""
    return code[:1].upper() + code[1:] if code else code


class BedrockKeyClient:
    """Bedrock Converse over HTTPS with a Bedrock API key ("Authorization: Bearer <key>"), standard library only.
    converse(**request) and converse_stream(**request) take the same arguments as boto3's client and return the same
    answer shapes."""

    def __init__(self, region, key, timeout):
        self.region, self._key, self.timeout = region, key, timeout

    def __repr__(self):   # never show the key
        return f"BedrockKeyClient(region={self.region!r})"

    def url(self, model_id, stream=False):
        return (f"https://bedrock-runtime.{self.region}.amazonaws.com/model/"
                f"{urllib.parse.quote(model_id, safe='')}/converse" + ("-stream" if stream else ""))

    def converse_stream(self, **request):
        data = json.dumps(_rest_body(request)).encode("utf-8")
        req = urllib.request.Request(self.url(request["modelId"], stream=True), data=data, method="POST",
                                     headers={"Content-Type": "application/json",
                                              "Accept": "application/vnd.amazon.eventstream",
                                              "Authorization": f"Bearer {self._key}"})
        try:
            response = urllib.request.urlopen(req, timeout=self.timeout)
        except urllib.error.HTTPError as e:
            raise self._status_error(e) from None
        return {"stream": self._events(response)}

    @staticmethod
    def _events(response):
        with response:
            for headers, payload in _event_stream_messages(response.read):
                try:
                    body = json.loads(payload or b"{}")
                except (ValueError, UnicodeDecodeError):
                    raise _AttemptError("the Bedrock answer could not be read (not JSON)", temporary=True) from None
                kind = headers.get(":message-type")
                if kind == "exception":
                    message = body.get("message") or body.get("Message") or "" if isinstance(body, dict) else ""
                    raise _HttpStatusError(200, _aws_code(headers.get(":exception-type", "")) or "StreamException",
                                           message)
                if kind == "event":
                    yield {headers.get(":event-type", ""): body}

    def converse(self, **request):
        data = json.dumps(_rest_body(request)).encode("utf-8")
        req = urllib.request.Request(self.url(request["modelId"]), data=data, method="POST",
                                     headers={"Content-Type": "application/json", "Accept": "application/json",
                                              "Authorization": f"Bearer {self._key}"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as response:
                raw = response.read()
        except urllib.error.HTTPError as e:
            raise self._status_error(e) from None
        try:
            return json.loads(raw)
        except (ValueError, UnicodeDecodeError):
            raise _AttemptError("the Bedrock answer could not be read (not JSON)", temporary=True) from None

    @staticmethod
    def _status_error(e):
        code = (e.headers.get("x-amzn-ErrorType", "") if e.headers else "").split(":")[0]
        message = ""
        try:
            body = json.loads(e.read() or b"{}")
            if isinstance(body, dict):
                message = body.get("message") or body.get("Message") or ""
                code = code or str(body.get("__type", "")).split("#")[-1]
        except (ValueError, OSError, http.client.HTTPException):
            pass
        return _HttpStatusError(e.code, code or "HTTPError", message or str(e.reason))


def _make_bedrock_client(region, key, timeout):
    if key:
        return BedrockKeyClient(region, key, timeout)
    import boto3
    from botocore.config import Config
    # total_max_attempts=1: boto3 makes exactly one attempt and never retries by itself (the retries are ours);
    # read_timeout: boto3's default (60 s) is far too short for a long paper
    config = Config(read_timeout=timeout, connect_timeout=CONNECT_TIMEOUT_S,
                    retries={"total_max_attempts": 1, "mode": "standard"})
    return boto3.client("bedrock-runtime", region_name=region, config=config)


def _bedrock_error(e):
    from botocore import exceptions as bx
    if isinstance(e, _AttemptError):
        return e
    if isinstance(e, (_HttpStatusError, bx.ClientError)):
        if isinstance(e, _HttpStatusError):
            code, status, message = e.code, e.status, e.message
        else:
            error = e.response.get("Error", {}) or {}
            code, message = _aws_code(error.get("Code", "")) or "ClientError", error.get("Message", "") or str(e)
            status = (e.response.get("ResponseMetadata", {}) or {}).get("HTTPStatusCode")
        temporary = code in _TEMPORARY_AWS_CODES or status in (408, 429) or (isinstance(status, int) and status >= 500)
        return _AttemptError(f"{code} (HTTP {status}): {message}", temporary)
    try:   # errors raised while a streamed answer is read: urllib3's own, not wrapped by botocore
        from urllib3 import exceptions as u3
        stream_timeouts, stream_breaks = (u3.ReadTimeoutError, u3.TimeoutError), (u3.ProtocolError, u3.HTTPError)
    except ImportError:   # pragma: no cover - urllib3 comes with botocore
        stream_timeouts, stream_breaks = (), ()
    if isinstance(e, (bx.ReadTimeoutError, bx.ConnectTimeoutError, TimeoutError, socket.timeout, *stream_timeouts)):
        return _AttemptError(f"the request timed out ({type(e).__name__}: {e})", temporary=True)
    if isinstance(e, (getattr(bx, "ResponseStreamingError", ()), *stream_breaks)):
        return _AttemptError(f"the streamed answer broke off ({type(e).__name__}: {e})", temporary=True)
    if isinstance(e, (bx.EndpointConnectionError, bx.ConnectionClosedError, bx.ConnectionError, bx.HTTPClientError,
                      urllib.error.URLError, ConnectionError, http.client.HTTPException)):
        return _AttemptError(f"connection problem ({type(e).__name__}: {e})", temporary=True)
    if isinstance(e, (bx.NoCredentialsError, bx.PartialCredentialsError, bx.CredentialRetrievalError)):
        return _AttemptError(f"no usable AWS credentials on this machine ({type(e).__name__}: {e}); set up AWS "
                             "credentials or put a Bedrock API key in the reviewer's key variable in .env",
                             temporary=False)
    return _AttemptError(f"{type(e).__name__}: {e}", temporary=False)


def parse_converse(response):
    """An _Answer from a Converse answer: the text of the content blocks that have "text" (reasoning skipped)."""
    message = ((response.get("output") or {}).get("message") or {})
    blocks = message.get("content") or []
    text = "".join(b["text"] for b in blocks if isinstance(b, dict) and isinstance(b.get("text"), str))
    usage = response.get("usage") or {}
    input_tokens = usage.get("inputTokens")
    if input_tokens is not None:
        input_tokens += (usage.get("cacheReadInputTokens") or 0) + (usage.get("cacheWriteInputTokens") or 0)
    return _Answer(text=text, input_tokens=input_tokens, output_tokens=usage.get("outputTokens"),
                   stop_reason=response.get("stopReason") or "", cache_read_tokens=usage.get("cacheReadInputTokens"),
                   cache_write_tokens=usage.get("cacheWriteInputTokens"))


def _call_bedrock(reviewer, system, user, images, timeout, key):
    region = reviewer["region"]
    try:
        client = _client(("bedrock", region, _fingerprint(key), timeout),
                         lambda: _make_bedrock_client(region, key, timeout))
        request = converse_request(reviewer, system, user, images)
        stream = getattr(client, "converse_stream", None)
        # streamed when the client can (boto3, the key client): a long answer is never lost to a read timeout
        response = collect_converse_stream(stream(**request)["stream"]) if callable(stream) \
            else client.converse(**request)
    except Exception as e:   # noqa: BLE001 - every library error becomes a readable, classified attempt error
        raise _bedrock_error(e) from None
    return parse_converse(response)


# --- anthropic / openai -------------------------------------------------------------------------------------------
def _body_message(body):
    if isinstance(body, dict):
        error = body.get("error")
        if isinstance(error, dict) and error.get("message"):
            return str(error["message"])
        if body.get("message"):
            return str(body["message"])
    return ""


def _sdk_error(e, sdk):
    """Classify an exception of the anthropic or openai SDK (both have the same exception family)."""
    if isinstance(e, sdk.APITimeoutError):
        return _AttemptError(f"the request timed out ({type(e).__name__})", temporary=True)
    if isinstance(e, sdk.APIConnectionError):
        return _AttemptError(f"connection problem ({type(e).__name__}: {e})", temporary=True)
    if isinstance(e, sdk.APIStatusError):
        status = getattr(e, "status_code", None)
        error_type = getattr(e, "type", None)
        message = getattr(e, "api_message", None) or _body_message(getattr(e, "body", None)) or getattr(e, "message", "") or str(e)
        temporary = (isinstance(e, (sdk.RateLimitError, sdk.InternalServerError)) or status in (408, 409, 429)
                     or (isinstance(status, int) and status >= 500) or error_type in _TEMPORARY_ERROR_TYPES)
        if getattr(e, "code", None) == "insufficient_quota":   # OpenAI: no credit left; waiting does not help
            temporary = False
        return _AttemptError(f"{type(e).__name__} (HTTP {status}): {message}", temporary)
    return _AttemptError(f"{type(e).__name__}: {e}", temporary=False)


def _b64(image):
    return base64.b64encode(image).decode("ascii")


def anthropic_request(reviewer, system, user, images=()):
    """Arguments for client.messages.stream(...) (the same as messages.create)."""
    content = [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": _b64(b)}}
               for b in images] + [{"type": "text", "text": user}]
    request = {"model": reviewer["model"], "max_tokens": reviewer["max_tokens"],
               "messages": [{"role": "user", "content": content}]}
    if system:
        request["system"] = system if not reviewer.get("cache_system_prompt") else \
            [{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}]
    extra = dict(reviewer.get("extra_request_fields") or {})
    if reviewer.get("temperature") is not None:   # this SDK has no temperature argument: sent as a body field
        extra["temperature"] = reviewer["temperature"]
    if extra:
        request["extra_body"] = extra
    return request


def _call_anthropic(reviewer, system, user, images, timeout, key):
    if not key:
        raise _AttemptError(_missing_key(reviewer), temporary=False)
    import anthropic
    try:
        client = _client(("anthropic", _fingerprint(key), timeout),
                         lambda: anthropic.Anthropic(api_key=key, max_retries=0, timeout=timeout))
        # streamed (the SDK's advice for long answers: no connection sits idle for minutes); same result as create()
        with client.messages.stream(**anthropic_request(reviewer, system, user, images)) as stream:
            message = stream.get_final_message()
    except Exception as e:   # noqa: BLE001
        raise _sdk_error(e, anthropic) from None
    text = "".join(getattr(b, "text", "") or "" for b in (message.content or []) if getattr(b, "type", "") == "text")
    usage = message.usage
    input_tokens = output_tokens = cache_read = cache_write = None
    if usage is not None:
        input_tokens = (usage.input_tokens or 0) + (getattr(usage, "cache_creation_input_tokens", None) or 0) \
            + (getattr(usage, "cache_read_input_tokens", None) or 0)
        output_tokens = usage.output_tokens
        cache_read, cache_write = (getattr(usage, "cache_read_input_tokens", None),
                                   getattr(usage, "cache_creation_input_tokens", None))
    stop = message.stop_reason or ""
    note = ""
    if stop == "refusal":
        category = getattr(getattr(message, "stop_details", None), "category", None)
        note = "the model refused to answer" + (f" (category: {category})" if category else " (stop reason: refusal)")
    return _Answer(text=text, model_reported=message.model or "", input_tokens=input_tokens,
                   output_tokens=output_tokens, stop_reason=stop, note=note, cache_read_tokens=cache_read,
                   cache_write_tokens=cache_write)


def openai_request(reviewer, system, user, images=()):
    """Arguments for client.chat.completions.create(...)."""
    content = [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{_b64(b)}"}} for b in images]
    content.append({"type": "text", "text": user})
    messages = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": content}]
    request = {"model": reviewer["model"], "messages": messages, "max_completion_tokens": reviewer["max_tokens"]}
    if reviewer.get("temperature") is not None:
        request["temperature"] = reviewer["temperature"]
    extra = reviewer.get("extra_request_fields") or {}
    if extra:
        request["extra_body"] = dict(extra)
    return request


def _call_openai(reviewer, system, user, images, timeout, key):
    if not key:
        raise _AttemptError(_missing_key(reviewer), temporary=False)
    import openai
    try:
        client = _client(("openai", _fingerprint(key), timeout),
                         lambda: openai.OpenAI(api_key=key, max_retries=0, timeout=timeout))
        response = client.chat.completions.create(**openai_request(reviewer, system, user, images))
    except Exception as e:   # noqa: BLE001
        raise _sdk_error(e, openai) from None
    usage = getattr(response, "usage", None)
    input_tokens = getattr(usage, "prompt_tokens", None) if usage else None
    output_tokens = getattr(usage, "completion_tokens", None) if usage else None
    choices = getattr(response, "choices", None) or []
    if not choices:
        return _Answer(text="", model_reported=getattr(response, "model", "") or "",
                       input_tokens=input_tokens, output_tokens=output_tokens)
    choice = choices[0]
    message = choice.message
    finish = choice.finish_reason or ""
    stop = _OPENAI_STOPS.get(finish, finish)
    note = ""
    refusal = getattr(message, "refusal", None)
    if refusal:
        stop = "refusal"
        note = f"the model refused to answer: {refusal}"
    return _Answer(text=message.content or "", model_reported=getattr(response, "model", "") or "",
                   input_tokens=input_tokens, output_tokens=output_tokens, stop_reason=stop, note=note)


# --- mock ---------------------------------------------------------------------------------------------------------
_MOCK_PAUSE = threading.Event().wait   # a pause that is not time.sleep (so tests that patch time.sleep still see the retries)


@lru_cache(maxsize=32)
def parse_mock_failures(spec):
    """"R001:A:malformed; R002:B:api_error" -> {("R001", "A"): "malformed", ("R002", "B"): "api_error"}."""
    out = {}
    for item in (spec or "").split(";"):
        item = item.strip()
        if not item:
            continue
        parts = [p.strip() for p in item.rsplit(":", 2)]
        if len(parts) != 3 or not parts[0]:
            raise ValueError(f"mock_failures: {item!r} should look like <PaperID>:<A|B>:<kind>")
        paper_id, reviewer, kind = parts
        if reviewer not in review_settings.REVIEWER_NAMES:
            raise ValueError(f"mock_failures: {item!r}: the reviewer must be one of {review_settings.REVIEWER_NAMES}")
        if kind not in MOCK_FAILURE_KINDS:
            raise ValueError(f"mock_failures: {item!r}: the kind must be one of {MOCK_FAILURE_KINDS}")
        if out.get((paper_id, reviewer), kind) != kind:
            raise ValueError(f"mock_failures: {paper_id}:{reviewer} is given two different kinds")
        out[(paper_id, reviewer)] = kind
    return out


def mock_failures():
    """The simulated failures in force: the MOCK_FAILURES environment variable if it is set, else [mock] mock_failures."""
    spec = os.environ.get("MOCK_FAILURES")
    if spec is None:
        spec = review_settings.section("mock")["mock_failures"]
    return parse_mock_failures(spec)


def _call_mock(reviewer, system, user, paper_id, purpose, mock_reply):
    kind = mock_failures().get((paper_id, reviewer.get("name")))
    _MOCK_PAUSE(MOCK_LATENCY_S)
    input_tokens = (len(system) + len(user)) // 4
    if kind == "api_error":
        raise _AttemptError(MOCK_API_ERROR, temporary=True)
    if kind == "refusal":
        return _Answer(text="", model_reported=reviewer["model"], input_tokens=input_tokens, output_tokens=0,
                       stop_reason="refusal", note=MOCK_REFUSAL_ERROR)
    if kind == "malformed" or (kind == "malformed_once" and purpose == "initial"):
        text = MOCK_MALFORMED_TEXT
    else:
        text = mock_reply()
        if not isinstance(text, str):
            raise TypeError(f"mock_reply() must return a text, not {type(text).__name__}")
    return _Answer(text=text, model_reported=reviewer["model"], input_tokens=input_tokens,
                   output_tokens=len(text) // 4, stop_reason="end_turn")


_PROVIDER_CALLS = {"bedrock": _call_bedrock, "anthropic": _call_anthropic, "openai": _call_openai}


# --- the log --------------------------------------------------------------------------------------------------------
_JITTER = random.Random()   # its own generator: the waits never touch the seeded draws of the pipeline


def retry_wait(first_wait, attempt):
    """Seconds to wait before retry number `attempt` (1, 2, ...): exponential backoff (first_wait, 2x, 4x, ...)
    times a random factor between 1 and 1.5, so parallel papers that were throttled together do not all retry at
    the same moment. Only the waiting time is random; the requests and answers are not affected."""
    return first_wait * 2 ** (attempt - 1) * (1 + 0.5 * _JITTER.random())


def _append_log(log_path, record):
    """One JSON line per attempt (append_line: one whole line at a time, also from many threads)."""
    append_line(log_path, json.dumps({k: record.get(k) for k in LOG_FIELDS}, ensure_ascii=False))


def read_call_log(log_path):
    """Every logged API attempt, oldest first, as dicts ([] if there is no log yet)."""
    return read_events(log_path)


def count_calls(log_path):
    """API attempts in the log per stage, reviewer, provider and ok, as a table with the columns
    stage, reviewer, provider, ok, calls (attempts sent to the API), papers (different paper IDs),
    input_tokens, output_tokens (sums). Empty table if there is no log."""
    import pandas as pd
    keys = ["stage", "reviewer", "provider", "ok"]
    columns = keys + ["calls", "papers", "input_tokens", "output_tokens"]
    rows = [r for r in read_call_log(log_path) if "attempt" in r]
    if not rows:
        return pd.DataFrame(columns=columns)
    df = pd.DataFrame(rows)
    for col in keys + ["paper_id", "input_tokens", "output_tokens"]:
        if col not in df:
            df[col] = None
    df["ok"] = df["ok"].fillna(False).astype(bool)
    for col in ("input_tokens", "output_tokens"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
    out = (df.groupby(keys, dropna=False)
             .agg(calls=("paper_id", "size"), papers=("paper_id", "nunique"),
                  input_tokens=("input_tokens", "sum"), output_tokens=("output_tokens", "sum"))
             .reset_index())
    return out[columns].sort_values(keys, ignore_index=True)


# --- saved requests (reproducibility) -------------------------------------------------------------------------------
_PLACEHOLDER_KEYS = ("sha256", "n_bytes")


def _json_default(value):
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (set, frozenset)):
        return sorted(value, key=str)
    raise TypeError(f"{type(value).__name__} cannot be saved in a request file")


def _json_safe(obj):
    """A deep copy that is plain JSON (lists, not tuples; texts for paths), so it compares equal after saving."""
    return json.loads(json.dumps(obj, ensure_ascii=False, default=_json_default))


def _wire_body(sdk_kwargs):
    """The HTTP body an SDK sends for these arguments: extra_body is merged into the top level (and wins)."""
    body = {k: v for k, v in sdk_kwargs.items() if k != "extra_body"}
    body.update(sdk_kwargs.get("extra_body") or {})
    return body


def _image_slots(provider, request):
    """Where the images are in a request, in order: [(the dict holding the image, its key), ...]."""
    if provider == "mock":
        images = request.get("images") or []
        return [(images, i) for i in range(len(images))]
    messages = request.get("messages") or []
    if not messages or not isinstance(messages[-1].get("content"), list):
        return []
    content = messages[-1]["content"]
    if provider == "bedrock":
        return [(b["image"]["source"], "bytes") for b in content if isinstance(b, dict) and "image" in b]
    if provider == "anthropic":
        return [(b["source"], "data") for b in content if isinstance(b, dict) and b.get("type") == "image"]
    if provider == "openai":
        return [(b["image_url"], "url") for b in content if isinstance(b, dict) and b.get("type") == "image_url"]
    return []


def _image_info_list(images, image_info):
    if image_info is None:
        return [{} for _ in images]
    image_info = list(image_info)
    if len(image_info) != len(images):
        raise ValueError(f"image_info has {len(image_info)} entries but there are {len(images)} images")
    for info in image_info:
        if not isinstance(info, dict):
            raise TypeError("each image_info entry must be a dict, e.g. {\"pdf\": ..., \"page\": 3, \"dpi\": 110}")
        if set(info) & set(_PLACEHOLDER_KEYS):
            raise ValueError(f"image_info cannot set {_PLACEHOLDER_KEYS}: they are computed from the image")
    return image_info


def _image_placeholder(image, info):
    return {"sha256": hashlib.sha256(image).hexdigest(), "n_bytes": len(image), **info}


def request_for(reviewer, system, user, images=(), image_info=None):
    """The exact request the provider receives for this reviewer, as plain JSON (images replaced by placeholders).
    bedrock: the Converse arguments (modelId, system, messages, inferenceConfig, additionalModelRequestFields);
    anthropic: the Messages API body; openai: the chat.completions body; mock: {"provider", "system", "user"}.
    Each image becomes {"sha256": ..., "n_bytes": ..., **image_info[i]}; the image bytes are not kept."""
    images = [bytes(b) for b in (images or ())]
    infos = _image_info_list(images, image_info)
    provider = reviewer.get("provider")
    if provider == "mock":
        request = {"provider": "mock", "system": system, "user": user}
        if images:
            request["images"] = [None] * len(images)
    elif provider == "bedrock":
        request = converse_request(reviewer, system, user, images)
    elif provider == "anthropic":
        request = {**_wire_body(anthropic_request(reviewer, system, user, images)), "stream": True}   # sent streamed
    elif provider == "openai":
        request = _wire_body(openai_request(reviewer, system, user, images))
    else:
        raise ValueError(f"Unknown provider {provider!r}: use one of {PROVIDERS}")
    for (holder, key), image, info in zip(_image_slots(provider, request), images, infos):
        holder[key] = _image_placeholder(image, info)
    return _json_safe(request)


def _library_versions():
    out = {}
    for name in LIBRARIES:
        try:
            out[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            out[name] = None
    return out


def _reviewer_settings(reviewer):
    settings = {"provider": reviewer.get("provider"), "model": reviewer.get("model"), "region": reviewer.get("region", ""),
                "api_key_env": reviewer.get("api_key_env", ""), "max_tokens": reviewer.get("max_tokens")}
    if reviewer.get("temperature") is not None:
        settings["temperature"] = reviewer["temperature"]
    settings["extra_request_fields"] = dict(reviewer.get("extra_request_fields") or {})
    return settings


def _write_json_atomic(path, obj):
    """Write JSON to path via a temporary file and a rename; the file gets the usual permissions (0666 - umask)."""
    from sheets import current_umask
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(obj, f, ensure_ascii=False, indent=1)
            f.write("\n")
        os.chmod(tmp, 0o666 & ~current_umask())
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return path


def preview_request(*, reviewer, system, user, stage, paper_id, purpose="initial", images=(), image_info=None):
    """The dict save_request() would write, without writing it or sending anything (to show a request before a run;
    describe_request() makes it readable). Its "saved_at" says "not saved (preview)"."""
    doc = _request_doc(reviewer=reviewer, system=system, user=user, stage=stage, paper_id=paper_id, purpose=purpose,
                       images=images, image_info=image_info)
    doc["saved_at"] = "not saved (preview)"
    return doc


def _request_doc(*, reviewer, system, user, stage, paper_id, purpose, images=(), image_info=None):
    if stage not in AI_STAGES:
        raise ValueError(f"AI may only be called for the stages {AI_STAGES}, not {stage!r}")
    if purpose not in PURPOSES:
        raise ValueError(f"purpose must be one of {PURPOSES}, not {purpose!r}")
    doc = {"format": REQUEST_FORMAT, "saved_at": now_iso(), "stage": stage, "paper_id": paper_id,
           "reviewer": reviewer.get("name"), "purpose": purpose, "provider": reviewer.get("provider"),
           "model": reviewer.get("model"), "region": reviewer.get("region", ""),
           "prompt_sha256": review_settings.prompt_sha256(system, user), "libraries": _library_versions(),
           "reviewer_settings": _reviewer_settings(reviewer),
           "request": request_for(reviewer, system, user, images, image_info)}
    return _json_safe(doc)


def save_request(path, *, reviewer, system, user, stage, paper_id, purpose, images=(), image_info=None):
    """Save the exact request (see request_for) with everything needed to send it again; returns the path.
    Never contains a key: only the NAME of the key variable is saved (credentials come from the machine at replay)."""
    doc = _request_doc(reviewer=reviewer, system=system, user=user, stage=stage, paper_id=paper_id, purpose=purpose,
                       images=images, image_info=image_info)
    key = _api_key(reviewer)
    if key and key in json.dumps(doc, ensure_ascii=False):
        raise ValueError("The request text contains the reviewer's API key; it was not saved")
    return _write_json_atomic(path, doc)


def _texts_of(provider, request):
    """(system, user) texts inside a saved request."""
    if provider == "mock":
        return request.get("system", ""), request.get("user", "")
    messages = request.get("messages") or []
    if provider == "bedrock":
        system = "".join(b.get("text", "") for b in request.get("system") or [] if isinstance(b, dict))
        content = messages[-1]["content"] if messages else []
        return system, "".join(b["text"] for b in content if isinstance(b, dict) and isinstance(b.get("text"), str))
    if provider == "anthropic":
        system = request.get("system", "")
        if isinstance(system, list):
            system = "".join(b.get("text", "") for b in system if isinstance(b, dict))
        content = messages[-1]["content"] if messages else []
        return system, "".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")
    if provider == "openai":
        system = "".join(m.get("content", "") for m in messages if m.get("role") == "system")
        user_messages = [m for m in messages if m.get("role") == "user"]
        content = user_messages[-1]["content"] if user_messages else ""
        if isinstance(content, str):
            return system, content
        return system, "".join(b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text")
    raise ValueError(f"Unknown provider {provider!r} in the saved request")


def load_request(path):
    """A saved request file as a dict, plus the convenience keys "system" and "user" (the texts in "request")."""
    path = Path(path)
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise ValueError(f"{path.name} is not a readable request file (not valid JSON: {e})") from None
    if not isinstance(doc, dict) or doc.get("format") != REQUEST_FORMAT:
        raise ValueError(f"{path.name} is not a saved AI request (format {REQUEST_FORMAT!r} expected)")
    missing = [k for k in ("stage", "paper_id", "reviewer", "provider", "model", "reviewer_settings", "request")
               if k not in doc]
    if missing:
        raise ValueError(f"{path.name} is incomplete: it has no {missing}")
    doc["system"], doc["user"] = _texts_of(doc["provider"], doc["request"])
    return doc


def image_placeholders(doc_or_request, provider=None):
    """The image placeholders of a saved request (dicts with sha256, n_bytes and the saved image_info), in order."""
    if provider is None:
        provider, request = doc_or_request["provider"], doc_or_request["request"]
    else:
        request = doc_or_request
    return [holder[key] for holder, key in _image_slots(provider, request)]


def _first_difference(saved, rebuilt, where="request"):
    if type(saved) is not type(rebuilt):
        return f"{where}: saved {_short(saved)}, rebuilt {_short(rebuilt)}"
    if isinstance(saved, dict):
        for k in list(saved) + [k for k in rebuilt if k not in saved]:
            if k not in rebuilt:
                return f"{where}.{k}: only in the saved file"
            if k not in saved:
                return f"{where}.{k}: missing in the saved file"
            diff = _first_difference(saved[k], rebuilt[k], f"{where}.{k}")
            if diff:
                return diff
        return ""
    if isinstance(saved, list):
        if len(saved) != len(rebuilt):
            return f"{where}: {len(saved)} items saved, {len(rebuilt)} rebuilt"
        for i, (a, b) in enumerate(zip(saved, rebuilt)):
            diff = _first_difference(a, b, f"{where}[{i}]")
            if diff:
                return diff
        return ""
    return "" if saved == rebuilt else f"{where}: saved {_short(saved)}, rebuilt {_short(rebuilt)}"


def _short(value, n=80):
    text = json.dumps(value, ensure_ascii=False)
    return text if len(text) <= n else text[: n - 1] + "…"


def rebuild_reviewer(doc):
    """The reviewer dict a saved request was made with (credentials are NOT in the file: the key variable is read
    from this machine's environment / .env when the request is sent)."""
    s = doc["reviewer_settings"]
    reviewer = {"name": doc["reviewer"], "label": f"Reviewer {doc['reviewer']} (replay)", "provider": s.get("provider"),
                "model": s.get("model"), "api_key_env": s.get("api_key_env", ""), "max_tokens": s.get("max_tokens"),
                "extra_request_fields": dict(s.get("extra_request_fields") or {})}
    if s.get("region"):
        reviewer["region"] = s["region"]
    if s.get("temperature") is not None:
        reviewer["temperature"] = s["temperature"]
    return reviewer


def replay_request(path, *, images=None, log_path=None, mock_reply=None):
    """Send a saved request again, exactly as it was sent (purpose "replay", logged like any AI call).

    Refuses (ValueError) a file whose request cannot be rebuilt exactly from its reviewer settings and texts (e.g.
    edited by hand), and images that are missing or not the saved ones (sha256). Mock requests need mock_reply."""
    doc = load_request(path)
    reviewer = rebuild_reviewer(doc)
    system, user = doc["system"], doc["user"]
    name = Path(path).name
    if (reviewer["provider"], reviewer["model"]) != (doc["provider"], doc["model"]):
        raise ValueError(f"the saved request cannot be rebuilt exactly: {name} says provider/model "
                         f"{doc['provider']}/{doc['model']} but its reviewer settings say "
                         f"{reviewer['provider']}/{reviewer['model']}")
    if doc.get("prompt_sha256") and review_settings.prompt_sha256(system, user) != doc["prompt_sha256"]:
        raise ValueError(f"the saved request cannot be rebuilt exactly: the prompt texts in {name} do not match its "
                         "prompt_sha256 (the file was changed after it was saved)")
    placeholders = image_placeholders(doc)
    images = [bytes(b) for b in (images or [])]
    if placeholders and not images:
        pages = "; ".join(_describe_image(p) for p in placeholders)
        raise ValueError(f"{name} was sent with {len(placeholders)} page image(s), which are not stored in the file: "
                         f"give them as images=[...] (render them again from: {pages})")
    if len(images) != len(placeholders):
        raise ValueError(f"{name} has {len(placeholders)} page image(s), but {len(images)} were given")
    for i, (image, placeholder) in enumerate(zip(images, placeholders), start=1):
        if hashlib.sha256(image).hexdigest() != placeholder.get("sha256"):
            raise ValueError(f"image {i} is not the image that was sent (its sha256 differs from the one in {name}): "
                             f"{_describe_image(placeholder)}")
    image_info = [{k: v for k, v in p.items() if k not in _PLACEHOLDER_KEYS} for p in placeholders]
    rebuilt = request_for(reviewer, system, user, images, image_info)
    if rebuilt != doc["request"]:
        raise ValueError(f"the saved request cannot be rebuilt exactly: {_first_difference(doc['request'], rebuilt)} "
                         f"({name} may have been edited by hand)")
    return call_model(reviewer, system, user, stage=doc["stage"], paper_id=doc["paper_id"], purpose="replay",
                      images=images, mock_reply=mock_reply, log_path=log_path)


def _describe_image(placeholder):
    info = {k: v for k, v in placeholder.items() if k not in _PLACEHOLDER_KEYS}
    where = ", ".join(f"{k} {v}" for k, v in info.items()) or "no source recorded"
    return f"{where} ({placeholder.get('n_bytes')} bytes, sha256 {str(placeholder.get('sha256'))[:12]}…)"


def describe_request(path_or_dict, max_user_chars=1500):
    """A readable summary of a saved request: who and what was asked, with which settings, and the prompts."""
    doc = load_request(path_or_dict) if isinstance(path_or_dict, (str, Path)) else dict(path_or_dict)
    if "system" not in doc or "user" not in doc:
        doc["system"], doc["user"] = _texts_of(doc["provider"], doc["request"])
    s = doc.get("reviewer_settings", {})
    system, user = doc["system"], doc["user"]
    libraries = ", ".join(f"{k} {v}" for k, v in (doc.get("libraries") or {}).items() if v) or "not recorded"
    placeholders = image_placeholders(doc)
    lines = [
        f"Saved AI request ({doc.get('format')}), saved {doc.get('saved_at', '?')}",
        f"  stage {doc['stage']} | paper {doc['paper_id']} | reviewer {doc['reviewer']} | purpose {doc.get('purpose', '?')}",
        f"  provider {doc['provider']} | model {doc['model']}" + (f" | region {doc['region']}" if doc.get("region") else ""),
        f"  settings: max_tokens {s.get('max_tokens')}"
        + (f", temperature {s['temperature']}" if "temperature" in s else ", temperature not set (provider default)")
        + f", extra request fields {json.dumps(s.get('extra_request_fields') or {}, ensure_ascii=False)}",
        f"  key variable: {s.get('api_key_env') or '-'} (the key itself is never saved; a replay uses this machine's)",
        f"  prompt_sha256 {doc.get('prompt_sha256')} | libraries: {libraries}",
        f"  sizes: system prompt {len(system):,} characters, user message {len(user):,} characters "
        f"(about {(len(system) + len(user)) // 4:,} tokens), {len(placeholders)} page image(s)",
    ]
    for i, p in enumerate(placeholders, start=1):
        lines.append(f"  image {i}: {_describe_image(p)}")
    lines += ["", "=== SYSTEM PROMPT ===", system, ""]
    shown = user[: max(0, int(max_user_chars))]
    title = "=== USER MESSAGE ===" if len(shown) == len(user) else \
        f"=== USER MESSAGE (first {len(shown):,} of {len(user):,} characters) ==="
    lines += [title, shown]
    if len(shown) < len(user):
        lines.append(f"[… {len(user) - len(shown):,} more characters not shown]")
    return "\n".join(lines)


# --- the call ------------------------------------------------------------------------------------------------------
def _judge(answer, reviewer):
    """(ok, error) for an answer the API returned."""
    stop = answer.stop_reason
    if stop in _BLOCKED_STOPS:
        return False, answer.note or f"{_BLOCKED_STOPS[stop]} (stop reason: {stop})"
    if not answer.text.strip():
        if stop == "max_tokens":
            return False, (f"the model returned an empty answer: the token limit (max_tokens = {reviewer['max_tokens']}) "
                           "was used up before any answer text (stop reason: max_tokens)")
        return False, f"the model returned an empty answer (stop reason: {stop or 'unknown'})"
    return True, ""


def _check_arguments(reviewer, system, user, stage, paper_id, purpose, images, mock_reply):
    if stage not in AI_STAGES:
        raise ValueError(f"AI may only be called for the stages {AI_STAGES}, not {stage!r}")
    if purpose not in PURPOSES:
        raise ValueError(f"purpose must be one of {PURPOSES}, not {purpose!r}")
    if not isinstance(reviewer, dict):
        raise TypeError("reviewer must be a dict (from review_settings.reviewers())")
    provider = reviewer.get("provider")
    if provider not in PROVIDERS:
        raise ValueError(f"Unknown provider {provider!r} for reviewer {reviewer.get('name')!r}: use one of {PROVIDERS}")
    for key in ("name", "model", "max_tokens"):
        if key not in reviewer:
            raise ValueError(f"The reviewer settings have no {key!r}")
    if provider == "bedrock" and not reviewer.get("region"):
        raise ValueError(f"Reviewer {reviewer['name']}: provider \"bedrock\" needs a region")
    if provider == "mock" and not callable(mock_reply):
        raise ValueError("The mock provider needs mock_reply (a function that returns the fake answer text)")
    if not isinstance(system, str) or not isinstance(user, str):
        raise TypeError("system and user must be texts")
    if not isinstance(paper_id, str) or not paper_id:
        raise ValueError("paper_id must be a non-empty text")
    if any(not isinstance(b, (bytes, bytearray)) for b in images):
        raise TypeError("images must be a list of PNG images as bytes")


def call_model(reviewer, system, user, *, stage, paper_id, purpose="initial", images=None, mock_reply=None,
               log_path=None, request_path=None, image_info=None):
    """Send one request (system text + one user message; PNG `images` go before the user text) and return a
    CallResult. Never raises for API problems (see the top of this file); raises ValueError/TypeError for
    mistakes in the code or the settings.

    reviewer   one entry of review_settings.reviewers()
    stage      "tiab_screening", "fulltext_screening" or "extraction" (anything else is refused)
    paper_id   the paper the request is about (logged)
    purpose    "initial"; "format_retry" when the model is asked again because its answer could not be used;
               "coverage_retry" when step 2 of the extraction asks again because code found numbers left out;
               "replay" when a saved request is sent again (replay_request)
    mock_reply provider "mock" only: a function returning the fake answer text
    log_path   the API log (default: logs/api_calls.jsonl of the configured output folder)
    request_path  if given, the exact request is saved there (save_request) BEFORE the first attempt
    image_info    one dict per image saved with its placeholder (e.g. {"pdf": ..., "page": 3, "dpi": 110})"""
    images = list(images or [])
    _check_arguments(reviewer, system, user, stage, paper_id, purpose, images, mock_reply)
    images = [bytes(b) for b in images]
    if request_path is not None:   # saved before any attempt, so a failed call can be reproduced too
        save_request(request_path, reviewer=reviewer, system=system, user=user, stage=stage, paper_id=paper_id,
                     purpose=purpose, images=images, image_info=image_info)
    elif image_info is not None:
        _image_info_list(images, image_info)
    settings = _ai_settings()
    retries, first_wait = settings["api_retries"], settings["retry_wait_seconds"]
    timeout = settings["request_timeout_seconds"]
    log_path = Path(log_path) if log_path else review_settings.run_paths().api_log
    provider, model = reviewer["provider"], reviewer["model"]
    key = _api_key(reviewer)
    base = {"stage": stage, "reviewer": reviewer["name"], "paper_id": paper_id, "provider": provider, "model": model,
            "purpose": purpose, "prompt_sha256": review_settings.prompt_sha256(system, user), "n_images": len(images)}

    started_at, total_latency, answer, ok, error, temporary = None, 0.0, None, False, "", False
    attempt = 0
    for attempt in range(1, retries + 2):
        time_start = now_iso()
        started_at = started_at or time_start
        t0 = time.monotonic()
        answer, error, temporary = None, "", False
        try:
            if provider == "mock":
                answer = _call_mock(reviewer, system, user, paper_id, purpose, mock_reply)
            else:
                try:
                    answer = _PROVIDER_CALLS[provider](reviewer, system, user, images, timeout, key)
                except _AttemptError:
                    raise
                except Exception as e:   # noqa: BLE001 - an unexpected library error must not stop the run
                    raise _AttemptError(f"unexpected error: {type(e).__name__}: {e}", temporary=False) from None
        except _AttemptError as e:
            error, temporary = scrub(e.message, key, (system, user)), e.temporary
        latency = time.monotonic() - t0
        total_latency += latency
        time_end = now_iso()
        ok = False
        if answer is not None:
            ok, error = _judge(answer, reviewer)
            error = scrub(error, key, (system, user)) if error else ""
        _append_log(log_path, {**base, "time_start": time_start, "time_end": time_end, "attempt": attempt, "ok": ok,
                               "error": error, "input_tokens": answer.input_tokens if answer else None,
                               "output_tokens": answer.output_tokens if answer else None,
                               "latency_s": round(latency, 3), "stop_reason": answer.stop_reason if answer else "",
                               "cache_read_tokens": answer.cache_read_tokens if answer else None,
                               "cache_write_tokens": answer.cache_write_tokens if answer else None})
        if answer is not None or not temporary or attempt > retries:
            break
        if provider != "mock":   # the mock simulates the retries without waiting
            time.sleep(retry_wait(first_wait, attempt))

    if answer is None:
        if temporary:
            error = f"temporary API error, gave up after {attempt} attempt{'s' if attempt > 1 else ''}: {error}"
        else:
            error = f"API error (not retried): {error}"
        error = scrub(error, key)
    return CallResult(ok=ok, text=answer.text if (answer is not None and ok) else "", provider=provider, model=model,
                      model_reported=answer.model_reported if answer else "",
                      input_tokens=answer.input_tokens if answer else None,
                      output_tokens=answer.output_tokens if answer else None,
                      stop_reason=answer.stop_reason if answer else "", latency_s=round(total_latency, 3),
                      attempts=attempt, error=error if not ok else "", started_at=started_at, finished_at=time_end)

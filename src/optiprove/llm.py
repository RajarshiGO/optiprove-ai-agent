"""A small, provider-shaped LLM layer.

* ``GeminiLLM``   - Google Gemini through the ``google-genai`` SDK, with retries.
* ``CachedLLM``   - wraps any LLM; identical requests replay from disk (record/replay).
* ``ScriptedLLM`` - deterministic fake for tests and keyless CI.

Every call is metered (tokens and dollars) so a run can enforce a budget.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import random
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

DEFAULT_MODEL = "gemini-3.5-flash-lite"

# USD per million tokens (input, output). Override with OPTIPROVE_PRICE_IN / _OUT.
PRICES = {
    "gemma-4": (0.0, 0.0),  # Gemma models are free of charge on the Gemini API
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-2.5-flash-lite": (0.10, 0.40),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-3-flash": (0.50, 3.00),
    "gemini-3-pro": (2.00, 12.00),
    # Estimates for newer models; set OPTIPROVE_PRICE_IN/_OUT to override.
    "gemini-3.5-flash": (0.50, 3.00),
    "gemini-3.5-flash-lite": (0.10, 0.40),
    "gemini-3.1-flash-lite": (0.10, 0.40),
}


class BudgetExceeded(RuntimeError):
    pass


@dataclass
class ToolSpec:
    name: str
    description: str
    parameters: dict  # JSON schema of the arguments


@dataclass
class ToolCall:
    name: str
    args: dict
    signature: str | None = None  # Gemini thought signature (base64), echoed back


@dataclass
class Message:
    role: str  # "user" | "model" | "tool"
    text: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_name: str = ""  # for role == "tool"
    tool_result: Any = None


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[ToolCall]
    input_tokens: int
    output_tokens: int
    cached: bool = False
    model: str = ""


class LLM(Protocol):
    model: str

    def chat(
        self,
        system: str,
        messages: list[Message],
        *,
        tools: list[ToolSpec] | None = None,
        json_schema: dict | None = None,
        temperature: float = 0.7,
    ) -> LLMResponse: ...


# --------------------------------------------------------------------------- metering
def price_of(model: str) -> tuple[float, float]:
    """USD per 1M (input, output) tokens. Longest matching prefix in PRICES wins."""
    if os.getenv("OPTIPROVE_PRICE_IN"):
        return float(os.environ["OPTIPROVE_PRICE_IN"]), float(os.getenv("OPTIPROVE_PRICE_OUT", 0))
    best = max((k for k in PRICES if model.startswith(k)), key=len, default=None)
    return PRICES[best] if best else (0.50, 3.00)


class Meter:
    """Thread-safe token/cost accounting per model, with an optional hard budget."""

    def __init__(self, model: str, budget_usd: float | None = None):
        self.model = model
        self.budget_usd = budget_usd
        self.calls = 0
        self.cached_calls = 0
        self.by_model: dict[str, dict[str, int]] = {}
        self._lock = threading.Lock()

    @property
    def input_tokens(self) -> int:
        return sum(v["in"] for v in self.by_model.values())

    @property
    def output_tokens(self) -> int:
        return sum(v["out"] for v in self.by_model.values())

    @property
    def cost_usd(self) -> float:
        total = 0.0
        for m, v in self.by_model.items():
            pin, pout = price_of(m)
            total += (v["in"] * pin + v["out"] * pout) / 1e6
        return total

    def check(self) -> None:
        if self.budget_usd is not None and self.cost_usd >= self.budget_usd:
            raise BudgetExceeded(f"budget ${self.budget_usd:.2f} reached")

    def add(self, r: LLMResponse) -> None:
        with self._lock:
            self.calls += 1
            if r.cached:
                self.cached_calls += 1
                return
            v = self.by_model.setdefault(r.model or self.model, {"calls": 0, "in": 0, "out": 0})
            v["calls"] += 1
            v["in"] += r.input_tokens
            v["out"] += r.output_tokens

    def snapshot(self) -> dict:
        return {
            "model": self.model,
            "calls": self.calls,
            "cached_calls": self.cached_calls,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cost_usd": round(self.cost_usd, 4),
            "by_model": {m: dict(v) for m, v in self.by_model.items()},
        }


class MeteredLLM:
    def __init__(self, inner: LLM, meter: Meter):
        self.inner, self.meter, self.model = inner, meter, inner.model

    def chat(self, system, messages, **kw) -> LLMResponse:
        self.meter.check()
        r = self.inner.chat(system, messages, **kw)
        self.meter.add(r)
        return r


# --------------------------------------------------------------------------- Gemini
def _is_transient(e: BaseException) -> bool:
    """Timeouts and dropped connections, whatever HTTP library the SDK uses underneath."""
    names = {c.__name__ for c in type(e).__mro__}
    return any(
        ("Timeout" in n or "Connect" in n or n in ("RemoteProtocolError", "ReadError"))
        for n in names
    )


class GeminiLLM:
    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        thinking_budget: int | None = None,
        max_retries: int = 6,
        timeout_s: float = 120,
    ):
        from google import genai
        from google.genai import types

        key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not key:
            raise RuntimeError("Set GEMINI_API_KEY (see .env.example)")
        # A hard per-request timeout: a stalled call must not hang a whole run.
        self.client = genai.Client(
            api_key=key, http_options=types.HttpOptions(timeout=int(timeout_s * 1000))
        )
        self.model = model or os.getenv("OPTIPROVE_MODEL", DEFAULT_MODEL)
        self.thinking_budget = thinking_budget
        self.max_retries = max_retries

    def _contents(self, messages: list[Message]):
        from google.genai import types

        out = []
        for m in messages:
            if m.role == "user":
                out.append(types.Content(role="user", parts=[types.Part(text=m.text)]))
            elif m.role == "model":
                parts = [types.Part(text=m.text)] if m.text else []
                parts += [
                    types.Part(
                        function_call=types.FunctionCall(name=c.name, args=c.args),
                        thought_signature=base64.b64decode(c.signature) if c.signature else None,
                    )
                    for c in m.tool_calls
                ]
                out.append(types.Content(role="model", parts=parts))
            elif m.role == "tool":
                result = (
                    m.tool_result if isinstance(m.tool_result, dict) else {"result": m.tool_result}
                )
                out.append(
                    types.Content(
                        role="user",
                        parts=[
                            types.Part.from_function_response(name=m.tool_name, response=result)
                        ],
                    )
                )
        return out

    def chat(self, system, messages, *, tools=None, json_schema=None, temperature=0.7, sample=0):
        from google.genai import errors, types

        cfg: dict[str, Any] = {"system_instruction": system, "temperature": temperature}
        if tools:
            cfg["tools"] = [
                types.Tool(
                    function_declarations=[
                        types.FunctionDeclaration(
                            name=t.name,
                            description=t.description,
                            parameters_json_schema=t.parameters,
                        )
                        for t in tools
                    ]
                )
            ]
            cfg["automatic_function_calling"] = types.AutomaticFunctionCallingConfig(disable=True)
        if json_schema:
            cfg["response_mime_type"] = "application/json"
            cfg["response_json_schema"] = json_schema
        if self.thinking_budget is not None:
            cfg["thinking_config"] = types.ThinkingConfig(thinking_budget=self.thinking_budget)

        for attempt in range(self.max_retries):
            try:
                resp = self.client.models.generate_content(
                    model=self.model,
                    contents=self._contents(messages),
                    config=types.GenerateContentConfig(**cfg),
                )
                break
            except errors.APIError as e:
                code = getattr(e, "code", None)
                if code not in (429, 500, 502, 503, 504) or attempt == self.max_retries - 1:
                    raise
                time.sleep(min(60, 2**attempt + random.random()))
            except Exception as e:  # noqa: BLE001 - transport errors vary by SDK version
                if not _is_transient(e) or attempt == self.max_retries - 1:
                    raise
                time.sleep(min(60, 2**attempt + random.random()))
        u = resp.usage_metadata
        calls = []
        parts = (
            (resp.candidates[0].content.parts or [])
            if resp.candidates and resp.candidates[0].content
            else []
        )
        for part in parts:
            if part.function_call:
                sig = getattr(part, "thought_signature", None)
                calls.append(
                    ToolCall(
                        part.function_call.name,
                        dict(part.function_call.args or {}),
                        base64.b64encode(sig).decode() if sig else None,
                    )
                )
        # Join visible text parts ourselves (skips thoughts and function calls quietly).
        text = "".join(
            p.text for p in parts if getattr(p, "text", None) and not getattr(p, "thought", False)
        )
        out_tokens = (u.candidates_token_count or 0) + (u.thoughts_token_count or 0) if u else 0
        return LLMResponse(
            text, calls, (u.prompt_token_count or 0) if u else 0, out_tokens, model=self.model
        )


# --------------------------------------------------------------------------- fallback
class FallbackLLM:
    """Try models in order. A model that stays overloaded (429/5xx/timeouts after its own
    retries) hands the request to the next one, so one busy endpoint cannot stall a run."""

    def __init__(self, models: list[LLM]):
        if not models:
            raise ValueError("need at least one model")
        self.models = models
        self.model = models[0].model
        self.fallbacks = 0
        self._lock = threading.Lock()

    def chat(self, system, messages, **kw):
        last: Exception | None = None
        for i, m in enumerate(self.models):
            try:
                r = m.chat(system, messages, **kw)
                if i:
                    with self._lock:
                        self.fallbacks += 1
                return r
            except Exception as e:  # noqa: BLE001
                if not _is_overload(e):
                    raise
                last = e
        raise last  # type: ignore[misc]


def _is_overload(e: BaseException) -> bool:
    return getattr(e, "code", None) in (429, 500, 502, 503, 504) or _is_transient(e)


# --------------------------------------------------------------------------- cache
class CachedLLM:
    """Content-addressed response cache. Makes runs reproducible and re-runs free.

    ``sample`` lets callers ask for several *different* samples of the same prompt.
    """

    def __init__(
        self,
        inner: LLM | None,
        cache_dir: Path,
        model: str | None = None,
        replay_only: bool = False,
    ):
        self.inner = inner
        self.model = model or inner.model
        self.dir = Path(cache_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.replay_only = replay_only

    def _key(self, system, messages, tools, json_schema, temperature, sample) -> str:
        blob = json.dumps(
            {
                "m": self.model,
                "s": system,
                "t": temperature,
                "k": sample,
                "msgs": [
                    m.__dict__ | {"tool_calls": [c.__dict__ for c in m.tool_calls]}
                    for m in messages
                ],
                "tools": [t.__dict__ for t in tools or []],
                "schema": json_schema,
            },
            sort_keys=True,
            default=str,
        )
        return hashlib.sha256(blob.encode()).hexdigest()[:32]

    def chat(
        self, system, messages, *, tools=None, json_schema=None, temperature=0.7, sample: int = 0
    ):
        key = self._key(system, messages, tools, json_schema, temperature, sample)
        path = self.dir / f"{key}.json"
        if path.exists():
            d = json.loads(path.read_text())
            return LLMResponse(
                d["text"],
                [ToolCall(**c) for c in d["tool_calls"]],
                d["input_tokens"],
                d["output_tokens"],
                cached=True,
                model=d.get("model", self.model),
            )
        if self.replay_only or self.inner is None:
            raise KeyError(f"no cached response for request {key} (replay-only mode)")
        r = self.inner.chat(
            system, messages, tools=tools, json_schema=json_schema, temperature=temperature
        )
        path.write_text(
            json.dumps(
                {
                    "text": r.text,
                    "tool_calls": [c.__dict__ for c in r.tool_calls],
                    "input_tokens": r.input_tokens,
                    "output_tokens": r.output_tokens,
                    "model": r.model,
                }
            )
        )
        return r


# --------------------------------------------------------------------------- fake
class ScriptedLLM:
    """Returns responses from a function of (system, messages, tools). For tests."""

    model = "scripted"

    def __init__(
        self, fn: Callable[[str, list[Message], list[ToolSpec] | None], LLMResponse | str]
    ):
        self.fn = fn

    def chat(self, system, messages, *, tools=None, json_schema=None, temperature=0.7, sample=0):
        r = self.fn(system, messages, tools)
        if isinstance(r, str):
            r = LLMResponse(r, [], len(system) // 4, len(r) // 4)
        return r

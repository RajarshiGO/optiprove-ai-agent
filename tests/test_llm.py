"""LLM layer: fallback chain, per-model metering, record/replay cache."""

import pytest

from optiprove.llm import (
    CachedLLM,
    FallbackLLM,
    LLMResponse,
    Message,
    Meter,
    MeteredLLM,
    ScriptedLLM,
)


class Overloaded(Exception):
    code = 503


class Busy:
    model = "busy-model"

    def __init__(self):
        self.calls = 0

    def chat(self, system, messages, **kw):
        self.calls += 1
        raise Overloaded("high demand")


def ok(model):
    s = ScriptedLLM(lambda *a: LLMResponse("hi", [], 10, 5, model=model))
    s.model = model
    return s


def test_fallback_moves_on_when_primary_is_overloaded():
    busy = Busy()
    llm = FallbackLLM([busy, ok("backup")])
    r = llm.chat("sys", [Message("user", "x")])
    assert r.text == "hi" and r.model == "backup" and busy.calls == 1 and llm.fallbacks == 1


def test_fallback_does_not_hide_real_errors():
    class Broken:
        model = "broken"

        def chat(self, *a, **k):
            raise ValueError("bad request")

    with pytest.raises(ValueError):
        FallbackLLM([Broken(), ok("backup")]).chat("s", [Message("user", "x")])


def test_meter_prices_each_model_separately():
    m = Meter("primary")
    m.add(LLMResponse("", [], 1_000_000, 0, model="gemma-4-31b-it"))  # free
    m.add(LLMResponse("", [], 1_000_000, 0, model="gemini-3.5-flash"))  # paid
    snap = m.snapshot()
    assert snap["by_model"]["gemma-4-31b-it"]["in"] == 1_000_000
    assert snap["cost_usd"] == pytest.approx(0.50)


def test_cache_replays_identical_requests_for_free(tmp_path):
    inner = ok("m")
    meter = Meter("m")
    llm = MeteredLLM(CachedLLM(inner, tmp_path, model="m"), meter)
    a = llm.chat("s", [Message("user", "same")])
    b = llm.chat("s", [Message("user", "same")])
    assert not a.cached and b.cached and meter.cached_calls == 1
    replay = CachedLLM(None, tmp_path, model="m", replay_only=True)
    assert replay.chat("s", [Message("user", "same")]).text == "hi"
    with pytest.raises(KeyError):
        replay.chat("s", [Message("user", "different")])

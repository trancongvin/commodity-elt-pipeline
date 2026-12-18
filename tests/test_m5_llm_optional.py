"""Unit tests for Member 5 Optional LLM commentary module (mocked HTTP, zero real key usage)."""

from __future__ import annotations

import httpx
import pytest
from fastapi.testclient import TestClient

from api.llm_optional import (
    DEFAULT_GROQ_MODEL,
    GEMINI_CHAT_URL,
    GROQ_CHAT_URL,
    _clear_commentary_cache,
    generate_llm_commentary,
)
from api.main import app
from api.schemas import AnalysisResponse


@pytest.fixture(autouse=True)
def _reset_cache() -> None:
    _clear_commentary_cache()


def _sample_analysis(feed: str = "spot") -> AnalysisResponse:
    unit = "USD/oz" if feed == "spot" else "USD/share"
    return AnalysisResponse(
        symbol="GOLD",
        feed=feed,  # type: ignore[arg-type]
        unit=unit,
        granularity="daily",
        month=None,
        latest_close=3694.82,
        period_return_pct=-9.32,
        rolling_volatility=1.24,
        ma_7_latest=3715.10,
        trend_signal="Bearish",
        summary_bullets=[
            f"Asset: GOLD ({feed.upper()} feed).",
            f"Latest closing price: 3694.82 {unit}.",
            "Trend signal: Bearish.",
        ],
    )


def test_llm_disabled_when_api_key_empty(monkeypatch) -> None:
    monkeypatch.delenv("LLM_API_KEY", raising=False)
    res = generate_llm_commentary(symbol="GOLD", feed="spot", analysis=_sample_analysis("spot"))
    assert res.enabled is False
    assert res.symbol == "GOLD"
    assert res.model is None
    assert "disabled" in res.commentary.lower()


def test_llm_enabled_groq_grounded_metrics(monkeypatch) -> None:
    captured: dict = {}

    def fake_post(url: str, headers: dict, json: dict, timeout: float):
        captured["url"] = url
        captured["headers"] = headers
        captured["json"] = json
        captured["timeout"] = timeout
        return httpx.Response(
            200,
            json={
                "model": DEFAULT_GROQ_MODEL,
                "choices": [{"message": {"content": "Gold spot is in a Bearish phase at 3694.82 USD/oz (-9.32%)."}}],
            },
            request=httpx.Request("POST", url),
        )

    monkeypatch.setenv("LLM_API_KEY", "gsk_test_dummy_key")
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.setenv("LLM_MODEL", DEFAULT_GROQ_MODEL)
    monkeypatch.setattr("api.llm_optional.httpx.post", fake_post)

    res = generate_llm_commentary(symbol="GOLD", feed="spot", analysis=_sample_analysis("spot"))
    assert res.enabled is True
    assert res.model == DEFAULT_GROQ_MODEL
    assert "3694.82 USD/oz" in res.commentary
    assert captured["url"] == GROQ_CHAT_URL
    assert captured["timeout"] == 10.0
    assert captured["headers"]["Authorization"] == "Bearer gsk_test_dummy_key"
    assert captured["json"]["reasoning_effort"] == "low"
    assert captured["json"]["max_tokens"] == 512
    user_msg = captured["json"]["messages"][1]["content"]
    assert "3694.8200 USD/oz" in user_msg
    assert "-9.32%" in user_msg
    assert "Bearish" in user_msg


def test_llm_groq_autoupgrades_deprecated_llama_model(monkeypatch) -> None:
    captured: dict = {}

    def fake_post(url: str, headers: dict, json: dict, timeout: float):
        captured["model"] = json["model"]
        return httpx.Response(
            200,
            json={"model": DEFAULT_GROQ_MODEL, "choices": [{"message": {"content": "Upgraded model ok."}}]},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setenv("LLM_API_KEY", "gsk_test_dummy_key")
    monkeypatch.setenv("LLM_MODEL", "llama-3.1-8b-instant")
    monkeypatch.setattr("api.llm_optional.httpx.post", fake_post)

    res = generate_llm_commentary(symbol="GOLD", feed="spot", analysis=_sample_analysis("spot"))
    assert res.enabled is True
    assert captured["model"] == DEFAULT_GROQ_MODEL


@pytest.mark.parametrize("dummy_key", ["AIza_test_dummy_key", "AQ.test_dummy_key"])
def test_llm_enabled_gemini_autodetects_endpoint_and_model(monkeypatch, dummy_key: str) -> None:
    captured: dict = {}

    def fake_post(url: str, headers: dict, json: dict, timeout: float):
        captured["url"] = url
        captured["json"] = json
        return httpx.Response(
            200,
            json={
                "model": "gemini-4-hydrogen",
                "choices": [{"message": {"content": "ETF GOLD proxy trades at 3694.82 USD/share with Bearish momentum."}}],
            },
            request=httpx.Request("POST", url),
        )

    monkeypatch.setenv("LLM_API_KEY", dummy_key)
    monkeypatch.delenv("LLM_BASE_URL", raising=False)
    monkeypatch.setenv("LLM_MODEL", DEFAULT_GROQ_MODEL)
    monkeypatch.setattr("api.llm_optional.httpx.post", fake_post)

    res = generate_llm_commentary(symbol="GOLD", feed="etf", analysis=_sample_analysis("etf"))
    assert res.enabled is True
    assert captured["url"] == GEMINI_CHAT_URL
    assert captured["json"]["model"] == "gemini-4-hydrogen"
    assert captured["json"]["reasoning_effort"] == "low"
    assert captured["json"]["max_tokens"] == 512
    assert res.model == "gemini-4-hydrogen"


def test_llm_caches_identical_requests_within_ttl(monkeypatch) -> None:
    calls = []

    def fake_post(url: str, headers: dict, json: dict, timeout: float):
        calls.append(url)
        return httpx.Response(
            200,
            json={"model": DEFAULT_GROQ_MODEL, "choices": [{"message": {"content": "Cached ok."}}]},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setenv("LLM_API_KEY", "gsk_test_dummy_key")
    monkeypatch.setattr("api.llm_optional.httpx.post", fake_post)

    analysis = _sample_analysis("spot")
    r1 = generate_llm_commentary(symbol="GOLD", feed="spot", analysis=analysis)
    r2 = generate_llm_commentary(symbol="GOLD", feed="spot", analysis=analysis)
    assert r1.commentary == "Cached ok."
    assert r2.commentary == "Cached ok."
    assert len(calls) == 1


def test_llm_handles_upstream_http_error_gracefully(monkeypatch) -> None:
    calls = []

    def fake_post(url: str, headers: dict, json: dict, timeout: float):
        calls.append(url)
        req = httpx.Request("POST", url)
        return httpx.Response(429, json={"error": "rate_limit"}, request=req)

    monkeypatch.setenv("LLM_API_KEY", "gsk_test_dummy_key")
    monkeypatch.setattr("api.llm_optional.httpx.post", fake_post)

    res = generate_llm_commentary(symbol="OIL", feed="spot", analysis=None)
    assert res.enabled is True
    assert res.symbol == "OIL"
    assert "429" in res.commentary
    assert len(calls) == 1


@pytest.mark.parametrize("statuses", [[503, 200], [503, 503, 503]])
def test_llm_retries_503_with_a_limit(monkeypatch, statuses) -> None:
    calls = []
    delays = []

    def fake_post(url: str, headers: dict, json: dict, timeout: float):
        status = statuses[len(calls)]
        calls.append(status)
        body = {"choices": [{"message": {"content": "Recovered"}}]} if status == 200 else {}
        return httpx.Response(status, json=body, request=httpx.Request("POST", url))

    monkeypatch.setenv("LLM_API_KEY", "gsk_test_dummy_key")
    monkeypatch.setattr("api.llm_optional.httpx.post", fake_post)
    monkeypatch.setattr("api.llm_optional.time.sleep", delays.append)
    monkeypatch.setattr("api.llm_optional.random.uniform", lambda a, b: 0)
    result = generate_llm_commentary(symbol="GOLD")

    assert calls == statuses
    assert delays == ([0.5] if len(statuses) == 2 else [0.5, 1.0])
    assert result.commentary == ("Recovered" if statuses[-1] == 200 else "Optional LLM service temporarily unavailable (HTTP 503).")


def test_llm_retries_timeout_then_recovers(monkeypatch) -> None:
    calls = []
    delays = []

    def fake_post(url, **kwargs):
        calls.append(url)
        if len(calls) == 1:
            raise httpx.ReadTimeout("timeout")
        return httpx.Response(200, json={"choices": [{"message": {"content": "Recovered"}}]}, request=httpx.Request("POST", url))

    monkeypatch.setenv("LLM_API_KEY", "gsk_test_dummy_key")
    monkeypatch.setattr("api.llm_optional.httpx.post", fake_post)
    monkeypatch.setattr("api.llm_optional.time.sleep", delays.append)
    monkeypatch.setattr("api.llm_optional.random.uniform", lambda a, b: 0)
    assert generate_llm_commentary("GOLD").commentary == "Recovered"
    assert len(calls) == 2
    assert delays == [0.5]


def test_post_llm_route_wires_db_analysis_when_enabled(monkeypatch) -> None:
    sample_rows = [
        {"bucket_start_utc": "2026-12-09T00:00:00Z", "open": 80.0, "high": 82.0, "low": 79.0, "close": 81.0, "volume": 100.0, "pct_change": 1.0, "ma_7": 79.5, "volatility": 1.1},
        {"bucket_start_utc": "2026-12-10T00:00:00Z", "open": 81.0, "high": 84.0, "low": 80.5, "close": 83.0, "volume": 120.0, "pct_change": 2.47, "ma_7": 80.2, "volatility": 1.2},
    ]
    seen: dict = {}

    def fake_fetch(symbol: str, granularity: str, year_month: str | None = None, feed_type: str = "spot"):
        seen["fetch"] = (symbol, granularity, year_month, feed_type)
        return sample_rows

    def fake_post(url: str, headers: dict, json: dict, timeout: float):
        seen["prompt"] = json["messages"][1]["content"]
        return httpx.Response(
            200,
            json={"model": "gemini-4-hydrogen", "choices": [{"message": {"content": "OIL spot bullish."}}]},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setenv("LLM_API_KEY", "AQ.test_dummy_key")
    monkeypatch.setattr("api.main.fetch_aggregated_prices", fake_fetch)
    monkeypatch.setattr("api.llm_optional.httpx.post", fake_post)

    client = TestClient(app)
    resp = client.post("/api/v1/analysis/llm", json={"symbol": "OIL", "feed": "spot", "granularity": "daily"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["enabled"] is True
    assert body["commentary"] == "OIL spot bullish."
    assert seen["fetch"] == ("OIL", "daily", None, "spot")
    assert "83.0000 USD/bbl" in seen["prompt"]

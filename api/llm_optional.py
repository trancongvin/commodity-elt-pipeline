"""Optional (OP) LLM Market Commentary integration (Member 5 ownership).

Runs ONLY when `LLM_API_KEY` is configured in environment / `.env`.
Core ELT pipeline and quantitative FastAPI endpoints work 100% without it.
"""

from __future__ import annotations

import logging
import os
import random
import threading
import time
from typing import Any

import httpx

from api.schemas import AnalysisResponse, CanonicalSymbol, FeedType, LLMAnalysisResponse

logger = logging.getLogger(__name__)

GROQ_CHAT_URL = "https://api.groq.com/openai/v1/chat/completions"
GEMINI_CHAT_URL = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"

DEFAULT_GROQ_MODEL = "openai/gpt-oss-20b"
DEFAULT_GEMINI_MODEL = "gemini-4-hydrogen"
DEPRECATED_GROQ_MODELS = {"llama-3.1-8b-instant"}

DEFAULT_TIMEOUT_SECONDS = 10.0
DEFAULT_CACHE_TTL_SECONDS = 120.0
TRANSIENT_STATUS_CODES = {502, 503}

_CACHE_LOCK = threading.Lock()
_COMMENTARY_CACHE: dict[tuple[Any, ...], tuple[float, LLMAnalysisResponse]] = {}


def _clear_commentary_cache() -> None:
    """Clear in-memory LLM response cache (used in tests)."""
    with _CACHE_LOCK:
        _COMMENTARY_CACHE.clear()


def _resolve_float_env(name: str, default: float) -> float:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = float(raw)
        return value if value > 0 else default
    except ValueError:
        return default


def _resolve_llm_target(api_key: str) -> tuple[str, str]:
    """Resolve OpenAI-compatible endpoint URL and model from environment settings."""
    is_gemini_key = api_key.startswith(("AIza", "AQ."))

    base_url = os.environ.get("LLM_BASE_URL", "").strip()
    if not base_url:
        base_url = GEMINI_CHAT_URL if is_gemini_key else GROQ_CHAT_URL

    configured_model = os.environ.get("LLM_MODEL", "").strip()
    if is_gemini_key:
        if not configured_model or configured_model in DEPRECATED_GROQ_MODELS or configured_model == DEFAULT_GROQ_MODEL:
            model = DEFAULT_GEMINI_MODEL
        else:
            model = configured_model
    elif configured_model and configured_model not in DEPRECATED_GROQ_MODELS:
        model = configured_model
    else:
        model = DEFAULT_GROQ_MODEL

    return base_url, model


def _build_grounded_messages(
    symbol: CanonicalSymbol,
    feed: FeedType,
    analysis: AnalysisResponse | None,
) -> list[dict[str, str]]:
    """Build concise system + user prompt grounded strictly in computed mart metrics."""
    system_prompt = (
        "You are a concise commodity market analyst. "
        "Summarize market movement in 2-3 short sentences using ONLY the supplied quantitative metrics. "
        "Never invent numbers or facts not present in the metrics, and state the price unit clearly."
    )

    if analysis is None:
        user_prompt = (
            f"Asset: {symbol} | Feed: {feed.upper()}. "
            "No quantitative metrics were supplied for the current filter; provide a brief neutral note."
        )
    else:
        ma7_str = f"{analysis.ma_7_latest:.2f} {analysis.unit}" if analysis.ma_7_latest is not None else "N/A"
        vol_str = f"{analysis.rolling_volatility:.2f}%" if analysis.rolling_volatility is not None else "N/A"
        bullets_text = "; ".join(analysis.summary_bullets)
        user_prompt = (
            f"Asset: {analysis.symbol} | Feed: {analysis.feed.upper()} | Unit: {analysis.unit}\n"
            f"Timeframe: {analysis.granularity} | Month filter: {analysis.month or 'All available'}\n"
            f"Latest close: {analysis.latest_close:.4f} {analysis.unit}\n"
            f"Period return: {analysis.period_return_pct:+.2f}%\n"
            f"MA7: {ma7_str} | Rolling volatility: {vol_str} | Trend signal: {analysis.trend_signal}\n"
            f"Key bullets: {bullets_text}"
        )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def _build_cache_key(
    symbol: CanonicalSymbol,
    feed: FeedType,
    model: str,
    analysis: AnalysisResponse | None,
) -> tuple[Any, ...]:
    return (
        symbol,
        feed,
        model,
        analysis.granularity if analysis else None,
        analysis.month if analysis else None,
        round(analysis.latest_close, 6) if analysis else None,
    )


def generate_llm_commentary(
    symbol: CanonicalSymbol,
    feed: FeedType = "spot",
    analysis: AnalysisResponse | None = None,
) -> LLMAnalysisResponse:
    """Return optional AI commentary or a clean disabled status if LLM_API_KEY is empty."""
    api_key = os.environ.get("LLM_API_KEY", "").strip()
    if not api_key:
        return LLMAnalysisResponse(
            enabled=False,
            symbol=symbol,
            commentary="Optional LLM module is disabled (set LLM_API_KEY to enable).",
            model=None,
        )

    base_url, model = _resolve_llm_target(api_key)
    cache_ttl = _resolve_float_env("LLM_CACHE_TTL_SECONDS", DEFAULT_CACHE_TTL_SECONDS)
    cache_key = _build_cache_key(symbol=symbol, feed=feed, model=model, analysis=analysis)

    now = time.monotonic()
    with _CACHE_LOCK:
        cached = _COMMENTARY_CACHE.get(cache_key)
        if cached and (now - cached[0]) < cache_ttl:
            return cached[1]

    timeout_seconds = _resolve_float_env("LLM_TIMEOUT_SECONDS", DEFAULT_TIMEOUT_SECONDS)
    payload: dict[str, Any] = {
        "model": model,
        "messages": _build_grounded_messages(symbol=symbol, feed=feed, analysis=analysis),
        "temperature": 0.2,
        "max_tokens": 512,
    }
    if base_url == GEMINI_CHAT_URL or model.startswith(("gemini-4", "openai/gpt-oss")):
        payload["reasoning_effort"] = "low"

    try:
        for attempt in range(3):
            try:
                response = httpx.post(
                    base_url,
                    headers={
                        "Authorization": f"Bearer {api_key}",
                        "Content-Type": "application/json",
                    },
                    json=payload,
                    timeout=timeout_seconds,
                )
            except httpx.RequestError as exc:
                if attempt == 2:
                    raise
                logger.warning("Optional LLM transient request failure %s (attempt %s/3)", type(exc).__name__, attempt + 1)
                time.sleep(0.5 * (2 ** attempt) + random.uniform(0, 0.25))
                continue
            if response.status_code not in TRANSIENT_STATUS_CODES or attempt == 2:
                break
            logger.warning("Optional LLM upstream HTTP %s (attempt %s/3)", response.status_code, attempt + 1)
            time.sleep(0.5 * (2 ** attempt) + random.uniform(0, 0.25))
        response.raise_for_status()
        data = response.json()
        choices = data.get("choices") or []
        content = ""
        if choices and isinstance(choices[0], dict):
            message = choices[0].get("message") or {}
            if isinstance(message, dict):
                content = str(message.get("content", "")).strip()

        if not content:
            raise ValueError("Empty LLM commentary response")

        result = LLMAnalysisResponse(
            enabled=True,
            symbol=symbol,
            commentary=content,
            model=str(data.get("model") or model),
        )
        with _CACHE_LOCK:
            _COMMENTARY_CACHE[cache_key] = (time.monotonic(), result)
        return result
    except httpx.HTTPStatusError as exc:
        logger.warning("Optional LLM upstream HTTP error %s for %s/%s", exc.response.status_code, symbol, feed)
        return LLMAnalysisResponse(
            enabled=True,
            symbol=symbol,
            commentary=f"Optional LLM service temporarily unavailable (HTTP {exc.response.status_code}).",
            model=model,
        )
    except (httpx.RequestError, ValueError) as exc:
        logger.warning("Optional LLM request failed for %s/%s: %s", symbol, feed, type(exc).__name__)
        return LLMAnalysisResponse(
            enabled=True,
            symbol=symbol,
            commentary="Optional LLM service is temporarily unavailable.",
            model=model,
        )

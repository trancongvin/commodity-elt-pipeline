"""FastAPI serving layer reading PostgreSQL marts (Member 3 ownership; Optional LLM by Member 5)."""

from __future__ import annotations
## This is change is to chceck the pipiline trigger 

import os

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from api.analysis import compute_asset_analysis
from api.db import fetch_aggregated_prices, fetch_monthly_summary, get_database_url
from api.llm_optional import generate_llm_commentary
from api.schemas import (
    AnalysisResponse,
    AssetInfo,
    CanonicalSymbol,
    FeedType,
    Granularity,
    HealthResponse,
    LLMAnalysisRequest,
    LLMAnalysisResponse,
    MonthlySummaryResponse,
    PricesResponse,
)
from ingestion.config import ASSETS

app = FastAPI(
    title="Commodity ELT Analytics API",
    description="REST API serving Gold, NatGas, and Oil mart tables (Spot & ETF feeds) from PostgreSQL.",
    version="0.2.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


def _resolve_unit(symbol: CanonicalSymbol, feed: FeedType) -> str:
    """Return display unit matching the selected feed without mixing Spot and ETF units."""
    return ASSETS[symbol]["unit"] if feed == "spot" else ASSETS[symbol]["etf_unit"]


@app.get("/api/v1/health", response_model=HealthResponse)
def health_check() -> HealthResponse:
    """Liveness check showing DB & optional LLM configuration status."""
    return HealthResponse(
        status="ok",
        database_configured=bool(get_database_url()),
        llm_enabled=bool(os.environ.get("LLM_API_KEY", "").strip()),
    )


@app.get("/api/v1/assets", response_model=list[AssetInfo])
def list_assets() -> list[AssetInfo]:
    """Return canonical asset metadata matching ingestion/config.py."""
    return [
        AssetInfo(
            symbol=sym,  # type: ignore[arg-type]
            name=meta["name"],
            unit=meta["unit"],
            etf_ticker=meta["alpaca"],
            etf_unit=meta["etf_unit"],
        )
        for sym, meta in ASSETS.items()
    ]


@app.get("/api/v1/prices", response_model=PricesResponse)
def get_prices(
    symbol: CanonicalSymbol = Query("GOLD"),
    feed: FeedType = Query("spot"),
    granularity: Granularity = Query("daily"),
    month: str | None = Query(None, pattern=r"^\d{4}-\d{2}$"),
) -> PricesResponse:
    """Return aggregated OHLCV + indicator time series for the dashboard Graph panel."""
    try:
        rows = fetch_aggregated_prices(
            symbol=symbol,
            granularity=granularity,
            year_month=month,
            feed_type=feed,
        )
    except NotImplementedError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    return PricesResponse(
        symbol=symbol,
        feed=feed,
        unit=_resolve_unit(symbol, feed),
        granularity=granularity,
        month=month,
        points=rows,
    )


@app.get("/api/v1/monthly-summary", response_model=MonthlySummaryResponse)
def get_monthly_summary(
    symbol: CanonicalSymbol = Query("GOLD"),
    feed: FeedType = Query("spot"),
) -> MonthlySummaryResponse:
    """Return monthly summary cards/table from `mart.monthly_summary` for the chosen feed."""
    try:
        rows = fetch_monthly_summary(symbol=symbol, feed_type=feed)
    except NotImplementedError as exc:
        raise HTTPException(status_code=501, detail=str(exc)) from exc
    return MonthlySummaryResponse(
        symbol=symbol,
        feed=feed,
        unit=_resolve_unit(symbol, feed),
        months=rows,
    )



@app.get("/api/v1/analysis", response_model=AnalysisResponse)
def get_analysis(
    symbol: CanonicalSymbol = Query("GOLD"),
    feed: FeedType = Query("spot"),
    granularity: Granularity = Query("daily"),
    month: str | None = Query(None, pattern=r"^\d{4}-\d{2}$"),
) -> AnalysisResponse:
    """Return quantitative KPI summary and trend signal."""

    try:
        rows = fetch_aggregated_prices(
            symbol=symbol,
            granularity=granularity,
            year_month=month,
            feed_type=feed,
        )

        if not rows:
            raise HTTPException(
                status_code=404,
                detail="No price data available for the selected period",
            )

        if float(rows[0]["close"]) == 0:
            raise HTTPException(
                status_code=422,
                detail="Initial closing price cannot be zero",
            )

        return compute_asset_analysis(
            symbol=symbol,
            granularity=granularity,
            rows=rows,
            month=month,
            feed=feed,
        )

    except NotImplementedError as exc:
        raise HTTPException(
            status_code=501,
            detail=str(exc),
        ) from exc



@app.post("/api/v1/analysis/llm", response_model=LLMAnalysisResponse)
def post_llm_analysis(payload: LLMAnalysisRequest) -> LLMAnalysisResponse:
    """Optional (OP) endpoint: generate LLM commentary when LLM_API_KEY is configured."""
    if not os.environ.get("LLM_API_KEY", "").strip():
        return generate_llm_commentary(symbol=payload.symbol, feed=payload.feed, analysis=None)

    analysis = None
    try:
        rows = fetch_aggregated_prices(
            symbol=payload.symbol,
            granularity=payload.granularity,
            year_month=payload.month,
            feed_type=payload.feed,
        )
        if rows and float(rows[0]["close"]) != 0:
            analysis = compute_asset_analysis(
                symbol=payload.symbol,
                granularity=payload.granularity,
                rows=rows,
                month=payload.month,
                feed=payload.feed,
            )
    except Exception:
        analysis = None

    return generate_llm_commentary(symbol=payload.symbol, feed=payload.feed, analysis=analysis)

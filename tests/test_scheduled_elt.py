"""Unit tests for standalone scheduled ELT runner (`ingestion/run_elt.py`)."""

from __future__ import annotations

from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from unittest.mock import MagicMock

import pytest

from ingestion import run_elt


def _set_required_env(monkeypatch) -> None:
    monkeypatch.setenv("DATABASE_URL", "postgresql://user:pass@neon.example/db?sslmode=require")
    monkeypatch.setenv("SIFTING_API_KEY", "sft_dummy")
    monkeypatch.setenv("ALPACA_API_KEY", "alpaca_dummy")
    monkeypatch.setenv("ALPACA_SECRET_KEY", "alpaca_secret_dummy")
    monkeypatch.setenv("TIINGO_API_KEY", "")


def _mock_record(symbol: str, feed_type: str, ts_utc: datetime) -> dict:
    return {
        "symbol": symbol,
        "feed_type": feed_type,
        "source": "sifting" if feed_type == "spot" else "alpaca",
        "interval": "1h",
        "ts_utc": ts_utc,
        "open": 100.0,
        "high": 101.0,
        "low": 99.0,
        "close": 100.5,
        "volume": 1000.0,
        "raw_payload": {"c": 100.5},
    }


def test_scheduled_elt_runs_extract_and_all_sql_steps(monkeypatch) -> None:
    _set_required_env(monkeypatch)

    fake_conn = MagicMock()
    fake_conn.__enter__.return_value = fake_conn
    fake_conn.__exit__.return_value = False
    fake_run = MagicMock(rows_loaded=0)

    sql_called: list[str] = []
    upsert_calls: list[int] = []

    now_hour = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    sample_ts = now_hour - timedelta(hours=2)

    monkeypatch.setattr(run_elt, "connect_database", lambda: fake_conn)
    monkeypatch.setattr(run_elt, "track_pipeline_run", lambda conn, dag_id: nullcontext(fake_run))
    monkeypatch.setattr(
        run_elt,
        "fetch_spot_series",
        lambda symbol, **kwargs: [_mock_record(symbol, "spot", sample_ts)],
    )
    monkeypatch.setattr(
        run_elt,
        "fetch_etf_series",
        lambda symbol, **kwargs: [_mock_record(symbol, "etf", sample_ts)],
    )
    monkeypatch.setattr(
        run_elt,
        "upsert_raw_prices",
        lambda conn, records: (upsert_calls.append(len(records)) or len(records)),
    )
    monkeypatch.setattr(
        run_elt,
        "run_sql_file",
        lambda filename, database_url=None: sql_called.append(filename),
    )

    summary = run_elt.run_scheduled_elt(lookback_hours=48, pause_seconds=0)

    assert summary["total_fetched"] == 6
    assert summary["total_inserted"] == 6
    assert fake_run.rows_loaded == 6
    assert upsert_calls == [1, 1, 1, 1, 1, 1]
    assert sql_called == [
        "01_clean_hourly.sql",
        "02_build_marts.sql",
        "03_quality_checks.sql",
    ]


def test_scheduled_elt_skips_empty_weekend_windows_without_crash(monkeypatch) -> None:
    _set_required_env(monkeypatch)

    fake_conn = MagicMock()
    fake_conn.__enter__.return_value = fake_conn
    fake_conn.__exit__.return_value = False
    fake_run = MagicMock(rows_loaded=0)
    sql_called: list[str] = []

    monkeypatch.setattr(run_elt, "connect_database", lambda: fake_conn)
    monkeypatch.setattr(run_elt, "track_pipeline_run", lambda conn, dag_id: nullcontext(fake_run))
    monkeypatch.setattr(run_elt, "fetch_spot_series", lambda symbol, **kwargs: [])
    monkeypatch.setattr(run_elt, "fetch_etf_series", lambda symbol, **kwargs: [])
    monkeypatch.setattr(
        run_elt,
        "run_sql_file",
        lambda filename, database_url=None: sql_called.append(filename),
    )

    summary = run_elt.run_scheduled_elt(lookback_hours=48, pause_seconds=0)
    assert summary["total_inserted"] == 0
    assert sql_called == list(run_elt.SQL_STEPS)


def test_scheduled_elt_partial_failure_transforms_healthy_data_then_raises(monkeypatch) -> None:
    _set_required_env(monkeypatch)

    fake_conn = MagicMock()
    fake_conn.__enter__.return_value = fake_conn
    fake_conn.__exit__.return_value = False
    fake_run = MagicMock(rows_loaded=0)
    sql_called: list[str] = []

    now_hour = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    sample_ts = now_hour - timedelta(hours=2)

    def flaky_spot(symbol: str, **kwargs):
        if symbol == "OIL":
            raise RuntimeError("Sifting temporary outage")
        return [_mock_record(symbol, "spot", sample_ts)]

    monkeypatch.setattr(run_elt, "connect_database", lambda: fake_conn)
    monkeypatch.setattr(run_elt, "track_pipeline_run", lambda conn, dag_id: nullcontext(fake_run))
    monkeypatch.setattr(run_elt, "fetch_spot_series", flaky_spot)
    monkeypatch.setattr(
        run_elt,
        "fetch_etf_series",
        lambda symbol, **kwargs: [_mock_record(symbol, "etf", sample_ts)],
    )
    monkeypatch.setattr(run_elt, "upsert_raw_prices", lambda conn, records: len(records))
    monkeypatch.setattr(
        run_elt,
        "run_sql_file",
        lambda filename, database_url=None: sql_called.append(filename),
    )

    with pytest.raises(RuntimeError, match="Partial extraction failure"):
        run_elt.run_scheduled_elt(lookback_hours=48, pause_seconds=0)

    # Healthy rows from GOLD/NATGAS/ETF were still loaded and transformed.
    assert fake_run.rows_loaded == 5
    assert sql_called == list(run_elt.SQL_STEPS)

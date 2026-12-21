"""Standalone full ELT runner for scheduled GitHub Actions (no Airflow required).

Executes the exact 4-step pipeline matching `airflow/dags/commodity_elt_dag.py`:
  1. Extract & idempotent upsert into `raw.commodity_prices_raw` (Spot + ETF, 1h bars)
  2. `transform/sql/01_clean_hourly.sql`  (raw -> clean)
  3. `transform/sql/02_build_marts.sql`   (clean -> mart 12h/daily/weekly/monthly + monthly_summary)
  4. `transform/sql/03_quality_checks.sql` (7-point DQ assertions)
"""

from __future__ import annotations

import argparse
import logging
import os
import time
from datetime import datetime, timedelta, timezone

from ingestion.backfill import connect_database
from ingestion.config import ASSETS
from ingestion.fetcher import fetch_etf_series, fetch_spot_series
from ingestion.loader import upsert_raw_prices
from ingestion.run_log import track_pipeline_run
from transform.runner import run_sql_file

logger = logging.getLogger(__name__)

SQL_STEPS = (
    "01_clean_hourly.sql",
    "02_build_marts.sql",
    "03_quality_checks.sql",
)


def _require_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise RuntimeError(f"Missing required environment variable: {name}")
    return value


def _positive_int_env(name: str, default: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    value = int(raw)
    if value < 1:
        raise ValueError(f"{name} must be >= 1, got {value}")
    return value


def run_scheduled_elt(
    lookback_hours: int = 120,
    pause_seconds: float = 1.1,
) -> dict[str, object]:
    """Run dual-feed incremental extract followed by SQL Clean, Mart, and DQ checks."""
    if lookback_hours < 1:
        raise ValueError("lookback_hours must be >= 1")
    if pause_seconds < 0:
        raise ValueError("pause_seconds must be >= 0")

    database_url = _require_env("DATABASE_URL")
    sifting_key = _require_env("SIFTING_API_KEY")
    alpaca_key = _require_env("ALPACA_API_KEY")
    alpaca_secret = _require_env("ALPACA_SECRET_KEY")
    tiingo_key = os.environ.get("TIINGO_API_KEY", "").strip()

    sifting_cap = _positive_int_env("SIFTING_DAILY_CAP", 500)
    alpaca_cap = _positive_int_env("ALPACA_DAILY_CAP", 1000)
    tiingo_cap = _positive_int_env("TIINGO_DAILY_CAP", 450)

    end_dt = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    start_dt = end_dt - timedelta(hours=lookback_hours)
    start = start_dt.isoformat()
    end = end_dt.isoformat()

    logger.info("Starting scheduled ELT window [%s, %s) (%dh lookback)", start, end, lookback_hours)

    total_inserted = 0
    total_fetched = 0
    failures: list[str] = []

    with connect_database() as conn:
        with track_pipeline_run(conn, dag_id="github_actions_scheduled_elt") as run:
            batch_count = 0
            for feed_type in ("spot", "etf"):
                for symbol in ASSETS:
                    if batch_count and pause_seconds > 0:
                        time.sleep(pause_seconds)
                    batch_count += 1

                    common = {
                        "conn": conn,
                        "symbol": symbol,
                        "tiingo_api_key": tiingo_key,
                        "tiingo_daily_cap": tiingo_cap,
                        "start": start,
                        "end": end,
                    }

                    try:
                        if feed_type == "spot":
                            records = fetch_spot_series(
                                **common,
                                sifting_api_key=sifting_key,
                                sifting_daily_cap=sifting_cap,
                            )
                        else:
                            records = fetch_etf_series(
                                **common,
                                alpaca_api_key=alpaca_key,
                                alpaca_secret_key=alpaca_secret,
                                alpaca_daily_cap=alpaca_cap,
                            )
                    except Exception as exc:
                        failures.append(f"{feed_type}/{symbol}: {type(exc).__name__}: {exc}")
                        logger.error("Extract failed for %s/%s: %s", feed_type, symbol, type(exc).__name__)
                        continue

                    if not records:
                        logger.warning("No bars returned for %s/%s in [%s, %s) (weekend/holiday).", feed_type, symbol, start, end)
                        continue

                    valid_records = [
                        r for r in records
                        if (
                            r["symbol"] == symbol
                            and r["feed_type"] == feed_type
                            and r["interval"] == "1h"
                            and start_dt <= r["ts_utc"] < end_dt
                        )
                    ]
                    if len(valid_records) != len(records):
                        logger.warning(
                            "Filtered %d out-of-window/contract records for %s/%s",
                            len(records) - len(valid_records),
                            feed_type,
                            symbol,
                        )

                    if not valid_records:
                        continue

                    inserted = upsert_raw_prices(conn, valid_records)
                    total_fetched += len(valid_records)
                    total_inserted += inserted
                    run.rows_loaded += inserted
                    logger.info(
                        "%s | %s | Fetched=%d | Inserted=%d | Ignored=%d",
                        feed_type,
                        symbol,
                        len(valid_records),
                        inserted,
                        len(valid_records) - inserted,
                    )

            for sql_file in SQL_STEPS:
                logger.info("Executing SQL transform: %s", sql_file)
                run_sql_file(sql_file, database_url=database_url)

            if failures:
                raise RuntimeError(f"Partial extraction failure ({len(failures)}): " + "; ".join(failures))

    summary = {
        "window_start": start,
        "window_end": end,
        "total_fetched": total_fetched,
        "total_inserted": total_inserted,
        "sql_steps": list(SQL_STEPS),
        "failures": failures,
    }
    logger.info("Scheduled ELT completed: %s", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full scheduled dual-feed ELT pipeline into PostgreSQL.")
    parser.add_argument(
        "--lookback-hours",
        type=int,
        default=int(os.environ.get("ELT_LOOKBACK_HOURS", "120")),
        help="Rolling lookback window in hours (default: 120h / 5 days to cover weekends & holidays).",
    )
    parser.add_argument(
        "--load-env",
        action="store_true",
        help="Load local .env file before running (for manual local runs only; not used in CI).",
    )
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    if args.load_env:
        from dotenv import load_dotenv

        load_dotenv(".env")

    summary = run_scheduled_elt(lookback_hours=args.lookback_hours)
    print(f"ELT OK | fetched={summary['total_fetched']} inserted={summary['total_inserted']} window={summary['window_start']}..{summary['window_end']}")


if __name__ == "__main__":
    main()

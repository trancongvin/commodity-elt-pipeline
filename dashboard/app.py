"""Commodity dashboard backed by the shared FastAPI contract."""
from __future__ import annotations

import base64
import csv
import io
import os
from html import escape
from pathlib import Path

import httpx
import plotly.graph_objects as go
import streamlit as st

API_BASE_URL = os.environ.get("API_BASE_URL", "https://commodity-elt-pipeline.onrender.com").rstrip("/")
ASSETS = {"Gold": "GOLD", "Natural Gas": "NATGAS", "Crude Oil": "OIL"}
TICKERS = {"GOLD": "XAU/USD", "NATGAS": "NG", "OIL": "WTI"}
TIMEFRAMES = {"12h": "12h", "Daily": "daily", "Weekly": "weekly", "Monthly": "monthly"}
FEEDS = {"Spot": "spot", "ETF": "etf"}
SPOT_UNITS = {"GOLD": "USD/oz", "NATGAS": "USD/MMBtu", "OIL": "USD/bbl"}
ETF_TICKERS = {"GOLD": "GLD", "NATGAS": "UNG", "OIL": "USO"}


def api_request(path: str, params: dict | None = None, payload: dict | None = None) -> dict:
    """Call the backend and surface transport, HTTP, and malformed-response errors."""
    try:
        with httpx.Client(timeout=60.0) as client:
            response = client.post(f"{API_BASE_URL}{path}", json=payload) if payload is not None else client.get(f"{API_BASE_URL}{path}", params=params)
            response.raise_for_status()
            result = response.json()
            if not isinstance(result, dict):
                raise ValueError("Response is not a JSON object")
            return result
    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 404 and path == "/api/v1/analysis":
            return {}
        raise RuntimeError(f"The API returned HTTP {exc.response.status_code} for {path}.") from exc
    except httpx.RequestError as exc:
        raise RuntimeError(f"Could not connect to the API at {path}. {exc}") from exc
    except ValueError as exc:
        raise RuntimeError(f"The API returned invalid data for {path}. {exc}") from exc


def format_number(value, suffix: str = "") -> str:
    return f"{value:,.2f}{suffix}" if isinstance(value, (int, float)) else "N/A"


def rows_to_csv(rows: list[dict]) -> bytes:
    output = io.StringIO(newline="")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    writer = csv.DictWriter(output, fieldnames=fields)
    writer.writeheader()
    writer.writerows(rows)
    return output.getvalue().encode("utf-8-sig")


@st.cache_data(ttl=60, show_spinner=False, max_entries=128)
def fetch(path, params=None):
    return api_request("/api/v1/" + path, params)


def icon(svg, css_class=""):
    svg = svg.replace("<svg ", '<svg xmlns="http://www.w3.org/2000/svg" ', 1)
    encoded = base64.b64encode(svg.encode()).decode()
    return f'<img alt="" class="{css_class}" src="data:image/svg+xml;base64,{encoded}">'


def sparkline(values, color, key):
    values = [v for v in values if v is not None]
    if len(values) < 2:
        return ""
    low = min(values)
    span = max(values) - low
    coords = " ".join(
        f"{i * 100 / (len(values)-1):.1f},{33 - 29 * (v-low)/span if span else 18:.1f}"
        for i, v in enumerate(values)
    )
    return icon(f"""<svg aria-hidden="true" viewBox="0 0 100 42" >
    <defs><linearGradient id="{key}" x2="0" y2="1">
    <stop stop-color="{color}" stop-opacity=".22"/><stop offset="1" stop-color="{color}" stop-opacity="0"/>
    </linearGradient></defs><polygon points="0,42 {coords} 100,42" fill="url(#{key})"/>
    <polyline points="{coords}" stroke="{color}" stroke-width="1.7" stroke-linejoin="round" fill="none"/></svg>""", "spark")


def overview(data, points, unit):
    change = data.get("period_return_pct")
    trend = data.get("trend_signal")
    closes = [p["close"] for p in points]
    returns = [(v / closes[0] - 1) * 100 for v in closes] if closes and closes[0] else []
    cards = [
        ("Latest close", format_number(data.get("latest_close")), escape(unit), closes, "#589aff",
         "M5 3v18M2 8h6v8H2zM17 2v20M14 5h6v9h-6z"),
        ("Period return", f"{change:+.2f}%" if change is not None else "—", "", returns,
         "#ff7688" if change and change < 0 else "#3edbb0",
         "M5 19 19 5M6 4a3 3 0 1 0 .1 0M18 14a3 3 0 1 0 .1 0"),
        ("Volatility", format_number(data.get("rolling_volatility"), "%"), "",
         [p.get("volatility") for p in points], "#8abaff", "M1 12h5l4-9 4 18 4-9h5"),
        ("Trend", escape(trend or "—"), "", [p.get("ma_7") for p in points],
         {"Bearish": "#ff7688", "Bullish": "#3edbb0"}.get(trend, "#b9c9e0"),
         "M2 6l7 7 5-5 8 10m-7 0h7v-7" if trend == "Bearish" else "M2 18l7-7 5 5 8-10m-7 0h7v7"),
    ]
    html = ""
    for i, (label, value, suffix, series, color, path) in enumerate(cards):
        glyph = icon(f"""<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="{color}"
        stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round"><path d="{path}"/></svg>""")
        html += f"""<article style="--ink:{color}">
        <div>{glyph}{label}</div>
        <strong>{value}</strong> <small>{suffix}</small>{sparkline(series, color, f"shade{i}")}</article>"""
    st.html(f'<section class="metrics">{html}</section>')


def price_chart(points, granularity):
    dates = [p["bucket_start_utc"] for p in points]
    up, down = "#34d4a6", "#ff6579"
    fig = go.Figure(go.Candlestick(
        x=dates, open=[p["open"] for p in points], high=[p["high"] for p in points],
        low=[p["low"] for p in points], close=[p["close"] for p in points],
        increasing=dict(line_color=up, fillcolor=up), decreasing=dict(line_color=down, fillcolor=down),
        line_width=1.2, name="OHLC", showlegend=False,
    ))
    if any(p.get("ma_7") is not None for p in points):
        fig.add_scatter(x=dates, y=[p.get("ma_7") for p in points], mode="lines",
                        name="MA 7", line=dict(color="#559cff", width=2))
    last = points[-1]
    color = up if last["close"] >= last["open"] else down
    fig.add_hline(y=last["close"], line_color=color, line_dash="dot", line_width=1)
    fig.add_annotation(xref="paper", x=1, xanchor="left", y=last["close"], showarrow=False,
                       text=format_number(last["close"]), bgcolor=color, borderpad=4, font=dict(color="#070a10", family="Consolas", size=13))
    fig.update_layout(
        template="plotly_dark", paper_bgcolor="#0e1521", plot_bgcolor="#0e1521",
        font=dict(color="#bfcee4", family="Consolas, monospace", size=13),
        hoverlabel=dict(bgcolor="#182941", font_color="#f2f6ff", bordercolor="#477aba"),
        height=410, margin=dict(l=6, r=80, t=8, b=32), hovermode="x",
        xaxis=dict(rangeslider_visible=False, gridcolor="#19263a", nticks=6,
                   tickformat="%d/%m/%y" if granularity != "12h" else "%d/%m<br>%H:%M"),
        yaxis=dict(side="right", gridcolor="#233149", tickformat=",.2f", zeroline=False),
        legend=dict(orientation="h", y=1.02, x=0, yanchor="bottom"),
    )
    st.plotly_chart(fig, use_container_width=True, theme=None, config={"displaylogo": False})


st.set_page_config(page_title="Commodity Markets", page_icon="📊", layout="wide")
styles = Path(__file__).with_name("style.css").read_text(encoding="utf-8")
st.html(f"<style>{styles}</style>")
with st.container(key="mast"):
    brand, status, refresh = st.columns([7, 1.6, 1.3], vertical_alignment="center")
    logo = icon("""<svg width="34" height="34" viewBox="0 0 34 34">
    <rect width="34" height="34" rx="9" fill="#235fdb"/>
    <path d="M9 24v-8m8 8V11m8 13V6" stroke="white" stroke-width="4" stroke-linecap="round"/>
    </svg>""")
    brand.html(f'<div class="brand">{logo}Commodity Markets</div>')
    if refresh.button("Refresh", icon=":material/refresh:", use_container_width=True):
        fetch.clear()
    connection = status.empty()

with st.container(key="intro"):
    title, period = st.columns([2, 1], vertical_alignment="center")
    title.html("<h1>Market overview</h1>")
    dates_label = period.empty()

with st.container(key="filters"):
    asset_col, source, calendar = st.columns([2.3, 1, 1])
    asset = asset_col.radio("Commodity", ASSETS.keys(), horizontal=True, label_visibility="collapsed")
    symbol = ASSETS[asset]
    feed = FEEDS[source.selectbox("Data source", list(FEEDS), label_visibility="collapsed")]
    query = {"symbol": symbol, "feed": feed}
    monthly = []
    try:
        with st.spinner("Loading available months…"):
            monthly = fetch("monthly-summary", query).get("months", [])
    except RuntimeError as exc:
        st.warning(str(exc))
    months = sorted({row["year_month"] for row in monthly}, reverse=True)
    month = calendar.selectbox("Month (UTC)", ["All months", *months],
                               key=f"month_{symbol}_{feed}", label_visibility="collapsed")
    month = month if month in months else None

metrics = st.empty()
with st.container(border=True, key="chart"):
    with st.container(key="tools"):
        heading, scale, export = st.columns([1.8, 1.45, .55], vertical_alignment="center")
        granularity = TIMEFRAMES[scale.radio("Time frame", list(TIMEFRAMES), index=1,
                                             horizontal=True, label_visibility="collapsed")]
        chart_title = heading.empty()
    params = dict(query, granularity=granularity)
    if month:
        params["month"] = month
    prices, analysis, health = {}, {}, {}
    with st.spinner("Loading market data…"):
        try:
            prices = fetch("prices", params)
        except RuntimeError as exc:
            st.error(str(exc))
        try:
            analysis = fetch("analysis", params)
        except RuntimeError as exc:
            st.warning(str(exc))
        try:
            health = fetch("health")
        except RuntimeError:
            pass
    connected = health.get("database_configured")
    connection.html('<div class="online">Connected</div>' if connected else
                    '<div class="offline">Disconnected</div>')
    if health and not connected:
        st.warning("The database is not configured.")
    points = prices.get("points", [])
    unit = prices.get("unit") or analysis.get("unit") or ("USD/share" if feed == "etf" else SPOT_UNITS[symbol])
    ticker = ETF_TICKERS[symbol] if feed == "etf" else TICKERS[symbol]
    chart_title.html(f'<div class="chart-title">{asset} <b>{ticker}</b> <span>{escape(unit)}</span></div>')
    if analysis:
        with metrics.container():
            overview(analysis, points, unit)
    else:
        metrics.info("No analysis is available for this selection.")
    if points:
        start, end = ["/".join(p["bucket_start_utc"][:10].split("-")[::-1]) for p in (points[0], points[-1])]
        dates_label.html(f'<div class="dates">{start} – {end} &nbsp; UTC</div>')
        export.download_button("Export CSV", rows_to_csv(points), icon=":material/download:",
                               file_name=f"prices_{symbol.lower()}_{feed}_{granularity}_{month or 'all'}.csv",
                               mime="text/csv", use_container_width=True)
        price_chart(points, granularity)
    elif prices:
        st.info("No prices available. Try another month or data source.")
    if granularity == "weekly" and month:
        st.caption("Each week is included in the month it starts in (UTC).")
    with st.expander("Data sources and indicator definitions"):
        st.write("Spot prices come from Sifting.io and ETF prices from Alpaca. Tiingo is the backup source.")
        st.write("MA 7 averages the last seven closing prices, or all available closes if there are fewer than seven. The trend compares the latest close with MA 7.")
        st.write("Volatility is the sample standard deviation of percentage changes over the last seven periods or fewer. It is not annualized.")

with st.container(border=True, key="monthly"):
    heading, download = st.columns([5, 1], vertical_alignment="center")
    heading.html("<h2>Monthly summary</h2>")
    st.caption(f"{unit} · Monthly return measures the change from the first open to the last close of the month.")
    if monthly:
        labels = {"year_month": "Month", "avg_close": "Average close", "min_low": "Low",
                  "max_high": "High", "monthly_return_pct": "Return (%)", "data_points": "Data points"}
        st.dataframe(monthly, column_order=list(labels), column_config=labels, use_container_width=True, hide_index=True)
        download.download_button("Export CSV", rows_to_csv(monthly), icon=":material/download:",
                                 file_name=f"monthly_summary_{symbol.lower()}_{feed}.csv",
                                 mime="text/csv", use_container_width=True)
    else:
        st.info("No monthly summary is available.")

with st.container(border=True, key="notes"):
    st.html("<h2>Market insights</h2>")
    if analysis:
        bullets = analysis.get("summary_bullets", [])
        st.markdown("\n".join(f"- {bullet.replace(f'Asset: {symbol} ', f'Asset: {asset} ')}" for bullet in bullets))
    else:
        st.caption("No insights are available for these filters.")
    if health.get("llm_enabled"):
        st.divider()
        st.caption("AI commentary")
        if st.button("Generate AI commentary", use_container_width=True):
            try:
                with st.spinner("Generating commentary…"):
                    result = api_request("/api/v1/analysis/llm", payload={"symbol": symbol, "feed": feed, "granularity": granularity, "month": month})
                commentary = result.get("commentary", "")
                if not result.get("enabled"):
                    st.info(commentary or "AI commentary is disabled.")
                elif not commentary or commentary.startswith("Optional LLM service "):
                    st.warning(commentary or "The AI service returned no commentary.")
                else:
                    st.write(commentary)
            except RuntimeError as exc:
                st.warning(str(exc))

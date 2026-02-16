#!/usr/bin/env python3
"""Download high-resolution price data for all Swedish listed stocks.

Features:
- Fetches all Nasdaq Stockholm symbols from a free Nasdaq endpoint.
- Downloads OHLCV from Yahoo Finance (free via yfinance).
- Calculates common technical indicators per ticker.
- Saves to CSV and returns a pandas DataFrame.
"""

from __future__ import annotations

import argparse
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import pandas as pd
import requests
import yfinance as yf

NASDAQ_STOCKHOLM_URL = "https://api.nasdaq.com/api/screener/stocks"


class DownloadError(Exception):
    """Raised when a network/API call fails in a non-recoverable way."""


def fetch_swedish_symbols(timeout: int = 30) -> list[str]:
    """Return all Nasdaq Stockholm symbols from Nasdaq's free screener API."""
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
            "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        ),
        "Accept": "application/json",
        "Referer": "https://www.nasdaq.com/",
    }
    params = {
        "tableonly": "true",
        "limit": "9999",
        "offset": "0",
        "download": "true",
        "exchange": "stockholm",
    }

    response = requests.get(
        NASDAQ_STOCKHOLM_URL,
        params=params,
        headers=headers,
        timeout=timeout,
    )
    if not response.ok:
        raise DownloadError(
            f"Could not fetch symbol list from Nasdaq. HTTP {response.status_code}"
        )

    payload = response.json()
    rows = payload.get("data", {}).get("rows", [])
    if not rows:
        raise DownloadError("Nasdaq response contained no rows for Stockholm exchange.")

    raw_symbols = [row.get("symbol", "").strip() for row in rows]
    return sorted({s for s in raw_symbols if s})


def to_yahoo_symbol(nasdaq_symbol: str) -> str:
    """Convert Nasdaq Stockholm symbol to Yahoo Finance ticker suffix."""
    return f"{nasdaq_symbol}.ST"


def chunks(items: list[str], size: int) -> Iterable[list[str]]:
    for i in range(0, len(items), size):
        yield items[i : i + size]


def download_ohlcv(
    tickers: list[str],
    interval: str,
    period: str,
    pause_seconds: float = 1.0,
    batch_size: int = 100,
) -> pd.DataFrame:
    """Download OHLCV for each ticker and return normalized long-format DataFrame."""
    frames: list[pd.DataFrame] = []

    for idx, batch in enumerate(chunks(tickers, batch_size), start=1):
        print(f"Downloading batch {idx} ({len(batch)} tickers)...")
        data = yf.download(
            tickers=batch,
            period=period,
            interval=interval,
            auto_adjust=False,
            progress=False,
            group_by="ticker",
            threads=True,
            prepost=False,
        )

        if data.empty:
            print("  -> No data returned for this batch.")
            time.sleep(pause_seconds)
            continue

        if isinstance(data.columns, pd.MultiIndex):
            for ticker in batch:
                if ticker not in data.columns.get_level_values(0):
                    continue
                one = data[ticker].copy()
                if one.dropna(how="all").empty:
                    continue
                one = one.rename(columns=str.lower)
                one["ticker"] = ticker
                one = one.reset_index(names="timestamp")
                frames.append(one)
        else:
            one = data.copy().rename(columns=str.lower)
            one["ticker"] = batch[0]
            one = one.reset_index(names="timestamp")
            if not one.dropna(how="all").empty:
                frames.append(one)

        time.sleep(pause_seconds)

    if not frames:
        return pd.DataFrame()

    out = pd.concat(frames, ignore_index=True)
    out["timestamp"] = pd.to_datetime(out["timestamp"], utc=True, errors="coerce")
    out = out.dropna(subset=["timestamp"])  # drop malformed rows

    ordered_cols = [
        "ticker",
        "timestamp",
        "open",
        "high",
        "low",
        "close",
        "adj close",
        "volume",
    ]
    existing_cols = [c for c in ordered_cols if c in out.columns]
    other_cols = [c for c in out.columns if c not in existing_cols]
    out = out[existing_cols + other_cols]

    return out.sort_values(["ticker", "timestamp"]).reset_index(drop=True)


def _add_indicators_for_one_ticker(df: pd.DataFrame) -> pd.DataFrame:
    """Calculate common technical indicators for a single ticker DataFrame."""
    df = df.sort_values("timestamp").copy()

    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df.get("volume")

    # Returns
    df["return_1"] = close.pct_change(1)
    ratio = close / close.shift(1)
    df["log_return_1"] = ratio.where(ratio > 0).map(lambda x: math.log(x) if pd.notna(x) else pd.NA)

    # Moving averages
    for w in (5, 10, 20, 50, 100, 200):
        df[f"sma_{w}"] = close.rolling(w, min_periods=w).mean()
        df[f"ema_{w}"] = close.ewm(span=w, adjust=False, min_periods=w).mean()

    # Weighted MA (20)
    w = 20
    weights = pd.Series(range(1, w + 1), dtype="float64")
    df[f"wma_{w}"] = close.rolling(w, min_periods=w).apply(
        lambda x: (x * weights).sum() / weights.sum(), raw=False
    )

    # RSI (14)
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0)
    loss = -delta.where(delta < 0, 0.0)
    avg_gain = gain.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    avg_loss = loss.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    rs = avg_gain / avg_loss
    df["rsi_14"] = 100 - (100 / (1 + rs))

    # MACD (12, 26, 9)
    ema12 = close.ewm(span=12, adjust=False, min_periods=12).mean()
    ema26 = close.ewm(span=26, adjust=False, min_periods=26).mean()
    df["macd"] = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False, min_periods=9).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]

    # Bollinger Bands (20, 2)
    bb_mid = close.rolling(20, min_periods=20).mean()
    bb_std = close.rolling(20, min_periods=20).std(ddof=0)
    df["bb_mid_20"] = bb_mid
    df["bb_upper_20_2"] = bb_mid + 2 * bb_std
    df["bb_lower_20_2"] = bb_mid - 2 * bb_std
    df["bb_width_20_2"] = (df["bb_upper_20_2"] - df["bb_lower_20_2"]) / bb_mid

    # True range / ATR (14)
    prev_close = close.shift(1)
    tr = pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    df["tr"] = tr
    df["atr_14"] = tr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()

    # Volatility from returns
    df["volatility_20"] = df["return_1"].rolling(20, min_periods=20).std(ddof=0)
    df["volatility_50"] = df["return_1"].rolling(50, min_periods=50).std(ddof=0)

    # Momentum metrics
    df["momentum_10"] = close / close.shift(10) - 1
    df["momentum_20"] = close / close.shift(20) - 1
    df["roc_12"] = close.pct_change(12)

    # Stochastic oscillator (14)
    low14 = low.rolling(14, min_periods=14).min()
    high14 = high.rolling(14, min_periods=14).max()
    df["stoch_k_14"] = 100 * (close - low14) / (high14 - low14)
    df["stoch_d_3"] = df["stoch_k_14"].rolling(3, min_periods=3).mean()

    # VWAP (cumulative, intra-dataset)
    if volume is not None:
        typical_price = (high + low + close) / 3
        pv = typical_price * volume
        df["vwap"] = pv.cumsum() / volume.cumsum()

    return df


def add_technical_indicators(data: pd.DataFrame) -> pd.DataFrame:
    """Add technical indicators for each ticker in the OHLCV DataFrame."""
    required = {"ticker", "timestamp", "open", "high", "low", "close"}
    missing = required - set(data.columns)
    if missing:
        raise ValueError(f"Missing required columns for indicators: {sorted(missing)}")

    if data.empty:
        return data.copy()

    enriched = (
        data.groupby("ticker", group_keys=False)
        .apply(_add_indicators_for_one_ticker)
        .reset_index(drop=True)
    )
    return enriched


def fetch_and_save_swedish_stocks(
    interval: str = "1m",
    period: str = "30d",
    output: str | Path | None = None,
    batch_size: int = 100,
    pause_seconds: float = 1.0,
) -> pd.DataFrame:
    """Fetch data, calculate indicators, save CSV, and return a pandas DataFrame."""
    print("Fetching Swedish listed symbols from Nasdaq...")
    symbols = fetch_swedish_symbols()
    print(f"Found {len(symbols)} symbols.")

    yahoo_tickers = [to_yahoo_symbol(s) for s in symbols]
    raw = download_ohlcv(
        tickers=yahoo_tickers,
        interval=interval,
        period=period,
        pause_seconds=pause_seconds,
        batch_size=batch_size,
    )

    if raw.empty:
        raise DownloadError(
            "No OHLCV data downloaded. Try a larger interval (e.g. 5m/1d) or shorter period."
        )

    enriched = add_technical_indicators(raw)

    output_path = Path(output) if output else Path(
        f"swedish_stocks_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.csv"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    enriched.to_csv(output_path, index=False)
    print(f"Saved {len(enriched):,} rows to {output_path}")

    return enriched


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Download free stock data for all listed Swedish stocks "
            "(Nasdaq Stockholm symbols -> Yahoo Finance OHLCV), "
            "calculate indicators, save CSV, and return DataFrame in Python usage."
        )
    )
    parser.add_argument("--interval", default="1m")
    parser.add_argument("--period", default="30d")
    parser.add_argument(
        "--output",
        default=f"swedish_stocks_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}.csv",
    )
    parser.add_argument("--batch-size", type=int, default=100)
    parser.add_argument("--pause-seconds", type=float, default=1.0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    fetch_and_save_swedish_stocks(
        interval=args.interval,
        period=args.period,
        output=args.output,
        batch_size=args.batch_size,
        pause_seconds=args.pause_seconds,
    )


if __name__ == "__main__":
    main()

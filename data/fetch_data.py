"""yfinance downloader -> training CSV (``Date`` + OHLCV + indicators, see ``data.features.chart_frame``).

Usage (repo root)::

    python -m data.fetch_data --ticker AAPL --resolution 1h --start_date 2024-01-01 --end_date 2024-06-01

Also the yfinance source of the web app (``download_ohlcv``). For the Alpaca/SIP source see
``data/fetch_alpaca.py``.
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time

import pandas as pd
import yfinance as yf

from data.features import RAW_COLS, chart_frame

logger = logging.getLogger(__name__)


class NoDataError(RuntimeError):
    """The source returned no bars for the requested range."""


def _empty_ohlcv() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype='float64') for c in RAW_COLS},
                        index=pd.DatetimeIndex([], tz='UTC', name='Date'))


def yfinance_to_ohlcv(raw: pd.DataFrame, symbol: str) -> pd.DataFrame:
    """``yf.download`` result -> lowercase OHLCV on a tz-aware UTC index (empty frame if no data).

    Handles both the ``(Price, Ticker)`` MultiIndex columns of current yfinance and flat columns.
    Naive timestamps are taken as UTC; rows with a missing OHLCV value are dropped.
    """
    if raw is None or raw.empty:
        return _empty_ohlcv()
    if isinstance(raw.columns, pd.MultiIndex):
        tickers = raw.columns.get_level_values(-1)
        raw = raw.xs(symbol, axis=1, level=-1) if symbol in tickers else raw.droplevel(-1, axis=1)
    out = raw.rename(columns=lambda c: str(c).lower())[list(RAW_COLS)].dropna()
    if out.empty:
        return _empty_ohlcv()
    idx = pd.DatetimeIndex(out.index)
    out.index = (idx.tz_localize('UTC') if idx.tz is None else idx.tz_convert('UTC')).rename('Date')
    return out


def download_ohlcv(symbol: str, resolution: str, start, end) -> pd.DataFrame:
    """Bars of ``symbol`` in ``[start, end)`` from yfinance as lowercase OHLCV (UTC index; may be empty)."""
    raw = yf.download(symbol, start=start, end=end, interval=resolution, progress=False)
    return yfinance_to_ohlcv(raw, symbol)


def fetch_data(args) -> str:
    from_date = pd.to_datetime(args.start_date).tz_localize('UTC')
    to_date = pd.to_datetime(args.end_date).tz_localize('UTC')
    directory = 'data/raw'
    os.makedirs(directory, exist_ok=True)
    return fetch_data_from_yfinance(args.ticker, args.resolution, from_date, to_date, directory)


def fetch_data_from_yfinance(symbol, resolution, from_date, to_date, directory) -> str:
    """Download, add indicators, write the CSV and return its path. Raises ``NoDataError`` if empty."""
    path = (f'{directory}/{symbol}_{resolution}_'
            f'{from_date.strftime("%Y-%m-%d")}_{to_date.strftime("%Y-%m-%d")}.csv')
    ohlcv = download_ohlcv(symbol, resolution, from_date, to_date)
    if ohlcv.empty:
        raise NoDataError(f"No data found for {symbol} ({resolution}, {from_date} .. {to_date}).")
    # No back-fill: leading indicator NaNs stay NaN (back-filling leaks future values). Model inputs
    # are recomputed by data.features.build_feature_frame, which drops the warm-up rows.
    chart_frame(ohlcv, resolution, from_date, to_date).to_csv(path, index=False)
    logger.info("Data retrieved successfully: %s", path)
    return path


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Fetch and process financial data.")
    parser.add_argument('--ticker', type=str, default='AAPL', help='Ticker symbol of the stock')
    parser.add_argument('--resolution', type=str, default='1h',
                        help='Data resolution (e.g., 1m, 5m, 1h, 1d)')
    parser.add_argument('--start_date', type=str,
                        default=time.strftime('%Y-%m-%d', time.gmtime(time.time() - 729 * 24 * 60 * 60)),
                        help='Start date in YYYY-MM-DD format (default: 729 days ago)')
    parser.add_argument('--end_date', type=str, default=time.strftime('%Y-%m-%d', time.gmtime()),
                        help='End date in YYYY-MM-DD format')
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format='%(message)s')
    try:
        print(fetch_data(args))
    except NoDataError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

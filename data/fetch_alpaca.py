"""Alpaca Market Data 1h bar fetcher (US stocks/ETFs, ~2016-present) -> training-pipeline CSV.

Why plain REST (``requests``) instead of ``alpaca-py``: the project only needs one endpoint
(``GET /v2/stocks/bars``), ``requests`` is already installed (yfinance depends on it), and the
retry/backoff/pagination logic stays small and fully mockable. No new dependency is added.

Output convention (identical to ``data/fetch_data.py`` 1h CSVs, so ``data.preprocess`` loads it as is):
* columns ``Date, open, high, low, close, volume, macd, ..., rsi`` (indicators recomputed here with the
  same formulas; the training loader ignores them and recomputes its own features);
* ``Date`` = bar start, floored to the hour, naive UTC, ``%Y-%m-%d %H:%M:%S`` (regular session
  09:00..15:00 ET -> 13..19 UTC in summer, 14..20 UTC in winter; see ``data.trading_calendar``);
* file name ``{SYMBOL}_1h_alpaca_{start}_{end}.csv`` so it is never mixed with yfinance files.

Credentials: environment variables ``ALPACA_API_KEY`` / ``ALPACA_SECRET_KEY`` (optionally read from a
git-ignored ``.env``). They are only sent as HTTP headers and never printed or put in exceptions.
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import os
import sys
import time

import pandas as pd

if __package__ in (None, ''):  # allow `python data/fetch_alpaca.py`
    sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data.trading_calendar import session_bar_labels

BASE_URL = 'https://data.alpaca.markets'
BARS_PATH = '/v2/stocks/bars'
SOURCE_TAG = 'alpaca'
PAGE_LIMIT = 10000
MAX_RETRIES = 6
OUT_COLUMNS = ['open', 'high', 'low', 'close', 'volume',
               'macd', 'signal_line', 'macd_hist', 'sma_10', 'sma_20', 'sma_50',
               'upper_band', 'lower_band', 'bollinger_width', 'rsi']
DATE_FMT = '%Y-%m-%d %H:%M:%S'


class AlpacaError(RuntimeError):
    """Fetch failure. Messages never contain credentials."""


# --------------------------------------------------------------------------- credentials

def load_dotenv(path: str = '.env') -> None:
    """Minimal ``KEY=VALUE`` .env reader (no dependency); never overrides real environment variables."""
    if not os.path.isfile(path):
        return
    with open(path, encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith('#') or '=' not in line:
                continue
            key, _, value = line.partition('=')
            key = key.strip().removeprefix('export ').strip()
            value = value.strip().strip('"').strip("'")
            if key and value:
                os.environ.setdefault(key, value)


def get_credentials() -> tuple[str, str]:
    key = os.environ.get('ALPACA_API_KEY', '').strip()
    secret = os.environ.get('ALPACA_SECRET_KEY', '').strip()
    missing = [n for n, v in (('ALPACA_API_KEY', key), ('ALPACA_SECRET_KEY', secret)) if not v]
    if missing:
        raise AlpacaError(
            f"Missing Alpaca credentials: set {', '.join(missing)} as environment variables "
            "(or in a git-ignored .env; see .env.example)."
        )
    return key, secret


# --------------------------------------------------------------------------- HTTP

def _get(session, params: dict, headers: dict, sleep=time.sleep) -> dict:
    """GET one page; retry 429/5xx with exponential backoff (honours ``Retry-After``)."""
    for attempt in range(MAX_RETRIES + 1):
        resp = session.get(BASE_URL + BARS_PATH, params=params, headers=headers, timeout=60)
        status = resp.status_code
        if status == 200:
            return resp.json()
        if status in (401, 403):
            raise AlpacaError(f"Alpaca rejected the credentials/subscription (HTTP {status}); "
                              "check keys and that the feed (iex/sip) is allowed for your plan.")
        if status == 429 or status >= 500:
            if attempt == MAX_RETRIES:
                raise AlpacaError(f"Alpaca still returned HTTP {status} after {MAX_RETRIES} retries.")
            retry_after = resp.headers.get('Retry-After') if getattr(resp, 'headers', None) else None
            try:
                delay = float(retry_after)
            except (TypeError, ValueError):
                delay = min(2.0 ** attempt, 60.0)
            sleep(delay)
            continue
        raise AlpacaError(f"Alpaca request failed (HTTP {status}).")
    raise AlpacaError("unreachable")  # pragma: no cover


def fetch_raw_bars(session, symbol: str, start: pd.Timestamp, end: pd.Timestamp, *, timeframe='1Hour',
                   adjustment='all', feed='iex', headers: dict, sleep=time.sleep) -> list[dict]:
    """All raw bar dicts of ``symbol`` in ``[start, end)``, following ``next_page_token``."""
    params = {
        'symbols': symbol, 'timeframe': timeframe, 'adjustment': adjustment, 'feed': feed,
        'start': start.strftime('%Y-%m-%dT%H:%M:%SZ'), 'end': end.strftime('%Y-%m-%dT%H:%M:%SZ'),
        'limit': PAGE_LIMIT, 'sort': 'asc',
    }
    bars: list[dict] = []
    while True:
        body = _get(session, params, headers, sleep)
        bars.extend((body.get('bars') or {}).get(symbol) or [])
        token = body.get('next_page_token')
        if not token:
            return bars
        params = {**params, 'page_token': token}


def year_chunks(start: pd.Timestamp, end: pd.Timestamp) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Split ``[start, end)`` at calendar-year boundaries (UTC)."""
    chunks, cur = [], start
    while cur < end:
        nxt = min(pd.Timestamp(year=cur.year + 1, month=1, day=1, tz='UTC'), end)
        chunks.append((cur, nxt))
        cur = nxt
    return chunks


# --------------------------------------------------------------------------- transform

def bars_to_frame(bars: list[dict]) -> pd.DataFrame:
    """Raw Alpaca bars -> frame indexed by tz-aware UTC bar start floored to the hour."""
    if not bars:
        return pd.DataFrame(columns=['open', 'high', 'low', 'close', 'volume'],
                            index=pd.DatetimeIndex([], tz='UTC', name='Date'))
    df = pd.DataFrame(bars).rename(columns={'t': 'Date', 'o': 'open', 'h': 'high', 'l': 'low',
                                            'c': 'close', 'v': 'volume'})
    df['Date'] = pd.to_datetime(df['Date'], utc=True).dt.floor('h')
    df = df[['Date', 'open', 'high', 'low', 'close', 'volume']].drop_duplicates('Date', keep='last')
    return df.set_index('Date').sort_index()


def filter_regular_session(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only bars whose label is a regular-session label of the trading calendar.

    Drops pre/post-market bars, weekends and holidays; early-close days keep 09..12 ET only.
    """
    if df.empty:
        return df
    days = df.index.tz_convert('America/New_York').date
    labels = set()
    for day in set(days):
        labels.update(l.tz_convert('UTC') for l in session_bar_labels(day))
    return df[df.index.isin(labels)]


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Same indicator formulas as ``data/fetch_data.py`` (no back-fill; warm-up stays NaN)."""
    out = df.copy()
    close = out['close']
    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    out['macd'] = macd
    out['signal_line'] = macd.ewm(span=9, adjust=False).mean()
    out['macd_hist'] = out['macd'] - out['signal_line']
    for w in (10, 20, 50):
        out[f'sma_{w}'] = close.rolling(w).mean()
    sma20, std20 = out['sma_20'], close.rolling(20).std()
    out['upper_band'] = sma20 + std20 * 2
    out['lower_band'] = sma20 - std20 * 2
    out['bollinger_width'] = out['upper_band'] - out['lower_band']
    delta = close.diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    out['rsi'] = 100 - 100 / (1 + gain / loss)
    return out[OUT_COLUMNS]


def read_existing(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df['Date'] = pd.to_datetime(df['Date'], utc=True)  # naive in file == UTC
    return df.set_index('Date').sort_index()[['open', 'high', 'low', 'close', 'volume']]


def write_csv(df: pd.DataFrame, path: str) -> None:
    out = add_indicators(df).astype({c: 'float32' for c in OUT_COLUMNS if c != 'volume'} | {'volume': 'int64'})
    out.index = out.index.tz_convert('UTC').tz_localize(None)
    out.index.name = 'Date'
    out.reset_index().assign(Date=lambda d: d['Date'].dt.strftime(DATE_FMT)).to_csv(path, index=False)


# --------------------------------------------------------------------------- orchestration

def output_path(out_dir: str, symbol: str, start: pd.Timestamp, end: pd.Timestamp) -> str:
    return os.path.join(out_dir, f"{symbol}_1h_{SOURCE_TAG}_{start:%Y-%m-%d}_{end:%Y-%m-%d}.csv")


def find_resume_file(out_dir: str, symbol: str, start: pd.Timestamp, target: str) -> str | None:
    """Existing alpaca file of the same symbol/start (any end date); the exact target name wins."""
    if os.path.isfile(target):
        return target
    pattern = os.path.join(out_dir, f"{symbol}_1h_{SOURCE_TAG}_{start:%Y-%m-%d}_*.csv")
    found = sorted(glob.glob(pattern))
    return found[-1] if found else None


def fetch_symbol(session, symbol: str, start: pd.Timestamp, end: pd.Timestamp, out_dir: str, *, headers: dict,
                 adjustment='all', feed='iex', regular_only=True, refresh=False, sleep=time.sleep) -> str:
    """Fetch (incrementally) one symbol and write its CSV; returns the path."""
    target = output_path(out_dir, symbol, start, end)
    old_path = None if refresh else find_resume_file(out_dir, symbol, start, target)
    existing = read_existing(old_path) if old_path else None
    fetch_from = start
    if existing is not None and len(existing):
        # Last stored bar may be partial (fetched mid-session): refetch from its hour on.
        fetch_from = max(start, existing.index[-1])

    frames = [existing] if existing is not None and len(existing) else []
    for c_start, c_end in year_chunks(fetch_from, end):
        raw = fetch_raw_bars(session, symbol, c_start, c_end, adjustment=adjustment, feed=feed,
                             headers=headers, sleep=sleep)
        frames.append(bars_to_frame(raw))
    frames = [f for f in frames if len(f)]
    if not frames:
        raise AlpacaError(f"No bars returned for {symbol} in the requested range.")
    df = pd.concat(frames)
    if regular_only:
        df = filter_regular_session(df)
    df = df[~df.index.duplicated(keep='last')].sort_index()  # newer fetch overrides stored rows
    df = df[(df.index >= start) & (df.index < end)]
    os.makedirs(out_dir, exist_ok=True)
    write_csv(df, target)
    if old_path and os.path.abspath(old_path) != os.path.abspath(target) and os.path.isfile(old_path):
        os.remove(old_path)  # our own superseded output (same symbol/start, older end date)
    return target


def parse_day(text: str) -> pd.Timestamp:
    if text.lower() == 'today':
        # exclusive end: include today's bars
        return pd.Timestamp(dt.datetime.now(dt.timezone.utc).date(), tz='UTC') + pd.Timedelta(days=1)
    return pd.Timestamp(text, tz='UTC')


def main(argv=None, session=None) -> list[str]:
    p = argparse.ArgumentParser(description="Fetch 1h bars from Alpaca Market Data into data/raw CSVs.")
    p.add_argument('--symbols', nargs='+', required=True)
    p.add_argument('--start', default='2016-01-01', help='YYYY-MM-DD (UTC)')
    p.add_argument('--end', default='today', help="YYYY-MM-DD (exclusive) or 'today' (includes today)")
    p.add_argument('--out', default='data/raw', help='output directory')
    p.add_argument('--adjustment', default='all', choices=['raw', 'split', 'dividend', 'all'])
    p.add_argument('--feed', default='iex', choices=['iex', 'sip'])
    p.add_argument('--include-extended', action='store_true', help='keep pre/post-market bars')
    p.add_argument('--refresh', action='store_true', help='ignore existing files and refetch everything')
    args = p.parse_args(argv)

    load_dotenv()
    key, secret = get_credentials()
    headers = {'APCA-API-KEY-ID': key, 'APCA-API-SECRET-KEY': secret}
    start, end = parse_day(args.start), parse_day(args.end)
    if start >= end:
        raise AlpacaError('--start must be before --end')
    if session is None:
        import requests
        session = requests.Session()

    paths = []
    for sym in args.symbols:
        path = fetch_symbol(session, sym.upper(), start, end, args.out, headers=headers,
                            adjustment=args.adjustment, feed=args.feed,
                            regular_only=not args.include_extended, refresh=args.refresh)
        print(f"{sym.upper()}: wrote {path}")
        paths.append(path)
    return paths


if __name__ == '__main__':
    try:
        main()
    except AlpacaError as e:
        sys.exit(f"error: {e}")

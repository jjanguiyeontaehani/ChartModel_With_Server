"""Alpaca Market Data hourly bar fetcher (US stocks/ETFs, 2016-present) -> training CSV.

Usage (repo root, run as a module; keys from env vars or a git-ignored .env, see README):
    python -m data.fetch_alpaca --symbols AAPL GOOGL TQQQ QQQ --start 2016-01-01 --end today

Design
------
* Plain REST (``GET /v2/stocks/bars``) via ``requests``; no SDK. Pagination, 429/5xx backoff and the
  HTTP layer are small and fully mockable (tests inject a fake session).
* Default ``feed=sip`` (consolidated tape, all venues). The free plan serves SIP history older than
  15 minutes; ``feed=iex`` has no bars before ~2020 and only IEX volume. If a SIP request is refused
  (HTTP 403) because it touches the last 15 minutes, the request is retried once ending at now-16min.
* Default ``--timeframe 1h``: 30Min bars are fetched and resampled to **09:30-anchored** regular-session
  hourly bars (America/New_York, DST-aware), exactly like yfinance's 1h bars:
  09:30-10:30, 10:30-11:30, ..., 14:30-15:30, 15:30-16:00 (half bar) -> 7 bars per full day;
  on a 13:00 ET early-close day only 09:30-13:00 is aggregated -> 4 bars (last one 12:30-13:00).
  Aggregation: open=first, high=max, low=min, close=last, volume=sum, over the 30m bars present.
  ``--timeframe 1Hour`` keeps Alpaca's raw clock-aligned hourly bars (09:00-10:00 ET bar = 09:30-10:00
  content after the session filter); its files are tagged ``1hclock`` so the two never mix.

Label convention (identical to the existing yfinance CSVs)
---------------------------------------------------------
``Date`` = bar start converted to UTC, **floored to the hour**, written as a naive string
``YYYY-MM-DD HH:MM:SS``. So the 09:30 ET bar is labelled 13:00 (EDT) / 14:00 (EST) and a full day
has labels 13..19 UTC in summer and 14..20 UTC in winter. Downstream code treats both sources the same.

Incremental resume
------------------
An existing file of the same symbol/start/timeframe (any end date) is reused: every row of its last
stored New-York trading date is dropped and refetched from that date's 00:00 ET (the day may have been
stored mid-session), then rows are merged and the file is renamed to the new end date.
With ``adjustment=all`` prices are adjusted as of the fetch time: after a later split/dividend the old
rows are on a different basis, so re-download with ``--refresh``.

Credentials: ``ALPACA_API_KEY`` / ``ALPACA_SECRET_KEY`` from the environment (``--env-file`` is read
first, never overriding real env vars). They are only sent as HTTP headers and are never printed or put
in exceptions.
"""
from __future__ import annotations

import argparse
import datetime as dt
import glob
import os
import re
import sys
import time

import pandas as pd

from data.features import INDICATOR_COLS, RAW_COLS, compute_indicators

# ---- repo-specific settings (the only lines that differ between repositories) ----
DEFAULT_OUT_DIR = 'data/raw'
WRITE_INDICATORS = True  # also write fetch_data.py's indicator columns (loaders ignore/recompute them)
# -----------------------------------------------------------------------------------

BASE_URL = 'https://data.alpaca.markets'
BARS_PATH = '/v2/stocks/bars'
MARKET_TZ = 'America/New_York'
SOURCE_TAG = 'alpaca'
PAGE_LIMIT = 10000
MAX_RETRIES = 6
SIP_DELAY = pd.Timedelta(minutes=16)  # free plan: no SIP data from the last 15 minutes
OHLCV = list(RAW_COLS)
INDICATORS = list(INDICATOR_COLS)
DATE_FMT = '%Y-%m-%d %H:%M:%S'
SESSION_OPEN_MIN = 9 * 60 + 30   # 09:30 ET
SESSION_CLOSE_MIN = 16 * 60      # 16:00 ET
EARLY_CLOSE_MIN = 13 * 60        # 13:00 ET
# --timeframe value -> (Alpaca API timeframe, file-name tag)
TIMEFRAMES = {'1h': ('30Min', '1h'), '1Hour': ('1Hour', '1hclock')}


class AlpacaError(RuntimeError):
    """Fetch failure. Messages never contain credentials."""


class AlpacaAuthError(AlpacaError):
    """HTTP 401/403 (keys or subscription)."""

    def __init__(self, status: int):
        super().__init__(f"Alpaca rejected the credentials/subscription (HTTP {status}); "
                         "check the keys and that the feed (sip/iex) and time range are allowed for your plan.")
        self.status = status


# --------------------------------------------------------------------------- credentials

def load_dotenv(path: str = '.env') -> None:
    """Minimal ``KEY=VALUE`` .env reader (no dependency); never overrides real environment variables."""
    if not path or not os.path.isfile(path):
        return
    with open(path, encoding='utf-8-sig') as f:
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

def _utc_now() -> pd.Timestamp:
    return pd.Timestamp(dt.datetime.now(dt.timezone.utc))


def _iso(ts: pd.Timestamp) -> str:
    return ts.tz_convert('UTC').strftime('%Y-%m-%dT%H:%M:%SZ')


def _get(session, params: dict, headers: dict, sleep=time.sleep) -> dict:
    """GET one page; retry 429/5xx with exponential backoff (honours ``Retry-After``)."""
    for attempt in range(MAX_RETRIES + 1):
        resp = session.get(BASE_URL + BARS_PATH, params=params, headers=headers, timeout=60)
        status = resp.status_code
        if status == 200:
            return resp.json()
        if status in (401, 403):
            raise AlpacaAuthError(status)
        if status == 429 or status >= 500:
            if attempt == MAX_RETRIES:
                raise AlpacaError(f"Alpaca still returned HTTP {status} after {MAX_RETRIES} retries.")
            retry_after = (getattr(resp, 'headers', None) or {}).get('Retry-After')
            try:
                delay = float(retry_after)
            except (TypeError, ValueError):
                delay = min(2.0 ** attempt, 60.0)
            sleep(delay)
            continue
        raise AlpacaError(f"Alpaca request failed (HTTP {status}).")
    raise AlpacaError("unreachable")  # pragma: no cover


def fetch_raw_bars(session, symbol: str, start: pd.Timestamp, end: pd.Timestamp, *, timeframe='30Min',
                   adjustment='all', feed='sip', headers: dict, sleep=time.sleep, now=None) -> list[dict]:
    """All raw bar dicts of ``symbol`` in ``[start, end)``, following ``next_page_token``.

    SIP + HTTP 403 + ``end`` within the last 16 minutes -> retried once with ``end = now - 16min``.
    """
    params = {
        'symbols': symbol, 'timeframe': timeframe, 'adjustment': adjustment, 'feed': feed,
        'start': _iso(start), 'end': _iso(end), 'limit': PAGE_LIMIT, 'sort': 'asc',
    }
    capped = False
    bars: list[dict] = []
    while True:
        try:
            body = _get(session, params, headers, sleep)
        except AlpacaAuthError as e:
            cap = (now if now is not None else _utc_now()) - SIP_DELAY
            if e.status != 403 or feed != 'sip' or capped or end <= cap:
                raise
            if start >= cap:
                return []
            capped, end, bars = True, cap, []  # restart this range with the delayed end
            params = {k: v for k, v in params.items() if k != 'page_token'} | {'end': _iso(cap)}
            continue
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


# --------------------------------------------------------------------------- session rules

def _thanksgiving(year: int) -> dt.date:
    first = dt.date(year, 11, 1)
    return first + dt.timedelta(days=(3 - first.weekday()) % 7 + 21)


def is_early_close(day: dt.date) -> bool:
    """NYSE 13:00 ET closes: July 3 and Dec 24 (Mon-Thu), and the day after Thanksgiving."""
    if day.weekday() <= 3 and (day.month, day.day) in ((7, 3), (12, 24)):
        return True
    return day == _thanksgiving(day.year) + dt.timedelta(days=1)


def _session_mask(index: pd.DatetimeIndex, clock_hours: bool) -> pd.Series:
    """True for bars inside the regular session (weekday, 09:30 <= start < close ET)."""
    et = index.tz_convert(MARKET_TZ)
    minutes = et.hour * 60 + et.minute
    close = pd.Index([EARLY_CLOSE_MIN if is_early_close(d) else SESSION_CLOSE_MIN for d in et.date])
    if clock_hours:  # a clock-aligned bar starting at 09:00 holds the 09:30-10:00 trades
        ok = (minutes + 60 > SESSION_OPEN_MIN) & (minutes < close)
    else:
        ok = (minutes >= SESSION_OPEN_MIN) & (minutes < close)
    return pd.Series((et.day_of_week < 5) & ok, index=index)


# --------------------------------------------------------------------------- transform

def _empty() -> pd.DataFrame:
    return pd.DataFrame({c: pd.Series(dtype='float64') for c in OHLCV},
                        index=pd.DatetimeIndex([], tz='UTC', name='Date'))


def bars_to_frame(bars: list[dict]) -> pd.DataFrame:
    """Raw Alpaca bars -> OHLCV frame indexed by the exact tz-aware UTC bar start."""
    if not bars:
        return _empty()
    df = pd.DataFrame(bars).rename(columns={'t': 'Date', 'o': 'open', 'h': 'high', 'l': 'low',
                                            'c': 'close', 'v': 'volume'})
    df['Date'] = pd.to_datetime(df['Date'], utc=True)
    df = df[['Date'] + OHLCV].drop_duplicates('Date', keep='last')
    return df.set_index('Date').sort_index()


def resample_session_hourly(df30: pd.DataFrame) -> pd.DataFrame:
    """30m bars -> 09:30-anchored regular-session hourly bars labelled by UTC start floored to the hour.

    Bars outside the regular session (pre/post market, after an early close, weekends) are dropped.
    Each 30m bar belongs to the hour bucket starting at the latest preceding HH:30 ET; because New York
    offsets are whole hours, that bucket start is ``t - ((minute_ET - 30) mod 60)`` in UTC as well.
    """
    if df30.empty:
        return _empty()
    df = df30[_session_mask(df30.index, clock_hours=False).to_numpy()].sort_index()
    if df.empty:
        return _empty()
    et = df.index.tz_convert(MARKET_TZ)
    offset = pd.to_timedelta(((et.hour * 60 + et.minute - SESSION_OPEN_MIN) % 60).to_numpy(), unit='min')
    label = (df.index - offset).floor('h')
    out = df.groupby(label).agg(open=('open', 'first'), high=('high', 'max'), low=('low', 'min'),
                                close=('close', 'last'), volume=('volume', 'sum'))
    out.index = pd.DatetimeIndex(out.index, name='Date')
    return out


def clock_hourly(df60: pd.DataFrame, regular_only: bool = True) -> pd.DataFrame:
    """Raw clock-aligned 1Hour bars (optional session filter), labels floored to the hour."""
    if regular_only and len(df60):
        df60 = df60[_session_mask(df60.index, clock_hours=True).to_numpy()]
    out = df60.copy()
    out.index = pd.DatetimeIndex(out.index.floor('h'), name='Date')
    return out[~out.index.duplicated(keep='last')]


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """OHLCV + the shared indicators (``data.features.compute_indicators``; warm-up stays NaN)."""
    out = df.copy()
    ind = compute_indicators(out)
    for col in INDICATORS:
        out[col] = ind[col]
    return out[OHLCV + INDICATORS]


def read_existing(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df['Date'] = pd.to_datetime(df['Date'], utc=True)  # naive in file == UTC
    return df.set_index('Date').sort_index()[OHLCV]


def write_csv(df: pd.DataFrame, path: str, indicators: bool = WRITE_INDICATORS) -> None:
    out = add_indicators(df) if indicators else df[OHLCV].copy()
    out['volume'] = out['volume'].round().astype('int64')
    out.index = out.index.tz_convert('UTC').tz_localize(None).strftime(DATE_FMT)
    out.index.name = 'Date'
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    out.reset_index().to_csv(path, index=False, float_format='%.8g')


# --------------------------------------------------------------------------- orchestration

def output_path(out_dir: str, symbol: str, start: pd.Timestamp, end_label: str, timeframe='1h') -> str:
    tag = TIMEFRAMES[timeframe][1]
    return os.path.join(out_dir, f"{symbol}_{tag}_{SOURCE_TAG}_{start:%Y-%m-%d}_{end_label}.csv")


def find_resume_file(out_dir: str, symbol: str, start: pd.Timestamp, timeframe='1h') -> str | None:
    """Existing file of the same symbol/start/timeframe with the latest end date."""
    tag = TIMEFRAMES[timeframe][1]
    pattern = os.path.join(out_dir, f"{symbol}_{tag}_{SOURCE_TAG}_{start:%Y-%m-%d}_*.csv")
    rx = re.compile(r'_(\d{4}-\d{2}-\d{2})\.csv$')
    found = sorted((m.group(1), p) for p in glob.glob(pattern) if (m := rx.search(p)))
    return found[-1][1] if found else None


def _et_midnight_utc(ts: pd.Timestamp) -> pd.Timestamp:
    """00:00 America/New_York of ``ts``'s New-York date, as UTC."""
    day = ts.tz_convert(MARKET_TZ).date()
    return pd.Timestamp(day).tz_localize(MARKET_TZ).tz_convert('UTC')


def fetch_bars_frame(session, symbol: str, start: pd.Timestamp, end: pd.Timestamp, *, headers: dict,
                     timeframe='1h', adjustment='all', feed='sip', regular_only=True, sleep=time.sleep,
                     now=None) -> pd.DataFrame:
    """Session-filtered hourly OHLCV of ``symbol`` in ``[start, end)`` (UTC index; may be empty)."""
    raw = []
    for c_start, c_end in year_chunks(start, end):
        raw.extend(fetch_raw_bars(session, symbol, c_start, c_end, timeframe=TIMEFRAMES[timeframe][0],
                                  adjustment=adjustment, feed=feed, headers=headers, sleep=sleep, now=now))
    frame = bars_to_frame(raw)
    return resample_session_hourly(frame) if timeframe == '1h' else clock_hourly(frame, regular_only)


def fetch_hourly_bars(symbol: str, start: pd.Timestamp, end: pd.Timestamp, *, feed='sip', adjustment='all',
                      session=None) -> pd.DataFrame:
    """Live-update entry point (web app): ``fetch_bars_frame`` with credentials from the environment."""
    key, secret = get_credentials()
    if session is None:
        import requests
        session = requests.Session()
    return fetch_bars_frame(session, symbol, start, end,
                            headers={'APCA-API-KEY-ID': key, 'APCA-API-SECRET-KEY': secret},
                            adjustment=adjustment, feed=feed)


def fetch_symbol(session, symbol: str, start: pd.Timestamp, end: pd.Timestamp, out_dir: str, *, headers: dict,
                 end_label: str | None = None, timeframe='1h', adjustment='all', feed='sip', regular_only=True,
                 refresh=False, sleep=time.sleep, now=None) -> str:
    """Fetch (incrementally) one symbol into ``[start, end)`` labels and write its CSV; returns the path."""
    end_label = end_label or f"{end - pd.Timedelta(days=1):%Y-%m-%d}"
    target = output_path(out_dir, symbol, start, end_label, timeframe)
    old_path = None if refresh else find_resume_file(out_dir, symbol, start, timeframe)
    existing = read_existing(old_path) if old_path else _empty()
    fetch_from = start
    if len(existing):
        # The last stored day may be partial (fetched mid-session): drop it and refetch the whole day.
        fetch_from = max(start, _et_midnight_utc(existing.index[-1]))
        existing = existing[existing.index < fetch_from]

    new = fetch_bars_frame(session, symbol, fetch_from, end, headers=headers, timeframe=timeframe,
                           adjustment=adjustment, feed=feed, regular_only=regular_only, sleep=sleep, now=now)
    df = pd.concat([f for f in (existing, new) if len(f)]) if len(existing) or len(new) else _empty()
    if df.empty:
        raise AlpacaError(f"No bars returned for {symbol} in the requested range (feed={feed}).")
    df = df[~df.index.duplicated(keep='last')].sort_index()  # newer fetch overrides stored rows
    df = df[(df.index >= start) & (df.index < end)]
    write_csv(df, target)
    if old_path and os.path.abspath(old_path) != os.path.abspath(target) and os.path.isfile(old_path):
        os.remove(old_path)  # our own superseded output (same symbol/start/timeframe, older end date)
    return target


def parse_range(start_text: str, end_text: str, now=None) -> tuple[pd.Timestamp, pd.Timestamp, str]:
    """``--start`` (UTC date) and inclusive ``--end`` (date or 'today') -> (start, exclusive end, end label)."""
    start = pd.Timestamp(start_text, tz='UTC')
    if end_text.lower() == 'today':
        today = (now if now is not None else _utc_now()).tz_convert('UTC').normalize()
        end_day = today.tz_localize(None)
    else:
        end_day = pd.Timestamp(end_text)
    end = pd.Timestamp(end_day, tz='UTC') + pd.Timedelta(days=1)
    if start >= end:
        raise AlpacaError('--start must not be after --end')
    return start, end, f"{end_day:%Y-%m-%d}"


def main(argv=None, session=None, now=None) -> list[str]:
    p = argparse.ArgumentParser(description="Fetch hourly bars from Alpaca Market Data into CSVs.")
    p.add_argument('--symbols', nargs='+', required=True)
    p.add_argument('--start', default='2016-01-01', help='YYYY-MM-DD (UTC)')
    p.add_argument('--end', default='today', help="YYYY-MM-DD (inclusive) or 'today'")
    p.add_argument('--out', default=DEFAULT_OUT_DIR, help='output directory')
    p.add_argument('--timeframe', default='1h', choices=sorted(TIMEFRAMES),
                   help="1h = 09:30-anchored session bars from 30Min (default); 1Hour = raw clock-aligned bars")
    p.add_argument('--adjustment', default='all', choices=['raw', 'split', 'dividend', 'all'])
    p.add_argument('--feed', default='sip', choices=['sip', 'iex'])
    p.add_argument('--include-extended', '--all-hours', action='store_true',
                   help='keep pre/post-market bars (only with --timeframe 1Hour)')
    p.add_argument('--refresh', '--no-resume', action='store_true',
                   help='ignore existing files and refetch everything')
    p.add_argument('--env-file', default='.env', help='KEY=VALUE file read before the environment check')
    args = p.parse_args(argv)
    if args.include_extended and args.timeframe == '1h':
        p.error('--include-extended needs --timeframe 1Hour (1h bars are regular-session by definition)')

    load_dotenv(args.env_file)
    key, secret = get_credentials()
    headers = {'APCA-API-KEY-ID': key, 'APCA-API-SECRET-KEY': secret}
    start, end, end_label = parse_range(args.start, args.end, now)
    if session is None:
        import requests
        session = requests.Session()

    paths = []
    for sym in args.symbols:
        path = fetch_symbol(session, sym.upper(), start, end, args.out, headers=headers, end_label=end_label,
                            timeframe=args.timeframe, adjustment=args.adjustment, feed=args.feed,
                            regular_only=not args.include_extended, refresh=args.refresh, now=now)
        print(f"{sym.upper()}: wrote {path}")
        paths.append(path)
    return paths


if __name__ == '__main__':
    try:
        main()
    except AlpacaError as e:
        sys.exit(f"error: {e}")

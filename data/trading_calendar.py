"""Self-contained US-equity (NYSE/Nasdaq regular session) trading calendar for 1h bar timestamps.

Why self-contained: ``pandas_market_calendars`` / ``exchange_calendars`` are not dependencies of this
project, and the serving path only needs "the k-th future 1h bar label" for US equities.

Bar labels
----------
yfinance returns intraday US bars in UTC (``yf.download`` with ``ignore_tz=False`` for intraday ->
``utc=True``), with 1h bars starting at 09:30, 10:30, ..., 15:30 America/New_York. The web app then
floors each timestamp to the hour (``domain.services.set_data_index_and_format``), so the DB labels
for a regular day are 09:00, 10:00, ..., 15:00 ET (7 bars; the last one is the 15:30-16:00 half bar).
On a 13:00 early-close day the labels are 09:00..12:00 ET (4 bars). ``next_trading_bars`` reproduces
exactly these labels, so predicted rows line up with the actual rows that later replace them.

Holidays (rule based, NYSE Rule 7.2 observance)
-----------------------------------------------
New Year's Day, MLK Day (3rd Mon Jan, from 1998), Washington's Birthday (3rd Mon Feb), Good Friday,
Memorial Day (last Mon May), Juneteenth (from 2022), Independence Day, Labor Day (1st Mon Sep),
Thanksgiving (4th Thu Nov), Christmas. Saturday holidays are observed on Friday and Sunday holidays on
Monday, except New Year's Day on a Saturday, which is not observed (NYSE does not close Dec 31).
Early closes (13:00 ET): July 3 (Mon-Thu), the day after Thanksgiving, Dec 24 (Mon-Thu).

Limits (documented, not handled)
--------------------------------
* Unscheduled closures beyond ``SPECIAL_CLOSURES`` (national days of mourning, weather, outages) must be
  added by hand; a missing one only makes a forecast label land one session too early.
* Pre/post-market bars are not modelled (yfinance ``prepost=False`` default).
* Only the 1h interval with hour-floored labels is supported (the only one the web app uses).
"""
from __future__ import annotations

import datetime as dt
from functools import lru_cache
from zoneinfo import ZoneInfo

import pandas as pd

EXCHANGE_TZ = ZoneInfo('America/New_York')
REGULAR_OPEN = dt.time(9, 30)
REGULAR_CLOSE = dt.time(16, 0)
EARLY_CLOSE = dt.time(13, 0)
BAR_INTERVAL = dt.timedelta(hours=1)

# Ad-hoc full-day closures that no rule produces (extend as needed).
SPECIAL_CLOSURES = frozenset({
    dt.date(2012, 10, 29), dt.date(2012, 10, 30),  # Hurricane Sandy
    dt.date(2018, 12, 5),                           # President G.H.W. Bush mourning
    dt.date(2025, 1, 9),                            # President Carter mourning
})


def _easter(year: int) -> dt.date:
    """Gregorian Easter Sunday (anonymous Gregorian algorithm)."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return dt.date(year, month, day)


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> dt.date:
    first = dt.date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + dt.timedelta(days=offset + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> dt.date:
    nxt = dt.date(year + (month == 12), month % 12 + 1, 1)
    last = nxt - dt.timedelta(days=1)
    return last - dt.timedelta(days=(last.weekday() - weekday) % 7)


def _observed(day: dt.date) -> dt.date:
    if day.weekday() == 5:
        return day - dt.timedelta(days=1)
    if day.weekday() == 6:
        return day + dt.timedelta(days=1)
    return day


@lru_cache(maxsize=None)
def nyse_holidays(year: int) -> frozenset:
    """Full-day NYSE holidays (observed dates) for ``year``."""
    days = set()
    new_year = dt.date(year, 1, 1)
    if new_year.weekday() != 5:  # Saturday New Year's Day is not observed on Dec 31
        days.add(_observed(new_year))
    if year >= 1998:
        days.add(_nth_weekday(year, 1, 0, 3))   # MLK Day
    days.add(_nth_weekday(year, 2, 0, 3))       # Washington's Birthday
    days.add(_easter(year) - dt.timedelta(days=2))  # Good Friday
    days.add(_last_weekday(year, 5, 0))         # Memorial Day
    if year >= 2022:
        days.add(_observed(dt.date(year, 6, 19)))  # Juneteenth
    days.add(_observed(dt.date(year, 7, 4)))    # Independence Day
    days.add(_nth_weekday(year, 9, 0, 1))       # Labor Day
    days.add(_nth_weekday(year, 11, 3, 4))      # Thanksgiving
    days.add(_observed(dt.date(year, 12, 25)))  # Christmas
    days.update(d for d in SPECIAL_CLOSURES if d.year == year)
    return frozenset(days)


def is_trading_day(day: dt.date) -> bool:
    return day.weekday() < 5 and day not in nyse_holidays(day.year)


def is_early_close(day: dt.date) -> bool:
    if not is_trading_day(day):
        return False
    if day.weekday() > 3:  # only Mon-Thu qualify for July 3 / Dec 24
        candidates = set()
    else:
        candidates = {dt.date(day.year, 7, 3), dt.date(day.year, 12, 24)}
    candidates.add(_nth_weekday(day.year, 11, 3, 4) + dt.timedelta(days=1))  # day after Thanksgiving
    return day in candidates


def session_close(day: dt.date) -> dt.time:
    return EARLY_CLOSE if is_early_close(day) else REGULAR_CLOSE


def session_bar_labels(day: dt.date, floor_to_hour: bool = True) -> list[pd.Timestamp]:
    """1h bar labels (tz-aware, America/New_York) of one trading day; ``[]`` on non-trading days."""
    if not is_trading_day(day):
        return []
    start = dt.datetime.combine(day, REGULAR_OPEN, tzinfo=EXCHANGE_TZ)
    end = dt.datetime.combine(day, session_close(day), tzinfo=EXCHANGE_TZ)
    labels = []
    bar = start
    while bar < end:
        ts = pd.Timestamp(bar)
        labels.append(ts.floor('h') if floor_to_hour else ts)
        bar += BAR_INTERVAL
    return labels


def _to_utc(ts) -> pd.Timestamp:
    ts = pd.Timestamp(ts)
    # Naive timestamps are UTC: Django stores TIME_ZONE='UTC' values and the pipeline drops the tz.
    return ts.tz_localize('UTC') if ts.tzinfo is None else ts.tz_convert('UTC')


def next_trading_bars(last_bar_time, n: int, floor_to_hour: bool = True) -> list[pd.Timestamp]:
    """Labels (tz-aware UTC) of the next ``n`` 1h bars strictly after ``last_bar_time``.

    Bar ``k`` (1-based) of the result is the k-th future trading bar, so a model horizon/offset of k
    bars maps to ``next_trading_bars(last, H)[k - 1]``. Weekends, holidays and overnight gaps are
    skipped; early-close days contribute fewer bars.
    """
    if n <= 0:
        return []
    last = _to_utc(last_bar_time)
    day = last.tz_convert(EXCHANGE_TZ).date()
    out: list[pd.Timestamp] = []
    # 3660 days ~ 10 years of slack; a guard against an infinite loop, not a real limit.
    for _ in range(3660):
        for label in session_bar_labels(day, floor_to_hour):
            utc_label = label.tz_convert('UTC')
            if utc_label > last:
                out.append(utc_label)
                if len(out) == n:
                    return out
        day += dt.timedelta(days=1)
    raise RuntimeError(f"Could not find {n} trading bars after {last_bar_time}")

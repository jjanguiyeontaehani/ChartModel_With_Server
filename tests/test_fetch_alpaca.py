"""data/fetch_alpaca.py tests. All HTTP is mocked (no network, no real keys)."""
import os
import sys

import pandas as pd
import pytest

# ---- repo-specific loader (the only block that differs between repositories) ----
from data import fetch_alpaca as fa  # noqa: E402
from data.preprocess import read_csv_to_dataframe  # noqa: E402
from model.config.config import ModelConfig  # noqa: E402


def load_with_repo_loader(path):
    return read_csv_to_dataframe(path, ModelConfig())
# -----------------------------------------------------------------------------------

H = {'APCA-API-KEY-ID': 'k', 'APCA-API-SECRET-KEY': 's'}
ET = 'America/New_York'


class Resp:
    def __init__(self, status=200, body=None, headers=None):
        self.status_code, self._body, self.headers, self.text = status, body or {}, headers or {}, 'err'

    def json(self):
        return self._body


class FakeSession:
    """Returns queued responses in order (or calls ``handler(params)``) and records params."""

    def __init__(self, responses=None, handler=None):
        self.responses, self.handler, self.calls = list(responses or []), handler, []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append(dict(params))
        if self.handler is not None:
            return self.handler(dict(params))
        return self.responses.pop(0)


def page(sym, bars, token=None):
    return Resp(200, {'bars': {sym: bars}, 'next_page_token': token})


def et_bar(day, hhmm, o, h, l, c, v):
    ts = pd.Timestamp(f'{day} {hhmm}', tz=ET).tz_convert('UTC')
    return {'t': ts.strftime('%Y-%m-%dT%H:%M:%SZ'), 'o': o, 'h': h, 'l': l, 'c': c, 'v': v}


def day_30m(day, last='15:30', pre_post=True, base=100.0):
    """Hand-built 30m bars of one day: bar k (from 09:30) has o=base+k, h=o+0.5, l=o-0.5, c=o+0.25, v=10*(k+1).

    With ``pre_post`` also 08:00-09:00 pre-market and 16:00-17:30 post-market bars (must be dropped).
    """
    times = pd.date_range(f'{day} 09:30', f'{day} {last}', freq='30min')
    bars = []
    if pre_post:
        bars += [et_bar(day, t, 1, 1, 1, 1, 999) for t in ('08:00', '08:30', '09:00')]
    for k, t in enumerate(times):
        o = base + k
        bars.append(et_bar(day, t.strftime('%H:%M'), o, o + 0.5, o - 0.5, o + 0.25, 10 * (k + 1)))
    if pre_post:
        bars += [et_bar(day, t, 1, 1, 1, 1, 999) for t in ('16:00', '16:30', '17:00', '17:30')]
    return bars


def expected_hourly(n30, base=100.0):
    """Expected 09:30-anchored aggregation of ``day_30m`` (pairs of 30m bars, last may be single)."""
    rows = []
    for k in range(0, n30, 2):
        ks = [k] if k + 1 >= n30 else [k, k + 1]
        rows.append((base + ks[0], base + ks[-1] + 0.5, base + ks[0] - 0.5, base + ks[-1] + 0.25,
                     sum(10 * (j + 1) for j in ks)))
    return rows


def labels(df):
    return list(df.index.tz_convert('UTC').strftime('%Y-%m-%d %H:%M:%S'))


# --------------------------------------------------------------------------- resampling

@pytest.mark.parametrize('day,first_utc_hour', [('2025-08-11', 13), ('2025-01-13', 14)])
def test_resample_full_day_dst_and_est(day, first_utc_hour):
    out = fa.resample_session_hourly(fa.bars_to_frame(day_30m(day)))
    assert labels(out) == [f'{day} {h:02d}:00:00' for h in range(first_utc_hour, first_utc_hour + 7)]
    got = list(out.itertuples(index=False, name=None))
    assert got == expected_hourly(13)  # 13 x 30m (09:30..15:30) -> 6 full hours + 15:30-16:00 half bar
    assert out['volume'].iloc[-1] == 130  # last bar = only the 15:30 30m bar


def test_resample_early_close_day_drops_after_hours():
    # 2025-11-28 = day after Thanksgiving, 13:00 ET close; feed still prints 13:00-15:30 extended trades.
    day = '2025-11-28'
    assert fa.is_early_close(pd.Timestamp(day).date())
    bars = day_30m(day, last='15:30')  # 13:00+ bars here are post-close trades
    out = fa.resample_session_hourly(fa.bars_to_frame(bars))
    assert labels(out) == [f'{day} {h}:00:00' for h in (14, 15, 16, 17)]
    assert list(out.itertuples(index=False, name=None)) == expected_hourly(7)  # 09:30..12:30 only
    assert out['volume'].iloc[-1] == 70  # 12:30-13:00 half bar


def test_resample_partial_bucket_uses_available_bars():
    bars = [b for i, b in enumerate(day_30m('2025-08-11', pre_post=False)) if i != 1]  # 10:00 bar missing
    out = fa.resample_session_hourly(fa.bars_to_frame(bars))
    assert len(out) == 7 and out.iloc[0].tolist() == [100.0, 100.5, 99.5, 100.25, 10]


def test_early_close_rules():
    d = lambda s: pd.Timestamp(s).date()  # noqa: E731
    assert fa.is_early_close(d('2024-07-03')) and fa.is_early_close(d('2024-12-24'))
    assert fa.is_early_close(d('2016-11-25')) and fa.is_early_close(d('2018-12-24'))
    assert not fa.is_early_close(d('2020-07-03'))  # Friday (holiday observed), not an early close
    assert not fa.is_early_close(d('2021-12-24'))  # Friday
    assert not fa.is_early_close(d('2025-08-11'))


def test_label_convention_equals_existing_yfinance_csv(tmp_path):
    # Verbatim label/close excerpt of the existing yfinance AAPL 1h CSV (2025-08-11, EDT; 2025-01-13, EST).
    existing = ['2025-08-11 13:00:00', '2025-08-11 14:00:00', '2025-08-11 15:00:00', '2025-08-11 16:00:00',
                '2025-08-11 17:00:00', '2025-08-11 18:00:00', '2025-08-11 19:00:00',
                '2025-01-13 14:00:00', '2025-01-13 15:00:00', '2025-01-13 16:00:00', '2025-01-13 17:00:00',
                '2025-01-13 18:00:00', '2025-01-13 19:00:00', '2025-01-13 20:00:00']
    out = fa.resample_session_hourly(fa.bars_to_frame(day_30m('2025-08-11') + day_30m('2025-01-13')))
    path = tmp_path / 'x.csv'
    fa.write_csv(out, str(path))
    assert sorted(pd.read_csv(path)['Date']) == sorted(existing)


def test_clock_timeframe_keeps_raw_hour_bars():
    day = '2025-08-11'
    bars = [et_bar(day, f'{h:02d}:00', 1, 2, 0.5, 1.5, 7) for h in range(4, 20)]
    out = fa.clock_hourly(fa.bars_to_frame(bars))
    assert labels(out) == [f'{day} {h}:00:00' for h in range(13, 20)]  # 09:00..15:00 ET
    assert len(fa.clock_hourly(fa.bars_to_frame(bars), regular_only=False)) == 16


# --------------------------------------------------------------------------- HTTP

def test_pagination_concatenates():
    s = FakeSession([page('X', [et_bar('2024-03-01', '09:30', 1, 1, 1, 1, 1)], 'tok'),
                     page('X', [et_bar('2024-03-01', '10:00', 1, 1, 1, 1, 1)])])
    bars = fa.fetch_raw_bars(s, 'X', pd.Timestamp('2024-03-01', tz='UTC'), pd.Timestamp('2024-03-02', tz='UTC'),
                             headers=H, sleep=lambda _: None)
    assert len(bars) == 2 and s.calls[1]['page_token'] == 'tok' and 'page_token' not in s.calls[0]


def test_429_backoff_then_success_and_retry_after():
    sleeps = []
    s = FakeSession([Resp(429, headers={'Retry-After': '3'}), Resp(503), page('X', [])])
    fa.fetch_raw_bars(s, 'X', pd.Timestamp('2024-01-01', tz='UTC'), pd.Timestamp('2024-01-02', tz='UTC'),
                      headers=H, sleep=sleeps.append)
    assert sleeps == [3.0, 2.0]


def test_429_gives_up():
    s = FakeSession([Resp(429)] * (fa.MAX_RETRIES + 1))
    with pytest.raises(fa.AlpacaError, match='429'):
        fa.fetch_raw_bars(s, 'X', pd.Timestamp('2024-01-01', tz='UTC'), pd.Timestamp('2024-01-02', tz='UTC'),
                          headers=H, sleep=lambda _: None)


def test_sip_403_on_recent_data_retries_with_delayed_end():
    now = pd.Timestamp('2025-08-12 15:00', tz='UTC')
    s = FakeSession([Resp(403), page('X', [])])
    fa.fetch_raw_bars(s, 'X', pd.Timestamp('2025-08-12', tz='UTC'), pd.Timestamp('2025-08-13', tz='UTC'),
                      headers=H, sleep=lambda _: None, now=now)
    assert s.calls[0]['end'] == '2025-08-13T00:00:00Z' and s.calls[1]['end'] == '2025-08-12T14:44:00Z'


def test_403_on_old_data_or_iex_is_raised():
    now = pd.Timestamp('2025-08-12 15:00', tz='UTC')
    old = (pd.Timestamp('2016-01-01', tz='UTC'), pd.Timestamp('2017-01-01', tz='UTC'))
    with pytest.raises(fa.AlpacaAuthError):
        fa.fetch_raw_bars(FakeSession([Resp(403)]), 'X', *old, headers=H, now=now)
    with pytest.raises(fa.AlpacaAuthError):
        fa.fetch_raw_bars(FakeSession([Resp(403)]), 'X', pd.Timestamp('2025-08-12', tz='UTC'),
                          pd.Timestamp('2025-08-13', tz='UTC'), feed='iex', headers=H, now=now)


def test_year_chunking():
    ch = fa.year_chunks(pd.Timestamp('2016-06-01', tz='UTC'), pd.Timestamp('2018-02-01', tz='UTC'))
    assert [(a.year, b.year, b.month) for a, b in ch] == [(2016, 2017, 1), (2017, 2018, 1), (2018, 2018, 2)]


# --------------------------------------------------------------------------- end to end

def bars_handler(days):
    """Fake API: returns the hand-built 30m bars of ``days`` falling in the request's [start, end)."""
    allbars = [b for d in days for b in day_30m(d)]

    def handler(params):
        a, b = pd.Timestamp(params['start']), pd.Timestamp(params['end'])
        sel = [x for x in allbars if a <= pd.Timestamp(x['t']) < b]
        return page(params['symbols'], sel)
    return handler


def run(tmp_path, days, argv_extra=(), monkeypatch=None, end='2025-08-13'):
    s = FakeSession(handler=bars_handler(days))
    paths = fa.main(['--symbols', 'aapl', '--start', '2025-08-01', '--end', end, '--out', str(tmp_path),
                     '--env-file', '', *argv_extra], session=s, now=pd.Timestamp('2025-11-01', tz='UTC'))
    return s, paths


@pytest.fixture
def keys(monkeypatch):
    monkeypatch.setenv('ALPACA_API_KEY', 'k')
    monkeypatch.setenv('ALPACA_SECRET_KEY', 's')


def test_cli_defaults_sip_30min_adjust_all_and_loads(tmp_path, keys):
    s, paths = run(tmp_path, ['2025-08-11', '2025-08-12'])
    assert {c['feed'] for c in s.calls} == {'sip'}
    assert {c['timeframe'] for c in s.calls} == {'30Min'} and {c['adjustment'] for c in s.calls} == {'all'}
    assert os.path.basename(paths[0]) == 'AAPL_1h_alpaca_2025-08-01_2025-08-13.csv'
    df = load_with_repo_loader(paths[0])
    assert len(df) == 14 and str(df['Date'].iloc[0]).startswith('2025-08-11 13:00:00')
    assert list(pd.read_csv(paths[0]).columns[:6]) == ['Date', 'open', 'high', 'low', 'close', 'volume']


def test_feed_iex_option(tmp_path, keys):
    s, _ = run(tmp_path, ['2025-08-11'], ['--feed', 'iex'])
    assert {c['feed'] for c in s.calls} == {'iex'}


def test_clock_timeframe_cli_uses_1hour_and_separate_file(tmp_path, keys):
    s = FakeSession(handler=lambda p: page('AAPL', [et_bar('2025-08-11', f'{h:02d}:00', 1, 1, 1, 1, 1)
                                                    for h in range(4, 20)]))
    paths = fa.main(['--symbols', 'AAPL', '--start', '2025-08-11', '--end', '2025-08-11', '--out', str(tmp_path),
                     '--env-file', '', '--timeframe', '1Hour'], session=s)
    assert s.calls[0]['timeframe'] == '1Hour' and '_1hclock_alpaca_' in paths[0]
    assert len(pd.read_csv(paths[0])) == 7


def test_incremental_resume_drops_and_refetches_last_day(tmp_path, keys):
    # Stored file: full 08-11 + partial 08-12 (3 bars, fetched mid-session) with a wrong close.
    full = fa.resample_session_hourly(fa.bars_to_frame(day_30m('2025-08-11') + day_30m('2025-08-12')))
    stored = full.iloc[:10].copy()
    stored.iloc[0, stored.columns.get_loc('close')] = 555.0  # marker: day 1 must be kept, not refetched
    stored.iloc[-1, stored.columns.get_loc('close')] = 999.0  # partial last day: must be replaced
    old = tmp_path / 'AAPL_1h_alpaca_2025-08-01_2025-08-12.csv'
    fa.write_csv(stored, str(old))

    s, paths = run(tmp_path, ['2025-08-11', '2025-08-12'])
    assert s.calls[0]['start'] == '2025-08-12T04:00:00Z'  # 00:00 ET of the last stored day
    out = fa.read_existing(paths[0])
    assert len(out) == 14 and out['close'].iloc[0] == 555.0 and 999.0 not in out['close'].values
    assert out['close'].tolist()[7:] == full['close'].tolist()[7:]
    assert not old.exists()  # superseded file of the same symbol/start removed


def test_refresh_ignores_existing(tmp_path, keys):
    run(tmp_path, ['2025-08-11'])
    s, _ = run(tmp_path, ['2025-08-11'], ['--refresh'])
    assert s.calls[0]['start'] == '2025-08-01T00:00:00Z'


def test_no_bars_is_an_error(tmp_path, keys):
    with pytest.raises(fa.AlpacaError, match='No bars'):
        run(tmp_path, [])


def test_include_extended_rejected_for_session_bars(tmp_path, keys):
    with pytest.raises(SystemExit):
        run(tmp_path, ['2025-08-11'], ['--include-extended'])


def test_end_today_label_and_range():
    start, end, label = fa.parse_range('2025-08-01', 'today', now=pd.Timestamp('2025-08-12 15:00', tz='UTC'))
    assert label == '2025-08-12' and end == pd.Timestamp('2025-08-13', tz='UTC')
    with pytest.raises(fa.AlpacaError):
        fa.parse_range('2025-08-02', '2025-08-01')


# --------------------------------------------------------------------------- credentials

def test_missing_keys_clear_error(monkeypatch, tmp_path):
    monkeypatch.delenv('ALPACA_API_KEY', raising=False)
    monkeypatch.delenv('ALPACA_SECRET_KEY', raising=False)
    with pytest.raises(fa.AlpacaError, match='ALPACA_API_KEY, ALPACA_SECRET_KEY'):
        fa.main(['--symbols', 'X', '--env-file', str(tmp_path / 'none.env')], session=FakeSession())


def test_secret_not_in_errors_or_output(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv('ALPACA_API_KEY', 'KEY-SHOULD-NOT-LEAK')
    monkeypatch.setenv('ALPACA_SECRET_KEY', 'SECRET-SHOULD-NOT-LEAK')
    with pytest.raises(fa.AlpacaError) as ei:
        fa.main(['--symbols', 'X', '--start', '2016-01-01', '--end', '2016-01-05', '--out', str(tmp_path),
                 '--env-file', ''], session=FakeSession([Resp(401)]))
    text = str(ei.value) + capsys.readouterr().out
    assert 'SHOULD-NOT-LEAK' not in text and '401' in text


def test_dotenv_loaded_without_overriding(monkeypatch, tmp_path):
    env = tmp_path / 'my.env'
    env.write_text('# c\nALPACA_API_KEY="from_file"\nexport ALPACA_SECRET_KEY=sec\n', encoding='utf-8')
    monkeypatch.setenv('ALPACA_API_KEY', 'from_env')
    monkeypatch.delenv('ALPACA_SECRET_KEY', raising=False)
    fa.load_dotenv(str(env))
    assert os.environ['ALPACA_API_KEY'] == 'from_env' and os.environ['ALPACA_SECRET_KEY'] == 'sec'
    monkeypatch.delenv('ALPACA_SECRET_KEY')

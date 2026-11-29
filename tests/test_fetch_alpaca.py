"""Alpaca fetcher tests: all HTTP is mocked (no network, no real keys)."""
import pandas as pd
import pytest

from data import fetch_alpaca as fa
from data.preprocess import read_csv_to_dataframe
from model.config.config import ModelConfig

H = {'APCA-API-KEY-ID': 'k', 'APCA-API-SECRET-KEY': 's'}
D0, D1 = pd.Timestamp('2024-03-01', tz='UTC'), pd.Timestamp('2024-04-01', tz='UTC')


class Resp:
    def __init__(self, status=200, body=None, headers=None):
        self.status_code, self._body, self.headers = status, body or {}, headers or {}

    def json(self):
        return self._body


class FakeSession:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    def get(self, url, params=None, headers=None, timeout=None):
        self.calls.append(dict(params))
        return self.responses.pop(0)


def bar(t, c=100.0):
    return {'t': t, 'o': c, 'h': c + 1, 'l': c - 1, 'c': c, 'v': 1000, 'n': 5, 'vw': c}


def page(sym, bars, token=None):
    return Resp(200, {'bars': {sym: bars}, 'next_page_token': token})


# 2024-03-05 (EST): regular labels 09..15 ET = 14..20 UTC
DAY = [bar(f'2024-03-05T{h}:00:00Z', 100 + h) for h in range(14, 21)]


def test_pagination_concatenates():
    s = FakeSession([page('AAPL', DAY[:3], 'tok'), page('AAPL', DAY[3:])])
    bars = fa.fetch_raw_bars(s, 'AAPL', D0, D1, headers=H)
    assert len(bars) == 7
    assert 'page_token' not in s.calls[0] and s.calls[1]['page_token'] == 'tok'
    assert s.calls[0]['adjustment'] == 'all' and s.calls[0]['feed'] == 'iex'


def test_429_backoff_then_success_and_retry_after():
    sleeps = []
    s = FakeSession([Resp(429), Resp(429, headers={'Retry-After': '7'}), page('AAPL', DAY)])
    bars = fa.fetch_raw_bars(s, 'AAPL', D0, D1, headers=H, sleep=sleeps.append)
    assert len(bars) == 7 and sleeps == [1.0, 7.0]


def test_429_gives_up():
    s = FakeSession([Resp(429)] * (fa.MAX_RETRIES + 1))
    with pytest.raises(fa.AlpacaError, match='HTTP 429'):
        fa.fetch_raw_bars(s, 'AAPL', D0, D1, headers=H, sleep=lambda _: None)


def test_session_filter_drops_extended_weekend_holiday():
    ts = ['2024-03-05T09:00:00Z', '2024-03-05T13:00:00Z', '2024-03-05T21:00:00Z',  # pre / pre / post
          '2024-03-09T15:00:00Z',                                                   # Saturday
          '2024-07-04T15:00:00Z'] + [d['t'] for d in DAY]                           # holiday
    df = fa.filter_regular_session(fa.bars_to_frame([bar(t) for t in ts]))
    assert [t.strftime('%m-%d %H') for t in df.index] == [f'03-05 {h}' for h in range(14, 21)]


def test_early_close_day_keeps_four_bars():
    # 2024-11-29 (day after Thanksgiving): 09..12 ET = 14..17 UTC
    df = fa.filter_regular_session(fa.bars_to_frame([bar(f'2024-11-29T{h}:00:00Z') for h in range(13, 23)]))
    assert [t.hour for t in df.index] == [14, 15, 16, 17]


def test_labels_floored_to_hour():
    df = fa.bars_to_frame([bar('2024-03-05T14:30:00Z')])
    assert df.index[0] == pd.Timestamp('2024-03-05 14:00', tz='UTC')


def run(tmp_path, responses, end='2024-03-08', **kw):
    s = FakeSession(responses)
    path = fa.fetch_symbol(s, 'AAPL', pd.Timestamp('2024-03-01', tz='UTC'), pd.Timestamp(end, tz='UTC'),
                           str(tmp_path), headers=H, sleep=lambda _: None, **kw)
    return s, path


def test_csv_schema_loads_through_existing_loader(tmp_path):
    s, path = run(tmp_path, [page('AAPL', DAY)])
    assert path.endswith('AAPL_1h_alpaca_2024-03-01_2024-03-08.csv')
    assert pd.read_csv(path).columns.tolist() == ['Date'] + fa.OUT_COLUMNS
    cfg = ModelConfig()
    df = read_csv_to_dataframe(path, cfg)
    assert len(df) == 7 and list(df.columns) == ['Date'] + list(cfg.raw_cols)
    assert df['Date'].iloc[0] == '2024-03-05 14:00:00'


def test_incremental_resume_fetches_after_last_and_dedupes(tmp_path):
    run(tmp_path, [page('AAPL', DAY[:4])])
    s, path = run(tmp_path, [page('AAPL', DAY[3:])], end='2024-03-09')  # overlaps the last stored bar
    assert s.calls[0]['start'] == '2024-03-05T17:00:00Z'  # last stored bar, not the original start
    assert [f.name for f in tmp_path.iterdir()] == ['AAPL_1h_alpaca_2024-03-01_2024-03-09.csv']
    df = pd.read_csv(path)
    assert len(df) == 7 and df['Date'].is_unique


def test_year_chunking():
    ch = fa.year_chunks(pd.Timestamp('2016-06-01', tz='UTC'), pd.Timestamp('2018-02-01', tz='UTC'))
    assert [(a.year, b.year, b.month) for a, b in ch] == [(2016, 2017, 1), (2017, 2018, 1), (2018, 2018, 2)]


def test_missing_keys_clear_error(monkeypatch, tmp_path):
    monkeypatch.delenv('ALPACA_API_KEY', raising=False)
    monkeypatch.delenv('ALPACA_SECRET_KEY', raising=False)
    monkeypatch.chdir(tmp_path)  # no .env here
    with pytest.raises(fa.AlpacaError, match='ALPACA_API_KEY, ALPACA_SECRET_KEY'):
        fa.main(['--symbols', 'AAPL'], session=FakeSession([]))


def test_secret_not_in_errors_or_output(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv('ALPACA_API_KEY', 'KEYVALUE123')
    monkeypatch.setenv('ALPACA_SECRET_KEY', 'SECRETVALUE456')
    monkeypatch.chdir(tmp_path)
    with pytest.raises(fa.AlpacaError) as e:
        fa.main(['--symbols', 'AAPL', '--start', '2024-03-01', '--end', '2024-03-08', '--out', str(tmp_path)],
                session=FakeSession([Resp(403)]))
    out = capsys.readouterr()
    for text in (str(e.value), out.out, out.err):
        assert 'KEYVALUE123' not in text and 'SECRETVALUE456' not in text


def test_cli_end_to_end_mocked(monkeypatch, tmp_path):
    monkeypatch.setenv('ALPACA_API_KEY', 'a')
    monkeypatch.setenv('ALPACA_SECRET_KEY', 'b')
    monkeypatch.chdir(tmp_path)
    paths = fa.main(['--symbols', 'aapl', '--start', '2024-03-01', '--end', '2024-03-08', '--out', 'out'],
                    session=FakeSession([page('AAPL', DAY)]))
    assert len(paths) == 1 and pd.read_csv(paths[0]).shape[0] == 7


def test_dotenv_loaded_without_overriding(monkeypatch, tmp_path):
    f = tmp_path / '.env'
    f.write_text('# c\nALPACA_API_KEY="fromfile"\nALPACA_SECRET_KEY=sfile\n')
    monkeypatch.setenv('ALPACA_API_KEY', 'fromenv')
    monkeypatch.delenv('ALPACA_SECRET_KEY', raising=False)
    try:
        fa.load_dotenv(str(f))
        assert fa.get_credentials() == ('fromenv', 'sfile')
    finally:
        monkeypatch.delenv('ALPACA_SECRET_KEY', raising=False)

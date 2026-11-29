"""P2/P3 tests: stationary features, train-only scaler, warm-up drop, log-return target,
shared preprocessing for web-app (DB-shaped) frames, shuffle training step. Synthetic CPU only."""

import importlib.util
import math
import os

import numpy as np
import pandas as pd
import pytest
import torch
from torch.utils.data import RandomSampler, SequentialSampler

from conftest import ROOT, make_ohlcv_df
from data.features import (
    FeaturePreprocessor,
    calendar_features,
    build_feature_frame,
    frame_to_numpy,
    log_return_targets,
    log_returns_to_prices,
    log_returns_to_ratios,
    ratios_to_log_returns,
    warmup_bars,
)
from data.preprocess import read_csv_to_dataframe
from model.checkpoint import save_checkpoint
from model.config.config import ModelConfig
from model.evaluate import chronological_split_indices, collect_predictions, compute_metrics
from model.train import get_preprocessor, load_data, train_one_epoch
from model.transformer import TransformerModel, precompute_freqs_cis


def _cfg(**kw):
    d = dict(window_size=6, dim_model=16, dim_ff=32, num_layers=2, num_heads=2, dropout=0.0,
             batch_size=8, epoch=1, future_offset=[1, 3, 5], device='cpu', seed=0,
             metrics_log_path=None)
    d.update(kw)
    return ModelConfig(**d)


# ---------------------------------------------------------------------------
# Features / warm-up
# ---------------------------------------------------------------------------


def test_feature_frame_columns_follow_config_and_are_stationary():
    cfg = _cfg()
    frame = build_feature_frame(make_ohlcv_df(300, seed=1), cfg)
    assert list(frame.columns) == ['Date', *cfg.feature_cols, 'close']
    assert cfg.input_size == len(cfg.feature_cols)
    feats = frame[cfg.feature_cols].to_numpy()
    assert np.isfinite(feats).all()
    # scale-free features: nothing close to the raw price level (~100)
    assert np.abs(feats).max() < 10


def test_feature_list_is_configurable():
    cfg = _cfg(feature_cols=['log_ret', 'rsi_centered'])
    assert cfg.input_size == 2
    assert cfg.raw_cols == ['close']  # only what the features need
    frame = build_feature_frame(make_ohlcv_df(100, seed=1), cfg)
    assert list(frame.columns) == ['Date', 'log_ret', 'rsi_centered', 'close']
    with pytest.raises(ValueError, match='Unknown feature'):
        _cfg(feature_cols=['close'])


def test_warmup_rows_are_dropped_not_backfilled():
    cfg = _cfg()
    df = make_ohlcv_df(200, seed=2)
    warm = warmup_bars(cfg.feature_cols)
    assert warm == 49  # sma_50 needs 50 bars

    # Stored (back-filled) indicator columns in the input must be ignored.
    poisoned = df.copy()
    poisoned['sma_50'] = 1e9
    poisoned['rsi'] = -5.0
    frame = build_feature_frame(poisoned, cfg)

    assert len(frame) == len(df) - warm
    assert frame['Date'].iloc[0] == pd.Timestamp(df['Date'].iloc[warm])
    # First kept row's sma_50 is computed from the 50 real bars ending at that row (no bfill).
    close = df['close'].to_numpy()
    expected = close[0:warm + 1].mean() / close[warm] - 1.0
    assert frame['sma_50_close'].iloc[0] == pytest.approx(expected, rel=1e-9)
    assert frame['log_ret'].iloc[0] == pytest.approx(math.log(close[warm] / close[warm - 1]))
    pd.testing.assert_frame_equal(frame, build_feature_frame(df, cfg))


def test_chronological_split_happens_after_warmup_drop(tmp_path):
    cfg = _cfg()
    df = make_ohlcv_df(260, seed=4)
    p = tmp_path / 'S.csv'
    df.to_csv(p, index=False)
    tr, va, te = load_data([str(p)], cfg, preprocessed_dir=str(tmp_path / 'prep'))
    warm = warmup_bars(cfg.feature_cols)
    split = chronological_split_indices(len(df) - warm, cfg)
    first_train_date = tr.dataset.index[0]
    assert first_train_date == pd.Timestamp(df['Date'].iloc[warm])
    assert len(tr.dataset.index) == split.train.stop - split.train.start
    assert len(va.dataset.index) == split.val.stop - split.val.start


# ---------------------------------------------------------------------------
# Scaler fit on train only
# ---------------------------------------------------------------------------


def test_scaler_only_sees_train_rows(tmp_path):
    cfg = _cfg()
    n = 300
    base = make_ohlcv_df(n, seed=5)
    warm = warmup_bars(cfg.feature_cols)
    split = chronological_split_indices(n - warm, cfg)
    train_end_raw = warm + split.train.stop  # first raw row NOT in train

    # Same train history; val/test rows replaced by a wildly different regime.
    altered = base.copy()
    tail = slice(train_end_raw, n)
    rng = np.random.default_rng(99)
    m = n - train_end_raw
    altered.loc[altered.index[tail], 'close'] = base['close'].iloc[train_end_raw - 1] * np.exp(
        np.cumsum(rng.normal(0.01, 0.2, size=m)))
    altered.loc[altered.index[tail], 'open'] = altered['close'].iloc[tail] * 1.3
    altered.loc[altered.index[tail], 'high'] = altered['close'].iloc[tail] * 1.5
    altered.loc[altered.index[tail], 'low'] = altered['close'].iloc[tail] * 0.5
    altered.loc[altered.index[tail], 'volume'] = 10 ** 9

    preps = []
    for name, d in (('base', base), ('altered', altered)):
        p = tmp_path / f'{name}.csv'
        d.to_csv(p, index=False)
        tr, va, te = load_data([str(p)], cfg, preprocessed_dir=str(tmp_path / name))
        preps.append((get_preprocessor(tr), va))

    (p_base, va_base), (p_alt, va_alt) = preps
    np.testing.assert_allclose(p_base.mean, p_alt.mean, rtol=0, atol=1e-12)
    np.testing.assert_allclose(p_base.std, p_alt.std, rtol=0, atol=1e-12)
    np.testing.assert_allclose(p_base.target_std, p_alt.target_std, rtol=0, atol=1e-12)
    # ... while the validation data really is different
    assert not np.allclose(va_base.dataset.features, va_alt.dataset.features)

    # And the stats equal those of the train rows alone (not of the full series).
    frame = build_feature_frame(base, cfg)
    train_feats = frame[cfg.feature_cols].to_numpy()[split.train]
    np.testing.assert_allclose(p_base.mean, train_feats.mean(axis=0), rtol=1e-10)
    all_mean = frame[cfg.feature_cols].to_numpy().mean(axis=0)
    assert not np.allclose(p_base.mean, all_mean)


def test_load_data_reuses_given_preprocessor(tmp_path):
    cfg = _cfg()
    p = tmp_path / 'S.csv'
    make_ohlcv_df(260, seed=6).to_csv(p, index=False)
    arr = frame_to_numpy(build_feature_frame(make_ohlcv_df(200, seed=7), cfg), cfg)
    given = FeaturePreprocessor.fit([arr], cfg)
    tr, va, te = load_data([str(p)], cfg, preprocessed_dir=str(tmp_path / 'prep'), preprocessor=given)
    assert get_preprocessor(tr) is given and get_preprocessor(te) is given


# ---------------------------------------------------------------------------
# Target / log-return round trip & metrics under the new target
# ---------------------------------------------------------------------------


def test_log_return_target_roundtrip():
    rng = np.random.default_rng(0)
    close = 50 * np.exp(np.cumsum(rng.normal(0, 0.01, 40)))
    W, H = 6, 5
    lr = log_return_targets(close, W, H)
    assert lr.shape == (40 - W - H, H)
    for s in (0, 7, lr.shape[0] - 1):
        t = s + W - 1
        for k in range(1, H + 1):
            assert lr[s, k - 1] == pytest.approx(math.log(close[t + k] / close[t]))
        np.testing.assert_allclose(log_returns_to_prices(close[t], lr[s]), close[t + 1:t + H + 1], rtol=1e-12)
    np.testing.assert_allclose(ratios_to_log_returns(log_returns_to_ratios(lr)), lr, atol=1e-14)

    cfg = _cfg()
    arr = frame_to_numpy(build_feature_frame(make_ohlcv_df(200, seed=8), cfg), cfg)
    prep = FeaturePreprocessor.fit([arr], cfg)
    assert prep.target_std.shape == (max(cfg.future_offset),)
    # longer horizons have larger variance -> larger scale
    assert prep.target_std[-1] > prep.target_std[0]
    np.testing.assert_allclose(prep.denormalize_targets(prep.normalize_targets(lr)), lr, rtol=1e-6, atol=1e-9)
    # normalization is scale-only: 0 log return (persistence) stays 0, sign preserved
    assert np.all(prep.normalize_targets(np.zeros(5)) == 0)
    assert np.all(np.sign(prep.normalize_targets(lr)) == np.sign(lr))


class _ZeroModel(torch.nn.Module):
    def __init__(self, horizon):
        super().__init__()
        self.horizon = horizon
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x, freqs_cis=None, **kwargs):
        return torch.zeros(x.shape[0], self.horizon) + 0 * self.dummy


def test_persistence_baseline_skill_zero_under_log_return_target(tmp_path):
    cfg = _cfg()
    p = tmp_path / 'S.csv'
    make_ohlcv_df(300, seed=9).to_csv(p, index=False)
    tr, va, te = load_data([str(p)], cfg, preprocessed_dir=str(tmp_path / 'prep'))

    # model predicting 0 log return == persistence
    preds, targets = collect_predictions(_ZeroModel(max(cfg.future_offset)), te, cfg)
    np.testing.assert_allclose(preds, 1.0)
    # targets are true price ratios, consistent with the dataset's raw closes
    ds = te.dataset
    t0 = cfg.window_size - 1
    assert targets[0, 0] == pytest.approx(ds.close[t0 + 1] / ds.close[t0], rel=1e-6)

    m = compute_metrics(preds, targets, cfg.future_offset, train_targets=None)
    assert m['aggregate']['persistence_skill_score'] == pytest.approx(0.0, abs=1e-12)
    for k in cfg.future_offset:
        assert m['per_offset'][str(k)]['persistence_skill_score'] == pytest.approx(0.0, abs=1e-12)

    # a model that outputs the exact normalized target -> perfect skill / direction
    class _Oracle(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.batches = iter(list(te))

        def forward(self, x, freqs_cis=None, **kwargs):
            return next(self.batches)['labels']['target']

    preds_o, targets_o = collect_predictions(_Oracle(), te, cfg)
    np.testing.assert_allclose(preds_o, targets_o, rtol=1e-5)
    m_o = compute_metrics(preds_o, targets_o, cfg.future_offset)
    assert m_o['aggregate']['directional_accuracy'] == pytest.approx(1.0)
    assert m_o['aggregate']['persistence_skill_score'] == pytest.approx(1.0, abs=1e-6)


def test_model_head_is_plain_linear_no_clamp(tiny_config):
    torch.manual_seed(0)  # unseeded init made this flaky (|W h| can exceed 2 for some draws)
    model = TransformerModel(tiny_config).eval()
    with torch.no_grad():
        model.output_projection.bias.fill_(5.0)  # exp(5) > old clamp max 2.0
        out = model(torch.zeros(2, tiny_config.window_size, tiny_config.input_size))
    assert out.shape == (2, max(tiny_config.future_offset))
    assert torch.all(out > 3.0)


# ---------------------------------------------------------------------------
# Shuffle + one tiny training step
# ---------------------------------------------------------------------------


def test_one_training_step_with_shuffle(tmp_path):
    cfg = _cfg(batch_size=4)
    p = tmp_path / 'S.csv'
    make_ohlcv_df(260, seed=10).to_csv(p, index=False)
    tr, va, te = load_data([str(p)], cfg, preprocessed_dir=str(tmp_path / 'prep'))
    # default: device-resident loader; only train is shuffled
    assert tr.shuffle and not va.shuffle and not te.shuffle
    # preload_to_device=False keeps the torch DataLoader path
    tr_dl, va_dl, te_dl = load_data([str(p)], _cfg(batch_size=4, preload_to_device=False),
                                    preprocessed_dir=str(tmp_path / 'prep2'))
    assert isinstance(tr_dl.sampler, RandomSampler)
    assert isinstance(va_dl.sampler, SequentialSampler) and isinstance(te_dl.sampler, SequentialSampler)

    torch.manual_seed(0)
    model = TransformerModel(cfg)
    before = [q.detach().clone() for q in model.parameters()]
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    batch = next(iter(tr))
    assert batch['input'].shape == (4, cfg.window_size, cfg.input_size)
    assert batch['labels']['target'].shape == (4, max(cfg.future_offset))
    loss = train_one_epoch(model, [batch], opt, precompute_freqs_cis(cfg.window_size, cfg.dim_head), cfg)
    assert math.isfinite(loss)
    assert any(not torch.equal(b, a) for b, a in zip(before, model.parameters()))


# ---------------------------------------------------------------------------
# Web app: DB-shaped DataFrame -> same columns as training; prices out
# ---------------------------------------------------------------------------


def _load_web_services():
    path = os.path.join(ROOT, 'web_app', 'domain', 'services.py')
    spec = importlib.util.spec_from_file_location('web_domain_services', path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _db_shaped_df(raw: pd.DataFrame, svc) -> pd.DataFrame:
    """Mimic services.controller.retrieve_stock_data_from_db (minus Django) on raw OHLCV."""
    df = pd.DataFrame({
        'Datetime': pd.to_datetime(raw['Date']),
        'Open': raw['open'], 'High': raw['high'], 'Low': raw['low'],
        'Close': raw['close'], 'Volume': raw['volume'], 'Is_Predicted': False,
    })
    df['Date'] = pd.to_datetime(df['Datetime'])
    df.set_index('Datetime', inplace=True)
    df = svc.add_technical_indicators(df)
    df = svc.set_data_index_and_format(df, '1h')
    return svc.convert_data_to_dataframe(df, pd.Timestamp('2000-01-01'), pd.Timestamp('2100-01-01'), '1h')


def test_db_shaped_frame_yields_training_columns(tmp_path):
    svc = _load_web_services()
    cfg = _cfg()
    raw = make_ohlcv_df(220, seed=11)
    # CSV path (training)
    csv = tmp_path / 'S.csv'
    raw.to_csv(csv, index=False)
    train_frame = build_feature_frame(read_csv_to_dataframe(str(csv), cfg), cfg)

    db_df = _db_shaped_df(raw, svc)
    assert {'high', 'low', 'macd', 'rsi'} <= set(db_df.columns)  # different shape/order than CSV
    assert db_df[['macd', 'sma_50']].isna().any().any()  # no bfill any more
    web_frame = build_feature_frame(db_df, cfg)

    assert list(web_frame.columns) == list(train_frame.columns) == ['Date', *cfg.feature_cols, 'close']
    np.testing.assert_allclose(web_frame[cfg.feature_cols].to_numpy(),
                               train_frame[cfg.feature_cols].to_numpy(), rtol=1e-5, atol=1e-6)

    # Raw capitalized DB columns + predicted rows: predicted rows are dropped
    raw_db = pd.DataFrame({'Datetime': pd.to_datetime(raw['Date']), 'Open': raw['open'],
                           'High': raw['high'], 'Low': raw['low'], 'Close': raw['close'],
                           'Volume': raw['volume'], 'Is_Predicted': False})
    pred_rows = raw_db.tail(5).copy()
    pred_rows['Datetime'] += pd.Timedelta(days=30)
    pred_rows['Is_Predicted'] = True
    pred_rows['High'] = np.nan
    raw_frame = build_feature_frame(pd.concat([raw_db, pred_rows]), cfg)
    pd.testing.assert_frame_equal(raw_frame, train_frame)


def test_web_predict_price_returns_prices_from_log_returns(tmp_path):
    svc = _load_web_services()
    cfg = _cfg()
    raw = make_ohlcv_df(220, seed=12)
    arr = frame_to_numpy(build_feature_frame(raw, cfg), cfg)
    prep = FeaturePreprocessor.fit([arr], cfg)
    torch.manual_seed(0)
    model = TransformerModel(cfg)
    ckpt = tmp_path / 'SYM_model.pth'
    save_checkpoint(str(ckpt), model, cfg, prep)

    db_df = _db_shaped_df(raw, svc)
    prices = svc.predict_price(str(ckpt), db_df, ModelConfig(device='cpu'))  # default config ignored
    assert prices.shape == (max(cfg.future_offset),)
    assert np.all(np.isfinite(prices)) and np.all(prices > 0)

    # equals last close * exp(denormalized model output) on the LATEST window
    frame = build_feature_frame(raw, cfg)
    x = prep.transform_features(frame[cfg.feature_cols].to_numpy()[-cfg.window_size:])[None]
    cal = calendar_features(frame['Date'].to_numpy(), cfg.calendar_timezone)[-cfg.window_size:][None]
    model.eval()
    with torch.no_grad():
        # no symbol passed to predict_price -> UNK (index 0); calendar from the bar dates
        out = model(torch.from_numpy(x), freqs_cis=precompute_freqs_cis(cfg.window_size, cfg.dim_head),
                    symbol=torch.zeros(1, dtype=torch.long), calendar=torch.from_numpy(cal))[0].numpy()
    expected = frame['close'].iloc[-1] * np.exp(out * prep.target_std)
    np.testing.assert_allclose(prices, expected, rtol=1e-5)

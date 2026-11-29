"""Round 3 architecture: causal attention + causal input embedding (optional patching), dense
all-position loss, symbol / calendar embeddings, checkpoint v3.

CPU only, tiny synthetic data, no network. Never trains on real data.
"""
import math

import numpy as np
import pandas as pd
import pytest
import torch

from conftest import make_ohlcv_df
from data.features import (
    UNK_SYMBOL_INDEX, FeaturePreprocessor, build_feature_frame, calendar_features,
    dense_log_return_targets, frame_to_numpy, log_return_targets, symbol_from_path, symbol_index,
)
from data.trading_calendar import next_trading_bars
from model.checkpoint import IncompatibleCheckpointError, load_checkpoint, save_checkpoint
from model.config.config import ModelConfig
from model.predict import predict_prices
from model.train import (
    PreprocessedDataset, build_optimizer, compute_loss, dense_mse_loss, dense_position_weights, fit,
    load_data, train_one_epoch, training_symbol_vocab,
)
from model.transformer import Conv1d, TransformerModel, precompute_freqs_cis


def _cfg(**kw):
    base = dict(window_size=12, dim_model=16, dim_ff=32, num_layers=2, num_heads=2, dropout=0.0,
                batch_size=8, device='cpu', future_offset=[1, 3], epoch=1, seed=1,
                metrics_log_path=None, min_context=4, symbol_vocab=['AAA', 'BBB'])
    base.update(kw)
    return ModelConfig(**base)


def _trading_df(n, seed=0):
    """OHLCV on real NYSE 1h bar labels (overnight / weekend / holiday gaps), naive UTC strings."""
    rng = np.random.default_rng(seed)
    dates = next_trading_bars(pd.Timestamp('2026-10-01 13:00', tz='UTC'), n)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=n)))
    open_ = close * (1.0 + rng.normal(0.0, 0.002, size=n))
    return pd.DataFrame({
        'Date': [d.tz_convert('UTC').tz_localize(None).strftime('%Y-%m-%d %H:%M:%S') for d in dates],
        'open': open_, 'high': np.maximum(open_, close) * 1.003, 'low': np.minimum(open_, close) * 0.997,
        'close': close, 'volume': rng.integers(1000, 10000, size=n),
    })


def _inputs(cfg, B=3, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.randn(B, cfg.window_size, cfg.input_size, generator=g)
    cal = torch.stack([
        torch.randint(0, 24, (B, cfg.window_size), generator=g).float(),
        torch.randint(0, 7, (B, cfg.window_size), generator=g).float(),
        torch.rand(B, cfg.window_size, generator=g) * 4,
    ], dim=-1)
    sym = torch.tensor([1, 2, 0][:B])
    return x, cal, sym


# ---------------------------------------------------------------------------
# Causality
# ---------------------------------------------------------------------------

def test_causal_conv_ignores_future_bars():
    torch.manual_seed(0)
    conv = Conv1d(5, 7, kernel_size=3, causal=True)
    x = torch.randn(2, 10, 5)
    y = conv(x)
    assert y.shape == (2, 10, 7)
    for t in range(9):
        x2 = x.clone()
        x2[:, t + 1:] = torch.randn_like(x2[:, t + 1:]) * 10
        torch.testing.assert_close(conv(x2)[:, :t + 1], y[:, :t + 1])
    # ... but it does see the two previous bars
    x3 = x.clone()
    x3[:, 3] += 1.0
    assert not torch.allclose(conv(x3)[:, 5], y[:, 5])
    assert torch.allclose(conv(x3)[:, 6], y[:, 6])


@pytest.mark.parametrize('patch_len', [1, 3])
def test_model_outputs_at_t_do_not_depend_on_later_bars(patch_len):
    cfg = _cfg(patch_len=patch_len)
    torch.manual_seed(0)
    model = TransformerModel(cfg).eval()
    x, cal, sym = _inputs(cfg)
    with torch.no_grad():
        ref = model(x, symbol=sym, calendar=cal, return_all=True)
    n_tok = cfg.window_size // patch_len
    assert ref.shape == (3, n_tok, max(cfg.future_offset))
    for bar in range(cfg.window_size - 1):
        x2, cal2 = x.clone(), cal.clone()
        x2[:, bar + 1:] = torch.randn_like(x2[:, bar + 1:]) * 5
        cal2[:, bar + 1:, 0] = (cal2[:, bar + 1:, 0] + 5) % 24
        cal2[:, bar + 1:, 2] += 3.0
        with torch.no_grad():
            out = model(x2, symbol=sym, calendar=cal2, return_all=True)
        done = (bar + 1) // patch_len  # tokens whose last bar is <= bar
        torch.testing.assert_close(out[:, :done], ref[:, :done])
        if done < n_tok:
            assert not torch.allclose(out[:, done:], ref[:, done:])


def test_last_position_default_matches_return_all():
    cfg = _cfg()
    torch.manual_seed(0)
    model = TransformerModel(cfg).eval()
    x, cal, sym = _inputs(cfg)
    with torch.no_grad():
        last = model(x, symbol=sym, calendar=cal)
        dense = model(x, symbol=sym, calendar=cal, return_all=True)
        bare = model(x)  # no symbol (-> UNK) / no calendar still works
    assert last.shape == (3, max(cfg.future_offset)) and bare.shape == last.shape
    torch.testing.assert_close(last, dense[:, -1])


def test_patch_len_must_divide_window():
    with pytest.raises(ValueError, match='patch_len'):
        _cfg(window_size=10, patch_len=3)


# ---------------------------------------------------------------------------
# Dense targets / loss mask
# ---------------------------------------------------------------------------

def test_dense_targets_masked_past_split_end():
    close = np.exp(np.linspace(0, 1, 9))
    lr, valid = dense_log_return_targets(close, horizon=3)
    assert lr.shape == valid.shape == (9, 3)
    for r in range(9):
        for k in (1, 2, 3):
            assert valid[r, k - 1] == (r + k < 9)
            if valid[r, k - 1]:
                assert lr[r, k - 1] == pytest.approx(math.log(close[r + k] / close[r]))
            else:
                assert lr[r, k - 1] == 0.0


def test_dataset_dense_targets_align_with_last_position_and_stay_in_split():
    cfg = _cfg(future_offset=[1, 3, 5])
    arr = frame_to_numpy(build_feature_frame(make_ohlcv_df(260, seed=4), cfg), cfg)
    prep = FeaturePreprocessor.fit([arr], cfg)
    ds = PreprocessedDataset(arr, cfg, prep, symbol='BBB')
    H, W = 5, cfg.window_size
    assert ds.symbol_idx == 2
    np.testing.assert_allclose(ds.dense_targets_norm[W - 1:W - 1 + len(ds)], ds.targets_norm)
    for idx in (0, len(ds) - 1):
        _, y, _, _, sym, cal, dt, dm = ds[idx]
        torch.testing.assert_close(dt[-1], y)  # last token == classic target
        rows = idx + np.arange(W)
        assert bool(dm.all())  # every in-window row of a valid sample has its targets inside the split
        assert (rows[:, None] + np.arange(1, H + 1)).max() < len(arr)
        assert cal.shape == (W, 3) and int(sym) == 2
    # The (unused) tail rows of the split array are masked: their t+k would leave the split.
    assert not ds.dense_valid[-1].any() and ds.dense_valid[-H - 1].all()


def test_dense_loss_ignores_masked_targets_and_short_context():
    cfg = _cfg(min_context=4)
    pw = dense_position_weights(cfg, cfg.window_size)
    assert pw[:3].sum() == 0 and torch.all(pw[3:] == 1)
    lin = dense_position_weights(_cfg(min_context=1, dense_weighting='linear'), 4)
    torch.testing.assert_close(lin, torch.tensor([0.25, 0.5, 0.75, 1.0]))
    # min_context larger than the window keeps the last position only
    big = dense_position_weights(_cfg(min_context=500), 12)
    assert big[-1] == 1 and big[:-1].sum() == 0

    torch.manual_seed(0)
    out = torch.randn(2, 12, 3)
    tgt = torch.randn(2, 12, 3)
    mask = torch.ones(2, 12, 3, dtype=torch.bool)
    mask[0, -2:, 1:] = False
    base = dense_mse_loss(out, tgt, mask, pw)
    tgt2 = tgt.clone()
    tgt2[~mask] = 1e6  # masked entries (past split end) must not matter
    tgt2[:, :3] = -1e6  # nor positions with too little context
    torch.testing.assert_close(dense_mse_loss(out, tgt2, mask, pw), base)
    w = mask.float() * pw.view(1, -1, 1)
    torch.testing.assert_close(base, (((out - tgt) ** 2) * w).sum() / w.sum())


def test_device_loader_dense_keys_match_dataloader(tmp_path):
    paths = []
    for i, name in enumerate(('AAA_1h.csv', 'CCC_1h.csv')):
        p = tmp_path / name
        make_ohlcv_df(400, seed=i).to_csv(p, index=False)
        paths.append(str(p))
    dev = load_data(paths, _cfg(batch_size=7), preprocessed_dir=str(tmp_path / 'p1'))
    ref = load_data(paths, _cfg(batch_size=7, preload_to_device=False), preprocessed_dir=str(tmp_path / 'p2'))
    seen = set()
    for d, r in zip(dev[1:], ref[1:]):
        for bd, br in zip(d, r):
            for key in ('input', 'symbol', 'calendar'):
                torch.testing.assert_close(bd[key], br[key])
            for key in ('target', 'dense_target', 'dense_mask'):
                torch.testing.assert_close(bd['labels'][key], br['labels'][key])
            torch.testing.assert_close(bd['labels']['dense_target'][:, -1], bd['labels']['target'])
            seen.update(bd['symbol'].tolist())
    assert seen == {1, 0}  # AAA in vocab, CCC unknown -> UNK


@pytest.mark.parametrize('patch_len', [1, 4])
def test_tiny_dense_train_step(tmp_path, patch_len):
    p = tmp_path / 'AAA_1h.csv'
    _trading_df(400, seed=2).to_csv(p, index=False)
    cfg = _cfg(patch_len=patch_len, dropout=0.1)
    train_dl, _, _ = load_data([str(p)], cfg, preprocessed_dir=str(tmp_path / 'p'))
    torch.manual_seed(0)
    model = TransformerModel(cfg)
    batch = next(iter(train_dl))
    assert batch['labels']['dense_target'].shape == (batch['input'].shape[0], cfg.window_size // patch_len, 3)
    before = [q.detach().clone() for q in model.parameters()]
    loss = train_one_epoch(model, train_dl, build_optimizer(model, cfg),
                           precompute_freqs_cis(cfg.window_size, cfg.dim_head), cfg)
    assert math.isfinite(loss) and loss > 0
    changed = {n for (n, q), b in zip(model.named_parameters(), before) if not torch.equal(q, b)}
    assert {'symbol_embedding.weight', 'hour_embedding.weight', 'gap_projection.weight'} <= changed
    # dense_loss=False falls back to the last-position loss
    model.eval()
    off = compute_loss(model, batch, None, _cfg(patch_len=patch_len, dense_loss=False), 'cpu')
    with torch.no_grad():
        out = model(batch['input'], symbol=batch['symbol'], calendar=batch['calendar'])
    torch.testing.assert_close(off, torch.nn.functional.mse_loss(out, batch['labels']['target']))


# ---------------------------------------------------------------------------
# Symbols / calendar
# ---------------------------------------------------------------------------

def test_symbol_vocab_and_unk():
    vocab = ['AAPL', 'GOOGL']
    assert symbol_index('AAPL', vocab) == 1 and symbol_index('GOOGL', vocab) == 2
    assert symbol_index('GOOG', vocab) == UNK_SYMBOL_INDEX == 0
    assert symbol_index(None, vocab) == 0 and symbol_index('AAPL', None) == 0
    assert symbol_from_path('data/raw/AAPL_1h_2024-01-01_2024-12-31.csv') == 'AAPL'
    assert training_symbol_vocab(['x/B_1h.csv', 'y/A_1h.csv', 'z/B_1d.csv']) == ['A', 'B']
    assert training_symbol_vocab(['TR_1h.csv', 'VA_1h.csv', 'TE_1h.csv'], split_mode='cross_symbol') == ['TR']

    cfg = _cfg()
    torch.manual_seed(0)
    model = TransformerModel(cfg).eval()
    assert model.symbol_embedding.num_embeddings == 3
    x, cal, _ = _inputs(cfg, B=1)
    with torch.no_grad():
        unk = model(x, symbol=torch.tensor([0]), calendar=cal)
        none = model(x, calendar=cal)
        known = model(x, symbol=torch.tensor([1]), calendar=cal)
    torch.testing.assert_close(none, unk)
    assert not torch.allclose(known, unk)


def test_symbol_dropout_only_in_training():
    cfg = _cfg(symbol_dropout=0.5)
    torch.manual_seed(0)
    model = TransformerModel(cfg)
    x, cal, _ = _inputs(cfg, B=1)
    xb, calb = x.expand(64, -1, -1), cal.expand(64, -1, -1)
    sym = torch.ones(64, dtype=torch.long)
    with torch.no_grad():
        model.eval()
        ev = model(xb, symbol=sym, calendar=calb)
        model.train()
        tr = model(xb, symbol=sym, calendar=calb)
        unk = model.eval()(xb[:1], symbol=torch.zeros(1, dtype=torch.long), calendar=calb[:1])
    assert torch.allclose(ev, ev[:1].expand_as(ev))
    as_unk = torch.isclose(tr, unk.expand_as(tr), atol=1e-6).all(dim=1)
    assert 10 < int(as_unk.sum()) < 54


def test_calendar_features_on_trading_calendar():
    # Fri 2026-11-20 14:00, 15:00 ET -> Mon 11-23 09:00 (weekend) ... Wed 11-25 15:00 -> Fri 11-27
    # 09:00 (Thanksgiving + early close day).
    bars = next_trading_bars(pd.Timestamp('2026-11-20 14:00', tz='America/New_York'), 24)
    naive_utc = np.array([b.tz_convert('UTC').tz_localize(None) for b in bars], dtype='datetime64[ns]')
    prev = pd.Timestamp('2026-11-20 14:00', tz='America/New_York')
    stamps = np.concatenate([[np.datetime64(prev.tz_convert('UTC').tz_localize(None))], naive_utc])
    cal = calendar_features(stamps)
    local = [prev] + [b.tz_convert('America/New_York') for b in bars]
    assert cal.shape == (25, 3) and cal.dtype == np.float32
    np.testing.assert_array_equal(cal[:, 0], [t.hour for t in local])
    np.testing.assert_array_equal(cal[:, 1], [t.dayofweek for t in local])
    gaps = np.expm1(cal[1:, 2])
    expect = np.array([(b - a).total_seconds() / 3600 for a, b in zip(local[:-1], local[1:])])
    np.testing.assert_allclose(gaps, expect, rtol=1e-5)
    assert local[1].hour == 15 and gaps[0] == pytest.approx(1.0, rel=1e-5)  # intraday
    assert local[2].dayofweek == 0 and local[2].hour == 9
    assert gaps[1] == pytest.approx(66.0, rel=1e-5)  # Fri 15:00 -> Mon 09:00 (weekend)
    assert gaps[8] == pytest.approx(18.0, rel=1e-5)  # Mon 15:00 -> Tue 09:00 (overnight)
    assert local[-2].day == 27 and local[-2].hour == 9 and gaps[-2] == pytest.approx(42.0, rel=1e-5)  # Wed 15:00 -> Fri 09:00 (Thanksgiving)
    # unix seconds (training arrays) give the same features; first row gets the median gap
    secs = stamps.astype('datetime64[s]').astype(np.int64).astype(np.float64)
    np.testing.assert_allclose(calendar_features(secs), cal, rtol=1e-6)
    assert np.expm1(cal[0, 2]) == pytest.approx(np.median(gaps), rel=1e-5)


def test_calendar_hour_is_dst_aware():
    summer = calendar_features(np.array(['2026-07-01 13:30:00'], dtype='datetime64[ns]'))
    winter = calendar_features(np.array(['2026-12-01 14:30:00'], dtype='datetime64[ns]'))
    assert summer[0, 0] == 9 and winter[0, 0] == 9  # 09:30 ET both times


# ---------------------------------------------------------------------------
# Checkpoint v3 / prediction path
# ---------------------------------------------------------------------------

def _fitted(cfg, df):
    arr = frame_to_numpy(build_feature_frame(df, cfg), cfg)
    return FeaturePreprocessor.fit([arr], cfg)


def test_checkpoint_v3_roundtrip_and_v2_rejected(tmp_path):
    cfg = _cfg(patch_len=3, symbol_vocab=['AAPL', 'MSFT'], use_time_features=True)
    torch.manual_seed(0)
    src = TransformerModel(cfg)
    df = _trading_df(300)
    prep = _fitted(cfg, df)
    path = tmp_path / 'm.pth'
    save_checkpoint(str(path), src, cfg, prep)
    payload = torch.load(path, weights_only=True)
    assert payload['format_version'] == 3 and payload['symbol_vocab'] == ['AAPL', 'MSFT']
    assert payload['architecture']['causal'] is True and payload['architecture']['patch_len'] == 3

    model, cfg2, _ = load_checkpoint(str(path), device='cpu')
    assert cfg2.symbol_vocab == ['AAPL', 'MSFT'] and cfg2.patch_len == 3 and cfg2.use_symbol_embedding
    for (k, a), (_, b) in zip(src.state_dict().items(), model.state_dict().items()):
        torch.testing.assert_close(a, b, msg=k)
    # prediction: known symbol differs from UNK; unknown symbol == UNK
    r_known = predict_prices(model, df, cfg2, prep, symbol='MSFT')
    r_unk = predict_prices(model, df, cfg2, prep, symbol='ZZZ')
    r_none = predict_prices(model, df, cfg2, prep)
    np.testing.assert_allclose(r_unk['prices'], r_none['prices'])
    assert not np.allclose(r_known['prices'], r_unk['prices'])

    payload['format_version'] = 2
    old = tmp_path / 'v2.pth'
    torch.save(payload, old)
    with pytest.raises(IncompatibleCheckpointError, match='v2 checkpoint.*bidirectional'):
        load_checkpoint(str(old))


def test_flags_off_gives_plain_causal_model(tmp_path):
    cfg = _cfg(use_symbol_embedding=False, use_time_features=False)
    model = TransformerModel(cfg)
    names = {n for n, _ in model.named_parameters()}
    assert not any(n.startswith(('symbol_embedding', 'hour_embedding', 'gap_projection')) for n in names)
    x, cal, sym = _inputs(cfg)
    model.eval()
    with torch.no_grad():
        torch.testing.assert_close(model(x, symbol=sym, calendar=cal), model(x))


def test_fit_builds_symbol_vocab_into_checkpoint(tmp_path):
    p = tmp_path / 'AAA_1h_x.csv'
    _trading_df(400, seed=5).to_csv(p, index=False)
    ckpt = tmp_path / 'AAA_model.pth'
    out = fit([str(p)], _cfg(symbol_vocab=None), checkpoint_path=str(ckpt),
              preprocessed_dir=str(tmp_path / 'pre'), metrics_log_path=None)
    assert out['selected']['config'].symbol_vocab == ['AAA']
    _, cfg2, _ = load_checkpoint(str(ckpt), device='cpu')
    assert cfg2.symbol_vocab == ['AAA']

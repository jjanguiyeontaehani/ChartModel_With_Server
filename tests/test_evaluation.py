"""Unit tests for the P1 evaluation framework (synthetic data on CPU only)."""

import json
import math

import numpy as np
import pandas as pd
import pytest
import torch

from model.config.config import ModelConfig
from model.evaluate import (
    append_run_log,
    chronological_split_indices,
    compute_metrics,
    compute_purge_gap,
    evaluate_checkpoint,
    evaluate_model,
    extract_targets,
    format_eval_summary,
    split_dataframe_chronological,
)
from model.train import load_data, train_model
from model.transformer import TransformerModel


def _make_synthetic_df(config: ModelConfig, n_bars: int = 240, start: str = '2024-01-01', seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start, periods=n_bars, freq='h')
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0005, 0.01, size=n_bars)))
    data = {'Date': dates.strftime('%Y-%m-%d %H:%M:%S')}
    for col in config.all_cols:
        if col == 'close':
            data[col] = close.astype(np.float32)
        elif col == 'open':
            data[col] = (close * (1.0 + rng.normal(0.0, 0.002, size=n_bars))).astype(np.float32)
        elif col == 'volume':
            data[col] = rng.integers(1000, 10000, size=n_bars)
        else:
            data[col] = rng.normal(0.0, 1.0, size=n_bars).astype(np.float32)
    return pd.DataFrame(data)


def _eval_config(**overrides) -> ModelConfig:
    defaults = dict(
        window_size=6,
        dim_model=16,
        dim_ff=32,
        num_layers=2,
        num_heads=2,
        dropout=0.0,
        batch_size=8,
        epoch=1,
        future_offset=[1, 3, 5],
        device='cpu',
        seed=42,
        metrics_log_path=None,
    )
    defaults.update(overrides)
    return ModelConfig(**defaults)


# ---------------------------------------------------------------------------
# 1. Chronological split & purge/embargo gap tests
# ---------------------------------------------------------------------------


def test_chronological_split_no_overlap_and_respects_gap():
    cfg = _eval_config(window_size=8, future_offset=[1, 3, 7], embargo_bars=3)
    max_offset = max(cfg.future_offset)
    expected_gap = max_offset + cfg.embargo_bars

    split = chronological_split_indices(n_bars=300, config=cfg)

    assert split.gap == expected_gap
    assert split.gap >= max_offset

    # Strict chronological ordering and mandatory purge/embargo gap between bar slices
    assert split.train.start == 0
    assert split.train.stop + split.gap <= split.val.start
    assert split.val.stop + split.gap <= split.test.start
    assert split.test.stop == 300

    # Zero bar index overlap across all three splits
    train_idx = set(range(split.train.start, split.train.stop))
    val_idx = set(range(split.val.start, split.val.stop))
    test_idx = set(range(split.test.start, split.test.stop))
    assert train_idx.isdisjoint(val_idx)
    assert train_idx.isdisjoint(test_idx)
    assert val_idx.isdisjoint(test_idx)

    # Every sample's full [input window + future target] bar span has zero overlap across splits
    train_spans = split.sample_bar_spans(split.train, cfg.window_size, max_offset)
    val_spans = split.sample_bar_spans(split.val, cfg.window_size, max_offset)
    test_spans = split.sample_bar_spans(split.test, cfg.window_size, max_offset)
    assert train_spans and val_spans and test_spans

    train_touched = {i for s, e in train_spans for i in range(s, e)}
    val_touched = {i for s, e in val_spans for i in range(s, e)}
    test_touched = {i for s, e in test_spans for i in range(s, e)}
    assert train_touched.isdisjoint(val_touched)
    assert train_touched.isdisjoint(test_touched)
    assert val_touched.isdisjoint(test_touched)
    assert min(val_touched) - max(train_touched) > split.gap
    assert min(test_touched) - max(val_touched) > split.gap


def test_chronological_split_rejects_insufficient_gap_or_short_series():
    cfg = _eval_config(window_size=6, future_offset=[1, 3, 10])
    with pytest.raises(ValueError, match='purge_gap'):
        chronological_split_indices(n_bars=300, config=cfg, purge_gap=5)
    with pytest.raises(ValueError, match='Not enough bars'):
        chronological_split_indices(n_bars=30, config=cfg)

    assert compute_purge_gap([1, 3, 7], window_size=10, embargo_bars=2, include_window_straddle=True) == 19


def test_chronological_split_by_date_cutoffs():
    cfg = _eval_config(window_size=6, future_offset=[1, 3, 5], embargo_bars=2)
    df = _make_synthetic_df(cfg, n_bars=200, start='2024-01-01')
    dates = pd.to_datetime(df['Date'])
    val_cutoff = dates.iloc[120].strftime('%Y-%m-%d %H:%M:%S')
    test_cutoff = dates.iloc[160].strftime('%Y-%m-%d %H:%M:%S')

    train_df, val_df, test_df = split_dataframe_chronological(
        df, cfg, date_cutoffs=(val_cutoff, test_cutoff)
    )

    train_ts = pd.to_datetime(train_df['Date'])
    val_ts = pd.to_datetime(val_df['Date'])
    test_ts = pd.to_datetime(test_df['Date'])

    gap = max(cfg.future_offset) + cfg.embargo_bars
    assert train_ts.max() < pd.Timestamp(val_cutoff)
    assert val_ts.min() == pd.Timestamp(val_cutoff)
    assert val_ts.max() < pd.Timestamp(test_cutoff)
    assert test_ts.min() == pd.Timestamp(test_cutoff)
    # Hourly data: gap dropped bars -> at least (gap + 1) hours between max(prev) and min(next)
    assert (val_ts.min() - train_ts.max()) >= pd.Timedelta(hours=gap + 1)
    assert (test_ts.min() - val_ts.max()) >= pd.Timedelta(hours=gap + 1)


def test_split_dataframe_chronological_fixes_web_app_duplication_leak():
    """Calling the split helper used by web_app/services/tasks.py produces disjoint chronological splits."""
    cfg = _eval_config(window_size=6, future_offset=[1, 3, 5])
    df = _make_synthetic_df(cfg, n_bars=200, seed=7)
    # Shuffle input rows to verify sorting before splitting
    shuffled_df = df.sample(frac=1.0, random_state=7).reset_index(drop=True)

    train_df, val_df, test_df = split_dataframe_chronological(shuffled_df, cfg)

    train_dates = set(train_df['Date'])
    val_dates = set(val_df['Date'])
    test_dates = set(test_df['Date'])
    assert train_dates.isdisjoint(val_dates)
    assert train_dates.isdisjoint(test_dates)
    assert val_dates.isdisjoint(test_dates)
    assert pd.to_datetime(train_df['Date']).is_monotonic_increasing
    assert pd.to_datetime(val_df['Date']).is_monotonic_increasing
    assert pd.to_datetime(test_df['Date']).is_monotonic_increasing
    assert pd.to_datetime(train_df['Date']).max() < pd.to_datetime(val_df['Date']).min()
    assert pd.to_datetime(val_df['Date']).max() < pd.to_datetime(test_df['Date']).min()
    # Gap bars were dropped so total rows < original rows by 2 * max(future_offset)
    assert len(train_df) + len(val_df) + len(test_df) == len(df) - 2 * max(cfg.future_offset)


def test_load_data_chronological_and_cross_symbol_modes(tmp_path):
    cfg = _eval_config(window_size=6, future_offset=[1, 3, 5])
    csv_paths = []
    for i, sym in enumerate(('SYM_A', 'SYM_B', 'SYM_C')):
        df = _make_synthetic_df(cfg, n_bars=120, seed=i + 1)
        p = tmp_path / f'{sym}.csv'
        df.to_csv(p, index=False)
        csv_paths.append(str(p))

    # Default chronological mode: splits each symbol chronologically and combines per-symbol datasets
    tr_dl, va_dl, te_dl = load_data(
        csv_paths[:2], cfg, preprocessed_dir=str(tmp_path / 'prep_chrono')
    )
    assert len(tr_dl.dataset) > 0 and len(va_dl.dataset) > 0 and len(te_dl.dataset) > 0
    # 2 symbols -> ConcatDataset of 2 independent per-symbol datasets
    assert len(tr_dl.dataset.datasets) == 2

    # Cross-symbol generalization mode: 3 separate symbol CSVs = train/val/test
    cfg_cross = _eval_config(window_size=6, future_offset=[1, 3, 5], split_mode='cross_symbol')
    tr_c, va_c, te_c = load_data(
        csv_paths, cfg_cross, preprocessed_dir=str(tmp_path / 'prep_cross')
    )
    expected_samples = 120 - cfg_cross.window_size - max(cfg_cross.future_offset)
    assert len(tr_c.dataset) == expected_samples
    assert len(va_c.dataset) == expected_samples
    assert len(te_c.dataset) == expected_samples

    # pre_split=True (web_app train_on_request path): loads 3 pre-split CSVs without re-splitting
    tr_df, va_df, te_df = split_dataframe_chronological(_make_synthetic_df(cfg, n_bars=120, seed=9), cfg)
    pre_paths = []
    for name, part in (('train', tr_df), ('valid', va_df), ('test', te_df)):
        p = tmp_path / f'SYM_A_{name}.csv'
        part.to_csv(p, index=False)
        pre_paths.append(str(p))
    tr_p, va_p, te_p = load_data(pre_paths, cfg, pre_split=True, preprocessed_dir=str(tmp_path / 'prep_presplit'))
    assert len(tr_p.dataset) == len(tr_df) - cfg.window_size - max(cfg.future_offset)
    assert len(va_p.dataset) == len(va_df) - cfg.window_size - max(cfg.future_offset)
    assert len(te_p.dataset) == len(te_df) - cfg.window_size - max(cfg.future_offset)


# ---------------------------------------------------------------------------
# 2, 3, 4. Naive baselines, skill score, directional accuracy, per-offset metrics
# ---------------------------------------------------------------------------


def test_persistence_baseline_skill_score_is_zero_when_model_equals_persistence():
    rng = np.random.default_rng(123)
    targets = 1.0 + rng.normal(0.002, 0.03, size=(50, 5))
    persistence_preds = np.ones_like(targets)

    metrics = compute_metrics(persistence_preds, targets, offsets=[1, 3, 5])

    assert metrics['aggregate']['persistence_skill_score'] == pytest.approx(0.0, abs=1e-12)
    assert metrics['baselines']['persistence']['aggregate']['skill_score'] == pytest.approx(0.0, abs=1e-12)
    for k in (1, 3, 5):
        m = metrics['per_offset'][str(k)]
        assert m['persistence_skill_score'] == pytest.approx(0.0, abs=1e-12)
        assert m['mse'] == pytest.approx(m['persistence_mse'], abs=1e-12)
        assert m['mae'] == pytest.approx(m['persistence_mae'], abs=1e-12)

    # Perfect predictions -> skill score == 1.0
    perfect = compute_metrics(targets, targets, offsets=[1, 3, 5])
    assert perfect['aggregate']['persistence_skill_score'] == pytest.approx(1.0, abs=1e-12)
    for k in (1, 3, 5):
        assert perfect['per_offset'][str(k)]['persistence_skill_score'] == pytest.approx(1.0, abs=1e-12)


def test_drift_baseline_uses_train_targets_and_skill_is_zero_at_train_mean():
    rng = np.random.default_rng(7)
    train_targets = 1.01 + rng.normal(0.0, 0.02, size=(100, 5))
    eval_targets = 1.01 + rng.normal(0.0, 0.02, size=(40, 5))
    drift_mean = train_targets.mean(axis=0, keepdims=True)
    drift_preds = np.repeat(drift_mean, eval_targets.shape[0], axis=0)

    metrics = compute_metrics(drift_preds, eval_targets, offsets=[1, 3, 5], train_targets=train_targets)

    assert metrics['baselines']['drift']['source'] == 'train_mean'
    assert metrics['aggregate']['drift_skill_score'] == pytest.approx(0.0, abs=1e-12)
    for k in (1, 3, 5):
        assert metrics['per_offset'][str(k)]['drift_skill_score'] == pytest.approx(0.0, abs=1e-12)


def test_directional_accuracy_and_per_offset_separation_hand_built():
    # 4 samples, 5 horizons; evaluate offsets [1, 3, 5] (columns 0, 2, 4)
    targets = np.ones((4, 5), dtype=np.float64)
    preds = np.ones((4, 5), dtype=np.float64)

    # Offset 1 (col 0): 3 up, 1 down -> always_up=0.75, majority=0.75; model gets 3/4 = 0.75
    targets[:, 0] = [1.05, 1.02, 0.96, 1.04]
    preds[:, 0] = [1.05, 0.99, 0.96, 1.04]  # sample 1 wrong sign

    # Offset 3 (col 2): 1 up, 3 down -> always_up=0.25, majority=0.75; model gets 4/4 = 1.00 (exact match)
    targets[:, 2] = [0.95, 0.92, 0.98, 1.06]
    preds[:, 2] = [0.95, 0.92, 0.98, 1.06]

    # Offset 5 (col 4): 2 up, 2 down -> always_up=0.50, majority=0.50; model gets 1/4 = 0.25
    targets[:, 4] = [1.10, 1.08, 0.90, 0.92]
    preds[:, 4] = [0.95, 0.95, 1.05, 0.95]  # only sample 3 matches (down)

    metrics = compute_metrics(preds, targets, offsets=[1, 3, 5])

    m1 = metrics['per_offset']['1']
    m3 = metrics['per_offset']['3']
    m5 = metrics['per_offset']['5']

    assert m1['directional_accuracy'] == pytest.approx(0.75)
    assert m1['always_up_accuracy'] == pytest.approx(0.75)
    assert m1['majority_class_accuracy'] == pytest.approx(0.75)

    assert m3['directional_accuracy'] == pytest.approx(1.0)
    assert m3['always_up_accuracy'] == pytest.approx(0.25)
    assert m3['majority_class_accuracy'] == pytest.approx(0.75)
    assert m3['mse'] == pytest.approx(0.0)
    assert m3['persistence_skill_score'] == pytest.approx(1.0)

    assert m5['directional_accuracy'] == pytest.approx(0.25)
    assert m5['always_up_accuracy'] == pytest.approx(0.50)
    assert m5['majority_class_accuracy'] == pytest.approx(0.50)
    assert m5['mse'] > m1['mse'] > m3['mse']

    # Aggregate combines offsets [1, 3, 5]: (3 + 4 + 1) / 12 = 2/3
    assert metrics['aggregate']['directional_accuracy'] == pytest.approx(8.0 / 12.0)
    assert '1h' in format_eval_summary(metrics)
    assert '5h' in format_eval_summary(metrics)


# ---------------------------------------------------------------------------
# 5 & 6. Structured JSONL writer, reusable checkpoint eval, and train_model integration
# ---------------------------------------------------------------------------


def test_jsonl_writer_produces_valid_json_with_expected_keys(tmp_path):
    cfg = _eval_config(window_size=6, future_offset=[1, 3, 5], seed=77)
    targets = np.array([[1.02, 1.01, 0.99, 1.00, 1.03], [0.98, 0.99, 1.01, 1.02, 0.97]])
    preds = np.array([[1.01, 1.00, 0.99, 1.01, 1.02], [0.99, 1.00, 1.00, 1.01, 0.98]])
    metrics = compute_metrics(preds, targets, offsets=cfg.future_offset)

    log_file = tmp_path / 'runs' / 'metrics.jsonl'
    append_run_log(log_file, metrics, cfg, split_mode='chronological', split_name='test')
    append_run_log(log_file, metrics, cfg, split_mode='cross_symbol', split_name='val')

    lines = log_file.read_text(encoding='utf-8').splitlines()
    assert len(lines) == 2

    rec0 = json.loads(lines[0])
    rec1 = json.loads(lines[1])

    required_keys = {
        'timestamp',
        'git_commit',
        'seed',
        'split_mode',
        'split_name',
        'config',
        'n_samples',
        'offsets',
        'aggregate',
        'per_offset',
        'baselines',
    }
    assert required_keys.issubset(rec0.keys())
    assert rec0['seed'] == 77
    assert rec0['split_mode'] == 'chronological'
    assert rec1['split_mode'] == 'cross_symbol'
    assert rec0['config']['window_size'] == 6
    assert rec0['config']['future_offset'] == [1, 3, 5]
    assert set(rec0['per_offset'].keys()) == {'1', '3', '5'}
    assert 'persistence' in rec0['baselines'] and 'drift' in rec0['baselines']


def test_train_model_and_standalone_checkpoint_evaluation_match(tmp_path):
    cfg = _eval_config(window_size=6, future_offset=[1, 3, 5], epoch=1, batch_size=8)
    csv_path = tmp_path / 'SYNTH.csv'
    _make_synthetic_df(cfg, n_bars=120, seed=11).to_csv(csv_path, index=False)

    train_dl, val_dl, test_dl = load_data(
        [str(csv_path)], cfg, preprocessed_dir=str(tmp_path / 'prep')
    )
    log_path = tmp_path / 'runs' / 'metrics.jsonl'
    ckpt_path = tmp_path / 'synth_model.pth'

    torch.manual_seed(cfg.seed)
    model = TransformerModel(cfg).to(cfg.device)
    trained_model, test_acc = train_model(
        model,
        train_dl,
        val_dl,
        test_dl,
        cfg,
        writer=None,
        metrics_log_path=log_path,
        checkpoint_path=str(ckpt_path),
    )
    assert math.isfinite(test_acc)
    torch.save(trained_model.state_dict(), ckpt_path)

    train_targets = extract_targets(train_dl)
    direct_metrics = evaluate_model(trained_model, test_dl, cfg, train_targets=train_targets)
    ckpt_metrics = evaluate_checkpoint(
        checkpoint_path=str(ckpt_path),
        dataloader=test_dl,
        config=cfg,
        train_targets=train_targets,
        split_name='test',
        log_path=log_path,
    )

    assert ckpt_metrics['aggregate']['mse'] == pytest.approx(direct_metrics['aggregate']['mse'])
    for k in ('1', '3', '5'):
        assert ckpt_metrics['per_offset'][k]['mse'] == pytest.approx(direct_metrics['per_offset'][k]['mse'])
        assert ckpt_metrics['per_offset'][k]['persistence_skill_score'] == pytest.approx(
            direct_metrics['per_offset'][k]['persistence_skill_score']
        )

    # Both train_model and evaluate_checkpoint appended one valid JSON line each
    records = [json.loads(line) for line in log_path.read_text(encoding='utf-8').splitlines()]
    assert len(records) == 2
    assert records[0]['split_mode'] == 'chronological'
    assert records[1]['checkpoint'] == str(ckpt_path)

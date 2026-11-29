"""Serving-path tests (P4). No real data, no network, no training: yfinance refresh and training are
patched out, and checkpoints are tiny random-weight models created in a temp directory."""
import datetime as dt
import os
import shutil
import sys
import tempfile

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if _REPO_ROOT not in sys.path:
    sys.path.append(_REPO_ROOT)
from unittest import mock

import numpy as np
import pandas as pd
import torch
from django.test import TestCase

from data.features import (
    FeaturePreprocessor, HISTORY_MARGIN_BARS, build_feature_frame, frame_to_numpy,
    required_history_bars, warmup_bars,
)
from data.trading_calendar import (
    is_early_close, next_trading_bars, nyse_holidays, session_bar_labels,
)
from model.checkpoint import save_checkpoint
from model.config.config import ModelConfig
from model.transformer import TransformerModel
from repositories.models import Stock, StockData
from services import controller, tasks
from services.controller import (
    retained_actual_bars, retrieve_recent_actual_bars, retrieve_stock_data_from_db, save_stock_data_to_db,
)

NY = 'America/New_York'


def tiny_config(**overrides):
    kw = dict(window_size=8, dim_model=16, dim_ff=32, num_layers=1, num_heads=2, dropout=0.0,
              batch_size=4, device='cpu', future_offset=[1, 3, 5], metrics_log_path=None)
    kw.update(overrides)
    return ModelConfig(**kw)


def synthetic_bars(n_bars, start_after='2026-11-02 13:00', seed=0):
    """Actual 1h bars on real trading-hour labels (UTC), DB/CSV-shaped."""
    rng = np.random.default_rng(seed)
    dates = next_trading_bars(pd.Timestamp(start_after, tz='UTC'), n_bars)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.01, size=n_bars)))
    open_ = close * (1.0 + rng.normal(0.0, 0.002, size=n_bars))
    return pd.DataFrame({
        'Date': dates,
        'open': open_,
        'high': np.maximum(open_, close) * 1.003,
        'low': np.minimum(open_, close) * 0.997,
        'close': close,
        'volume': rng.integers(1000, 10000, size=n_bars),
    })


def write_tiny_checkpoint(path, cfg, seed=0):
    torch.manual_seed(seed)
    arr = frame_to_numpy(build_feature_frame(synthetic_bars(200, seed=seed + 1), cfg), cfg)
    save_checkpoint(path, TransformerModel(cfg), cfg, FeaturePreprocessor.fit([arr], cfg))


def ny(s):
    return pd.Timestamp(s, tz=NY).tz_convert('UTC')


class TradingCalendarTests(TestCase):
    def test_friday_after_close_maps_to_monday_open(self):
        # Fri 2026-11-20 15:00 ET is the last (15:30-16:00) bar label of the day.
        bars = next_trading_bars(ny('2026-11-20 15:00'), 2)
        self.assertEqual(bars, [ny('2026-11-23 09:00'), ny('2026-11-23 10:00')])
        # Naive input is UTC (DB convention): 20:00 UTC == 15:00 EST.
        self.assertEqual(next_trading_bars(pd.Timestamp('2026-11-20 20:00'), 1), [ny('2026-11-23 09:00')])

    def test_thanksgiving_holiday_and_early_close_are_skipped(self):
        bars = next_trading_bars(ny('2026-11-25 15:00'), 6)
        expected = [ny(f'2026-11-27 {h:02d}:00') for h in (9, 10, 11, 12)]  # 13:00 early close
        expected += [ny('2026-11-30 09:00'), ny('2026-11-30 10:00')]
        self.assertEqual(bars, expected)

    def test_good_friday_and_dst_shift(self):
        # Good Friday 2026-04-03; EDT -> 09:00 ET == 13:00 UTC.
        self.assertEqual(next_trading_bars(ny('2026-04-02 15:00'), 1), [ny('2026-04-06 09:00')])
        self.assertEqual(next_trading_bars(ny('2026-04-02 15:00'), 1)[0].hour, 13)
        # Across DST start (2026-03-08): Fri 20:00 UTC -> Mon 13:00 UTC.
        self.assertEqual(next_trading_bars(pd.Timestamp('2026-03-06 20:00', tz='UTC'), 1),
                         [pd.Timestamp('2026-03-09 13:00', tz='UTC')])

    def test_intraday_and_regular_day_bar_count(self):
        self.assertEqual(next_trading_bars(ny('2026-11-23 10:00'), 1), [ny('2026-11-23 11:00')])
        labels = session_bar_labels(dt.date(2026, 11, 23))
        self.assertEqual([t.hour for t in labels], [9, 10, 11, 12, 13, 14, 15])
        self.assertEqual(session_bar_labels(dt.date(2026, 11, 28)), [])  # Saturday

    def test_holiday_rules(self):
        self.assertEqual(sorted(nyse_holidays(2025)), [
            dt.date(2025, 1, 1), dt.date(2025, 1, 9), dt.date(2025, 1, 20), dt.date(2025, 2, 17),
            dt.date(2025, 4, 18), dt.date(2025, 5, 26), dt.date(2025, 6, 19), dt.date(2025, 7, 4),
            dt.date(2025, 9, 1), dt.date(2025, 11, 27), dt.date(2025, 12, 25),
        ])
        h27 = nyse_holidays(2027)
        self.assertIn(dt.date(2027, 6, 18), h27)    # Juneteenth Sat -> Fri
        self.assertIn(dt.date(2027, 12, 24), h27)   # Christmas Sat -> Fri
        self.assertNotIn(dt.date(2027, 12, 31), h27)  # New Year 2028 is Sat: not observed
        self.assertIn(dt.date(2026, 7, 3), nyse_holidays(2026))  # July 4 2026 is Sat
        self.assertFalse(is_early_close(dt.date(2026, 7, 2)))
        self.assertTrue(is_early_close(dt.date(2025, 7, 3)))
        self.assertTrue(is_early_close(dt.date(2026, 12, 24)))


class FetchLimitTests(TestCase):
    def test_required_history_bars_derived_from_config(self):
        cfg = ModelConfig(device='cpu')
        self.assertEqual(warmup_bars(cfg.feature_cols), 49)
        self.assertEqual(required_history_bars(cfg), 49 + cfg.window_size + HISTORY_MARGIN_BARS)
        self.assertGreaterEqual(required_history_bars(cfg), 49 + 100)
        big = ModelConfig(device='cpu', window_size=400)
        self.assertEqual(required_history_bars(big), 49 + 400 + HISTORY_MARGIN_BARS)
        # DB retention never drops below what a prediction needs, whatever the chart wants.
        self.assertEqual(retained_actual_bars(big, visible_amount=300), required_history_bars(big))
        self.assertEqual(retained_actual_bars(cfg, visible_amount=1000), 1000)

    def test_recent_actual_bars_excludes_forecasts_and_respects_limit(self):
        save_stock_data_to_db('AAA', synthetic_bars(30))
        last = StockData.objects.filter(stock__symbol='AAA').order_by('-time').first().time
        pred = pd.DataFrame({'Date': next_trading_bars(last, 3), 'close': [1.0, 2.0, 3.0], 'is_predicted': True})
        save_stock_data_to_db('AAA', pred)
        df = retrieve_recent_actual_bars('AAA', 10)
        self.assertEqual(len(df), 10)
        self.assertTrue(df['Date'].is_monotonic_increasing)
        self.assertEqual(df['Date'].iloc[-1], pd.Timestamp(last))


class SavePredictedRowsTests(TestCase):
    def setUp(self):
        self.actual = synthetic_bars(20)
        save_stock_data_to_db('AAA', self.actual)
        self.last = pd.Timestamp(self.actual['Date'].iloc[-1])

    def _forecast(self, closes, version='m@1'):
        return pd.DataFrame({
            'Date': next_trading_bars(self.last, len(closes)),
            'close': closes,
            'open': float(self.actual['close'].iloc[-1]),
            'horizon': list(range(1, len(closes) + 1)),
            'model_version': version,
            'is_predicted': True,
        })

    def test_predicted_rows_without_high_low_volume_are_saved(self):
        save_stock_data_to_db('AAA', self._forecast([10.0, 11.0, 12.0]))  # no high/low/volume columns
        preds = StockData.objects.filter(stock__symbol='AAA', is_predicted=True).order_by('time')
        self.assertEqual(preds.count(), 3)
        first = preds.first()
        self.assertIsNone(first.high)
        self.assertIsNone(first.low)
        self.assertIsNone(first.volume)
        self.assertEqual([p.horizon for p in preds], [1, 2, 3])
        self.assertEqual(first.model_version, 'm@1')
        self.assertIsNotNone(first.created_at)
        self.assertEqual(StockData.objects.filter(stock__symbol='AAA', is_predicted=False).count(), 20)

    def test_new_forecast_replaces_old_one(self):
        save_stock_data_to_db('AAA', self._forecast([10.0, 11.0, 12.0, 13.0], 'm@1'))
        save_stock_data_to_db('AAA', self._forecast([20.0, 21.0], 'm@2'))
        preds = StockData.objects.filter(stock__symbol='AAA', is_predicted=True).order_by('time')
        self.assertEqual([p.close for p in preds], [20.0, 21.0])
        self.assertEqual({p.model_version for p in preds}, {'m@2'})
        # unique (stock, time): no duplicates at all
        self.assertEqual(StockData.objects.filter(stock__symbol='AAA').count(), 22)

    def test_actual_bar_overwrites_forecast_and_forecast_never_overwrites_actual(self):
        save_stock_data_to_db('AAA', self._forecast([10.0, 11.0]))
        t1 = next_trading_bars(self.last, 1)[0]
        save_stock_data_to_db('AAA', pd.DataFrame({
            'Date': [t1], 'open': [1.0], 'high': [2.0], 'low': [0.5], 'close': [1.5], 'volume': [100],
        }))
        row = StockData.objects.get(stock__symbol='AAA', time=t1)
        self.assertFalse(row.is_predicted)
        self.assertIsNone(row.horizon)
        self.assertEqual(row.close, 1.5)
        # A forecast at an actual bar's time is skipped, not written over it.
        save_stock_data_to_db('AAA', pd.DataFrame({'Date': [t1], 'close': [99.0], 'is_predicted': [True]}))
        self.assertEqual(StockData.objects.get(stock__symbol='AAA', time=t1).close, 1.5)

    def test_pruning_keeps_required_history_and_ignores_forecasts(self):
        cfg = tiny_config()
        need = required_history_bars(cfg)
        save_stock_data_to_db('BBB', synthetic_bars(need + 25), visible_amount=10, config=cfg)
        self.assertEqual(StockData.objects.filter(stock__symbol='BBB').count(), need)
        last = StockData.objects.filter(stock__symbol='BBB').order_by('-time').first().time
        pred = pd.DataFrame({'Date': next_trading_bars(last, 5), 'close': [1.0] * 5, 'is_predicted': True})
        save_stock_data_to_db('BBB', pred, visible_amount=10, config=cfg)
        self.assertEqual(StockData.objects.filter(stock__symbol='BBB', is_predicted=False).count(), need)
        self.assertEqual(StockData.objects.filter(stock__symbol='BBB', is_predicted=True).count(), 5)

    def test_chart_retrieval_handles_forecast_rows(self):
        save_stock_data_to_db('AAA', self._forecast([10.0, 11.0]))
        df = retrieve_stock_data_from_db('AAA', '2026-10-01', '2027-01-01')
        self.assertEqual(int(df['is_predicted'].sum()), 2)
        self.assertEqual(len(df), 22)
        self.assertTrue(df['is_predicted'].iloc[-2:].all())
        self.assertTrue(df['Date'].is_monotonic_increasing)


class ModelFileSelectionTests(TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)

    def _touch(self, name, mtime):
        path = os.path.join(self.dir, name)
        with open(path, 'wb') as f:
            f.write(b'x')
        os.utime(path, (mtime, mtime))
        return path

    def test_exact_symbol_match(self):
        self._touch('GOOGL_model.pth', 1000)
        self.assertIsNone(tasks.find_latest_model_file('GOOG', self.dir))
        goog = self._touch('GOOG_model.pth', 900)
        self.assertEqual(tasks.find_latest_model_file('GOOG', self.dir), goog)
        self.assertTrue(tasks.find_latest_model_file('GOOGL', self.dir).endswith('GOOGL_model.pth'))

    def test_latest_by_mtime_not_lexicographic(self):
        self._touch('AAPL_model_zzz.pth', 1000)       # lexicographically last, oldest
        newest = self._touch('AAPL_model_v2.pth', 3000)
        self._touch('AAPL_model.pth', 2000)
        self.assertEqual(tasks.find_latest_model_file('AAPL', self.dir), newest)

    def test_missing_dir_returns_none(self):
        self.assertIsNone(tasks.find_latest_model_file('AAPL', os.path.join(self.dir, 'nope')))


class UpdateModelsTests(TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        patches = [
            mock.patch.object(tasks, 'MODEL_DIR', self.dir),
            mock.patch.object(tasks, 'update_stock_datas'),  # no yfinance
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)
        self.cfg = tiny_config()

    def test_one_failing_symbol_does_not_stop_the_loop(self):
        # AAA: corrupt checkpoint (load fails); BBB: valid tiny checkpoint; CCC: no checkpoint; GOOG must
        # not pick up GOOGL's file.
        with open(os.path.join(self.dir, 'AAA_model.pth'), 'wb') as f:
            f.write(b'not a checkpoint')
        write_tiny_checkpoint(os.path.join(self.dir, 'BBB_model.pth'), self.cfg)
        write_tiny_checkpoint(os.path.join(self.dir, 'GOOGL_model.pth'), self.cfg)
        history = synthetic_bars(required_history_bars(self.cfg), seed=5)
        for sym in ('AAA', 'BBB', 'CCC', 'GOOG'):
            save_stock_data_to_db(sym, history, config=self.cfg)

        with mock.patch.object(tasks, 'retrieve_recent_actual_bars',
                               wraps=retrieve_recent_actual_bars) as fetch:
            with self.assertLogs('services.tasks', level='WARNING'):
                results = tasks.update_models()

        self.assertEqual(results['AAA']['status'], 'error')
        self.assertEqual(results['BBB']['status'], 'ok')
        self.assertEqual(results['CCC']['status'], 'skipped')
        self.assertEqual(results['GOOG']['status'], 'skipped')
        # fetch limit came from the checkpoint config, not a magic number
        fetch.assert_called_once_with('BBB', required_history_bars(self.cfg))

        preds = StockData.objects.filter(stock__symbol='BBB', is_predicted=True).order_by('time')
        horizon = max(self.cfg.future_offset)
        self.assertEqual([p.horizon for p in preds], list(range(1, horizon + 1)))
        last = pd.Timestamp(history['Date'].iloc[-1])
        self.assertEqual([pd.Timestamp(p.time) for p in preds], next_trading_bars(last, horizon))
        self.assertTrue(preds.first().model_version.startswith('BBB_model.pth@'))
        self.assertAlmostEqual(preds.first().open, float(history['close'].iloc[-1]), places=4)
        for sym in ('AAA', 'CCC', 'GOOG'):
            self.assertFalse(StockData.objects.filter(stock__symbol=sym, is_predicted=True).exists())

        # Running again replaces the forecast instead of duplicating it.
        tasks.update_models()
        self.assertEqual(StockData.objects.filter(stock__symbol='BBB', is_predicted=True).count(), horizon)

    def test_train_on_request_enqueues_prediction_for_that_symbol(self):
        with mock.patch.object(tasks, 'fetch_stock_data', return_value=synthetic_bars(10)), \
                mock.patch.object(tasks, 'save_stock_data_to_csv', return_value='data/raw/ZZZ_1h.csv'), \
                mock.patch.object(tasks, 'train_model') as train, \
                mock.patch.object(tasks.predict_for_symbol, 'delay') as delay, \
                mock.patch.object(tasks, 'update_models') as update_all:
            tasks.train_on_request('ZZZ')
        train.assert_called_once()
        self.assertEqual(train.call_args.args[1], os.path.join(self.dir, 'ZZZ_model.pth'))
        delay.assert_called_once_with('ZZZ')
        update_all.assert_not_called()
        update_all.delay.assert_not_called()

    def test_prediction_passes_symbol_and_bar_times_to_model(self):
        cfg = tiny_config(symbol_vocab=['BBB'])
        write_tiny_checkpoint(os.path.join(self.dir, 'BBB_model.pth'), cfg)
        save_stock_data_to_db('BBB', synthetic_bars(required_history_bars(cfg), seed=6), config=cfg)
        seen = {}
        orig_forward = TransformerModel.forward

        def spy(model, x, *args, **kwargs):
            seen.update(symbol=kwargs.get('symbol'), calendar=kwargs.get('calendar'))
            return orig_forward(model, x, *args, **kwargs)

        with mock.patch.object(TransformerModel, 'forward', spy):
            self.assertEqual(tasks.update_symbol_prediction('BBB')['status'], 'ok')
        self.assertEqual(seen['symbol'].cpu().tolist(), [1])  # 'BBB' is vocab entry 0 -> index 1 (0 = UNK)
        cal = seen['calendar'][0].cpu().numpy()
        self.assertEqual(cal.shape, (cfg.window_size, 3))
        self.assertTrue(set(cal[:, 0].tolist()) <= set(range(9, 16)))  # 1h NYSE session hours (ET)

    def test_predict_for_symbol_task_runs_eagerly(self):
        write_tiny_checkpoint(os.path.join(self.dir, 'BBB_model.pth'), self.cfg)
        save_stock_data_to_db('BBB', synthetic_bars(required_history_bars(self.cfg), seed=2), config=self.cfg)
        result = tasks.predict_for_symbol.apply(args=('BBB',)).get()
        self.assertEqual(result['status'], 'ok')
        self.assertEqual(StockData.objects.filter(stock__symbol='BBB', is_predicted=True).count(),
                         max(self.cfg.future_offset))


class WebTrainingPathTests(TestCase):
    """controller.train_model reuses model.train.fit (best checkpoint + early stopping) on tiny
    synthetic data and records the test persistence skill score in ModelStatus."""

    def setUp(self):
        self.dir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        cwd = os.getcwd()
        os.chdir(self.dir)  # data/preprocessed and logs/ go to the temp dir
        self.addCleanup(os.chdir, cwd)

    def test_train_model_uses_fit_and_stores_skill_score(self):
        from repositories.models import ModelStatus
        from model.checkpoint import load_checkpoint
        from model import train as train_mod

        csv = os.path.join(self.dir, 'ZZZ_1h_x.csv')
        bars = synthetic_bars(500, seed=3)
        bars['Date'] = pd.to_datetime(bars['Date']).dt.strftime('%Y-%m-%d %H:%M:%S')
        bars.to_csv(csv, index=False)
        cfg = tiny_config(epoch=3, early_stopping_patience=1, future_offset=[1, 3], seed=4)
        ckpt = os.path.join(self.dir, 'ZZZ_model.pth')

        with mock.patch.object(train_mod, 'fit', wraps=train_mod.fit) as fit:
            status = controller.train_model([csv], ckpt, cfg, symbol='ZZZ')
        fit.assert_called_once()
        self.assertTrue(os.path.exists(ckpt))
        _, ckpt_cfg, _ = load_checkpoint(ckpt, device='cpu')
        self.assertEqual(ckpt_cfg.future_offset, [1, 3])

        status.refresh_from_db()
        self.assertEqual(status.stock.symbol, 'ZZZ')
        self.assertEqual(status.status, 'Trained')
        self.assertEqual(status.model_path, ckpt)
        self.assertIsNotNone(status.skill_score)
        self.assertGreaterEqual(status.metrics['best_epoch'], 1)
        self.assertLessEqual(status.metrics['epochs_run'], 3)
        self.assertEqual(ModelStatus.objects.count(), 1)
        info = controller.retrieve_model_status_from_db('ZZZ')
        self.assertTrue(info['is_trained'])
        self.assertAlmostEqual(info['skill_score'], status.skill_score)

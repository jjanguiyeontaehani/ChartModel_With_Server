"""R4 web-app efficiency: bulk upsert, incremental fetch, data-source switch, dashboard query count,
checkpoint cache, celery routing/beat. No network, no training; temporary test DB only."""
import os
import tempfile
from datetime import timedelta
from unittest import mock

import numpy as np
import pandas as pd
from django.conf import settings
from django.db import connection
from django.test import TestCase, override_settings
from django.test.utils import CaptureQueriesContext
from django.utils import timezone

from data.trading_calendar import next_trading_bars
from model import checkpoint as ckpt_mod
from model.checkpoint import clear_checkpoint_cache, load_checkpoint_cached
from model.config.config import ModelConfig
from repositories.models import ModelStatus, Stock, StockData
from services import controller
from services.controller import (
    retrieve_chart_points, retrieve_model_statuses, retrieve_stock_data_from_db, save_stock_data_to_db,
    update_stock_datas,
)
from web_app import settings as settings_mod
from services.tests import synthetic_bars, tiny_config, write_tiny_checkpoint

CFG = ModelConfig(window_size=8, dim_model=16, dim_ff=32, num_layers=1, num_heads=2, device='cpu',
                  future_offset=[1, 3], metrics_log_path=None)


def bars_before(now, n, seed=0):
    """``n`` complete hourly bars (UTC labels, one per hour) ending 2h before ``now``."""
    rng = np.random.default_rng(seed)
    end = now.floor('h') - pd.Timedelta(hours=2)
    dates = pd.date_range(end=end, periods=n, freq='h', tz='UTC')
    close = 100 + np.cumsum(rng.normal(0, 0.5, n))
    return pd.DataFrame({'Date': dates, 'open': close, 'high': close + 1, 'low': close - 1,
                         'close': close, 'volume': rng.integers(1000, 9000, n)})


class UpsertTests(TestCase):
    def test_actual_upsert_updates_in_place_without_duplicates(self):
        df = synthetic_bars(20)
        save_stock_data_to_db('AAA', df, config=CFG)
        ids = set(StockData.objects.values_list('id', flat=True))
        changed = df.copy()
        changed['close'] += 5.0
        changed = pd.concat([changed, synthetic_bars(5, start_after=str(df['Date'].iloc[-1]), seed=3)])
        save_stock_data_to_db('AAA', changed, config=CFG)
        self.assertEqual(StockData.objects.count(), 25)
        self.assertTrue(ids <= set(StockData.objects.values_list('id', flat=True)))  # same rows updated
        row = StockData.objects.get(time=df['Date'].iloc[0])
        self.assertAlmostEqual(row.close, df['close'].iloc[0] + 5.0)

    def test_real_bar_overrides_prediction_and_forecast_never_overrides_actual(self):
        base = synthetic_bars(10)
        save_stock_data_to_db('AAA', base, config=CFG)
        future = next_trading_bars(base['Date'].iloc[-1], 3)
        pred = pd.DataFrame({'Date': future, 'close': [1.0, 2.0, 3.0], 'horizon': [1, 2, 3],
                             'model_version': 'm@1', 'is_predicted': True})
        save_stock_data_to_db('AAA', pred, config=CFG)
        self.assertEqual(StockData.objects.filter(is_predicted=True).count(), 3)
        # the first forecast hour becomes a real bar: the forecast row turns into an actual row
        real = pd.DataFrame({'Date': [future[0]], 'open': [9.0], 'high': [10.0], 'low': [8.0],
                             'close': [9.5], 'volume': [123]})
        save_stock_data_to_db('AAA', real, config=CFG)
        row = StockData.objects.get(time=future[0])
        self.assertFalse(row.is_predicted)
        self.assertEqual((row.close, row.volume, row.horizon, row.model_version), (9.5, 123, None, None))
        # a fresh forecast replaces the old forecast rows and skips the time that has an actual bar
        pred2 = pd.DataFrame({'Date': future, 'close': [7.0, 8.0, 9.0], 'horizon': [1, 2, 3],
                              'is_predicted': True})
        save_stock_data_to_db('AAA', pred2, config=CFG)
        self.assertEqual(StockData.objects.get(time=future[0]).close, 9.5)
        self.assertEqual(sorted(StockData.objects.filter(is_predicted=True).values_list('close', flat=True)),
                         [8.0, 9.0])

    def test_duplicate_times_in_one_frame_and_bulk_query_count(self):
        df = synthetic_bars(400)
        dup = pd.concat([df, df.tail(3)])  # repeated keys must not break the single statement
        with CaptureQueriesContext(connection) as ctx:
            save_stock_data_to_db('AAA', dup, visible_amount=300, config=CFG)
        self.assertEqual(StockData.objects.filter(is_predicted=False).count(),
                         controller.retained_actual_bars(CFG, 300))
        # get_or_create + savepoint/commit bookkeeping + 1-2 insert batches + prune: far below 1 per row
        self.assertLess(len(ctx), 15, [q['sql'][:60] for q in ctx.captured_queries])

    def test_prune_keeps_newest_retained_bars(self):
        save_stock_data_to_db('AAA', synthetic_bars(500), visible_amount=300, config=CFG)
        keep = controller.retained_actual_bars(CFG, 300)
        self.assertEqual(StockData.objects.filter(is_predicted=False).count(), keep)
        newest = synthetic_bars(500)['Date'].iloc[-1]
        self.assertTrue(StockData.objects.filter(time=newest).exists())


class IncrementalUpdateTests(TestCase):
    NOW = pd.Timestamp('2026-11-24 18:20', tz='UTC')

    def setUp(self):
        Stock.objects.create(symbol='AAA')

    def _fake_source(self, n=40):
        full = bars_before(self.NOW, n).set_index('Date')
        calls = []

        def fake(symbol, resolution, from_date, to_date):
            calls.append((from_date, to_date))
            return full[(full.index >= pd.Timestamp(from_date, tz='UTC')) &
                        (full.index < pd.Timestamp(to_date, tz='UTC'))]
        return full, fake, calls

    def test_full_download_only_when_empty_then_incremental(self):
        full, fake, calls = self._fake_source()
        with mock.patch.object(controller, 'retrieve_bars', side_effect=fake):
            n1 = update_stock_datas('AAA', now=self.NOW)
            first_from = pd.Timestamp(calls[0][0])
            self.assertEqual(first_from, (self.NOW - pd.Timedelta(days=729)).normalize().tz_localize(None))
            self.assertEqual(n1, len(full))
            update_stock_datas('AAA', now=self.NOW)
            inc_from = pd.Timestamp(calls[1][0], tz='UTC')
            last = StockData.objects.filter(is_predicted=False).order_by('-time').first().time
            self.assertEqual(inc_from, (pd.Timestamp(last) - pd.Timedelta(days=2)).normalize())
            self.assertLess(self.NOW - inc_from, pd.Timedelta(days=5))     # not 729 days
            update_stock_datas('AAA', now=self.NOW, force=True)
            self.assertEqual(pd.Timestamp(calls[2][0]), pd.Timestamp(calls[0][0]))  # forced: full again
        self.assertEqual(StockData.objects.count(), len(full))                    # overlap: no duplicates

    def test_incomplete_current_bar_is_not_stored(self):
        now = pd.Timestamp('2026-11-24 15:20', tz='UTC')
        labels = pd.DatetimeIndex([now.floor('h') - pd.Timedelta(hours=2), now.floor('h') - pd.Timedelta(hours=1)],
                                  name='Date')
        src = pd.DataFrame({'open': 1.0, 'high': 2.0, 'low': 0.5, 'close': 1.5, 'volume': 10}, index=labels)
        with mock.patch.object(controller, 'retrieve_bars', return_value=src):
            update_stock_datas('AAA', now=now)
        # the 14:00 label bar (14:30-15:30) is still forming at 15:20, the 13:00 one is complete
        self.assertEqual(list(StockData.objects.values_list('time', flat=True)), [labels[0].to_pydatetime()])

    def test_unknown_symbol_and_empty_fetch(self):
        with mock.patch.object(controller, 'retrieve_bars') as rb:
            self.assertEqual(update_stock_datas('NOPE', now=self.NOW), 0)
            rb.assert_not_called()
        with mock.patch.object(controller, 'retrieve_bars', return_value=pd.DataFrame()):
            self.assertEqual(update_stock_datas('AAA', now=self.NOW), 0)


class DataSourceTests(TestCase):
    def test_default_is_yfinance(self):
        self.assertEqual(settings.CHARTMODEL_DATA_SOURCE, 'yfinance')
        with mock.patch('data.fetch_data.download_ohlcv', return_value='yf') as yf, \
                mock.patch('data.fetch_alpaca.fetch_hourly_bars') as al:
            self.assertEqual(controller.retrieve_bars('AAA', '1h', '2026-01-01', '2026-01-03'), 'yf')
        yf.assert_called_once()
        al.assert_not_called()

    @override_settings(CHARTMODEL_DATA_SOURCE='alpaca', CHARTMODEL_ALPACA_FEED='sip')
    def test_alpaca_switch(self):
        with mock.patch('data.fetch_data.download_ohlcv') as yf, \
                mock.patch('data.fetch_alpaca.fetch_hourly_bars', return_value='al') as al:
            self.assertEqual(controller.retrieve_bars('AAA', '1h', '2026-01-01', '2026-01-03'), 'al')
        yf.assert_not_called()
        args, kwargs = al.call_args
        self.assertEqual(args[0], 'AAA')
        self.assertEqual(args[1], pd.Timestamp('2026-01-01', tz='UTC'))
        self.assertEqual(kwargs['feed'], 'sip')
        with self.assertRaises(ValueError):
            controller.retrieve_bars('AAA', '1d', '2026-01-01', '2026-01-03')


class DashboardQueryTests(TestCase):
    def _seed(self, n_symbols):
        now = timezone.now().replace(minute=0, second=0, microsecond=0)
        for i in range(n_symbols):
            sym = f'S{i}'
            bars = bars_before(pd.Timestamp(now), 60, seed=i)
            save_stock_data_to_db(sym, bars, config=CFG)
            ModelStatus.objects.create(stock=Stock.objects.get(symbol=sym), model_name=sym,
                                       skill_score=0.1 * i, status='Trained')

    def test_index_query_count_is_independent_of_symbol_count(self):
        counts = {}
        for n in (2, 6):
            StockData.objects.all().delete()
            Stock.objects.all().delete()
            self._seed(n)
            with CaptureQueriesContext(connection) as ctx:
                resp = self.client.get('/')
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(len(resp.context['chart_data']), n)
            counts[n] = len(ctx)
        self.assertEqual(counts[2], counts[6])
        self.assertLessEqual(counts[6], 3)

    def test_chart_points_and_statuses_helpers(self):
        self._seed(2)
        series = retrieve_chart_points(['S0', 'S1', 'MISSING'])
        self.assertEqual(set(series), {'S0', 'S1', 'MISSING'})
        self.assertEqual(series['MISSING'], [])
        self.assertEqual(len(series['S0']), 60)
        self.assertEqual(set(series['S0'][0]), {'date', 'close', 'isPredicted'})
        st = retrieve_model_statuses(['S1', 'MISSING'])
        self.assertTrue(st['S1']['is_trained'])
        self.assertFalse(st['MISSING']['is_trained'])

    def test_chart_points_match_dataframe_view(self):
        self._seed(1)
        df = retrieve_stock_data_from_db('S0', None, None)
        self.assertEqual([p['date'] for p in retrieve_chart_points(['S0'])['S0']], list(df['Date']))
        self.assertTrue(retrieve_stock_data_from_db('S0', None, None, indicators=False).shape[1] < df.shape[1])


class CheckpointCacheTests(TestCase):
    def setUp(self):
        clear_checkpoint_cache()
        self.dir = tempfile.mkdtemp()
        self.addCleanup(clear_checkpoint_cache)

    def test_cache_hit_and_reload_on_change(self):
        path = os.path.join(self.dir, 'AAA_model.pth')
        write_tiny_checkpoint(path, tiny_config())
        with mock.patch.object(ckpt_mod, 'load_checkpoint', wraps=ckpt_mod.load_checkpoint) as lc:
            a = load_checkpoint_cached(path, device='cpu')
            b = load_checkpoint_cached(path, device='cpu')
            self.assertIs(a[0], b[0])
            self.assertEqual(lc.call_count, 1)
            write_tiny_checkpoint(path, tiny_config(), seed=5)       # retrained: new mtime/size
            os.utime(path, (os.path.getatime(path), os.path.getmtime(path) + 10))
            c = load_checkpoint_cached(path, device='cpu')
            self.assertIsNot(a[0], c[0])
            self.assertEqual(lc.call_count, 2)


class CeleryConfigTests(TestCase):
    def test_training_routed_to_train_queue(self):
        self.assertEqual(settings.CELERY_TASK_ROUTES['services.tasks.train_on_request'], {'queue': 'train'})
        from services import tasks
        self.assertEqual(tasks.train_on_request.name, 'services.tasks.train_on_request')
        self.assertEqual(tasks.update_models.name, settings.CELERY_BEAT_SCHEDULE['update-models-market-hours']['task'])

    def test_beat_schedule_is_market_hours_and_configurable(self):
        from celery.schedules import crontab
        sched = settings.CELERY_BEAT_SCHEDULE['update-models-market-hours']['schedule']
        self.assertIsInstance(sched, crontab)
        self.assertEqual(sched.hour, set(range(13, 22)))
        self.assertEqual(sched.day_of_week, {1, 2, 3, 4, 5})
        self.assertEqual(sched.minute, {5})
        with mock.patch.dict(os.environ, {'CHARTMODEL_UPDATE_CRON': '30 14-20 * * mon-fri'}):
            custom = settings_mod._beat_schedule()['update-models-market-hours']['schedule']
            self.assertEqual((custom.minute, custom.hour), ({30}, set(range(14, 21))))
        with mock.patch.dict(os.environ, {'CHARTMODEL_UPDATE_CRON': 'off'}):
            self.assertEqual(settings_mod._beat_schedule(), {})

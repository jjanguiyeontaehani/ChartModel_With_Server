"""Chart query bounds (R1): today's bars and future forecast rows must reach the dashboard."""
import os
import sys
from datetime import timedelta

_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if _REPO_ROOT not in sys.path:
    sys.path.append(_REPO_ROOT)

import numpy as np
import pandas as pd
from django.test import TestCase
from django.utils import timezone

from model.config.config import ModelConfig
from repositories.models import Stock, StockData
from services.controller import retrieve_stock_data_from_db, save_stock_data_to_db


def _actual_bars_until_now(n=30):
    now = timezone.now().replace(minute=0, second=0, microsecond=0)
    dates = [now - timedelta(hours=n - 1 - i) for i in range(n)]  # the newest bar is TODAY
    close = 100.0 * np.exp(np.cumsum(np.random.default_rng(0).normal(0, 0.01, n)))
    return pd.DataFrame({'Date': dates, 'open': close, 'high': close * 1.01, 'low': close * 0.99,
                         'close': close, 'volume': np.arange(n) + 1000})


class ChartRangeTests(TestCase):
    def setUp(self):
        cfg = ModelConfig(window_size=8, dim_model=16, dim_ff=32, num_layers=1, num_heads=2,
                          device='cpu', future_offset=[1, 3], metrics_log_path=None)
        self.actual = _actual_bars_until_now()
        save_stock_data_to_db('AAA', self.actual, visible_amount=300, config=cfg)
        last = pd.Timestamp(self.actual['Date'].iloc[-1])
        # forecasts 1 hour .. 3 days ahead (future trading bars can be days away over a weekend)
        self.future = [last + pd.Timedelta(hours=1), last + pd.Timedelta(days=1), last + pd.Timedelta(days=3)]
        pred = pd.DataFrame({'Date': self.future, 'close': [1.0, 2.0, 3.0], 'horizon': [1, 2, 3],
                             'is_predicted': True})
        save_stock_data_to_db('AAA', pred, visible_amount=300, config=cfg)
        self.assertEqual(StockData.objects.filter(stock__symbol='AAA', is_predicted=True).count(), 3)

    def test_old_string_upper_bound_dropped_today_and_forecasts(self):
        # Regression reference: the old view passed to_date='YYYY-MM-DD' (= today 00:00 UTC).
        today = timezone.now().strftime('%Y-%m-%d')
        start = timezone.now() - timedelta(days=10)
        old = retrieve_stock_data_from_db('AAA', start, today)
        self.assertEqual(int(old['is_predicted'].sum()) if not old.empty else 0, 0)

    def test_open_upper_bound_returns_all_forecast_rows_and_today(self):
        start = timezone.now() - timedelta(days=10)
        df = retrieve_stock_data_from_db('AAA', start, None)
        self.assertEqual(int(df['is_predicted'].sum()), 3)
        self.assertEqual(int((~df['is_predicted'].astype(bool)).sum()), len(self.actual))
        self.assertTrue(df['Date'].is_monotonic_increasing)

    def test_aware_upper_bound_includes_forecast_horizon(self):
        start = timezone.now() - timedelta(days=10)
        end = timezone.now() + timedelta(days=7)
        df = retrieve_stock_data_from_db('AAA', start, end)
        self.assertEqual(int(df['is_predicted'].sum()), 3)

    def test_dashboard_view_shows_future_predictions(self):
        resp = self.client.get('/')
        self.assertEqual(resp.status_code, 200)
        points = resp.context['chart_data']['AAA']
        self.assertEqual(sum(p['isPredicted'] for p in points), 3)
        self.assertEqual([p['close'] for p in points if p['isPredicted']], [1.0, 2.0, 3.0])
        self.assertEqual(len(points), len(self.actual) + 3)
        self.assertIn(b'id="chart-data"', resp.content)
        self.assertIn('AAA', resp.context['model_status'])
        self.assertFalse(resp.context['model_status']['AAA']['is_trained'])

    def test_unknown_symbol_returns_empty(self):
        self.assertTrue(retrieve_stock_data_from_db('NOPE', None, None).empty)
        self.assertFalse(Stock.objects.filter(symbol='NOPE').exists())

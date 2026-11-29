import logging
import time
import torch
import numpy as np
import yfinance as yf
import pandas as pd

import os
import sys

from django.db import transaction
from django.utils import timezone

from domain.services import add_technical_indicators, set_data_index_and_format, convert_data_to_dataframe
from repositories.models import Stock, StockData, ModelStatus

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from model.config.config import ModelConfig, load_config
from model.checkpoint import save_checkpoint
from data.features import required_history_bars

logger = logging.getLogger(__name__)

# Bars the chart shows by default; the DB keeps max(this, required_history_bars(config)) actual bars.
DEFAULT_VISIBLE_BARS = 300


def fetch_stock_data(symbol, resolution, from_date, to_date):
    data = retrieve_stock_data_from_yfinance(symbol, resolution, from_date, to_date)
    if data[('Volume', symbol)].isnull().all():
        print("No existing data found.")
        return pd.DataFrame()

    data = add_technical_indicators(data)
    # No bfill: leading indicator NaNs stay NaN (bfill leaked future values into early rows).
    # Training/prediction recompute features via data.features.build_feature_frame, which drops
    # the warm-up rows instead.

    data = set_data_index_and_format(data, resolution)

    df = convert_data_to_dataframe(data, from_date, to_date, resolution)

    return df


def _as_utc_datetime(value):
    """DB/yfinance/forecast timestamps -> tz-aware UTC ``datetime`` (naive values are UTC)."""
    ts = pd.Timestamp(value)
    ts = ts.tz_localize('UTC') if ts.tzinfo is None else ts.tz_convert('UTC')
    return ts.to_pydatetime()


def _optional_float(value):
    return None if value is None or pd.isna(value) else float(value)


def _optional_int(value):
    return None if value is None or pd.isna(value) else int(value)


def _optional_str(value):
    return None if value is None or (not isinstance(value, str) and pd.isna(value)) else str(value)


def retained_actual_bars(config: ModelConfig | None = None, visible_amount: int | None = None) -> int:
    """How many newest ACTUAL bars the DB keeps per stock.

    At least ``required_history_bars(config)`` (warm-up + window + margin, derived from the model
    config) so the next prediction always has a full window, and at least ``visible_amount`` (chart).
    """
    config = config or load_config()
    return max(int(visible_amount or 0), required_history_bars(config))


def save_stock_data_to_db(symbol, df, visible_amount=DEFAULT_VISIBLE_BARS, config: ModelConfig | None = None):
    """Upsert actual and/or predicted bars of ``symbol``.

    Schema (see ``repositories.models.StockData``):

    * actual rows (``is_predicted`` missing/False): need ``Date, open, high, low, close, volume``;
      upserted by (stock, time) and always win over a forecast at the same time.
    * predicted rows (``is_predicted=True``): need ``Date, close``; optional ``open``, ``horizon``,
      ``model_version``. ``high/low/volume`` are stored as NULL. When a frame contains predicted rows,
      the stock's previous forecast rows are deleted first (a new forecast replaces the old one, no
      duplicates); a forecast at a time that already has an actual bar is skipped.

    Afterwards only the newest ``retained_actual_bars(config, visible_amount)`` actual rows are kept
    (forecast rows are not counted against that limit).
    """
    stock, _ = Stock.objects.get_or_create(symbol=symbol)
    if 'is_predicted' in df.columns:
        pred_mask = df['is_predicted'].fillna(False).astype(bool)
    else:
        pred_mask = pd.Series(False, index=df.index)
    actual_df = df[~pred_mask]
    predicted_df = df[pred_mask]
    now = timezone.now()

    with transaction.atomic():
        for _, row in actual_df.iterrows():
            StockData.objects.update_or_create(
                stock=stock,
                time=_as_utc_datetime(row['Date']),
                defaults={
                    'open': float(row['open']),
                    'high': float(row['high']),
                    'low': float(row['low']),
                    'close': float(row['close']),
                    'volume': int(row['volume']),
                    'is_predicted': False,
                    'horizon': None,
                    'model_version': None,
                    'created_at': now,
                },
            )

        if len(predicted_df):
            StockData.objects.filter(stock=stock, is_predicted=True).delete()
            actual_times = set(
                StockData.objects.filter(stock=stock, is_predicted=False).values_list('time', flat=True)
            )
            rows = []
            for _, row in predicted_df.iterrows():
                when = _as_utc_datetime(row['Date'])
                if when in actual_times:
                    logger.warning("Skipping forecast for %s at %s: an actual bar already exists", symbol, when)
                    continue
                rows.append(StockData(
                    stock=stock,
                    time=when,
                    open=_optional_float(row.get('open')),
                    high=None,
                    low=None,
                    close=float(row['close']),
                    volume=None,
                    is_predicted=True,
                    horizon=_optional_int(row.get('horizon')),
                    model_version=_optional_str(row.get('model_version')),
                    created_at=now,
                ))
            StockData.objects.bulk_create(rows)

        keep = retained_actual_bars(config, visible_amount)
        stale_ids = list(
            StockData.objects.filter(stock=stock, is_predicted=False)
            .order_by('-time').values_list('id', flat=True)[keep:]
        )
        if stale_ids:
            StockData.objects.filter(id__in=stale_ids).delete()


def retrieve_recent_actual_bars(symbol, n_bars: int) -> pd.DataFrame:
    """Newest ``n_bars`` ACTUAL bars of ``symbol`` (oldest first): ``Date, open, high, low, close, volume``.

    Forecast rows are excluded so a prediction is never fed its own previous output. ``Date`` is
    tz-aware UTC.
    """
    columns = ['Date', 'open', 'high', 'low', 'close', 'volume']
    rows = list(
        StockData.objects.filter(stock__symbol=symbol, is_predicted=False)
        .order_by('-time')
        .values_list('time', 'open', 'high', 'low', 'close', 'volume')[:n_bars]
    )
    df = pd.DataFrame(rows[::-1], columns=columns)
    if not df.empty:
        df['Date'] = pd.to_datetime(df['Date'], utc=True)
    return df


def update_stock_datas(symbol, resolution='1h'):
    from datetime import datetime, timedelta

    for stock in Stock.objects.filter(symbol=symbol):

        from_date = time.strftime('%Y-%m-%d', time.gmtime(time.time() - 729*24*60*60))
        to_date = time.strftime('%Y-%m-%d', time.gmtime())

        if from_date >= to_date:
            print(f"No new data to update for {symbol}.")
            return

        df = fetch_stock_data(symbol, resolution, from_date, to_date)
        if not df.empty:
            save_stock_data_to_db(symbol, df)
            print(f"Updated stock data for {symbol} from {from_date} to {to_date}.")
        else:
            print(f"No new data fetched for {symbol} from {from_date} to {to_date}.")


def save_stock_data_to_csv(df, symbol, resolution, from_date, to_date, directory):
    save_dir = f'{directory}/{symbol}_{resolution}_{from_date}_{to_date}.csv'
    os.makedirs(directory, exist_ok=True)

    df.to_csv(save_dir, index=False)

    if not os.path.exists(save_dir):
        raise FileNotFoundError("[ERROR] Failed to save data to CSV.")

    return save_dir


def retrieve_stock_data_from_yfinance(symbol, resolution, from_date, to_date):
    data = yf.download(symbol, start=from_date, end=to_date, interval=resolution)

    if data[('Volume', symbol)].isnull().all():
        raise ValueError("[ERROR] No data found for the specified date range and resolution.")

    return data


def retrieve_stock_data_from_db(symbol, from_date=None, to_date=None, resolution='1h'):
    """Chart data: actual bars with display indicators, plus forecast rows flagged ``is_predicted``.

    ``from_date``/``to_date`` are inclusive bounds; each may be ``None`` (open), an aware/naive
    ``datetime``/``Timestamp`` or a string (naive values are UTC). Pass ``to_date=None`` for "up to the
    newest row" so today's bars and ALL future forecast rows are included (a 'YYYY-MM-DD' upper bound
    means today 00:00 UTC and silently drops them).

    Indicators are computed on actual bars only; forecast rows (close only; NULL high/low/volume) are
    appended afterwards, sorted by ``Date``.
    """
    try:
        stock = Stock.objects.get(symbol=symbol)
    except Stock.DoesNotExist:
        return pd.DataFrame()

    from_dt = None if from_date is None else _as_utc_datetime(from_date)
    to_dt = None if to_date is None else _as_utc_datetime(to_date)
    stock_data_qs = StockData.objects.filter(stock=stock)
    if from_dt is not None:
        stock_data_qs = stock_data_qs.filter(time__gte=from_dt)
    if to_dt is not None:
        stock_data_qs = stock_data_qs.filter(time__lte=to_dt)
    stock_data_qs = stock_data_qs.order_by('time')

    columns = ['time', 'open', 'high', 'low', 'close', 'volume', 'is_predicted']
    raw = pd.DataFrame(list(stock_data_qs.values(*columns)), columns=columns)
    if raw.empty:
        return pd.DataFrame()

    actual = raw[~raw['is_predicted'].astype(bool)].drop(columns='is_predicted')
    predicted = raw[raw['is_predicted'].astype(bool)]

    if not actual.empty:
        df = actual.rename(columns={
            'time': 'Datetime', 'open': 'Open', 'high': 'High', 'low': 'Low',
            'close': 'Close', 'volume': 'Volume',
        })
        df["Date"] = pd.to_datetime(df['Datetime'])
        df.set_index('Datetime', inplace=True)
        df = add_technical_indicators(df)
        # No bfill (lookahead); see fetch_stock_data.
        df = set_data_index_and_format(df, resolution)
        df = convert_data_to_dataframe(df, from_dt, to_dt, resolution)
    else:
        df = pd.DataFrame(columns=['Date', 'open', 'high', 'low', 'close', 'volume'])
    df['is_predicted'] = False

    if not predicted.empty:
        fmt = '%Y-%m-%d %H:%M:%S' if resolution == '1h' else '%Y-%m-%d'
        pred = pd.DataFrame({
            'Date': pd.to_datetime(predicted['time'], utc=True).dt.tz_localize(None).dt.strftime(fmt),
            'open': predicted['open'].astype('float64'),
            'close': predicted['close'].astype('float64'),
            'is_predicted': True,
        })
        df = pd.concat([df, pred], ignore_index=True, sort=False)
        df = df.sort_values(by='Date', kind='mergesort').reset_index(drop=True)

    return df


def retrieve_model_status_from_db(symbol):
    """Newest training status of ``symbol``'s model (``ModelStatus`` via its Stock FK)."""
    status = ModelStatus.objects.filter(stock__symbol=symbol).order_by('-last_trained', '-id').first()
    if status is None:
        return {
            'is_trained': False,
            'last_trained': None,
            'skill_score': None,
            'model_path': None,
            'status': None,
        }
    return {
        'is_trained': status.status == 'Trained',
        'last_trained': status.last_trained,
        'skill_score': status.skill_score,
        'model_path': status.model_path or None,
        'status': status.status,
    }


def retrieve_stock_list_from_db():
    stocks = Stock.objects.all()
    stock_list = [stock.symbol for stock in stocks]
    return stock_list


def train_model(train_file_paths, model_save_path, config: ModelConfig, pre_split: bool = False,
                symbol: str | None = None):
    """Request training for the web app: the same ``model.train.fit`` as the CLI (best-validation
    checkpoint, early stopping, seeds/walk-forward folds from ``config``), then a ``ModelStatus`` row
    with the saved model's test persistence skill score. Returns the ``ModelStatus``."""
    from model.train import fit
    from torch.utils.tensorboard import SummaryWriter

    symbol = symbol or os.path.basename(str(train_file_paths[0])).split('_')[0]

    def writer_factory(seed, fold):
        suffix = f"/fold_{fold}" if int(config.walk_forward_folds) > 1 else ''
        return SummaryWriter(log_dir=f"logs/seed_{seed}/symbol_{symbol}{suffix}")

    result = fit(
        train_file_paths,
        config,
        checkpoint_path=model_save_path,
        pre_split=pre_split,
        split_mode='chronological' if pre_split else config.split_mode,
        writer_factory=writer_factory,
        # every training CSV is this symbol: the checkpoint's symbol vocab is [symbol] (+ UNK)
        symbols=[symbol] * len(train_file_paths),
    )
    selected = result['selected']
    test_agg = selected['test_metrics']['aggregate']
    metrics = {
        'best_epoch': selected['best_epoch'],
        'best_val_loss': selected['best_val_loss'],
        'epochs_run': selected['epochs_run'],
        'stopped_early': selected['stopped_early'],
        'seed': selected['seed'],
        'fold': selected['fold'],
        'test_mse': test_agg.get('mse'),
        'test_directional_accuracy': test_agg.get('directional_accuracy'),
        'test_drift_skill_score': test_agg.get('drift_skill_score'),
    }
    summary = result.get('summary')
    if summary and summary['aggregate'].get('persistence_skill_score'):
        metrics['persistence_skill_score_mean'] = summary['aggregate']['persistence_skill_score']['mean']
        metrics['persistence_skill_score_std'] = summary['aggregate']['persistence_skill_score']['std']
        metrics['n_runs'] = summary['n_runs']

    stock, _ = Stock.objects.get_or_create(symbol=symbol)
    return ModelStatus.objects.create(
        stock=stock,
        model_name=symbol,
        last_trained=timezone.now(),
        skill_score=test_agg.get('persistence_skill_score'),
        metrics=_json_safe_metrics(metrics),
        model_path=str(model_save_path),
        status='Trained',
    )


def _json_safe_metrics(values: dict) -> dict:
    out = {}
    for k, v in values.items():
        if isinstance(v, (bool, int, str)) or v is None:
            out[k] = v
        else:
            fv = float(v)
            out[k] = fv if np.isfinite(fv) else None
    return out

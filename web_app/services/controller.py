"""Web-app data flow: fetch bars, upsert them into the DB, read them back for the dashboard.

Data source: ``settings.CHARTMODEL_DATA_SOURCE`` = ``yfinance`` (default) or ``alpaca``; both yield
lowercase OHLCV on a tz-aware UTC index with the same 09:30-anchored hourly bar boundaries.
"""
import datetime as dt
import logging
import os

import numpy as np
import pandas as pd
from django.conf import settings
from django.db import transaction
from django.db.models import Max
from django.utils import timezone

from data.features import RAW_COLS, chart_frame, required_history_bars
from model.config.config import ModelConfig, load_config
from repositories.models import ModelStatus, Stock, StockData

logger = logging.getLogger(__name__)

# Bars the chart shows by default; the DB keeps max(this, required_history_bars(config)) actual bars.
DEFAULT_VISIBLE_BARS = 300
# yfinance serves 1h bars for ~730 days only.
MAX_LOOKBACK_DAYS = 729
# A bar labelled L (UTC hour) starts at L+30min and lasts <= 1h, so it is complete from L+90min on.
BAR_COMPLETE_AFTER = pd.Timedelta(minutes=90)
DB_TIME_FMT = '%Y-%m-%d %H:%M:%S'


# ------------------------------------------------------------------------------------------ fetch
def retrieve_bars(symbol, resolution, from_date, to_date) -> pd.DataFrame:
    """Bars in ``[from_date, to_date)`` from the configured source: lowercase OHLCV, UTC index (maybe empty)."""
    source = getattr(settings, 'CHARTMODEL_DATA_SOURCE', 'yfinance')
    if source == 'alpaca':
        if resolution != '1h':
            raise ValueError("The Alpaca data source only supports resolution '1h'")
        from data.fetch_alpaca import fetch_hourly_bars
        return fetch_hourly_bars(symbol, pd.Timestamp(from_date, tz='UTC'), pd.Timestamp(to_date, tz='UTC'),
                                 feed=getattr(settings, 'CHARTMODEL_ALPACA_FEED', 'sip'))
    from data.fetch_data import download_ohlcv
    return download_ohlcv(symbol, resolution, from_date, to_date)


def fetch_stock_data(symbol, resolution, from_date, to_date):
    """Chart/training-CSV frame (``data.features.chart_frame``) for the range, or an empty frame."""
    bars = retrieve_bars(symbol, resolution, from_date, to_date)
    if bars.empty:
        logger.warning("No data fetched for %s (%s .. %s)", symbol, from_date, to_date)
        return pd.DataFrame()
    # No bfill: leading indicator NaNs stay NaN (bfill leaked future values into early rows).
    return chart_frame(bars, resolution, from_date, to_date)


def _optional_list(series: pd.Series, cast) -> list:
    return [None if pd.isna(v) else cast(v) for v in series.tolist()]


def _utc_datetimes(values) -> list:
    """Timestamps (naive = UTC) -> list of tz-aware UTC ``datetime`` (vectorized)."""
    return list(pd.DatetimeIndex(pd.to_datetime(values, utc=True)).to_pydatetime())


def _as_utc_datetime(value):
    """Bound -> tz-aware UTC ``datetime`` (naive values are UTC)."""
    ts = pd.Timestamp(value)
    ts = ts.tz_localize('UTC') if ts.tzinfo is None else ts.tz_convert('UTC')
    return ts.to_pydatetime()


def retained_actual_bars(config: ModelConfig | None = None, visible_amount: int | None = None) -> int:
    """How many newest ACTUAL bars the DB keeps per stock.

    At least ``required_history_bars(config)`` (warm-up + window + margin, derived from the model
    config) so the next prediction always has a full window, and at least ``visible_amount`` (chart).
    """
    config = config or load_config()
    return max(int(visible_amount or 0), required_history_bars(config))


_ACTUAL_UPDATE_FIELDS = ['open', 'high', 'low', 'close', 'volume', 'is_predicted', 'horizon',
                         'model_version', 'created_at']


def save_stock_data_to_db(symbol, df, visible_amount=DEFAULT_VISIBLE_BARS, config: ModelConfig | None = None):
    """Upsert actual and/or predicted bars of ``symbol``.

    Schema (see ``repositories.models.StockData``):

    * actual rows (``is_predicted`` missing/False): need ``Date, open, high, low, close, volume``;
      upserted by (stock, time) in ONE ``bulk_create(update_conflicts=True)`` and always win over a
      forecast at the same time (all fields incl. ``is_predicted`` are overwritten).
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
        if len(actual_df):
            actual = pd.DataFrame({
                'time': pd.to_datetime(actual_df['Date'].to_numpy(), utc=True),
                **{c: actual_df[c].to_numpy() for c in RAW_COLS},
            }).drop_duplicates('time', keep='last')  # one row per key in the statement
            times = pd.DatetimeIndex(actual['time']).to_pydatetime()
            StockData.objects.bulk_create(
                [StockData(stock=stock, time=t, open=o, high=h, low=lo, close=c, volume=v,
                           is_predicted=False, horizon=None, model_version=None, created_at=now)
                 for t, o, h, lo, c, v in zip(
                     times, actual['open'].astype(float).tolist(),
                     actual['high'].astype(float).tolist(), actual['low'].astype(float).tolist(),
                     actual['close'].astype(float).tolist(), actual['volume'].astype('int64').tolist())],
                batch_size=500,
                update_conflicts=True,
                unique_fields=['stock', 'time'],
                update_fields=_ACTUAL_UPDATE_FIELDS,
            )

        if len(predicted_df):
            StockData.objects.filter(stock=stock, is_predicted=True).delete()
            times = _utc_datetimes(predicted_df['Date'].to_numpy())
            actual_times = set(
                StockData.objects.filter(stock=stock, is_predicted=False, time__in=times)
                .values_list('time', flat=True)
            )
            n = len(times)
            opens = _optional_list(predicted_df['open'], float) if 'open' in predicted_df else [None] * n
            horizons = _optional_list(predicted_df['horizon'], int) if 'horizon' in predicted_df else [None] * n
            versions = (_optional_list(predicted_df['model_version'], str)
                        if 'model_version' in predicted_df else [None] * n)
            closes = predicted_df['close'].astype(float).tolist()
            rows = []
            for when, op, close, hz, ver in zip(times, opens, closes, horizons, versions):
                if when in actual_times:
                    logger.warning("Skipping forecast for %s at %s: an actual bar already exists", symbol, when)
                    continue
                rows.append(StockData(stock=stock, time=when, open=op, high=None, low=None, close=close,
                                      volume=None, is_predicted=True, horizon=hz, model_version=ver,
                                      created_at=now))
            StockData.objects.bulk_create(rows, batch_size=500)

        # Prune: delete actual rows older than the keep-th newest one (no id-list round trip).
        keep = retained_actual_bars(config, visible_amount)
        actual_qs = StockData.objects.filter(stock=stock, is_predicted=False)
        cutoff = list(actual_qs.order_by('-time').values_list('time', flat=True)[keep - 1:keep])
        if cutoff:
            actual_qs.filter(time__lt=cutoff[0]).delete()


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


def update_stock_datas(symbol, resolution='1h', force=False, now=None):
    """Refresh the stored ACTUAL bars of ``symbol`` and return how many bars were upserted.

    Incremental: only bars from ``CHARTMODEL_FETCH_OVERLAP_DAYS`` before the newest stored actual bar
    are downloaded (the overlap picks up late corrections and the bar that was still forming last
    time). A full ``MAX_LOOKBACK_DAYS`` download happens only when the DB has no actual bar for the
    symbol or ``force=True``. Hourly bars that are still forming are not stored.
    """
    stock = Stock.objects.filter(symbol=symbol).first()
    if stock is None:
        logger.info("Unknown stock %s; nothing to update", symbol)
        return 0

    now = pd.Timestamp(now if now is not None else timezone.now())
    now = now.tz_localize('UTC') if now.tzinfo is None else now.tz_convert('UTC')
    earliest = now - pd.Timedelta(days=MAX_LOOKBACK_DAYS)
    last = None if force else (StockData.objects.filter(stock=stock, is_predicted=False)
                               .aggregate(last=Max('time'))['last'])
    if last is None:
        start = earliest
    else:
        overlap = pd.Timedelta(days=int(getattr(settings, 'CHARTMODEL_FETCH_OVERLAP_DAYS', 2)))
        start = max(pd.Timestamp(last).tz_convert('UTC') - overlap, earliest)
    from_date = start.strftime('%Y-%m-%d')
    to_date = (now + pd.Timedelta(days=1)).strftime('%Y-%m-%d')  # exclusive: includes today's bars

    bars = retrieve_bars(symbol, resolution, from_date, to_date)
    if resolution == '1h' and not bars.empty:
        bars = bars[bars.index + BAR_COMPLETE_AFTER <= now]
    if bars.empty:
        logger.info("No new data fetched for %s from %s to %s.", symbol, from_date, to_date)
        return 0
    save_stock_data_to_db(symbol, bars.reset_index())
    logger.info("Updated %s: %d bars from %s to %s (%s).", symbol, len(bars), from_date, to_date,
                'full' if last is None else 'incremental')
    return len(bars)


def save_stock_data_to_csv(df, symbol, resolution, from_date, to_date, directory):
    save_dir = f'{directory}/{symbol}_{resolution}_{from_date}_{to_date}.csv'
    os.makedirs(directory, exist_ok=True)

    df.to_csv(save_dir, index=False)

    if not os.path.exists(save_dir):
        raise FileNotFoundError("[ERROR] Failed to save data to CSV.")

    return save_dir


# ------------------------------------------------------------------------------------------ read
def retrieve_stock_data_from_db(symbol, from_date=None, to_date=None, resolution='1h', indicators=True):
    """Chart data: actual bars (with display indicators), plus forecast rows flagged ``is_predicted``.

    ``from_date``/``to_date`` are inclusive bounds; each may be ``None`` (open), an aware/naive
    ``datetime``/``Timestamp`` or a string (naive values are UTC). Pass ``to_date=None`` for "up to the
    newest row" so today's bars and ALL future forecast rows are included (a 'YYYY-MM-DD' upper bound
    means today 00:00 UTC and silently drops them).

    Indicators are computed on actual bars only (skip with ``indicators=False``); forecast rows (close
    only; NULL high/low/volume) are appended afterwards, sorted by ``Date``.
    """
    qs = StockData.objects.filter(stock__symbol=symbol)
    if from_date is not None:
        qs = qs.filter(time__gte=_as_utc_datetime(from_date))
    if to_date is not None:
        qs = qs.filter(time__lte=_as_utc_datetime(to_date))
    columns = ['time', 'open', 'high', 'low', 'close', 'volume', 'is_predicted']
    raw = pd.DataFrame(list(qs.order_by('time').values(*columns)), columns=columns)
    if raw.empty:
        return pd.DataFrame()

    is_pred = raw['is_predicted'].astype(bool)
    actual, predicted = raw[~is_pred], raw[is_pred]
    if actual.empty:
        df = pd.DataFrame(columns=['Date', *RAW_COLS])
    else:
        ohlcv = actual.set_index(pd.to_datetime(actual['time'], utc=True))[list(RAW_COLS)]
        df = chart_frame(ohlcv, resolution, from_date, to_date, indicators=indicators)
        if not indicators:
            df = df[['Date', *RAW_COLS]]
    df['is_predicted'] = False

    if not predicted.empty:
        fmt = DB_TIME_FMT if resolution == '1h' else '%Y-%m-%d'
        pred = pd.DataFrame({
            'Date': pd.to_datetime(predicted['time'], utc=True).dt.tz_localize(None).dt.strftime(fmt),
            'open': predicted['open'].astype('float64'),
            'close': predicted['close'].astype('float64'),
            'is_predicted': True,
        })
        df = pd.concat([f for f in (df, pred) if len(f)], ignore_index=True, sort=False)
        df = df.sort_values(by='Date', kind='mergesort').reset_index(drop=True)

    return df


def retrieve_chart_points(symbols, from_date=None) -> dict[str, list[dict]]:
    """Dashboard series for ALL ``symbols`` in ONE query: ``{symbol: [{'date', 'close', 'isPredicted'}]}``.

    Actual bars and forecast rows from ``from_date`` on (no upper bound), oldest first. Only what the
    chart draws is read: no indicators are computed per request.
    """
    symbols = list(symbols)
    qs = StockData.objects.filter(stock__symbol__in=symbols)
    if from_date is not None:
        qs = qs.filter(time__gte=_as_utc_datetime(from_date))
    series: dict[str, list[dict]] = {symbol: [] for symbol in symbols}
    rows = qs.order_by('time').values_list('stock__symbol', 'time', 'close', 'is_predicted')
    for symbol, when, close, predicted in rows.iterator():
        series[symbol].append({
            'date': when.astimezone(dt.timezone.utc).strftime(DB_TIME_FMT),
            'close': None if close is None or np.isnan(close) else float(close),
            'isPredicted': bool(predicted),
        })
    return series


_NO_STATUS = {'is_trained': False, 'last_trained': None, 'skill_score': None, 'model_path': None, 'status': None}


def retrieve_model_statuses(symbols) -> dict[str, dict]:
    """Newest training status per symbol in ONE query (symbols without a row get the "untrained" dict)."""
    symbols = list(symbols)
    out = {symbol: dict(_NO_STATUS) for symbol in symbols}
    seen = set()
    rows = (ModelStatus.objects.filter(stock__symbol__in=symbols)
            .order_by('-last_trained', '-id')
            .values('stock__symbol', 'status', 'last_trained', 'skill_score', 'model_path'))
    for row in rows:
        symbol = row['stock__symbol']
        if symbol in seen:
            continue
        seen.add(symbol)
        out[symbol] = {
            'is_trained': row['status'] == 'Trained',
            'last_trained': row['last_trained'],
            'skill_score': row['skill_score'],
            'model_path': row['model_path'] or None,
            'status': row['status'],
        }
    return out


def retrieve_model_status_from_db(symbol):
    """Newest training status of ``symbol``'s model (``ModelStatus`` via its Stock FK)."""
    return retrieve_model_statuses([symbol])[symbol]


def retrieve_stock_list_from_db():
    return list(Stock.objects.values_list('symbol', flat=True))


def train_model(train_file_paths, model_save_path, config: ModelConfig, pre_split: bool = False,
                symbol: str | None = None):
    """Request training for the web app: the same ``model.train.fit`` as the CLI (best-validation
    checkpoint, early stopping, seeds/walk-forward folds from ``config``), then a ``ModelStatus`` row
    with the saved model's test persistence skill score. Returns the ``ModelStatus``."""
    from model.train import fit, make_writer_factory

    symbol = symbol or os.path.basename(str(train_file_paths[0])).split('_')[0]

    result = fit(
        train_file_paths,
        config,
        checkpoint_path=model_save_path,
        pre_split=pre_split,
        split_mode='chronological' if pre_split else config.split_mode,
        writer_factory=make_writer_factory(config, f"symbol_{symbol}"),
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

"""Celery tasks for the serving path.

Task layout (async decision)
----------------------------
* ``update_models`` (periodic / manual): refreshes data and writes a forecast for every stock. It
  loops over symbols IN-PROCESS with per-symbol ``try/except`` isolation, so one failing symbol
  (missing/incompatible checkpoint, yfinance error, too little history) is logged and skipped and
  the remaining symbols still update. Returns a per-symbol status dict.
* ``predict_for_symbol(symbol)``: the same work for one symbol, as its own task.
* ``train_on_request(symbol)``: fetch -> train -> save checkpoint, then ENQUEUES
  ``predict_for_symbol.delay(symbol)``. Commit b0b920f had replaced ``update_models.delay()`` with a
  synchronous ``update_models()`` call, which made a single training request re-predict every symbol
  inside the (long, GPU-bound) training task and propagate any other symbol's failure as a training
  failure. Predicting only the trained symbol in a separate task keeps the training worker free,
  isolates failures and still runs right after training (Celery FIFO; eager mode runs it inline).
"""
import logging
import os
import re
import sys
import time

from celery import shared_task
import pandas as pd

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if _REPO_ROOT not in sys.path:
    sys.path.append(_REPO_ROOT)

from services.controller import (
    DEFAULT_VISIBLE_BARS,
    fetch_stock_data,
    retrieve_recent_actual_bars,
    save_stock_data_to_csv,
    save_stock_data_to_db,
    train_model,
    update_stock_datas,
)
from repositories.models import Stock
from model.config.config import load_config
from model.checkpoint import load_checkpoint
from model.predict import predict_prices
from data.features import required_history_bars
from data.trading_calendar import next_trading_bars

logger = logging.getLogger(__name__)

config = load_config()  # defaults, or the file in $CHARTMODEL_CONFIG

# Checkpoints live next to the Django project (web_app/model/trained), independent of the CWD.
WEB_APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
MODEL_DIR = os.path.join(WEB_APP_DIR, 'model', 'trained')


def find_latest_model_file(symbol: str, model_dir: str | None = None) -> str | None:
    """Newest checkpoint for exactly ``symbol``, or ``None``.

    Matches ``{symbol}_model.pth`` and versioned ``{symbol}_model_<tag>.pth`` only, so ``GOOG`` never
    picks up ``GOOGL_model.pth`` (the old ``glob('{symbol}*.pth')`` prefix bug). Among matches the most
    recently modified file wins (file name breaks ties), not the lexicographically last one.
    """
    model_dir = MODEL_DIR if model_dir is None else model_dir
    if not os.path.isdir(model_dir):
        return None
    pattern = re.compile(rf'^{re.escape(symbol)}_model(?:_[^/\\]+)?\.pth$')
    candidates = [
        os.path.join(model_dir, name)
        for name in os.listdir(model_dir)
        if pattern.match(name) and os.path.isfile(os.path.join(model_dir, name))
    ]
    if not candidates:
        return None
    return max(candidates, key=lambda p: (os.path.getmtime(p), os.path.basename(p)))


def _model_version(model_file: str) -> str:
    mtime = pd.Timestamp(os.path.getmtime(model_file), unit='s', tz='UTC')
    return f"{os.path.basename(model_file)}@{mtime.strftime('%Y-%m-%dT%H:%M:%SZ')}"


def build_prediction_frame(prices, last_bar_time, last_close, model_version: str) -> pd.DataFrame:
    """Forecast rows for ``save_stock_data_to_db``: horizon k -> k-th future trading bar."""
    horizons = list(range(1, len(prices) + 1))
    return pd.DataFrame({
        'Date': next_trading_bars(last_bar_time, len(prices)),
        'open': float(last_close),
        'close': [float(p) for p in prices],
        'horizon': horizons,
        'model_version': model_version,
        'is_predicted': True,
    })


def update_symbol_prediction(symbol: str, refresh_data: bool = True) -> dict:
    """Refresh data and write a forecast for one symbol. Raises on failure (callers isolate).

    Returns ``{'status': 'skipped', 'reason': ...}`` when there is no checkpoint for the symbol.
    """
    model_file = find_latest_model_file(symbol)
    if model_file is None:
        logger.warning("No checkpoint for %s in %s; skipping prediction", symbol, MODEL_DIR)
        return {'status': 'skipped', 'reason': 'no model file'}

    # The checkpoint's own config decides window/features, hence how much history to read.
    model, ckpt_config, preprocessor = load_checkpoint(model_file, device=config.device)

    if refresh_data:
        update_stock_datas(symbol, resolution='1h')

    n_bars = required_history_bars(ckpt_config)
    history = retrieve_recent_actual_bars(symbol, n_bars)
    if history.empty:
        raise ValueError(f"No stored bars for {symbol}")

    result = predict_prices(model, history, ckpt_config, preprocessor, symbol=symbol)
    predicted_df = build_prediction_frame(
        result['prices'], result['last_date'], result['last_close'], _model_version(model_file)
    )
    save_stock_data_to_db(symbol, predicted_df, visible_amount=DEFAULT_VISIBLE_BARS, config=ckpt_config)
    return {'status': 'ok', 'model_file': os.path.basename(model_file), 'rows': len(predicted_df)}


@shared_task
def predict_for_symbol(symbol, refresh_data=True):
    return update_symbol_prediction(symbol, refresh_data=refresh_data)


@shared_task
def update_models():
    """Forecast every stock; one symbol's failure is logged and does not stop the others."""
    results = {}
    for stock in Stock.objects.all():
        symbol = stock.symbol
        try:
            results[symbol] = update_symbol_prediction(symbol)
        except Exception as exc:  # isolate per symbol: log, record, continue
            logger.exception("Prediction update failed for %s", symbol)
            results[symbol] = {'status': 'error', 'error': f"{type(exc).__name__}: {exc}"}
    return results


@shared_task
def train_on_request(symbol):
    from_date = time.strftime('%Y-%m-%d', time.gmtime(time.time() - 729*24*60*60))
    to_date = time.strftime('%Y-%m-%d', time.gmtime())

    df = fetch_stock_data(symbol, '1h', from_date, to_date)

    if df.empty:
        print(f"No data available for {symbol}. Skipping training.")
        return

    # Save the full series once; load_data(chronological) builds features, drops warm-up rows and
    # THEN splits by time with a purge gap (so split indices account for the warm-up).
    data_path = save_stock_data_to_csv(df, symbol, '1h', from_date, to_date, directory='data/raw')
    os.makedirs(MODEL_DIR, exist_ok=True)
    model_save_path = os.path.join(MODEL_DIR, f'{symbol}_model.pth')

    train_model([data_path], model_save_path, config, pre_split=False, symbol=symbol)

    # Async follow-up: forecast only the symbol just trained (see module docstring).
    predict_for_symbol.delay(symbol)

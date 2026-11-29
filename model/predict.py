import argparse
import glob
import time
import os
import sys
from collections import namedtuple

import numpy as np
import pandas as pd
import torch

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from data.features import FeaturePreprocessor, log_returns_to_prices, prepare_inference_window, symbol_index
from model.checkpoint import load_checkpoint, load_weights_into
from model.config.config import ModelConfig
from model.transformer import precompute_freqs_cis


def load_model(model, model_path, config: ModelConfig | None = None):
    """Load v3 checkpoint weights into ``model`` (legacy bare state_dicts are rejected).

    Prefer :func:`model.checkpoint.load_checkpoint`, which also returns the saved config and the
    train-fitted preprocessor needed for inference.
    """
    return load_weights_into(model, model_path, config)


def predict_log_returns(model, x, preprocessor: FeaturePreprocessor, config: ModelConfig,
                        symbol: str | None = None, calendar=None) -> np.ndarray:
    """Model input ``(1, W, F)`` -> de-normalized log returns ``(max(future_offset),)``.

    ``symbol`` is mapped through ``config.symbol_vocab`` (unknown / None -> UNK); ``calendar`` is the
    ``(1, W, 3)`` window from ``prepare_inference_window`` (None -> no time features). The forecast
    is the model's LAST position (the window's latest bar).
    """
    model.eval()
    freqs_cis = precompute_freqs_cis(config.window_size, config.dim_head, device=config.device)
    with torch.no_grad():
        inp = torch.as_tensor(x, dtype=torch.float32, device=config.device)
        sym = torch.full((inp.size(0),), symbol_index(symbol, getattr(config, 'symbol_vocab', None)),
                         dtype=torch.long, device=config.device)
        cal = None if calendar is None else torch.as_tensor(calendar, dtype=torch.float32, device=config.device)
        out = model(inp, freqs_cis=freqs_cis, symbol=sym, calendar=cal)
    return preprocessor.denormalize_targets(out[0].cpu().numpy())


def predict_prices(model, df: pd.DataFrame, config: ModelConfig, preprocessor: FeaturePreprocessor,
                   symbol: str | None = None) -> dict:
    """Predict future close prices for horizons 1..max(future_offset) from a raw OHLCV DataFrame.

    ``df`` may be CSV-, yfinance- or DB-shaped; it goes through the same shared preprocessing as
    training (``data.features.build_feature_frame``) and uses the LATEST ``window_size`` bars.
    ``symbol`` selects the symbol embedding (a symbol not in the checkpoint's vocab uses UNK); the
    bar timestamps give the calendar features. Returns ``{'prices', 'log_returns', 'last_close', 'last_date'}``.
    """
    if df is None or len(df) == 0:
        raise ValueError("No data found in the provided DataFrame")
    window = prepare_inference_window(df, config, preprocessor)
    log_returns = predict_log_returns(model, window['input'], preprocessor, config,
                                      symbol=symbol, calendar=window['calendar'])
    return {
        'prices': log_returns_to_prices(window['last_close'], log_returns),
        'log_returns': log_returns,
        'last_close': window['last_close'],
        'last_date': window['last_date'],
    }


if __name__ == "__main__":
    from data.fetch_data import fetch_data
    from data.preprocess import read_csv_to_dataframe

    parser = argparse.ArgumentParser(description="Predict future prices with a trained checkpoint.")
    parser.add_argument('--ticker', type=str, default='GOOGL', help='Ticker symbol of the stock')
    ticker = parser.parse_args().ticker

    model_files = sorted(glob.glob(f'model/trained/{ticker}*.pth'))
    if not model_files:
        raise FileNotFoundError(f"No model files found for model/trained/{ticker}*.pth")

    model, config, preprocessor = load_checkpoint(model_files[-1])

    args = namedtuple('Args', ['ticker', 'resolution', 'start_date', 'end_date'])(
        ticker=ticker,
        resolution='1h',
        start_date=time.strftime('%Y-%m-%d', time.gmtime(time.time() - config.window_size * 24 * 60 * 60)),
        end_date=time.strftime('%Y-%m-%d', time.gmtime()),
    )
    fetch_data(args)

    file_path = f'data/raw/{ticker}_{args.resolution}_{args.start_date}_{args.end_date}.csv'
    print(f"Using data file: {file_path}")

    result = predict_prices(model, read_csv_to_dataframe(file_path, config), config, preprocessor,
                            symbol=ticker)
    print(result['prices'])

import numpy as np
import pandas as pd
from collections import namedtuple
import glob
import time
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..')))

from model.config.config import ModelConfig
from data import features as shared_features
from model.checkpoint import load_checkpoint
from model.predict import predict_prices

def add_technical_indicators(data):
    data['MACD'], data['Signal_Line'] = calculate_macd(data)
    data['MACD_Hist'] = data['MACD'] - data['Signal_Line']

    data['SMA_10'] = calculate_sma(data, window=10)
    data['SMA_20'] = calculate_sma(data, window=20)
    data['SMA_50'] = calculate_sma(data, window=50)

    data['Upper_Band'], data['Lower_Band'] = calculate_bollinger_bands(data)
    data['Bollinger_Width'] = data['Upper_Band'] - data['Lower_Band']

    data['RSI'] = calculate_rsi(data)

    return data


# Display indicators (chart DataFrame) delegate to the shared definitions in data/features.py so the
# web app and the model use one indicator implementation. The MODEL input is not built from these
# columns: predict_price recomputes stationary features via data.features.build_feature_frame.
def calculate_macd(data, short_window=12, long_window=26, signal_window=9):
    return shared_features.calculate_macd(data['Close'], short_window, long_window, signal_window)


def calculate_sma(data, window=20):
    return shared_features.calculate_sma(data['Close'], window)


def calculate_bollinger_bands(data, window=20, num_std_dev=2):
    return shared_features.calculate_bollinger_bands(data['Close'], window, num_std_dev)


def calculate_rsi(data, window=14):
    return shared_features.calculate_rsi(data['Close'], window)


def z_score_normalization(series):
    return (series - series.mean()) / series.std()


def set_data_index_and_format(data, resolution):
    data.reset_index(inplace=True)
    if resolution == '1h':
        data['Date'] = pd.to_datetime(data['Datetime']).dt.floor('h')
    if resolution == '1d':
        data['Date'] = data['Date'].dt.strftime('%Y-%m-%d')
        
    return data

def set_df_index_and_format(df, resolution):
    df.reset_index(inplace=True)
    if resolution == '1h':
        df['Date'] = df['Date'].dt.strftime('%Y-%m-%d %H:%M:%S')
    else:
        df['Date'] = df['Date'].dt.strftime('%Y-%m-%d')

    return df

def _bound_like(value, index):
    """Bound -> Timestamp comparable with ``index`` (naive values are UTC)."""
    ts = pd.Timestamp(value)
    if getattr(index, 'tz', None) is not None:
        return ts.tz_localize('UTC') if ts.tzinfo is None else ts
    return ts.tz_convert('UTC').tz_localize(None) if ts.tzinfo is not None else ts


def _filter_index_range(df, from_date, to_date):
    """Inclusive ``[from_date, to_date]`` filter on a DatetimeIndex; ``None`` = open bound."""
    mask = np.ones(len(df), dtype=bool)
    if from_date is not None:
        mask &= np.asarray(df.index >= _bound_like(from_date, df.index))
    if to_date is not None:
        mask &= np.asarray(df.index <= _bound_like(to_date, df.index))
    return df[mask]


def convert_data_to_dataframe(data, from_date, to_date, resolution):
    data = data[['Date', 'Open', 'High', 'Low', 'Close', 'Volume',
                'MACD', 'Signal_Line', 'MACD_Hist',
                'SMA_10', 'SMA_20', 'SMA_50',
                'Upper_Band', 'Lower_Band', 'Bollinger_Width',
                'RSI']]
    data.columns = ['Date', 'open', 'high', 'low', 'close', 'volume',
                    'macd', 'signal_line', 'macd_hist',
                    'sma_10', 'sma_20', 'sma_50',
                    'upper_band', 'lower_band', 'bollinger_width',
                    'rsi']
    df = pd.DataFrame(data)
    df['Date'] = pd.to_datetime(df['Date'])
    df.set_index('Date', inplace=True)
    df = _filter_index_range(df, from_date, to_date)
    df = df[['open', 'high', 'low', 'close', 'volume',
                'macd', 'signal_line', 'macd_hist',
                'sma_10', 'sma_20', 'sma_50',
                'upper_band', 'lower_band', 'bollinger_width',
                'rsi']]
    df = df.astype({
        'open': 'float32',
        'high': 'float32',
        'low': 'float32',
        'close': 'float32',
        'volume': 'int64',
        'macd': 'float32',
        'signal_line': 'float32',
        'macd_hist': 'float32',
        'sma_10': 'float32',
        'sma_20': 'float32',
        'sma_50': 'float32',
        'upper_band': 'float32',
        'lower_band': 'float32',
        'bollinger_width': 'float32',
        'rsi': 'float32'
    })
    df = set_df_index_and_format(df, resolution)
    df = df.sort_values(by='Date')
    df.reset_index(drop=True, inplace=True)

    return df


def predict_price(model_path, dataframe, config: ModelConfig | None = None, symbol: str | None = None):
    """Predict future close PRICES for horizons 1..max(future_offset) from a DB/yfinance DataFrame.

    Uses the checkpoint's own config, feature list and train-fitted scaler (``config`` argument is
    ignored except for ``device``), runs the shared preprocessing (``build_feature_frame``) so the
    column count/order matches training regardless of the DataFrame's shape (high/low, indicator
    columns, column order), and converts predicted log returns back to prices from the last close.
    ``symbol`` selects the symbol embedding (unknown -> UNK); calendar features come from the bar dates.
    """
    device = getattr(config, 'device', None)
    model, ckpt_config, preprocessor = load_checkpoint(model_path, device=device)
    result = predict_prices(model, dataframe, ckpt_config, preprocessor, symbol=symbol)
    return result['prices']

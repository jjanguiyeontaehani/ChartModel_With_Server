import os
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from model.config.config import ModelConfig  # noqa: E402


@pytest.fixture
def tiny_config():
    """Tiny CPU config so tests run in seconds. Never touches real data."""
    return ModelConfig(
        window_size=8,
        dim_model=16,
        dim_ff=32,
        num_layers=2,
        num_heads=2,
        dropout=0.0,
        batch_size=4,
        device='cpu',
    )


def make_ohlcv_df(n_bars: int = 240, start: str = '2024-01-01', seed: int = 0, drift: float = 0.0005,
                  vol: float = 0.01) -> 'pd.DataFrame':
    """Synthetic hourly OHLCV DataFrame (CSV-shaped: Date + lowercase raw columns)."""
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(seed)
    dates = pd.date_range(start=start, periods=n_bars, freq='h')
    close = 100.0 * np.exp(np.cumsum(rng.normal(drift, vol, size=n_bars)))
    open_ = close * (1.0 + rng.normal(0.0, 0.002, size=n_bars))
    high = np.maximum(open_, close) * (1.0 + np.abs(rng.normal(0.0, 0.003, size=n_bars)))
    low = np.minimum(open_, close) * (1.0 - np.abs(rng.normal(0.0, 0.003, size=n_bars)))
    return pd.DataFrame({
        'Date': dates.strftime('%Y-%m-%d %H:%M:%S'),
        'open': open_,
        'high': high,
        'low': low,
        'close': close,
        'volume': rng.integers(1000, 10000, size=n_bars),
    })

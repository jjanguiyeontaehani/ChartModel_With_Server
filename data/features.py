"""Shared, leakage-safe preprocessing used by training, evaluation, prediction and the web app.

Single source of truth for:

* technical indicator definitions (computed from raw OHLCV, causal / backward-looking only),
* the stationary feature catalog (log returns and ratio features) and their warm-up lookbacks,
* the column order fed to the model (``config.feature_cols``),
* log-return targets ``log(close_{t+k} / close_t)`` for horizons ``k = 1..max(future_offset)``,
* the train-split-only ``FeaturePreprocessor`` (per-feature z-score + per-horizon target std).

Every path (``model/train.py``, ``model/evaluate.py``, ``model/predict.py``,
``web_app/domain/services.py``) calls :func:`build_feature_frame`, so the column count and order
always match training regardless of how the caller's DataFrame is shaped (CSV, yfinance, DB).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd

RAW_COLS = ('open', 'high', 'low', 'close', 'volume')
INDICATOR_COLS = ('macd', 'signal_line', 'macd_hist', 'sma_10', 'sma_20', 'sma_50',
                  'upper_band', 'lower_band', 'bollinger_width', 'rsi')
# Column set / dtypes of the chart + training-CSV frame (``chart_frame``); the single place for them.
CHART_COLS = RAW_COLS + INDICATOR_COLS
CHART_DTYPES = {**{c: 'float32' for c in CHART_COLS}, 'volume': 'int64'}
VOLUME_Z_WINDOW = 20
PREPROCESSOR_VERSION = 1


# ---------------------------------------------------------------------------
# Indicators (causal: each value only uses bars at or before its own bar)
# ---------------------------------------------------------------------------


def calculate_macd(close: pd.Series, short_window=12, long_window=26, signal_window=9):
    short_ema = close.ewm(span=short_window, adjust=False).mean()
    long_ema = close.ewm(span=long_window, adjust=False).mean()
    macd = short_ema - long_ema
    signal_line = macd.ewm(span=signal_window, adjust=False).mean()
    return macd, signal_line


def calculate_sma(close: pd.Series, window=20):
    return close.rolling(window=window).mean()


def calculate_bollinger_bands(close: pd.Series, window=20, num_std_dev=2):
    sma = calculate_sma(close, window)
    rolling_std = close.rolling(window=window).std()
    return sma + rolling_std * num_std_dev, sma - rolling_std * num_std_dev


def calculate_rsi(close: pd.Series, window=14):
    delta = close.diff()
    gain = delta.where(delta > 0, 0.0).rolling(window=window).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(window=window).mean()
    rs = gain / loss
    rsi = 100 - (100 / (1 + rs))
    # loss == 0: all-up window -> 100; flat window (gain == loss == 0) -> neutral 50.
    rsi = rsi.where(loss != 0, np.where(gain > 0, 100.0, 50.0))
    return rsi.where(gain.notna() & loss.notna())


def compute_indicators(df: pd.DataFrame) -> pd.DataFrame:
    """Return lowercase indicator columns computed from ``df['close']`` (leading rows stay NaN)."""
    close = df['close'].astype('float64')
    out = pd.DataFrame(index=df.index)
    out['macd'], out['signal_line'] = calculate_macd(close)
    out['macd_hist'] = out['macd'] - out['signal_line']
    out['sma_10'] = calculate_sma(close, 10)
    out['sma_20'] = calculate_sma(close, 20)
    out['sma_50'] = calculate_sma(close, 50)
    out['upper_band'], out['lower_band'] = calculate_bollinger_bands(close)
    out['bollinger_width'] = out['upper_band'] - out['lower_band']
    out['rsi'] = calculate_rsi(close)
    return out


def _bound_like(value, index: pd.DatetimeIndex) -> pd.Timestamp:
    """Range bound -> Timestamp comparable with ``index`` (naive values are UTC)."""
    ts = pd.Timestamp(value)
    if index.tz is not None:
        return ts.tz_localize('UTC') if ts.tzinfo is None else ts
    return ts.tz_convert('UTC').tz_localize(None) if ts.tzinfo is not None else ts


def chart_frame(ohlcv: pd.DataFrame, resolution: str = '1h', from_date=None, to_date=None,
                indicators: bool = True) -> pd.DataFrame:
    """Lowercase OHLCV frame on a DatetimeIndex -> ``['Date', *CHART_COLS]`` (chart / training CSV).

    The one implementation behind ``data/fetch_data.py``, the web app's yfinance/DB frames and the
    Alpaca CSV writer: causal indicators (no back-fill; warm-up rows stay NaN), inclusive
    ``[from_date, to_date]`` filter (``None`` = open, naive bounds are UTC), the shared dtypes, and
    ``Date`` as a string (``YYYY-MM-DD HH:MM:SS`` floored to the hour for ``1h``, else ``YYYY-MM-DD``).
    Timezone-aware indexes are converted to UTC first.
    """
    df = ohlcv[list(RAW_COLS)].copy()
    idx = pd.DatetimeIndex(df.index)
    if idx.tz is not None:
        idx = idx.tz_convert('UTC')
    df.index = idx.floor('h') if resolution == '1h' else idx
    if indicators:
        ind = compute_indicators(df)
        for col in INDICATOR_COLS:
            df[col] = ind[col].to_numpy()
    else:
        for col in INDICATOR_COLS:
            df[col] = np.nan
    keep = np.ones(len(df), dtype=bool)
    if from_date is not None:
        keep &= np.asarray(df.index >= _bound_like(from_date, df.index))
    if to_date is not None:
        keep &= np.asarray(df.index <= _bound_like(to_date, df.index))
    df = df[keep].astype(CHART_DTYPES).sort_index()
    fmt = '%Y-%m-%d %H:%M:%S' if resolution == '1h' else '%Y-%m-%d'
    df.insert(0, 'Date', df.index.strftime(fmt))
    return df.reset_index(drop=True)


# ---------------------------------------------------------------------------
# Stationary feature catalog
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FeatureSpec:
    fn: Callable[[pd.DataFrame, pd.DataFrame], pd.Series]
    lookback: int  # number of leading rows that are NaN / not yet warmed up
    raw: tuple[str, ...]


def _log_volume_z(df: pd.DataFrame, _ind: pd.DataFrame) -> pd.Series:
    lv = np.log1p(df['volume'].astype('float64').clip(lower=0))
    roll = lv.rolling(VOLUME_Z_WINDOW)
    std = roll.std()
    z = (lv - roll.mean()) / std
    return z.where(std > 0, 0.0).where(std.notna())


FEATURE_SPECS: dict[str, FeatureSpec] = {
    'log_ret': FeatureSpec(lambda d, i: np.log(d['close'] / d['close'].shift(1)), 1, ('close',)),
    'open_close': FeatureSpec(lambda d, i: d['open'] / d['close'] - 1.0, 0, ('open', 'close')),
    'high_close': FeatureSpec(lambda d, i: d['high'] / d['close'] - 1.0, 0, ('high', 'close')),
    'low_close': FeatureSpec(lambda d, i: d['low'] / d['close'] - 1.0, 0, ('low', 'close')),
    'sma_10_close': FeatureSpec(lambda d, i: i['sma_10'] / d['close'] - 1.0, 9, ('close',)),
    'sma_20_close': FeatureSpec(lambda d, i: i['sma_20'] / d['close'] - 1.0, 19, ('close',)),
    'sma_50_close': FeatureSpec(lambda d, i: i['sma_50'] / d['close'] - 1.0, 49, ('close',)),
    'upper_band_close': FeatureSpec(lambda d, i: i['upper_band'] / d['close'] - 1.0, 19, ('close',)),
    'lower_band_close': FeatureSpec(lambda d, i: i['lower_band'] / d['close'] - 1.0, 19, ('close',)),
    'bollinger_width_close': FeatureSpec(lambda d, i: i['bollinger_width'] / d['close'], 19, ('close',)),
    'rsi_centered': FeatureSpec(lambda d, i: i['rsi'] / 100.0 - 0.5, 14, ('close',)),
    # EMA has no NaN, but early values are biased by the seed; treat 26 + 9 bars as warm-up.
    'macd_close': FeatureSpec(lambda d, i: i['macd'] / d['close'], 34, ('close',)),
    'signal_line_close': FeatureSpec(lambda d, i: i['signal_line'] / d['close'], 34, ('close',)),
    'macd_hist_close': FeatureSpec(lambda d, i: i['macd_hist'] / d['close'], 34, ('close',)),
    'log_volume_z': FeatureSpec(_log_volume_z, VOLUME_Z_WINDOW - 1, ('volume',)),
}

DEFAULT_FEATURE_COLS = [
    'log_ret',
    'open_close', 'high_close', 'low_close',
    'sma_10_close', 'sma_20_close', 'sma_50_close',
    'upper_band_close', 'lower_band_close', 'bollinger_width_close',
    'rsi_centered',
    'macd_close', 'signal_line_close', 'macd_hist_close',
    'log_volume_z',
]


def validate_feature_cols(feature_cols: Sequence[str]) -> None:
    unknown = [c for c in feature_cols if c not in FEATURE_SPECS]
    if unknown:
        raise ValueError(f"Unknown feature(s) {unknown}; available: {sorted(FEATURE_SPECS)}")
    if len(set(feature_cols)) != len(feature_cols):
        raise ValueError(f"Duplicate feature names in {list(feature_cols)}")
    if not feature_cols:
        raise ValueError("feature_cols must be non-empty")


def required_raw_columns(feature_cols: Sequence[str]) -> list[str]:
    """Raw OHLCV columns needed for ``feature_cols`` (always includes ``close`` for targets)."""
    validate_feature_cols(feature_cols)
    needed = {'close'}
    for c in feature_cols:
        needed.update(FEATURE_SPECS[c].raw)
    return [c for c in RAW_COLS if c in needed]


def warmup_bars(feature_cols: Sequence[str]) -> int:
    validate_feature_cols(feature_cols)
    return max(FEATURE_SPECS[c].lookback for c in feature_cols)


# Extra bars fetched on top of warm-up + window so a few missing/irregular rows still leave a full
# window (e.g. a bar dropped by a data-provider hiccup). Small on purpose: the DB keeps ~300 bars.
HISTORY_MARGIN_BARS = 50


def required_history_bars(config, margin: int = HISTORY_MARGIN_BARS) -> int:
    """Raw bars needed for one inference window: warm-up drop + ``window_size`` + ``margin``.

    The serving path (DB fetch for prediction, DB pruning) derives its limits from this instead of a
    hard-coded row count, so a checkpoint with a larger window or longer-lookback features still gets
    enough history.
    """
    if margin < 0:
        raise ValueError(f"margin must be >= 0, got {margin}")
    return warmup_bars(config.feature_cols) + int(config.window_size) + int(margin)


# ---------------------------------------------------------------------------
# Shared frame builder
# ---------------------------------------------------------------------------


_COLUMN_ALIASES = {'datetime': 'Date', 'date': 'Date', 'time': 'Date'}


def _normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename = {}
    for c in df.columns:
        lc = str(c).lower()
        if lc in _COLUMN_ALIASES:
            rename[c] = _COLUMN_ALIASES[lc]
        else:
            rename[c] = lc
    out = df.rename(columns=rename)
    # Several date-like columns (e.g. DB 'Datetime' + derived 'Date'): keep the first.
    return out.loc[:, ~out.columns.duplicated()]


def _to_naive_utc(values) -> pd.Series:
    parsed = pd.to_datetime(pd.Series(values), utc=True)
    return parsed.dt.tz_localize(None)


def build_feature_frame(df: pd.DataFrame, config) -> pd.DataFrame:
    """Shared preprocessing: raw OHLCV DataFrame -> ``['Date', *config.feature_cols, 'close']``.

    * Accepts CSV / yfinance / DB-shaped frames: column names are matched case-insensitively,
      extra columns (high/low when unused, stored indicators, ``Is_Predicted`` ...) are ignored and
      the output column order is always ``config.feature_cols``.
    * Indicators are recomputed from close here; stored (possibly back-filled) indicator columns are
      never used.
    * Rows flagged ``is_predicted`` and rows with missing raw values are dropped.
    * The first ``warmup_bars(feature_cols)`` rows are dropped (no back-fill -> no lookahead).
      Callers must split train/val/test on the returned frame, so split indices already account
      for the warm-up.
    """
    feature_cols = list(config.feature_cols)
    raw_cols = required_raw_columns(feature_cols)

    work = _normalize_columns(df)
    if 'Date' not in work.columns:
        if isinstance(work.index, pd.DatetimeIndex):
            work = work.reset_index(names='Date')
        else:
            raise ValueError(f"No Date/Datetime column found in {list(df.columns)}")
    missing = [c for c in raw_cols if c not in work.columns]
    if missing:
        raise ValueError(f"Missing raw column(s) {missing} required by feature_cols; got {list(work.columns)}")

    if 'is_predicted' in work.columns:
        work = work[~work['is_predicted'].fillna(False).astype(bool)]

    work = work[['Date'] + raw_cols].copy()
    work['Date'] = _to_naive_utc(work['Date']).to_numpy()
    for c in raw_cols:
        work[c] = pd.to_numeric(work[c], errors='coerce').astype('float64')
    work = work.dropna(subset=raw_cols)
    work = work.sort_values('Date', kind='mergesort').reset_index(drop=True)

    if (work['close'] <= 0).any():
        raise ValueError("close prices must be strictly positive for log returns")

    indicators = compute_indicators(work)
    out = pd.DataFrame({'Date': work['Date']})
    for name in feature_cols:
        out[name] = FEATURE_SPECS[name].fn(work, indicators).astype('float64')
    out['close'] = work['close']

    warm = warmup_bars(feature_cols)
    out = out.iloc[warm:].reset_index(drop=True)

    values = out[feature_cols].to_numpy()
    if not np.isfinite(values).all():
        bad = out.loc[~np.isfinite(values).all(axis=1), 'Date']
        raise ValueError(
            f"Non-finite feature values after warm-up drop ({len(bad)} rows, first at {bad.iloc[0]}); "
            "check raw data for zero/invalid prices"
        )
    return out


def frame_to_numpy(frame: pd.DataFrame, config) -> np.ndarray:
    """Feature frame -> float64 array ``[Date (unix seconds), *feature_cols, close]``."""
    cols = list(config.feature_cols) + ['close']
    if frame.empty:
        return np.empty((0, 1 + len(cols)), dtype=np.float64)
    ts = pd.to_datetime(frame['Date']).dt.as_unit('ns').astype('int64').to_numpy() / 1e9
    return np.column_stack([ts, frame[cols].to_numpy(dtype=np.float64)])


# ---------------------------------------------------------------------------
# Targets
# ---------------------------------------------------------------------------


def num_samples(n_rows: int, window_size: int, horizon: int) -> int:
    return max(0, n_rows - window_size - horizon)


def log_return_targets(close: np.ndarray, window_size: int, horizon: int) -> np.ndarray:
    """``(N, horizon)`` log returns ``log(close[t+k] / close[t])`` with ``t`` = last window bar.

    Sample ``s`` uses window rows ``[s, s + window_size)``; ``t = s + window_size - 1``.
    """
    close = np.asarray(close, dtype=np.float64)
    n = num_samples(len(close), window_size, horizon)
    if n == 0:
        return np.empty((0, horizon), dtype=np.float64)
    t = np.arange(n) + window_size - 1
    k = np.arange(1, horizon + 1)
    return np.log(close[t[:, None] + k[None, :]] / close[t][:, None])


def dense_log_return_targets(close: np.ndarray, horizon: int) -> tuple[np.ndarray, np.ndarray]:
    """Per-ROW targets for the dense (all-position) loss of one split array.

    Returns ``(log_returns, valid)``, both ``(n_rows, horizon)``: ``log_returns[r, k-1] =
    log(close[r+k] / close[r])`` and ``valid[r, k-1] = r + k < n_rows``. ``close`` must be exactly one
    split slice, so a target never reaches past the split end (into the purge gap / next split);
    invalid entries are 0 and must be masked out of the loss.
    """
    close = np.asarray(close, dtype=np.float64)
    n, horizon = len(close), int(horizon)
    if n == 0:
        return np.empty((0, horizon)), np.empty((0, horizon), dtype=bool)
    r = np.arange(n)[:, None]
    k = np.arange(1, horizon + 1)[None, :]
    valid = (r + k) < n
    fut = close[np.minimum(r + k, n - 1)]
    return np.where(valid, np.log(fut / close[:, None]), 0.0), valid


# ---------------------------------------------------------------------------
# Calendar (time) features and symbols -- known in advance, no leakage
# ---------------------------------------------------------------------------

CALENDAR_FEATURES = ('hour', 'dow', 'log_gap_hours')  # columns of calendar_features()
NUM_HOURS = 24
NUM_DOWS = 7


def calendar_features(dates, timezone: str = 'America/New_York') -> np.ndarray:
    """``(n, 3)`` float32 ``[hour_of_day, day_of_week, log1p(hours since previous bar)]``.

    ``dates`` are bar timestamps (naive = UTC, the convention of ``build_feature_frame``; or unix
    seconds). Hour/day are taken in ``timezone`` (exchange local time, DST-aware), so for 1h US
    equity bars the hour is the session bar index (09..15). The gap captures overnight / weekend /
    holiday breaks; the first row has no previous bar and gets the series' median gap.
    Only the bar's own timestamp and the previous one are used.
    """
    values = np.asarray(dates)
    if values.size == 0:
        return np.empty((0, len(CALENDAR_FEATURES)), dtype=np.float32)
    if np.issubdtype(values.dtype, np.number):
        ts = pd.to_datetime(values.astype('float64') * 1e9, utc=True)
    else:
        ts = pd.to_datetime(pd.Series(values), utc=True)
    ts = pd.DatetimeIndex(ts)
    local = ts.tz_convert(timezone)
    ns = ts.as_unit('ns').asi8.astype(np.float64)
    gap_h = np.empty(len(ns))
    gap_h[1:] = np.diff(ns) / 3.6e12
    gap_h[0] = np.median(gap_h[1:]) if len(ns) > 1 else 1.0
    gap_h = np.clip(gap_h, 0.0, None)
    return np.column_stack([
        np.asarray(local.hour, dtype=np.float64),
        np.asarray(local.dayofweek, dtype=np.float64),
        np.log1p(gap_h),
    ]).astype(np.float32)


UNK_SYMBOL_INDEX = 0


def symbol_from_path(path) -> str:
    """``data/raw/AAPL_1h_2024-01-01_2024-12-31.csv`` -> ``'AAPL'`` (web app / fetcher file naming)."""
    import os
    return os.path.basename(str(path)).split('_')[0].split('.')[0]


def symbol_index(symbol, vocab) -> int:
    """Embedding index of ``symbol``: ``vocab.index(symbol) + 1``; unknown / None -> UNK (0)."""
    if symbol is None or not vocab:
        return UNK_SYMBOL_INDEX
    try:
        return list(vocab).index(str(symbol)) + 1
    except ValueError:
        return UNK_SYMBOL_INDEX


def log_returns_to_ratios(log_returns):
    return np.exp(np.asarray(log_returns, dtype=np.float64))


def ratios_to_log_returns(ratios):
    return np.log(np.asarray(ratios, dtype=np.float64))


def log_returns_to_prices(last_close: float, log_returns) -> np.ndarray:
    return float(last_close) * log_returns_to_ratios(log_returns)


# ---------------------------------------------------------------------------
# Train-only scaler
# ---------------------------------------------------------------------------


class FeaturePreprocessor:
    """Per-feature z-score + per-horizon target scale, fitted on train-split rows only.

    One global scaler (pooled over all training symbols) rather than one per symbol: the features
    are already scale-free (log returns / ratios to close), so pooled stats are comparable across
    symbols, and a global scaler can be applied at inference to any symbol without a symbol id.
    (The web app trains one model per symbol, where global == per-symbol anyway.)

    Targets are divided by the train std of each horizon but NOT centred, so a normalized target of
    0 is still "no change" (persistence) and the sign (direction) is preserved.
    """

    def __init__(self, feature_cols, mean, std, target_std, window_size, horizon, warmup):
        self.feature_cols = list(feature_cols)
        self.mean = np.asarray(mean, dtype=np.float64)
        self.std = np.asarray(std, dtype=np.float64)
        self.target_std = np.asarray(target_std, dtype=np.float64)
        self.window_size = int(window_size)
        self.horizon = int(horizon)
        self.warmup = int(warmup)

    @classmethod
    def fit(cls, train_arrays: Iterable[np.ndarray], config) -> 'FeaturePreprocessor':
        """Fit on train-split arrays from :func:`frame_to_numpy` (``[Date, *features, close]``)."""
        n_feat = len(config.feature_cols)
        horizon = int(max(config.future_offset))
        feats, targets = [], []
        for arr in train_arrays:
            arr = np.asarray(arr, dtype=np.float64)
            if arr.shape[1] != n_feat + 2:
                raise ValueError(f"Expected {n_feat + 2} columns, got {arr.shape[1]}")
            feats.append(arr[:, 1:1 + n_feat])
            targets.append(log_return_targets(arr[:, -1], config.window_size, horizon))
        feats = np.concatenate(feats, axis=0) if feats else np.empty((0, n_feat))
        targets = np.concatenate(targets, axis=0) if targets else np.empty((0, horizon))
        if len(feats) == 0 or len(targets) == 0:
            raise ValueError("Cannot fit FeaturePreprocessor on empty train split")
        std = feats.std(axis=0)
        t_std = targets.std(axis=0)
        return cls(
            feature_cols=config.feature_cols,
            mean=feats.mean(axis=0),
            std=np.where(std > 1e-12, std, 1.0),
            target_std=np.where(t_std > 1e-12, t_std, 1.0),
            window_size=config.window_size,
            horizon=horizon,
            warmup=warmup_bars(config.feature_cols),
        )

    def check_config(self, config) -> None:
        if list(config.feature_cols) != self.feature_cols:
            raise ValueError(
                f"feature_cols mismatch: preprocessor {self.feature_cols} vs config {list(config.feature_cols)}"
            )
        if int(max(config.future_offset)) != self.horizon:
            raise ValueError(f"horizon mismatch: preprocessor {self.horizon} vs config {max(config.future_offset)}")

    def transform_features(self, features: np.ndarray) -> np.ndarray:
        features = np.asarray(features, dtype=np.float64)
        if features.shape[-1] != len(self.feature_cols):
            raise ValueError(f"Expected {len(self.feature_cols)} features, got {features.shape[-1]}")
        return ((features - self.mean) / self.std).astype(np.float32)

    def normalize_targets(self, log_returns: np.ndarray) -> np.ndarray:
        return (np.asarray(log_returns, dtype=np.float64) / self.target_std).astype(np.float32)

    def denormalize_targets(self, normalized) -> np.ndarray:
        return np.asarray(normalized, dtype=np.float64) * self.target_std

    def to_dict(self) -> dict:
        return {
            'version': PREPROCESSOR_VERSION,
            'feature_cols': list(self.feature_cols),
            'mean': self.mean.tolist(),
            'std': self.std.tolist(),
            'target_std': self.target_std.tolist(),
            'window_size': self.window_size,
            'horizon': self.horizon,
            'warmup': self.warmup,
        }

    @classmethod
    def from_dict(cls, d: dict) -> 'FeaturePreprocessor':
        if d.get('version') != PREPROCESSOR_VERSION:
            raise ValueError(f"Unsupported preprocessor version {d.get('version')!r}")
        return cls(
            feature_cols=d['feature_cols'], mean=d['mean'], std=d['std'], target_std=d['target_std'],
            window_size=d['window_size'], horizon=d['horizon'], warmup=d['warmup'],
        )


def prepare_inference_window(df: pd.DataFrame, config, preprocessor: FeaturePreprocessor) -> dict:
    """Latest ``window_size`` bars as a scaled model input ``(1, W, F)`` plus last close/date."""
    preprocessor.check_config(config)
    frame = build_feature_frame(df, config)
    if len(frame) < config.window_size:
        raise ValueError(
            f"Need at least {config.window_size} bars after a {warmup_bars(config.feature_cols)}-bar "
            f"warm-up drop, got {len(frame)}"
        )
    window = frame.iloc[-config.window_size:]
    x = preprocessor.transform_features(window[list(config.feature_cols)].to_numpy())
    # Calendar features on the whole frame first, so the window's first bar still has its true gap.
    cal = calendar_features(frame['Date'].to_numpy(), getattr(config, 'calendar_timezone', 'America/New_York'))
    return {
        'input': x[None, :, :],
        'calendar': cal[-config.window_size:][None, :, :],
        'last_close': float(window['close'].iloc[-1]),
        'last_date': pd.Timestamp(window['Date'].iloc[-1]),
    }

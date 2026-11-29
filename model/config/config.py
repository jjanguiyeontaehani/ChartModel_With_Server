from dataclasses import dataclass, field
import os
import sys

import torch

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from data.features import DEFAULT_FEATURE_COLS, required_raw_columns, validate_feature_cols

@dataclass
class ModelConfig:
    input_size: int = 0  # derived: len(feature_cols) (set in __post_init__)
    input_feature_variants: int = 1
    window_size: int = 100
    dim_model: int = 512
    dim_ff: int = 1024
    num_layers: int = 3 # 6
    num_heads: int = 4 # 8
    dropout: float = 0.15
    batch_size: int = 64
    epoch: int = 10
    future_offset: list = field(default_factory=lambda: [1, 3, 7, 14, 30])
    # Stationary model inputs (see data/features.py FEATURE_SPECS for the catalog). The order here is
    # the single source of column order for train / evaluate / predict / web app.
    feature_cols: list = field(default_factory=lambda: list(DEFAULT_FEATURE_COLS))
    target_cols: list = field(default_factory=lambda: [
        'close'
    ])
    error_threshold: float = 0.02
    learning_rate: float = 0.0015
    min_learning_rate: float = 0.0001
    pad_token_id: float = 0.0
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    seed: int = 218
    split_mode: str = 'chronological'  # 'chronological' or 'cross_symbol'
    split_ratios: tuple = (0.7, 0.15, 0.15)
    split_dates: tuple | None = None  # optional (val_start_date, test_start_date)
    embargo_bars: int = 0  # extra embargo bars beyond mandatory max(future_offset) purge gap
    metrics_log_path: str | None = 'runs/metrics.jsonl'

    def __post_init__(self):
        if self.split_mode not in ('chronological', 'cross_symbol'):
            raise ValueError(
                f"Invalid split_mode={self.split_mode!r}; expected 'chronological' or 'cross_symbol'"
            )
        if self.embargo_bars < 0:
            raise ValueError(f"embargo_bars must be >= 0, got {self.embargo_bars}")

        validate_feature_cols(self.feature_cols)
        if list(self.target_cols) != ['close']:
            raise ValueError(f"Only target_cols=['close'] is supported (log-return target), got {self.target_cols!r}")

        # Raw OHLCV columns read from CSV / DB; features are derived from these.
        self.raw_cols = required_raw_columns(self.feature_cols)
        self.all_cols = list(self.raw_cols)  # backward-compatible alias

        self.input_size = len(self.feature_cols)
        self.dim_head = self.dim_model // self.num_heads

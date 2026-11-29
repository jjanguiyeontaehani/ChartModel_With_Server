from dataclasses import dataclass, field, fields
import os
import sys

import torch

_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from data.features import DEFAULT_FEATURE_COLS, required_raw_columns, validate_feature_cols

@dataclass
class ModelConfig:
    """Single place for every model/training/evaluation hyper-parameter.

    Defaults here are the full-training defaults. Experiments override them with a config file
    (``load_config('configs/x.toml')`` / env ``CHARTMODEL_CONFIG``) or CLI flags (``model/train.py
    --set key=value``); see ``load_config``. Tests build tiny configs directly in code.
    """
    input_size: int = 0  # derived: len(feature_cols); do not set (overwritten in __post_init__)
    input_feature_variants: int = 1  # kept for the model signature; 1 = a single feature view
    # --- model architecture ---
    window_size: int = 100  # input bars per sample (the model sees the latest window_size bars)
    dim_model: int = 512  # transformer hidden size
    dim_ff: int = 1024  # feed-forward hidden size
    num_layers: int = 3  # decoder blocks
    num_heads: int = 4  # attention heads (dim_model must be divisible by this)
    dropout: float = 0.15
    # --- training ---
    batch_size: int = 64
    epoch: int = 100  # training epochs (ReduceLROnPlateau patience is 15, so short runs never decay lr)
    learning_rate: float = 0.0015
    min_learning_rate: float = 0.0001  # lr floor for ReduceLROnPlateau
    pad_token_id: float = 0.0
    seed: int = 218  # 0/None disables seeding
    device: str = 'cuda' if torch.cuda.is_available() else 'cpu'
    # --- targets / features ---
    future_offset: list = field(default_factory=lambda: [1, 3, 7, 14, 30])  # evaluated horizons (bars)
    # Stationary model inputs (see data/features.py FEATURE_SPECS for the catalog). The order here is
    # the single source of column order for train / evaluate / predict / web app.
    feature_cols: list = field(default_factory=lambda: list(DEFAULT_FEATURE_COLS))
    target_cols: list = field(default_factory=lambda: ['close'])  # only ['close'] (log-return target)
    error_threshold: float = 0.02  # relative-error threshold of the legacy "accuracy" metric
    # --- data split / logging ---
    split_mode: str = 'chronological'  # 'chronological' or 'cross_symbol'
    split_ratios: tuple = (0.7, 0.15, 0.15)  # train/val/test fractions (chronological)
    split_dates: tuple | None = None  # optional (val_start_date, test_start_date)
    embargo_bars: int = 0  # extra embargo bars beyond mandatory max(future_offset) purge gap
    metrics_log_path: str | None = 'runs/metrics.jsonl'  # JSONL run log; None disables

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



# ---------------------------------------------------------------------------------------------
# Loading: defaults < config file < explicit overrides
# ---------------------------------------------------------------------------------------------
CONFIG_ENV_VAR = 'CHARTMODEL_CONFIG'


def _read_config_file(path) -> dict:
    ext = os.path.splitext(str(path))[1].lower()
    if ext == '.json':
        import json
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    elif ext == '.toml':
        import tomllib
        with open(path, 'rb') as f:
            data = tomllib.load(f)
    else:
        raise ValueError(f"Unsupported config file type {ext!r} for {path}; use .toml or .json")
    if not isinstance(data, dict):
        raise ValueError(f"Config file {path} must contain a table/object at top level")
    return data


def load_config(path=None, overrides: dict | None = None) -> ModelConfig:
    """Build a ``ModelConfig``: dataclass defaults < config file < ``overrides``.

    ``path`` is a ``.toml`` or ``.json`` file whose keys are ``ModelConfig`` field names (a
    ``[model]`` table is also accepted). If ``path`` is None, the file named by the environment
    variable ``CHARTMODEL_CONFIG`` is used when set (this is how the web app is configured).
    Unknown keys raise ``ValueError`` so typos cannot silently fall back to defaults.
    """
    path = path or os.environ.get(CONFIG_ENV_VAR) or None
    data = _read_config_file(path) if path else {}
    if isinstance(data.get('model'), dict):
        data = data['model']
    data = {**data, **(overrides or {})}

    names = {f.name for f in fields(ModelConfig)} - {'input_size'}
    unknown = sorted(set(data) - names)
    if unknown:
        raise ValueError(f"Unknown config keys {unknown}; valid keys: {sorted(names)}")
    for k in ('split_ratios', 'split_dates'):
        if isinstance(data.get(k), list):
            data[k] = tuple(data[k])
    return ModelConfig(**data)

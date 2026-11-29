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
    # Sized to the data: ~2-7k training windows per symbol (1h bars, ~2y) cannot support the old
    # 512/1024/3-layer (~6.3M param) model; 128/256/2 layers is ~0.3M params.
    window_size: int = 100  # input bars per sample (the model sees the latest window_size bars)
    dim_model: int = 128  # transformer hidden size
    dim_ff: int = 256  # feed-forward hidden size
    num_layers: int = 2  # decoder blocks
    num_heads: int = 4  # attention heads (dim_model must be divisible by this; dim_head = 32)
    dropout: float = 0.2  # higher than before (0.15): small, noisy data
    # Attention is always causal (position t attends to <= t) and the input embedding is causal too,
    # so every position is a valid "last bar" and can be trained (dense loss below).
    patch_len: int = 1  # 1 = one token per bar via causal Conv1d(k=3); >1 = non-overlapping patches of
    #                     patch_len bars (Linear embedding), token j ends at bar (j+1)*patch_len-1;
    #                     window_size must be divisible by patch_len
    # --- symbol / calendar embeddings (added to the token embeddings) ---
    use_symbol_embedding: bool = True  # learned per-symbol vector; index 0 = UNK (unknown symbol)
    symbol_vocab: list | None = None  # training symbols (index i+1); None = filled by fit() from paths
    symbol_dropout: float = 0.1  # train-time prob. of replacing the symbol with UNK (trains UNK row)
    use_time_features: bool = True  # hour-of-day + day-of-week embeddings + log gap since prev bar
    calendar_timezone: str = 'America/New_York'  # hour-of-day / day-of-week are taken in this tz
    # --- dense (all-position) training loss ---
    dense_loss: bool = True  # train heads on every position t (targets t->t+k), not only the last
    min_context: int = 16  # positions with fewer than this many bars of context are left out of the loss
    dense_weighting: str = 'uniform'  # 'uniform' or 'linear' (weight of position p grows as p+1)
    # --- training ---
    batch_size: int = 64
    epoch: int = 100  # max training epochs (early stopping usually ends earlier)
    learning_rate: float = 3e-4  # peak lr (after warmup)
    min_learning_rate: float = 1e-5  # lr floor: end of the cosine decay / ReduceLROnPlateau floor
    lr_schedule: str = 'cosine'  # 'cosine' (step-based linear warmup + cosine), 'plateau' (val objective), 'constant'
    warmup_ratio: float = 0.05  # fraction of total optimizer steps used for linear warmup ('cosine')
    weight_decay: float = 0.05  # AdamW decay for weight matrices only (no decay: norms, biases, embeddings)
    grad_clip: float = 1.0  # max global grad norm (<= 0 disables)
    early_stopping_patience: int = 10  # epochs without val-objective improvement before stopping; 0 = off
    early_stopping_min_delta: float = 0.0  # improvement must exceed this (absolute, val objective units)
    amp: bool = False  # bf16 autocast for forward/loss (intended for CUDA; off by default everywhere)
    preload_to_device: bool = True  # keep features/targets as device tensors and slice windows by index
    debug_checks: bool = False  # per-forward NaN/Inf checks (forces a device sync; debugging only)
    num_seeds: int = 1  # runs with seeds seed, seed+1, ...; >1 also logs mean/std to metrics_log_path
    walk_forward_folds: int = 1  # expanding-window folds (chronological split only); 1 = single split
    pad_token_id: float = 0.0
    seed: int = 218  # 0/None disables seeding (single run)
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
        if self.lr_schedule not in ('cosine', 'plateau', 'constant'):
            raise ValueError(f"Invalid lr_schedule={self.lr_schedule!r}; expected 'cosine', 'plateau' or 'constant'")
        if not 0.0 <= self.warmup_ratio < 1.0:
            raise ValueError(f"warmup_ratio must be in [0, 1), got {self.warmup_ratio}")
        if self.early_stopping_patience < 0:
            raise ValueError(f"early_stopping_patience must be >= 0, got {self.early_stopping_patience}")
        if int(self.num_seeds) < 1 or int(self.walk_forward_folds) < 1:
            raise ValueError("num_seeds and walk_forward_folds must be >= 1")

        if int(self.patch_len) < 1 or int(self.window_size) % int(self.patch_len) != 0:
            raise ValueError(f"patch_len ({self.patch_len}) must be >= 1 and divide window_size ({self.window_size})")
        if self.dense_weighting not in ('uniform', 'linear'):
            raise ValueError(f"Invalid dense_weighting={self.dense_weighting!r}; expected 'uniform' or 'linear'")
        if int(self.min_context) < 1:
            raise ValueError(f"min_context must be >= 1, got {self.min_context}")
        if not 0.0 <= float(self.symbol_dropout) < 1.0:
            raise ValueError(f"symbol_dropout must be in [0, 1), got {self.symbol_dropout}")
        if self.symbol_vocab is not None:
            self.symbol_vocab = [str(s) for s in self.symbol_vocab]
            if len(set(self.symbol_vocab)) != len(self.symbol_vocab):
                raise ValueError(f"Duplicate symbols in symbol_vocab {self.symbol_vocab}")

        validate_feature_cols(self.feature_cols)
        if list(self.target_cols) != ['close']:
            raise ValueError(f"Only target_cols=['close'] is supported (log-return target), got {self.target_cols!r}")

        # Raw OHLCV columns read from CSV / DB; features are derived from these.
        self.raw_cols = required_raw_columns(self.feature_cols)
        self.all_cols = list(self.raw_cols)  # backward-compatible alias

        self.input_size = len(self.feature_cols)
        self.dim_head = self.dim_model // self.num_heads
        self.num_tokens = int(self.window_size) // int(self.patch_len)  # sequence length seen by attention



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

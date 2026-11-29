"""Reusable evaluation, chronological splitting, baseline metrics, and JSONL logging.

Usable both during training/validation (model/train.py), in web_app request training,
and for standalone evaluation of a saved checkpoint.
"""

from __future__ import annotations

import argparse
import dataclasses
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
import subprocess
import sys
from typing import Iterable, Sequence

import numpy as np
import pandas as pd
import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from model.config.config import ModelConfig
from model.transformer import TransformerModel, precompute_freqs_cis


@dataclass(frozen=True)
class ChronologicalSplit:
    """Disjoint chronological bar slices for a single symbol time series."""

    train: slice
    val: slice
    test: slice
    gap: int
    n_bars: int

    def sample_bar_spans(self, split_slice: slice, window_size: int, max_offset: int) -> list[tuple[int, int]]:
        """Return original-index [start, end) full bar footprint for every sample in split_slice."""
        split_len = split_slice.stop - split_slice.start
        n_samples = max(0, split_len - window_size - max_offset)
        span_len = window_size + max_offset
        return [
            (split_slice.start + s, split_slice.start + s + span_len)
            for s in range(n_samples)
        ]


def compute_purge_gap(
    future_offset: Sequence[int],
    window_size: int = 0,
    embargo_bars: int = 0,
    include_window_straddle: bool = False,
) -> int:
    """Compute mandatory purge + optional embargo gap in bars between adjacent splits.

    For bar-sliced splits (where each split builds its windows strictly inside its own slice),
    no window straddles a split boundary, so the minimum gap is ``max(future_offset)`` bars
    (which yields ``window_size + 2 * max(future_offset)`` separation between adjacent sample
    start indices). When splitting sample indices on a shared array where windows would
    straddle the boundary, set ``include_window_straddle=True`` to add ``window_size`` bars.
    """
    if not future_offset:
        raise ValueError("future_offset must be non-empty")
    if embargo_bars < 0:
        raise ValueError(f"embargo_bars must be >= 0, got {embargo_bars}")
    max_offset = int(max(future_offset))
    if max_offset <= 0:
        raise ValueError(f"max(future_offset) must be > 0, got {max_offset}")
    straddle = int(window_size) if include_window_straddle else 0
    return max_offset + straddle + int(embargo_bars)


def _to_utc_nanoseconds(values) -> np.ndarray:
    """Convert a sequence/Series/Index of timestamps to int64 nanoseconds."""
    ts = pd.to_datetime(values)
    if isinstance(ts, pd.Series):
        if ts.dt.tz is not None:
            ts = ts.dt.tz_convert('UTC').dt.tz_localize(None)
        # pandas >= 3 infers 'us'/'s' units; force ns so values compare with Timestamp.value
        return ts.dt.as_unit('ns').astype('int64').to_numpy()
    if getattr(ts, 'tz', None) is not None:
        ts = ts.tz_convert('UTC').tz_localize(None)
    return ts.as_unit('ns').astype('int64').to_numpy()


def _parse_cutoff_ns(cutoff, tz_aware: bool) -> int:
    dt = pd.Timestamp(cutoff)
    if dt.tzinfo is not None:
        dt = dt.tz_convert('UTC').tz_localize(None)
    elif tz_aware:
        dt = dt.tz_localize('UTC').tz_localize(None)
    return int(dt.value)


def chronological_split_indices(
    n_bars: int,
    config: ModelConfig,
    timestamps=None,
    ratios: Sequence[float] | None = None,
    date_cutoffs: Sequence[str] | None = None,
    purge_gap: int | None = None,
    min_split_bars: int | None = None,
) -> ChronologicalSplit:
    """Compute non-overlapping chronological train/val/test bar slices with purge/embargo gap.

    Args:
        n_bars: Total number of chronologically sorted bars for a single symbol.
        config: ModelConfig supplying ``window_size``, ``future_offset``, ``split_ratios``,
            ``split_dates``, and ``embargo_bars``.
        timestamps: Optional sorted timestamp sequence of length ``n_bars`` (required when
            using ``date_cutoffs`` / ``config.split_dates``).
        ratios: Optional ``(train, val, test)`` ratios summing to 1.0.
        date_cutoffs: Optional ``(val_start_date, test_start_date)`` cutoffs.
        purge_gap: Optional explicit gap in bars; must be ``>= max(config.future_offset)``.
        min_split_bars: Minimum bars required per split (defaults to
            ``config.window_size + max(config.future_offset) + 1`` so every split has >= 1 sample).
    """
    max_offset = int(max(config.future_offset))
    min_gap = max_offset
    if purge_gap is None:
        gap = compute_purge_gap(config.future_offset, embargo_bars=config.embargo_bars)
    else:
        gap = int(purge_gap)
        if gap < min_gap:
            raise ValueError(
                f"purge_gap ({gap}) must be at least max(future_offset) ({min_gap}) "
                "to prevent target/window leakage across splits"
            )

    req_bars = (
        int(min_split_bars)
        if min_split_bars is not None
        else int(config.window_size + max_offset + 1)
    )
    if req_bars <= 0:
        raise ValueError(f"min_split_bars must be > 0, got {req_bars}")

    cutoffs = date_cutoffs if date_cutoffs is not None else config.split_dates

    if cutoffs is not None:
        if len(cutoffs) != 2:
            raise ValueError(f"date_cutoffs must have 2 entries (val_start, test_start), got {cutoffs!r}")
        if timestamps is None:
            raise ValueError("timestamps must be provided when using date_cutoffs")
        if len(timestamps) != n_bars:
            raise ValueError(f"len(timestamps)={len(timestamps)} does not match n_bars={n_bars}")

        raw_ts = pd.to_datetime(timestamps)
        tz_aware = (
            (isinstance(raw_ts, pd.Series) and raw_ts.dt.tz is not None)
            or (not isinstance(raw_ts, pd.Series) and getattr(raw_ts, 'tz', None) is not None)
        )
        ts_ns = _to_utc_nanoseconds(raw_ts)
        if len(ts_ns) > 1 and np.any(np.diff(ts_ns) < 0):
            raise ValueError("timestamps must be sorted in non-decreasing chronological order")

        val_ns = _parse_cutoff_ns(cutoffs[0], tz_aware)
        test_ns = _parse_cutoff_ns(cutoffs[1], tz_aware)
        if val_ns >= test_ns:
            raise ValueError(f"val_start_date ({cutoffs[0]}) must be strictly before test_start_date ({cutoffs[1]})")

        val_start = int(np.searchsorted(ts_ns, val_ns, side='left'))
        test_start = int(np.searchsorted(ts_ns, test_ns, side='left'))
        # Purge backwards from each cutoff so val starts at val_start_date and test starts at test_start_date
        train_end = val_start - gap
        val_end = test_start - gap
    else:
        use_ratios = ratios if ratios is not None else config.split_ratios
        if len(use_ratios) != 3:
            raise ValueError(f"split_ratios must have 3 entries (train, val, test), got {use_ratios!r}")
        r_train, r_val, r_test = [float(r) for r in use_ratios]
        if any(r <= 0.0 for r in (r_train, r_val, r_test)):
            raise ValueError(f"split_ratios entries must all be > 0, got {use_ratios!r}")
        if not math.isclose(r_train + r_val + r_test, 1.0, rel_tol=0.0, abs_tol=1e-6):
            raise ValueError(f"split_ratios must sum to 1.0, got {r_train + r_val + r_test}")

        usable = n_bars - 2 * gap
        if usable < 3 * req_bars:
            raise ValueError(
                f"Not enough bars ({n_bars}) for chronological split: need at least "
                f"{3 * req_bars + 2 * gap} bars (3 * {req_bars} min split bars + 2 * {gap} gap bars)"
            )

        n_train = int(round(usable * r_train))
        n_val = int(round(usable * r_val))
        n_test = usable - n_train - n_val

        train_end = n_train
        val_start = train_end + gap
        val_end = val_start + n_val
        test_start = val_end + gap

    train_slice = slice(0, train_end)
    val_slice = slice(val_start, val_end)
    test_slice = slice(test_start, n_bars)

    sizes = {
        'train': train_slice.stop - train_slice.start,
        'val': val_slice.stop - val_slice.start,
        'test': test_slice.stop - test_slice.start,
    }
    for name, sz in sizes.items():
        if sz < req_bars:
            raise ValueError(
                f"Chronological {name} split has {sz} bars, need at least {req_bars} "
                f"(window_size={config.window_size}, max_offset={max_offset}, gap={gap})"
            )

    assert train_slice.stop + gap <= val_slice.start
    assert val_slice.stop + gap <= test_slice.start

    return ChronologicalSplit(
        train=train_slice,
        val=val_slice,
        test=test_slice,
        gap=gap,
        n_bars=n_bars,
    )


def walk_forward_prefix_len(n_bars: int, config: ModelConfig, fold: int, n_folds: int) -> int:
    """Number of leading bars used by expanding walk-forward ``fold`` (0-based) of ``n_folds``.

    The last fold uses all bars; each earlier fold drops one more test-sized block
    (``round(n_bars * split_ratios[2])`` bars) from the end. Applying the usual ratio split
    (``chronological_split_indices``) to each prefix gives expanding train sets and test blocks
    that move forward in time, ending at the newest data in the last fold.
    """
    n_folds = int(n_folds)
    if n_folds < 1 or not 0 <= int(fold) < n_folds:
        raise ValueError(f"fold must be in [0, {n_folds}), got {fold}")
    if n_folds > 1 and config.split_dates is not None:
        raise ValueError("walk_forward_folds > 1 cannot be combined with split_dates (use split_ratios)")
    step = int(round(n_bars * float(config.split_ratios[2])))
    prefix = int(n_bars) - (n_folds - 1 - int(fold)) * step
    if prefix <= 0:
        raise ValueError(f"Not enough bars ({n_bars}) for {n_folds} walk-forward folds")
    return prefix


def split_dataframe_chronological(
    df: pd.DataFrame,
    config: ModelConfig,
    date_col: str = 'Date',
    ratios: Sequence[float] | None = None,
    date_cutoffs: Sequence[str] | None = None,
    purge_gap: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Sort a symbol DataFrame by ``date_col`` and split into chronological (train, val, test) DataFrames."""
    if df.empty:
        raise ValueError("Cannot chronologically split an empty DataFrame")
    if date_col not in df.columns:
        raise ValueError(f"Column {date_col!r} not found in DataFrame columns {list(df.columns)}")

    parsed_dates = pd.to_datetime(df[date_col])
    order = np.argsort(_to_utc_nanoseconds(parsed_dates), kind='mergesort')
    sorted_df = df.iloc[order].reset_index(drop=True)
    sorted_dates = parsed_dates.iloc[order].reset_index(drop=True)

    split = chronological_split_indices(
        n_bars=len(sorted_df),
        config=config,
        timestamps=sorted_dates,
        ratios=ratios,
        date_cutoffs=date_cutoffs,
        purge_gap=purge_gap,
    )

    train_df = sorted_df.iloc[split.train].reset_index(drop=True)
    val_df = sorted_df.iloc[split.val].reset_index(drop=True)
    test_df = sorted_df.iloc[split.test].reset_index(drop=True)
    return train_df, val_df, test_df


def _ensure_2d(arr: np.ndarray) -> np.ndarray:
    arr = np.asarray(arr, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[:, None]
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D array (n_samples, n_horizons), got shape {arr.shape}")
    return arr


def extract_targets(dataloader: Iterable) -> np.ndarray:
    """Extract concatenated ground-truth normalized price ratios from a dataloader."""
    chunks = []
    for batch in dataloader:
        target = batch['labels']['price']
        if isinstance(target, torch.Tensor):
            target = target.detach().cpu().numpy()
        arr = np.asarray(target, dtype=np.float64)
        if arr.ndim == 3 and arr.shape[-1] == 1:
            arr = arr.squeeze(-1)
        elif arr.ndim == 1:
            arr = arr[:, None]
        chunks.append(arr)
    if not chunks:
        raise ValueError("Dataloader yielded no batches")
    return np.concatenate(chunks, axis=0)


def batch_model_kwargs(batch, device) -> dict:
    """Optional model inputs carried by a batch dict: ``symbol`` (B,) and ``calendar`` (B, W, 3)."""
    kwargs = {}
    if isinstance(batch, dict):
        if batch.get('symbol') is not None:
            kwargs['symbol'] = batch['symbol'].to(device, non_blocking=True)
        if batch.get('calendar') is not None:
            kwargs['calendar'] = batch['calendar'].to(device, dtype=torch.float32, non_blocking=True)
    return kwargs


def collect_predictions(
    model: torch.nn.Module,
    dataloader: Iterable,
    config: ModelConfig,
    freqs_cis: torch.Tensor | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Run model in eval mode over dataloader and return (preds, targets) as float64 (N, H).

    Both are future price RATIOS ``close_{t+k} / close_t`` so the persistence baseline (ratio 1 ==
    log return 0), skill scores and directional accuracy keep their meaning. The model outputs
    std-normalized log returns; they are converted with ``exp(out * batch['target_scale'])``
    (``target_scale`` = per-horizon train std; 1.0 if the batch does not carry one).
    """
    model.eval()
    if freqs_cis is None:
        freqs_cis = precompute_freqs_cis(config.window_size, config.dim_head, device=config.device)

    pred_chunks = []
    target_chunks = []

    with torch.no_grad():
        for batch in dataloader:
            inputs = batch['input'].to(config.device, dtype=torch.float32)
            targets = batch['labels']['price'].to(config.device, dtype=torch.float32)

            # last position only (causal model): the forecast from the window's last bar
            out_prices = model(inputs, freqs_cis=freqs_cis, **batch_model_kwargs(batch, config.device))

            if out_prices.ndim == 3 and out_prices.shape[-1] == 1:
                out_prices = out_prices.squeeze(-1)
            elif out_prices.ndim == 1:
                out_prices = out_prices.unsqueeze(-1)

            scale = batch.get('target_scale') if isinstance(batch, dict) else None
            if scale is not None:
                out_prices = out_prices * scale.to(out_prices.device, dtype=out_prices.dtype)
            out_prices = torch.exp(out_prices)  # log return -> price ratio

            if targets.ndim == 3 and targets.shape[-1] == 1:
                targets = targets.squeeze(-1)
            elif targets.ndim == 1:
                targets = targets.unsqueeze(-1)

            pred_chunks.append(out_prices.detach().cpu().numpy().astype(np.float64))
            target_chunks.append(targets.detach().cpu().numpy().astype(np.float64))

    if not pred_chunks:
        raise ValueError("Dataloader yielded no batches")

    return np.concatenate(pred_chunks, axis=0), np.concatenate(target_chunks, axis=0)


def compute_skill_score(mse_model: float, mse_baseline: float) -> float | None:
    """Compute skill score = 1 - MSE_model / MSE_baseline (JSON-safe when baseline MSE == 0)."""
    if mse_baseline == 0.0:
        return 0.0 if mse_model == 0.0 else None
    return float(1.0 - (mse_model / mse_baseline))


def compute_metrics(
    preds,
    targets,
    offsets: Sequence[int],
    error_threshold: float = 0.02,
    train_targets=None,
) -> dict:
    """Compute per-offset and aggregate metrics, naive baselines, skill scores, and directional accuracy.

    ``preds`` and ``targets`` are normalized future price ratios ``P_{t+k} / P_t`` of shape
    ``(N, H)`` where column ``k - 1`` corresponds to offset ``k``.
    """
    if isinstance(preds, torch.Tensor):
        preds = preds.detach().cpu().numpy()
    if isinstance(targets, torch.Tensor):
        targets = targets.detach().cpu().numpy()

    preds_arr = _ensure_2d(preds)
    targets_arr = _ensure_2d(targets)
    if preds_arr.shape != targets_arr.shape:
        raise ValueError(f"preds shape {preds_arr.shape} != targets shape {targets_arr.shape}")
    if preds_arr.shape[0] == 0:
        raise ValueError("Cannot compute metrics on empty predictions")

    offset_list = [int(k) for k in offsets]
    if not offset_list:
        raise ValueError("offsets must be non-empty")
    max_col = preds_arr.shape[1]
    for k in offset_list:
        if k < 1 or k > max_col:
            raise ValueError(f"offset {k} out of range for predictions with {max_col} horizons")

    if train_targets is not None:
        if isinstance(train_targets, torch.Tensor):
            train_targets = train_targets.detach().cpu().numpy()
        train_arr = _ensure_2d(train_targets)
        if train_arr.shape[1] < max_col:
            raise ValueError(
                f"train_targets has {train_arr.shape[1]} horizons, need at least {max_col}"
            )
        drift_ratios = np.mean(train_arr[:, :max_col], axis=0)
        drift_source = 'train_mean'
    else:
        drift_ratios = np.mean(targets_arr, axis=0)
        drift_source = 'eval_mean'

    per_offset: dict[str, dict] = {}
    persist_per_offset: dict[str, dict] = {}
    drift_per_offset: dict[str, dict] = {}
    dir_baseline_per_offset: dict[str, dict] = {}

    for k in offset_list:
        col = k - 1
        p = preds_arr[:, col]
        t = targets_arr[:, col]

        mse = float(np.mean((p - t) ** 2))
        mae = float(np.mean(np.abs(p - t)))
        rmse = float(math.sqrt(mse))

        err_ratio = np.abs(p - t) / (t + 1e-6)
        threshold_acc = float(np.mean(err_ratio < error_threshold))

        actual_up = t > 1.0
        pred_up = p > 1.0
        dir_acc = float(np.mean(actual_up == pred_up))
        always_up_acc = float(np.mean(actual_up))
        majority_acc = float(max(always_up_acc, 1.0 - always_up_acc))

        # Naive persistence baseline: future close == last close -> ratio == 1.0
        p_mse = float(np.mean((1.0 - t) ** 2))
        p_mae = float(np.mean(np.abs(1.0 - t)))
        p_skill = compute_skill_score(mse, p_mse)

        # Drift / mean-return baseline: constant mean ratio from train (or eval reference)
        d_ratio = float(drift_ratios[col])
        d_mse = float(np.mean((d_ratio - t) ** 2))
        d_mae = float(np.mean(np.abs(d_ratio - t)))
        d_skill = compute_skill_score(mse, d_mse)

        key = str(k)
        per_offset[key] = {
            'mse': mse,
            'mae': mae,
            'rmse': rmse,
            'threshold_accuracy': threshold_acc,
            'directional_accuracy': dir_acc,
            'always_up_accuracy': always_up_acc,
            'majority_class_accuracy': majority_acc,
            'persistence_mse': p_mse,
            'persistence_mae': p_mae,
            'persistence_skill_score': p_skill,
            'drift_mse': d_mse,
            'drift_mae': d_mae,
            'drift_skill_score': d_skill,
        }
        persist_per_offset[key] = {
            'mse': p_mse,
            'mae': p_mae,
            'skill_score': p_skill,
        }
        drift_per_offset[key] = {
            'mse': d_mse,
            'mae': d_mae,
            'skill_score': d_skill,
            'predicted_ratio': d_ratio,
        }
        dir_baseline_per_offset[key] = {
            'always_up_accuracy': always_up_acc,
            'majority_class_accuracy': majority_acc,
        }

    # Aggregate over the configured offsets (and all horizons for parity with F.mse_loss)
    cols = [k - 1 for k in offset_list]
    p_sel = preds_arr[:, cols]
    t_sel = targets_arr[:, cols]

    agg_mse = float(np.mean((p_sel - t_sel) ** 2))
    agg_mae = float(np.mean(np.abs(p_sel - t_sel)))
    agg_rmse = float(math.sqrt(agg_mse))
    all_horizons_mse = float(np.mean((preds_arr - targets_arr) ** 2))

    agg_err_ratio = np.abs(p_sel - t_sel) / (t_sel + 1e-6)
    agg_threshold_acc = float(np.mean(agg_err_ratio < error_threshold))

    agg_actual_up = t_sel > 1.0
    agg_pred_up = p_sel > 1.0
    agg_dir_acc = float(np.mean(agg_actual_up == agg_pred_up))
    agg_always_up_acc = float(np.mean(agg_actual_up))
    agg_majority_acc = float(
        np.mean([per_offset[str(k)]['majority_class_accuracy'] for k in offset_list])
    )

    agg_p_mse = float(np.mean((1.0 - t_sel) ** 2))
    agg_p_mae = float(np.mean(np.abs(1.0 - t_sel)))
    agg_p_skill = compute_skill_score(agg_mse, agg_p_mse)

    drift_sel = drift_ratios[cols][None, :]
    agg_d_mse = float(np.mean((drift_sel - t_sel) ** 2))
    agg_d_mae = float(np.mean(np.abs(drift_sel - t_sel)))
    agg_d_skill = compute_skill_score(agg_mse, agg_d_mse)

    return {
        'n_samples': int(targets_arr.shape[0]),
        'offsets': offset_list,
        'aggregate': {
            'mse': agg_mse,
            'mae': agg_mae,
            'rmse': agg_rmse,
            'all_horizons_mse': all_horizons_mse,
            'threshold_accuracy': agg_threshold_acc,
            'directional_accuracy': agg_dir_acc,
            'always_up_accuracy': agg_always_up_acc,
            'majority_class_accuracy': agg_majority_acc,
            'persistence_skill_score': agg_p_skill,
            'drift_skill_score': agg_d_skill,
        },
        'per_offset': per_offset,
        'baselines': {
            'persistence': {
                'aggregate': {
                    'mse': agg_p_mse,
                    'mae': agg_p_mae,
                    'skill_score': agg_p_skill,
                },
                'per_offset': persist_per_offset,
            },
            'drift': {
                'source': drift_source,
                'aggregate': {
                    'mse': agg_d_mse,
                    'mae': agg_d_mae,
                    'skill_score': agg_d_skill,
                },
                'per_offset': drift_per_offset,
            },
            'directional': {
                'aggregate': {
                    'always_up_accuracy': agg_always_up_acc,
                    'majority_class_accuracy': agg_majority_acc,
                },
                'per_offset': dir_baseline_per_offset,
            },
        },
    }


def evaluate_model(
    model: torch.nn.Module,
    dataloader: Iterable,
    config: ModelConfig,
    freqs_cis: torch.Tensor | None = None,
    train_targets=None,
) -> dict:
    """Evaluate a model on a dataloader and return full per-offset, aggregate, and baseline metrics."""
    preds, targets = collect_predictions(model, dataloader, config, freqs_cis=freqs_cis)
    return compute_metrics(
        preds=preds,
        targets=targets,
        offsets=config.future_offset,
        error_threshold=config.error_threshold,
        train_targets=train_targets,
    )


def evaluate_checkpoint(
    checkpoint_path: str,
    dataloader: Iterable,
    config: ModelConfig,
    train_targets=None,
    split_name: str = 'test',
    split_mode: str | None = None,
    log_path: str | os.PathLike | None = None,
    extra: dict | None = None,
) -> dict:
    """Load a saved checkpoint and evaluate it on dataloader, optionally appending to JSONL log."""
    from model.checkpoint import load_weights_into

    model = TransformerModel(config).to(config.device)
    model = load_weights_into(model, checkpoint_path, config)
    metrics = evaluate_model(model, dataloader, config, train_targets=train_targets)

    if log_path:
        append_run_log(
            log_path=log_path,
            metrics=metrics,
            config=config,
            split_mode=split_mode or config.split_mode,
            split_name=split_name,
            checkpoint=str(checkpoint_path),
            extra=extra,
        )
    return metrics


def get_git_commit(cwd: str | None = None) -> str:
    """Return current git HEAD commit hash, or 'unknown' if unavailable."""
    try:
        out = subprocess.check_output(
            ['git', 'rev-parse', 'HEAD'],
            cwd=cwd or ROOT,
            stderr=subprocess.DEVNULL,
            timeout=5,
        )
        return out.decode('utf-8').strip()
    except Exception:
        return 'unknown'


def _json_safe(value):
    if isinstance(value, (tuple, list)):
        return [_json_safe(v) for v in value]
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (np.floating, float)):
        v = float(value)
        return v if math.isfinite(v) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, os.PathLike):
        return os.fspath(value)
    return value


def serialize_config(config: ModelConfig) -> dict:
    """Serialize all ModelConfig fields (including derived fields) to a JSON-safe dict."""
    data = dataclasses.asdict(config)
    data['all_cols'] = list(config.all_cols)
    data['raw_cols'] = list(config.raw_cols)
    data['dim_head'] = int(config.dim_head)
    return _json_safe(data)


def build_run_record(
    metrics: dict,
    config: ModelConfig,
    split_mode: str | None = None,
    split_name: str = 'test',
    checkpoint: str | None = None,
    extra: dict | None = None,
    git_commit: str | None = None,
) -> dict:
    """Construct a structured evaluation record ready for JSONL serialization."""
    record = {
        'timestamp': datetime.now(timezone.utc).isoformat(),
        'git_commit': git_commit if git_commit is not None else get_git_commit(),
        'seed': config.seed,
        'split_mode': split_mode or config.split_mode,
        'split_name': split_name,
        'checkpoint': checkpoint,
        'n_samples': metrics['n_samples'],
        'offsets': metrics['offsets'],
        'config': serialize_config(config),
        'aggregate': metrics['aggregate'],
        'per_offset': metrics['per_offset'],
        'baselines': metrics['baselines'],
    }
    if extra:
        record['extra'] = _json_safe(extra)
    return _json_safe(record)


def append_run_log(
    log_path: str | os.PathLike,
    metrics: dict,
    config: ModelConfig,
    split_mode: str | None = None,
    split_name: str = 'test',
    checkpoint: str | None = None,
    extra: dict | None = None,
    git_commit: str | None = None,
) -> dict:
    """Append one structured JSON line to ``log_path`` and return the written record."""
    record = build_run_record(
        metrics=metrics,
        config=config,
        split_mode=split_mode,
        split_name=split_name,
        checkpoint=checkpoint,
        extra=extra,
        git_commit=git_commit,
    )
    path_str = os.fspath(log_path)
    parent = os.path.dirname(path_str)
    if parent:
        os.makedirs(parent, exist_ok=True)
    line = json.dumps(record, allow_nan=False)
    with open(path_str, 'a', encoding='utf-8') as f:
        f.write(line + '\n')
    return record


def _mean_std(values: list) -> dict | None:
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if not vals:
        return None
    arr = np.asarray(vals, dtype=np.float64)
    return {'mean': float(arr.mean()), 'std': float(arr.std(ddof=0)), 'n': int(arr.size)}


def aggregate_run_metrics(metrics_list: Sequence[dict]) -> dict:
    """Mean/std (population std, ddof=0) of every numeric ``aggregate`` and ``per_offset`` metric
    across runs (seeds and/or walk-forward folds) of ``compute_metrics`` results.

    Returns ``{'n_runs', 'aggregate': {metric: {'mean','std','n'}}, 'per_offset': {k: {metric: ...}}}``.
    Metrics that are ``None`` (e.g. undefined skill score) in some runs are averaged over the rest.
    """
    if not metrics_list:
        raise ValueError("metrics_list must not be empty")
    first = metrics_list[0]
    agg = {}
    for name, value in first['aggregate'].items():
        if isinstance(value, (int, float)) or value is None:
            agg[name] = _mean_std([m['aggregate'].get(name) for m in metrics_list])
    per_offset = {}
    for k, row in first['per_offset'].items():
        per_offset[k] = {}
        for name, value in row.items():
            if isinstance(value, (int, float)) or value is None:
                per_offset[k][name] = _mean_std([m['per_offset'][k].get(name) for m in metrics_list])
    return {'n_runs': len(metrics_list), 'aggregate': agg, 'per_offset': per_offset}


def append_aggregate_log(
    log_path: str | os.PathLike,
    summary: dict,
    config: ModelConfig,
    runs: Sequence[dict],
    split_mode: str | None = None,
    split_name: str = 'test',
    checkpoint: str | None = None,
    git_commit: str | None = None,
) -> dict:
    """Append one ``record_type='multi_run_summary'`` JSON line (mean/std across seeds/folds)."""
    record = {
        'record_type': 'multi_run_summary',
        'timestamp': datetime.now(timezone.utc).isoformat(),
        'git_commit': git_commit if git_commit is not None else get_git_commit(),
        'split_mode': split_mode or config.split_mode,
        'split_name': split_name,
        'checkpoint': checkpoint,
        'n_runs': summary['n_runs'],
        'runs': list(runs),  # [{'seed', 'fold', 'best_epoch', 'best_val_loss', ...}]
        'config': serialize_config(config),
        'aggregate': summary['aggregate'],
        'per_offset': summary['per_offset'],
    }
    record = _json_safe(record)
    path_str = os.fspath(log_path)
    parent = os.path.dirname(path_str)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(path_str, 'a', encoding='utf-8') as f:
        f.write(json.dumps(record, allow_nan=False) + '\n')
    return record


def _fmt_skill(value: float | None) -> str:
    return '   N/A' if value is None else f'{value:+6.3f}'


def format_eval_summary(metrics: dict, title: str = 'Evaluation') -> str:
    """Format per-offset and aggregate metrics into a readable text table."""
    lines = [
        f"=== {title} (n={metrics['n_samples']}) ===",
        f"{'Offset':>6} | {'MSE':>10} | {'PersistMSE':>10} | {'Skill(P)':>8} | {'Skill(D)':>8} | {'MAE':>8} | {'DirAcc':>7} | {'UpBase':>7} | {'MajBase':>7}",
        "-" * 92,
    ]
    for k in metrics['offsets']:
        m = metrics['per_offset'][str(k)]
        lines.append(
            f"{k:>5}h | {m['mse']:>10.6f} | {m['persistence_mse']:>10.6f} | "
            f"{_fmt_skill(m['persistence_skill_score']):>8} | {_fmt_skill(m['drift_skill_score']):>8} | "
            f"{m['mae']:>8.5f} | {m['directional_accuracy']*100:>6.2f}% | "
            f"{m['always_up_accuracy']*100:>6.2f}% | {m['majority_class_accuracy']*100:>6.2f}%"
        )
    agg = metrics['aggregate']
    p_agg = metrics['baselines']['persistence']['aggregate']
    lines.append("-" * 92)
    lines.append(
        f"{'AGG':>6} | {agg['mse']:>10.6f} | {p_agg['mse']:>10.6f} | "
        f"{_fmt_skill(agg['persistence_skill_score']):>8} | {_fmt_skill(agg['drift_skill_score']):>8} | "
        f"{agg['mae']:>8.5f} | {agg['directional_accuracy']*100:>6.2f}% | "
        f"{agg['always_up_accuracy']*100:>6.2f}% | {agg['majority_class_accuracy']*100:>6.2f}%"
    )
    return '\n'.join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description='Standalone evaluation for a saved Transformer checkpoint.')
    parser.add_argument('--checkpoint', required=True, help='Path to saved .pth checkpoint')
    parser.add_argument(
        '--data',
        nargs='+',
        required=True,
        help='CSV file path(s): 1+ symbol CSVs for chronological mode, or 3 CSVs (train val test) for cross_symbol',
    )
    parser.add_argument(
        '--split-mode',
        choices=['chronological', 'cross_symbol'],
        default='chronological',
        help='Data split mode (default: chronological)',
    )
    parser.add_argument(
        '--split',
        choices=['val', 'test'],
        default='test',
        help='Which split to evaluate (default: test)',
    )
    parser.add_argument(
        '--log-path',
        default='runs/metrics.jsonl',
        help='Path to JSONL metrics log file (pass empty string to disable)',
    )
    args = parser.parse_args(argv)

    from model.checkpoint import load_checkpoint
    from model.train import load_data

    # Config (feature list, window, offsets) and the train-fitted scaler come from the checkpoint;
    # the scaler is reused as-is (never refitted on the evaluation data).
    _, config, preprocessor = load_checkpoint(args.checkpoint)
    config.split_mode = args.split_mode
    train_dl, val_dl, test_dl = load_data(
        args.data, config, split_mode=args.split_mode, preprocessor=preprocessor
    )
    eval_dl = val_dl if args.split == 'val' else test_dl
    train_targets = extract_targets(train_dl)

    metrics = evaluate_checkpoint(
        checkpoint_path=args.checkpoint,
        dataloader=eval_dl,
        config=config,
        train_targets=train_targets,
        split_name=args.split,
        split_mode=args.split_mode,
        log_path=args.log_path or None,
        extra={'data_paths': list(args.data)},
    )
    print(format_eval_summary(metrics, title=f"{args.split.upper()} ({args.split_mode})"))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

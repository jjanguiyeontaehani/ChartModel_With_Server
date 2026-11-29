import copy
import dataclasses
import os
import time
import math
import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import ConcatDataset, Dataset, DataLoader
from functools import partial
from torch.optim.lr_scheduler import LambdaLR, ReduceLROnPlateau
from torch.utils.tensorboard import SummaryWriter

from model.config.config import ModelConfig, load_config
from data.features import (
    FeaturePreprocessor, calendar_features, dense_log_return_targets, log_return_targets,
    log_returns_to_ratios, symbol_from_path, symbol_index,
)
from data.preprocess import preprocessData, preprocess_chronological
from model.checkpoint import save_checkpoint
from model.evaluate import (
    aggregate_run_metrics,
    append_aggregate_log,
    append_run_log,
    batch_model_kwargs,
    collect_predictions,
    compute_metrics,
    extract_targets,
    format_eval_summary,
)
from model.transformer import RMSNorm, TransformerModel, precompute_freqs_cis

_USE_CONFIG_LOG_PATH = object()

def collate_fn_global(batch, config):
    x, y_norm, y_ratio, target_scale, symbol, calendar, dense_t, dense_m = zip(*batch)

    return {
        'input': torch.stack(x),
        # (B,) symbol vocab index (0 = UNK) and (B, W, 3) calendar features (hour, dow, log gap)
        'symbol': torch.stack(symbol),
        'calendar': torch.stack(calendar),
        'labels': {
            # training target: log(close_{t+k}/close_t) / train_std_k  (k = 1..max(future_offset))
            'target': torch.stack(y_norm),
            # true future price ratio close_{t+k}/close_t, used by evaluation metrics/baselines
            'price': torch.stack(y_ratio),
            # dense loss: the same normalized targets at every token end (B, tokens, H) + validity mask
            'dense_target': torch.stack(dense_t),
            'dense_mask': torch.stack(dense_m),
        },
        # per-horizon train std; collect_predictions uses it to turn outputs back into log returns
        'target_scale': target_scale[0],
    }


class PreprocessedDataset(Dataset):
    """Windows over one symbol/split array ``[Date, *feature_cols, close]`` (unscaled features).

    Features are scaled with the train-fitted ``preprocessor``; targets are log returns normalized
    by the preprocessor's per-horizon train std. Sample ``s`` uses rows ``[s, s + window_size)``
    and targets ``log(close[t+k] / close[t])`` with ``t = s + window_size - 1``.

    Dense targets: per-row normalized targets ``dense_targets_norm[r]`` (+ ``dense_valid[r]``, False
    when ``r + k`` is past the end of THIS split array) are precomputed once; a sample's dense targets
    are the rows at its token ends (``s + token_ends``). The last token end is ``t``, so the last
    dense target equals the classic target. ``symbol`` (e.g. ``'AAPL'``) is mapped through
    ``config.symbol_vocab`` (unknown -> UNK 0); calendar features come from the Date column.
    """

    def __init__(self, path, config, preprocessor: FeaturePreprocessor, symbol: str | None = None):
        self.config = config
        self.window_size = config.window_size
        self.horizon = int(max(config.future_offset))
        preprocessor.check_config(config)
        self.preprocessor = preprocessor
        if isinstance(path, np.ndarray):
            self.path = None
            arr = np.asarray(path, dtype=np.float64)
        else:
            self.path = path
            arr = np.load(path)

        n_feat = len(config.feature_cols)
        if arr.ndim != 2 or arr.shape[1] != n_feat + 2:
            raise ValueError(
                f"Expected array with {n_feat + 2} columns [Date, *features, close], got {arr.shape}"
            )
        self.index = pd.to_datetime(arr[:, 0], unit='s')
        self.features = preprocessor.transform_features(arr[:, 1:1 + n_feat])
        self.close = arr[:, -1]
        self.log_returns = log_return_targets(self.close, self.window_size, self.horizon)
        self.targets_norm = preprocessor.normalize_targets(self.log_returns)
        self.ratios = log_returns_to_ratios(self.log_returns).astype(np.float32)
        self.target_scale = torch.tensor(preprocessor.target_std, dtype=torch.float32)

        self.symbol = symbol
        self.symbol_idx = symbol_index(symbol, getattr(config, 'symbol_vocab', None))
        self.calendar = calendar_features(arr[:, 0], getattr(config, 'calendar_timezone', 'America/New_York'))
        dense_lr, self.dense_valid = dense_log_return_targets(self.close, self.horizon)
        self.dense_targets_norm = preprocessor.normalize_targets(dense_lr)
        patch = int(getattr(config, 'patch_len', 1))
        self.token_ends = np.arange(patch - 1, self.window_size, patch)

    def __len__(self):
        return len(self.log_returns)

    def __getitem__(self, idx):
        x = torch.from_numpy(self.features[idx:idx + self.window_size])
        rows = idx + self.token_ends
        return (
            x,
            torch.from_numpy(self.targets_norm[idx]),
            torch.from_numpy(self.ratios[idx]),
            self.target_scale,
            torch.tensor(self.symbol_idx, dtype=torch.long),
            torch.from_numpy(self.calendar[idx:idx + self.window_size]),
            torch.from_numpy(self.dense_targets_norm[rows]),
            torch.from_numpy(self.dense_valid[rows]),
        )


def default_symbols(paths) -> list:
    """One symbol per data path from its file name (``symbol_from_path``); None for a None path."""
    return [symbol_from_path(p) if p else None for p in paths]


def training_symbol_vocab(paths, symbols=None, pre_split: bool = False, split_mode=None) -> list:
    """Symbol vocab = sorted symbols that contribute TRAINING rows (cross_symbol / pre_split: the
    first path only, so a held-out test symbol stays UNK)."""
    symbols = default_symbols(paths) if symbols is None else list(symbols)
    if pre_split or split_mode == 'cross_symbol':
        symbols = symbols[:1]
    return sorted({str(s) for s in symbols if s})


def get_preprocessor(dataloader) -> FeaturePreprocessor:
    """Return the train-fitted preprocessor attached to a dataloader built by ``load_data``."""
    prep = getattr(dataloader, 'preprocessor', None)
    if prep is None:
        ds = dataloader.dataset
        ds = ds.datasets[0] if isinstance(ds, ConcatDataset) else ds
        prep = ds.preprocessor
    return prep


class DeviceBatchLoader:
    """DataLoader replacement for small in-memory data: everything lives on ``config.device``.

    Per-symbol scaled features, normalized targets and price ratios are concatenated into device
    tensors once; a batch gathers its ``(B, window_size, F)`` windows with one index operation
    (``features[start + arange(W)]``), so there is no per-sample Python work, no collate and no
    host->device copy per step. Yields the same batch dict as ``collate_fn_global``. ``.dataset``
    keeps the original (Concat)Dataset for introspection.
    """

    def __init__(self, dataset, config, shuffle: bool):
        self.dataset = dataset
        self.batch_size = int(config.batch_size)
        self.shuffle = bool(shuffle)
        self.device = torch.device(config.device)
        parts = list(dataset.datasets) if isinstance(dataset, ConcatDataset) else [dataset]
        window = int(config.window_size)

        def f32(a):
            return torch.from_numpy(np.ascontiguousarray(a, dtype=np.float32))

        feats, starts, targets, ratios, cals, symbols, dense_t, dense_m = [], [], [], [], [], [], [], []
        row_offset = 0
        for ds in parts:
            feats.append(f32(ds.features))
            starts.append(torch.arange(len(ds), dtype=torch.long) + row_offset)
            targets.append(f32(ds.targets_norm))
            ratios.append(f32(ds.ratios))
            cals.append(f32(ds.calendar))
            symbols.append(torch.full((len(ds),), int(ds.symbol_idx), dtype=torch.long))
            # per-row dense targets; validity is per series (split array), never across parts
            dense_t.append(f32(ds.dense_targets_norm))
            dense_m.append(torch.from_numpy(np.ascontiguousarray(ds.dense_valid, dtype=bool)))
            row_offset += ds.features.shape[0]

        self.features = torch.cat(feats).to(self.device)
        self.starts = torch.cat(starts).to(self.device)
        self.targets = torch.cat(targets).to(self.device)
        self.ratios = torch.cat(ratios).to(self.device)
        self.calendar = torch.cat(cals).to(self.device)
        self.symbols = torch.cat(symbols).to(self.device)
        self.dense_targets = torch.cat(dense_t).to(self.device)
        self.dense_valid = torch.cat(dense_m).to(self.device)
        self.target_scale = parts[0].target_scale.to(self.device)
        self.window_offsets = torch.arange(window, device=self.device)
        self.token_ends = torch.as_tensor(parts[0].token_ends, dtype=torch.long, device=self.device)

    def __len__(self):
        return math.ceil(len(self.starts) / self.batch_size)

    def __iter__(self):
        n = len(self.starts)
        if self.shuffle:
            order = torch.randperm(n, device=self.device)
        else:
            order = torch.arange(n, device=self.device)
        for i in range(0, n, self.batch_size):
            idx = order[i:i + self.batch_size]
            start = self.starts[idx].unsqueeze(1)
            rows = start + self.window_offsets  # (B, W)
            dense_rows = start + self.token_ends  # (B, tokens)
            yield {
                'input': self.features[rows],
                'symbol': self.symbols[idx],
                'calendar': self.calendar[rows],
                'labels': {
                    'target': self.targets[idx], 'price': self.ratios[idx],
                    'dense_target': self.dense_targets[dense_rows], 'dense_mask': self.dense_valid[dense_rows],
                },
                'target_scale': self.target_scale,
            }


def _make_loader(dataset, config, collator, train: bool):
    # Windows are independent samples, so only training batches are shuffled; validation/test
    # stay in chronological order (prediction order == target order for evaluation/logging).
    if config.preload_to_device:
        return DeviceBatchLoader(dataset, config, shuffle=train)
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=train,
        collate_fn=collator,
        pin_memory=config.device != 'cpu',
    )


def load_data(paths, config, split_mode=None, pre_split=False, preprocessed_dir='data/preprocessed',
              preprocessor: FeaturePreprocessor | None = None, fold: int | None = None,
              n_folds: int | None = None, symbols: list | None = None):
    """Build (train_dl, valid_dl, test_dl) for chronological or cross-symbol evaluation.

    - ``split_mode='chronological'`` (default): features are built per symbol CSV (warm-up rows
      dropped), then each symbol is split chronologically by time with a purge/embargo gap of at
      least ``max(config.future_offset)`` bars, and per-symbol datasets are combined via
      ``ConcatDataset`` so no window straddles symbols or splits.
    - ``split_mode='cross_symbol'``: legacy cross-symbol generalization mode expecting 3 CSV
      paths ``[train_path, valid_path, test_path]``.
    - ``pre_split=True``: treats 3 CSV paths as already-split train/valid/test files (each file
      loses its own warm-up rows).
    - ``fold``/``n_folds`` (chronological only): expanding walk-forward fold, see
      ``model.evaluate.walk_forward_prefix_len``. ``n_folds`` defaults to ``config.walk_forward_folds``.

    The ``FeaturePreprocessor`` (feature z-score + per-horizon target std) is fitted on the train
    split arrays only, unless an already-fitted ``preprocessor`` (e.g. from a checkpoint) is given,
    in which case it is reused as-is. It is attached to every returned loader as ``.preprocessor``.
    Loaders are ``DeviceBatchLoader`` when ``config.preload_to_device`` (default), else DataLoader.

    ``symbols``: one symbol name per path (default: ``symbol_from_path``, i.e. the file name prefix
    ``AAPL_1h_....csv`` -> ``AAPL``); mapped through ``config.symbol_vocab`` (unknown -> UNK).
    """
    mode = split_mode or config.split_mode
    if mode not in ('chronological', 'cross_symbol'):
        raise ValueError(f"Unsupported split_mode={mode!r}; expected 'chronological' or 'cross_symbol'")
    n_folds = int(config.walk_forward_folds if n_folds is None else n_folds)

    collator = partial(collate_fn_global, config=config)
    symbols = default_symbols(paths) if symbols is None else list(symbols)
    if len(symbols) != len(paths):
        raise ValueError(f"Expected one symbol per path ({len(paths)}), got {len(symbols)}")

    if pre_split or mode == 'cross_symbol':
        if len(paths) != 3:
            raise ValueError(
                f"Expected 3 paths [train, valid, test] when pre_split={pre_split} or "
                f"split_mode={mode!r}, got {len(paths)}"
            )
        if fold is not None and n_folds > 1:
            raise ValueError("walk-forward folds require split_mode='chronological' without pre_split")
        npy_paths = preprocessData(paths, config, preprocessed_dir=preprocessed_dir)
        split_arrays = [[np.load(p)] for p in npy_paths]
        split_symbols = [[sym] for sym in symbols]
    else:
        if not paths:
            raise ValueError("paths must contain at least one symbol CSV in chronological split mode")
        sym_npy_tuples = preprocess_chronological(
            paths, config, preprocessed_dir=preprocessed_dir, fold=fold, n_folds=n_folds,
        )
        split_arrays = [[np.load(sym[i]) for sym in sym_npy_tuples] for i in range(3)]
        split_symbols = [symbols] * 3

    if preprocessor is None:
        preprocessor = FeaturePreprocessor.fit(split_arrays[0], config)  # train split rows only

    dataloaders = []
    for split_idx, arrays in enumerate(split_arrays):
        datasets = [PreprocessedDataset(arr, config, preprocessor, symbol=sym)
                    for arr, sym in zip(arrays, split_symbols[split_idx])]
        combined = datasets[0] if len(datasets) == 1 else ConcatDataset(datasets)
        dl = _make_loader(combined, config, collator, train=(split_idx == 0))
        dl.preprocessor = preprocessor
        dataloaders.append(dl)

    train_dl, valid_dl, test_dl = dataloaders
    return train_dl, valid_dl, test_dl


# ---------------------------------------------------------------------------------------------
# Optimizer / LR schedule
# ---------------------------------------------------------------------------------------------
_NO_DECAY_MODULES = (nn.Embedding, nn.LayerNorm, RMSNorm)


def param_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    """AdamW groups: weight matrices decay; biases, norm weights and embedding tables do not.

    The Conv1d input projection is a weight matrix (ndim 3) and decays like the Linear layers;
    the symbol / hour / day-of-week ``nn.Embedding`` tables are excluded.
    """
    decay, no_decay = [], []
    for _, module in model.named_modules():
        for p_name, p in module.named_parameters(recurse=False):
            if not p.requires_grad:
                continue
            if isinstance(module, _NO_DECAY_MODULES) or p_name == 'bias' or p.ndim < 2:
                no_decay.append(p)
            else:
                decay.append(p)
    return [
        {'params': decay, 'weight_decay': float(weight_decay), 'group': 'decay'},
        {'params': no_decay, 'weight_decay': 0.0, 'group': 'no_decay'},
    ]


def build_optimizer(model: nn.Module, config) -> optim.AdamW:
    return optim.AdamW(param_groups(model, config.weight_decay), lr=config.learning_rate,
                       betas=(0.9, 0.98), eps=1e-8)


def warmup_cosine_factor(step: int, total_steps: int, warmup_steps: int, min_ratio: float) -> float:
    """LR multiplier at optimizer step ``step`` (0-based): linear warmup to 1, then cosine to ``min_ratio``."""
    if warmup_steps > 0 and step < warmup_steps:
        return (step + 1) / warmup_steps
    decay_steps = max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, (step - warmup_steps) / decay_steps))
    return min_ratio + (1.0 - min_ratio) * 0.5 * (1.0 + math.cos(math.pi * progress))


def build_lr_scheduler(optimizer, config, steps_per_epoch: int):
    """Returns ``(scheduler, kind)``; ``kind='step'`` is stepped per optimizer step, ``'val'`` per epoch
    with the validation objective, ``None`` means constant lr."""
    if config.lr_schedule == 'constant':
        return None, None
    if config.lr_schedule == 'plateau':
        sched = ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=3,
                                  min_lr=config.min_learning_rate)
        return sched, 'val'
    total_steps = max(1, int(config.epoch) * int(steps_per_epoch))
    warmup_steps = int(round(config.warmup_ratio * total_steps))
    min_ratio = min(1.0, float(config.min_learning_rate) / float(config.learning_rate))
    sched = LambdaLR(optimizer, partial(warmup_cosine_factor, total_steps=total_steps,
                                        warmup_steps=warmup_steps, min_ratio=min_ratio))
    return sched, 'step'


# ---------------------------------------------------------------------------------------------
# Train / validate
# ---------------------------------------------------------------------------------------------
def _autocast(config):
    device_type = torch.device(config.device).type
    return torch.autocast(device_type=device_type, dtype=torch.bfloat16, enabled=bool(config.amp))


def dense_position_weights(config, window_size: int, patch_len: int = 1, device=None) -> torch.Tensor:
    """(tokens,) loss weight per token: 0 for tokens ending before ``min_context`` bars of context
    (the last token is always kept), then 1 (``'uniform'``) or proportional to context (``'linear'``)."""
    ends = torch.arange(patch_len - 1, window_size, patch_len, device=device)
    context = (ends + 1).float()
    w = torch.ones_like(context) if config.dense_weighting == 'uniform' else context / context[-1]
    keep = context >= min(float(config.min_context), float(context[-1]))
    return w * keep


def dense_mse_loss(out_all, dense_target, dense_mask, position_weights) -> torch.Tensor:
    """Masked weighted mean of squared errors over (sample, token, horizon). ``dense_mask`` drops
    targets past the split end; ``position_weights`` drops / weights tokens (min_context)."""
    w = dense_mask.to(out_all.dtype) * position_weights.view(1, -1, 1).to(out_all.dtype)
    sq = (out_all - dense_target) ** 2
    return (sq * w).sum() / w.sum().clamp_min(1e-12)


def compute_loss(model, batch, freqs_cis, config, device):
    """Training loss: dense masked MSE over all positions (``config.dense_loss`` and the batch has
    dense targets), else last-position MSE (the evaluation objective)."""
    input = batch['input'].to(device, dtype=torch.float32, non_blocking=True)
    labels = batch['labels']
    kwargs = batch_model_kwargs(batch, device)
    dense = bool(getattr(config, 'dense_loss', False)) and 'dense_target' in labels
    with _autocast(config):
        out = model(input, freqs_cis=freqs_cis, return_all=dense, **kwargs)
    if dense:
        target = labels['dense_target'].to(device, dtype=torch.float32, non_blocking=True)
        mask = labels['dense_mask'].to(device, non_blocking=True)
        pw = dense_position_weights(config, input.size(1), int(getattr(config, 'patch_len', 1)), device=device)
        return dense_mse_loss(out.float(), target, mask, pw)
    targets = labels['target'].to(device, dtype=torch.float32, non_blocking=True)
    # Linear head predicts std-normalized log returns for horizons 1..max(offset); the loss is
    # computed in fp32 even under bf16 autocast.
    return F.mse_loss(out.float().reshape(-1), targets.reshape(-1), reduction='mean')


def train_one_epoch(model, train_dataloader, optimizer, freqs_cis, config, scheduler=None):
    """One pass with one optimizer step per batch (``scheduler.step()`` after each step if given).

    The loss is accumulated as a detached device tensor and read with ``.item()`` once per epoch
    (no per-step host sync). Returns the mean batch loss (dense loss when ``config.dense_loss``).
    """
    model.train()
    device = torch.device(config.device)
    total = torch.zeros((), device=device)
    batch_count = 0

    for batch in train_dataloader:
        # Attention is causal inside the model (no attention_mask needed): every sample is exactly
        # window_size long (no padding) and token t only sees bars <= t.
        optimizer.zero_grad(set_to_none=True)
        loss = compute_loss(model, batch, freqs_cis, config, device)

        loss.backward()
        if config.grad_clip and config.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=float(config.grad_clip))
        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        total += loss.detach()
        batch_count += 1

    return float(total.item()) / batch_count if batch_count else 0.0


def evaluate_objective(model, dataloader, freqs_cis, config) -> float:
    """Validation objective: LAST-position MSE of std-normalized log returns over all samples and
    horizons (sample-weighted, no dropout). With ``dense_loss`` the train loss also covers earlier
    positions, so train and val values are not directly comparable; selection uses this one.
    Used for best-checkpoint selection, early stopping and the 'plateau' scheduler."""
    model.eval()
    device = torch.device(config.device)
    sse = torch.zeros((), device=device, dtype=torch.float64)
    count = 0
    with torch.no_grad():
        for batch in dataloader:
            input = batch['input'].to(device, dtype=torch.float32, non_blocking=True)
            targets = batch['labels']['target'].to(device, dtype=torch.float32, non_blocking=True)
            with _autocast(config):
                out = model(input, freqs_cis=freqs_cis, **batch_model_kwargs(batch, device))
            sse += ((out.float() - targets.reshape(out.shape)) ** 2).sum(dtype=torch.float64)
            count += targets.numel()
    if count == 0:
        raise ValueError("Validation dataloader yielded no samples")
    return float(sse.item()) / count


def _legacy_metrics_from_arrays(preds: np.ndarray, targets: np.ndarray, error_threshold: float):
    running_loss = float(np.mean((preds - targets) ** 2))
    error_ratio = np.abs(preds - targets) / (targets + 1e-6)
    accuracies = (error_ratio < error_threshold).mean(axis=0) * 100.0
    error_ratios = error_ratio.mean(axis=0) * 100.0
    error_trends = ((preds - targets) / (targets + 1e-6)).mean(axis=0) * 100.0
    running_accuracy_ud = ((targets > 1.0) == (preds > 1.0)).mean(axis=0) * 100.0
    running_accuracy = float(accuracies.mean())
    return running_loss, running_accuracy, running_accuracy_ud, accuracies, error_ratios, error_trends


def train_model(
    model,
    train_dataloader,
    validation_dataloader,
    test_dataloader,
    config,
    writer=None,
    metrics_log_path=_USE_CONFIG_LOG_PATH,
    split_mode=None,
    checkpoint_path=None,
    save_best_checkpoint: bool = True,
    preprocessor: FeaturePreprocessor | None = None,
    log_extra: dict | None = None,
):
    """Train with best-validation tracking + early stopping, then evaluate test ONCE.

    * Validation objective each epoch = ``evaluate_objective`` (normalized log-return MSE, i.e. the
      training loss). The weights with the lowest value are kept (improvement must exceed
      ``early_stopping_min_delta``); training stops after ``early_stopping_patience`` epochs
      without improvement (0 = never stop early).
    * After training the best weights are restored into ``model``, the test split is evaluated
      exactly once, and - when ``checkpoint_path`` is given and ``save_best_checkpoint`` - the best
      model is saved there (self-describing v2 checkpoint).
    * Optimizer: AdamW with decay/no-decay groups; lr schedule per ``config.lr_schedule``.

    Returns ``(model, result)`` where ``result`` has ``test_metrics`` (``compute_metrics`` dict),
    ``best_epoch`` (1-based), ``best_val_loss``, ``epochs_run``, ``stopped_early``,
    ``train_loss_history``, ``val_loss_history``, ``lr_history`` and legacy ``test_accuracy``.
    """
    startTime = time.time()
    avg_loss = 0.0
    train_hist, val_hist, lr_hist = [], [], []

    effective_split_mode = split_mode or config.split_mode
    effective_log_path = (
        config.metrics_log_path if metrics_log_path is _USE_CONFIG_LOG_PATH else metrics_log_path
    )

    optimizer = build_optimizer(model, config)
    scheduler, sched_kind = build_lr_scheduler(optimizer, config, steps_per_epoch=len(train_dataloader))
    freqs_cis = precompute_freqs_cis(config.window_size, config.dim_head, device=config.device)

    best_val = math.inf
    best_epoch = 0
    best_state = None
    bad_epochs = 0
    stopped_early = False
    patience = int(config.early_stopping_patience)

    for epoch in range(config.epoch):
        epochStartTime = time.time()

        avg_loss = train_one_epoch(model, train_dataloader, optimizer, freqs_cis, config,
                                   scheduler=scheduler if sched_kind == 'step' else None)
        val_loss = evaluate_objective(model, validation_dataloader, freqs_cis, config)
        if sched_kind == 'val':
            scheduler.step(val_loss)
        lr_now = optimizer.param_groups[0]['lr']
        train_hist.append(avg_loss)
        val_hist.append(val_loss)
        lr_hist.append(lr_now)

        improved = math.isfinite(val_loss) and val_loss < best_val - float(config.early_stopping_min_delta)
        if improved:
            best_val, best_epoch, bad_epochs = val_loss, epoch + 1, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad_epochs += 1

        if writer:
            writer.add_scalar('Loss/train', avg_loss, epoch + 1)
            writer.add_scalar('Loss/validation', val_loss, epoch + 1)
            writer.add_scalar('Learning Rate', lr_now, epoch + 1)

        print(f"Epoch {epoch+1}/{config.epoch}: train {avg_loss:.6f}, val {val_loss:.6f}"
              f"{' *best*' if improved else ''}, lr {lr_now:.2e}, {time.time() - epochStartTime:.2f}s")

        if patience and bad_epochs >= patience:
            stopped_early = True
            print(f"Early stopping after epoch {epoch+1}: no val improvement for {patience} epochs "
                  f"(best epoch {best_epoch}, val {best_val:.6f})")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    elapsedTime = time.time() - startTime
    print(f"Training completed in {elapsedTime:.2f} seconds (best epoch {best_epoch}, val {best_val:.6f})")

    if checkpoint_path and save_best_checkpoint:
        save_checkpoint(checkpoint_path, model, config, preprocessor or get_preprocessor(train_dataloader))

    # Test: exactly one pass, with the best weights.
    train_targets = extract_targets(train_dataloader)
    test_preds, test_targets = collect_predictions(model, test_dataloader, config, freqs_cis=freqs_cis)
    test_metrics = compute_metrics(
        preds=test_preds,
        targets=test_targets,
        offsets=config.future_offset,
        error_threshold=config.error_threshold,
        train_targets=train_targets,
    )
    test_loss, test_accuracy, _, _, _, _ = _legacy_metrics_from_arrays(
        test_preds, test_targets, config.error_threshold)
    print(format_eval_summary(test_metrics, title=f"Test Evaluation ({effective_split_mode})"))

    if writer:
        step = best_epoch
        for k in test_metrics['offsets']:
            m = test_metrics['per_offset'][str(k)]
            writer.add_scalar(f'MSE/test_offset_{k}', m['mse'], step)
            writer.add_scalar(f'MAE/test_offset_{k}', m['mae'], step)
            writer.add_scalar(f'DirectionalAccuracy/test_offset_{k}', m['directional_accuracy'], step)
            if m['persistence_skill_score'] is not None:
                writer.add_scalar(f'SkillScore/persistence_offset_{k}', m['persistence_skill_score'], step)

    result = {
        'test_metrics': test_metrics,
        'best_epoch': best_epoch,
        'best_val_loss': best_val if math.isfinite(best_val) else None,
        'epochs_run': len(train_hist),
        'stopped_early': stopped_early,
        'train_loss_history': train_hist,
        'val_loss_history': val_hist,
        'lr_history': lr_hist,
        'test_accuracy': test_accuracy,  # legacy 2%-threshold accuracy (display only)
        'elapsed_seconds': elapsedTime,
    }

    if effective_log_path:
        extra = {
            'train_loss_last': float(avg_loss),
            'elapsed_seconds': float(elapsedTime),
            'best_epoch': best_epoch,
            'best_val_loss': result['best_val_loss'],
            'epochs_run': result['epochs_run'],
            'stopped_early': stopped_early,
        }
        extra.update(log_extra or {})
        append_run_log(
            log_path=effective_log_path,
            metrics=test_metrics,
            config=config,
            split_mode=effective_split_mode,
            split_name='test',
            checkpoint=checkpoint_path,
            extra=extra,
        )

    return model, result


def validate_model(model, dataloader, freqs_cis, config):
    """Legacy price-ratio metrics on a dataloader (not used for model selection)."""
    preds, targets = collect_predictions(model, dataloader, config, freqs_cis=freqs_cis)
    return _legacy_metrics_from_arrays(preds, targets, config.error_threshold)


def make_writer_factory(config, name: str):
    """``writer_factory(seed, fold)`` for ``fit``: TensorBoard logs in ``logs/seed_<seed>/<name>[/fold_<k>]``."""
    def writer_factory(seed, fold):
        suffix = f"/fold_{fold}" if int(config.walk_forward_folds) > 1 else ''
        return SummaryWriter(log_dir=f"logs/seed_{seed}/{name}{suffix}")
    return writer_factory


def set_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# ---------------------------------------------------------------------------------------------
# Multi-seed / walk-forward driver (shared by the CLI and the web app)
# ---------------------------------------------------------------------------------------------
def run_seeds(config) -> list:
    """Seeds for ``config.num_seeds`` runs: ``[seed]`` for one run, else ``seed, seed+1, ...``."""
    n = int(config.num_seeds)
    if n == 1:
        return [config.seed]
    base = int(config.seed or 0)
    return [base + i for i in range(n)]


def fit(
    paths,
    config,
    checkpoint_path=None,
    writer=None,
    pre_split: bool = False,
    split_mode=None,
    metrics_log_path=_USE_CONFIG_LOG_PATH,
    preprocessed_dir='data/preprocessed',
    writer_factory=None,
    symbols=None,
):
    """Full training entry point: ``walk_forward_folds`` x ``num_seeds`` runs of ``train_model``.

    Each run logs its own test record; with more than one run a ``multi_run_summary`` record with
    mean/std per metric (``model.evaluate.aggregate_run_metrics``) is appended too. The checkpoint
    written to ``checkpoint_path`` is the best-validation model of the LAST fold (newest data),
    choosing the seed with the lowest best validation objective. ``writer_factory(seed, fold)`` may
    return a TensorBoard writer per run (``writer`` is used for a single run).

    Returns a dict: ``runs`` (per-run summaries), ``summary`` (aggregate or None), ``selected``
    (the saved run's summary incl. ``test_metrics``) and ``checkpoint_path``.

    ``symbols`` (one per path, default from file names) feed the symbol embedding; when
    ``config.symbol_vocab`` is None it is set to the training symbols (saved in the checkpoint).
    """
    effective_split_mode = split_mode or ('chronological' if pre_split else config.split_mode)
    effective_log_path = (
        config.metrics_log_path if metrics_log_path is _USE_CONFIG_LOG_PATH else metrics_log_path
    )
    n_folds = int(config.walk_forward_folds)
    if n_folds > 1 and (pre_split or effective_split_mode != 'chronological'):
        raise ValueError("walk_forward_folds > 1 requires split_mode='chronological' without pre_split")
    if config.symbol_vocab is None:
        config = dataclasses.replace(config, symbol_vocab=training_symbol_vocab(
            paths, symbols, pre_split=pre_split, split_mode=effective_split_mode))
    seeds = run_seeds(config)
    multi = n_folds * len(seeds) > 1

    runs, metrics_list = [], []
    selected, selected_state, selected_prep = None, None, None
    for fold in range(n_folds):
        # Data (and the train-only scaler) depend on the fold only; seeds reuse the loaders.
        train_dl, valid_dl, test_dl = load_data(
            paths, config, split_mode=effective_split_mode, pre_split=pre_split,
            preprocessed_dir=preprocessed_dir, fold=fold if n_folds > 1 else None, n_folds=n_folds,
            symbols=symbols,
        )
        preprocessor = get_preprocessor(train_dl)
        for seed in seeds:
            run_cfg = dataclasses.replace(config, seed=seed) if seed != config.seed else config
            if seed or multi:
                set_seed(seed or 0)
            model = TransformerModel(run_cfg).to(run_cfg.device)
            run_writer = writer_factory(seed, fold) if writer_factory else (writer if not multi else None)
            model, result = train_model(
                model, train_dl, valid_dl, test_dl, run_cfg, run_writer,
                metrics_log_path=effective_log_path, split_mode=effective_split_mode,
                checkpoint_path=checkpoint_path, save_best_checkpoint=False,
                preprocessor=preprocessor,
                log_extra={'seed': seed, 'fold': fold, 'n_folds': n_folds} if multi else None,
            )
            if writer_factory and run_writer is not None:
                run_writer.close()
            run = {k: result[k] for k in ('best_epoch', 'best_val_loss', 'epochs_run', 'stopped_early')}
            run.update(seed=seed, fold=fold, test_metrics=result['test_metrics'], config=run_cfg)
            runs.append(run)
            metrics_list.append(result['test_metrics'])

            if fold == n_folds - 1:
                score = result['best_val_loss'] if result['best_val_loss'] is not None else math.inf
                sel_score = math.inf if selected is None or selected['best_val_loss'] is None                     else selected['best_val_loss']
                if selected is None or score < sel_score:
                    selected = run
                    selected_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                    selected_prep = preprocessor

    summary = None
    if multi:
        summary = aggregate_run_metrics(metrics_list)
        if effective_log_path:
            append_aggregate_log(
                effective_log_path, summary, config,
                runs=[{k: r[k] for k in ('seed', 'fold', 'best_epoch', 'best_val_loss', 'epochs_run',
                                         'stopped_early')} for r in runs],
                split_mode=effective_split_mode, checkpoint=checkpoint_path,
            )
        agg = summary['aggregate']
        for name in ('mse', 'directional_accuracy', 'persistence_skill_score'):
            if agg.get(name):
                print(f"[{summary['n_runs']} runs] test {name}: {agg[name]['mean']:.6f} ± {agg[name]['std']:.6f}")

    if checkpoint_path and selected is not None:
        best_model = TransformerModel(selected['config'])
        best_model.load_state_dict(selected_state)
        save_checkpoint(checkpoint_path, best_model, selected['config'], selected_prep)

    return {'runs': runs, 'summary': summary, 'selected': selected, 'checkpoint_path': checkpoint_path}


def default_checkpoint_path(data_paths, out_dir='model/trained'):
    """``model/trained/<first CSV stem>.pth``."""
    stem = os.path.splitext(os.path.basename(data_paths[0]))[0]
    return os.path.join(out_dir, f"{stem}.pth")


def _parse_overrides(args) -> dict:
    import json
    overrides = {}
    for item in args.set or []:
        key, sep, raw = item.partition('=')
        if not sep:
            raise SystemExit(f"--set expects key=value, got {item!r}")
        try:
            overrides[key.strip()] = json.loads(raw)
        except json.JSONDecodeError:
            overrides[key.strip()] = raw  # bare string, e.g. device=cpu
    for flag, key in (('epoch', 'epoch'), ('batch_size', 'batch_size'), ('device', 'device'), ('seed', 'seed')):
        if getattr(args, flag) is not None:
            overrides[key] = getattr(args, flag)
    return overrides


def main(argv=None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Train the Transformer on raw OHLCV CSV file(s).")
    parser.add_argument('--data', nargs='+', required=True,
                        help="CSV path(s): 1+ symbol CSVs (chronological split) or 3 CSVs "
                             "[train valid test] with --split-mode cross_symbol")
    parser.add_argument('--config', default=None,
                        help="TOML/JSON config file (default: $CHARTMODEL_CONFIG or built-in defaults)")
    parser.add_argument('--out', default=None, help="Checkpoint path (default: model/trained/<first CSV stem>.pth)")
    parser.add_argument('--epoch', type=int, default=None)
    parser.add_argument('--batch-size', dest='batch_size', type=int, default=None)
    parser.add_argument('--device', default=None)
    parser.add_argument('--seed', type=int, default=None)
    parser.add_argument('--split-mode', dest='split_mode', choices=['chronological', 'cross_symbol'], default=None)
    parser.add_argument('--set', action='append', metavar='KEY=VALUE',
                        help="Override any ModelConfig field, e.g. --set learning_rate=0.001 "
                             "--set future_offset=[1,3]; repeatable (JSON values)")
    parser.add_argument('--no-tensorboard', action='store_true', help="Do not write TensorBoard logs")
    args = parser.parse_args(argv)

    overrides = _parse_overrides(args)
    if args.split_mode:
        overrides['split_mode'] = args.split_mode
    config = load_config(args.config, overrides)

    model_save_path = args.out or default_checkpoint_path(args.data)
    writer_factory = None if args.no_tensorboard else make_writer_factory(config, f"window_{config.window_size}")

    # Best-validation checkpoint (weights + config + feature list + train-only scaler) is saved by fit().
    out = fit(args.data, config, checkpoint_path=model_save_path, writer_factory=writer_factory)
    sel = out['selected']
    print(f"Model saved to {model_save_path} (seed {sel['seed']}, fold {sel['fold']}, "
          f"best epoch {sel['best_epoch']}, val {sel['best_val_loss']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

import os
import sys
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
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.utils.tensorboard import SummaryWriter

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from model.config.config import ModelConfig, load_config
from data.features import FeaturePreprocessor, log_return_targets, log_returns_to_ratios
from data.preprocess import preprocessData, preprocess_chronological
from model.checkpoint import save_checkpoint
from model.evaluate import (
    append_run_log,
    collect_predictions,
    compute_metrics,
    extract_targets,
    format_eval_summary,
)
from model.transformer import TransformerModel, precompute_freqs_cis

_USE_CONFIG_LOG_PATH = object()

def collate_fn_global(batch, config):
    x, y_norm, y_ratio, target_scale = zip(*batch)

    x = torch.stack(x)
    y_norm = torch.stack(y_norm)
    y_ratio = torch.stack(y_ratio)

    return {
        'input': x,
        'labels': {
            # training target: log(close_{t+k}/close_t) / train_std_k  (k = 1..max(future_offset))
            'target': y_norm,
            # true future price ratio close_{t+k}/close_t, used by evaluation metrics/baselines
            'price': y_ratio,
        },
        # per-horizon train std; collect_predictions uses it to turn outputs back into log returns
        'target_scale': target_scale[0],
        'is_positive': (y_ratio > 1).float(),
    }


class PreprocessedDataset(Dataset):
    """Windows over one symbol/split array ``[Date, *feature_cols, close]`` (unscaled features).

    Features are scaled with the train-fitted ``preprocessor``; targets are log returns normalized
    by the preprocessor's per-horizon train std. Sample ``s`` uses rows ``[s, s + window_size)``
    and targets ``log(close[t+k] / close[t])`` with ``t = s + window_size - 1``.
    """

    def __init__(self, path, config, preprocessor: FeaturePreprocessor):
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

    def __len__(self):
        return len(self.log_returns)

    def __getitem__(self, idx):
        x = torch.from_numpy(self.features[idx:idx + self.window_size])
        return (
            x,
            torch.from_numpy(self.targets_norm[idx]),
            torch.from_numpy(self.ratios[idx]),
            self.target_scale,
        )


def get_preprocessor(dataloader) -> FeaturePreprocessor:
    """Return the train-fitted preprocessor attached to a dataloader built by ``load_data``."""
    prep = getattr(dataloader, 'preprocessor', None)
    if prep is None:
        ds = dataloader.dataset
        ds = ds.datasets[0] if isinstance(ds, ConcatDataset) else ds
        prep = ds.preprocessor
    return prep


def _make_loader(dataset, config, collator, train: bool):
    # Windows are independent samples, so only training batches are shuffled; validation/test
    # stay in chronological order (prediction order == target order for evaluation/logging).
    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=train,
        collate_fn=collator,
        pin_memory=config.device != 'cpu',
    )


def load_data(paths, config, split_mode=None, pre_split=False, preprocessed_dir='data/preprocessed',
              preprocessor: FeaturePreprocessor | None = None):
    """Build (train_dl, valid_dl, test_dl) for chronological or cross-symbol evaluation.

    - ``split_mode='chronological'`` (default): features are built per symbol CSV (warm-up rows
      dropped), then each symbol is split chronologically by time with a purge/embargo gap of at
      least ``max(config.future_offset)`` bars, and per-symbol datasets are combined via
      ``ConcatDataset`` so no window straddles symbols or splits.
    - ``split_mode='cross_symbol'``: legacy cross-symbol generalization mode expecting 3 CSV
      paths ``[train_path, valid_path, test_path]``.
    - ``pre_split=True``: treats 3 CSV paths as already-split train/valid/test files (each file
      loses its own warm-up rows).

    The ``FeaturePreprocessor`` (feature z-score + per-horizon target std) is fitted on the train
    split arrays only, unless an already-fitted ``preprocessor`` (e.g. from a checkpoint) is given,
    in which case it is reused as-is. It is attached to every returned loader as ``.preprocessor``.
    """
    mode = split_mode or config.split_mode
    if mode not in ('chronological', 'cross_symbol'):
        raise ValueError(f"Unsupported split_mode={mode!r}; expected 'chronological' or 'cross_symbol'")

    collator = partial(collate_fn_global, config=config)

    if pre_split or mode == 'cross_symbol':
        if len(paths) != 3:
            raise ValueError(
                f"Expected 3 paths [train, valid, test] when pre_split={pre_split} or "
                f"split_mode={mode!r}, got {len(paths)}"
            )
        npy_paths = preprocessData(paths, config, preprocessed_dir=preprocessed_dir)
        split_arrays = [[np.load(p)] for p in npy_paths]
    else:
        if not paths:
            raise ValueError("paths must contain at least one symbol CSV in chronological split mode")
        sym_npy_tuples = preprocess_chronological(paths, config, preprocessed_dir=preprocessed_dir)
        split_arrays = [[np.load(sym[i]) for sym in sym_npy_tuples] for i in range(3)]

    if preprocessor is None:
        preprocessor = FeaturePreprocessor.fit(split_arrays[0], config)  # train split rows only

    dataloaders = []
    for split_idx, arrays in enumerate(split_arrays):
        datasets = [PreprocessedDataset(arr, config, preprocessor) for arr in arrays]
        combined = datasets[0] if len(datasets) == 1 else ConcatDataset(datasets)
        dl = _make_loader(combined, config, collator, train=(split_idx == 0))
        dl.preprocessor = preprocessor
        dataloaders.append(dl)

    train_dl, valid_dl, test_dl = dataloaders
    return train_dl, valid_dl, test_dl

def train_one_epoch(model, train_dataloader, optimizer, freqs_cis, config):
    """One pass over train_dataloader with one optimizer step per batch. Returns mean batch loss."""
    model.train()
    epoch_loss = 0.0
    batch_count = 0

    for batch in train_dataloader:
        input = batch['input'].to(config.device, dtype=torch.float32)
        labels = batch['labels']
        targets = labels['target'].to(config.device, dtype=torch.float32)

        # attention_mask is intentionally not passed (bidirectional attention inside the window):
        # - every sample is exactly window_size long, so pad_sequence never pads and the padding
        #   part of the mask is all False;
        # - the window holds only past bars and the targets are strictly after the window, so
        #   attending to "later" bars inside the window is not a future leak;
        # - validate_model and predict.py also run without a mask, so adding a causal mask here
        #   only would create a train/inference mismatch.
        optimizer.zero_grad()
        # Plain linear head predicts std-normalized log returns for horizons 1..max(offset);
        # dividing by the per-horizon train std equalizes the loss scale across horizons.
        out = model(input, freqs_cis=freqs_cis)
        loss = F.mse_loss(
            out.reshape(-1),
            targets.reshape(-1),
            reduction='mean'
        )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        epoch_loss += loss.item()
        batch_count += 1

    return epoch_loss / max(batch_count, 1)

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
):
    startTime = time.time()
    avg_loss = 0.0
    trainLossHistory = []
    validationLossHistory = []
    validationAccuracyHistory = []
    validationAccuracyHistory_ud = []

    effective_split_mode = split_mode or config.split_mode
    effective_log_path = (
        config.metrics_log_path if metrics_log_path is _USE_CONFIG_LOG_PATH else metrics_log_path
    )

    optimizer = optim.AdamW(model.parameters(), lr=config.learning_rate, betas=(0.9, 0.98), eps=1e-9)
    scheduler = ReduceLROnPlateau(optimizer, mode='min', factor=0.7, patience=15, min_lr=config.min_learning_rate)
    freqs_cis = precompute_freqs_cis(config.window_size, config.dim_head, device=config.device)

    for epoch in range(config.epoch):
        epochStartTime = time.time()

        avg_loss = train_one_epoch(model, train_dataloader, optimizer, freqs_cis, config)
        trainLossHistory.append(avg_loss)

        val_loss, val_acc, val_acc_ud, val_accuracies, error_ratios, error_trends = validate_model(
            model, validation_dataloader, freqs_cis, config
        )
        scheduler.step(val_loss)
        print(f"Validation Loss after Epoch {epoch+1}: {val_loss:.6f}, Validation Accuracy: {val_acc:.2f}")
        model.train()
        validationLossHistory.append(val_loss)
        validationAccuracyHistory.append(val_acc)
        validationAccuracyHistory_ud.append(val_acc_ud)

        if writer:
            writer.add_scalar('Loss/train', avg_loss, epoch)
            writer.add_scalar('Learning Rate', optimizer.param_groups[0]['lr'], epoch)
            if val_loss is not None:
                writer.add_scalar('Loss/validation', val_loss, epoch+1)
            if val_acc is not None:
                writer.add_scalar('Accuracy/validation', val_acc, epoch+1)
            if val_acc_ud is not None:
                writer.add_scalar('Accuracy/validation_ud', torch.tensor(val_acc_ud).mean(), epoch+1)
            if val_accuracies is not None:
                for i, offset_acc in enumerate(val_accuracies):
                    if i+1 in config.future_offset:
                        writer.add_scalar(f'Accuracy/validation_offset_{i+1}', offset_acc, epoch+1)
            if error_ratios is not None:
                for i, error_ratio in enumerate(error_ratios):
                    if i+1 in config.future_offset:
                        writer.add_scalar(f'Error Ratio/validation_offset_{i+1}', error_ratio, epoch+1)
            if error_trends is not None:
                for i, error_trend in enumerate(error_trends):
                    if i+1 in config.future_offset:
                        writer.add_scalar(f'Error Trend/validation_offset_{i+1}', error_trend, epoch+1)

        epochEndTime = time.time()
        print(f"Epoch {epoch+1}/{config.epoch}, train Loss: {avg_loss:.6f} completed in {epochEndTime - epochStartTime:.2f} seconds")

    elapsedTime = time.time() - startTime
    print(f"Training completed in {elapsedTime:.2f} seconds")

    train_targets = extract_targets(train_dataloader)
    test_preds, test_targets = collect_predictions(model, test_dataloader, config, freqs_cis=freqs_cis)
    test_metrics = compute_metrics(
        preds=test_preds,
        targets=test_targets,
        offsets=config.future_offset,
        error_threshold=config.error_threshold,
        train_targets=train_targets,
    )
    test_loss, test_accuracy, test_accuracy_ud, test_accuracies, error_ratios, error_trends = (
        _legacy_metrics_from_arrays(test_preds, test_targets, config.error_threshold)
    )
    print(format_eval_summary(test_metrics, title=f"Test Evaluation ({effective_split_mode})"))
    print(f"Test Loss: {test_loss:.6f}, Test Accuracy: {test_accuracy:.2f}, Test Accuracy (UD): {torch.tensor(test_accuracy_ud).mean():.2f}")

    if writer:
        writer.add_scalar('Loss/test', test_loss, config.epoch)
        writer.add_scalar('Accuracy/test', test_accuracy, config.epoch)
        for k in test_metrics['offsets']:
            m = test_metrics['per_offset'][str(k)]
            writer.add_scalar(f'MSE/test_offset_{k}', m['mse'], config.epoch)
            writer.add_scalar(f'MAE/test_offset_{k}', m['mae'], config.epoch)
            writer.add_scalar(f'DirectionalAccuracy/test_offset_{k}', m['directional_accuracy'], config.epoch)
            if m['persistence_skill_score'] is not None:
                writer.add_scalar(f'SkillScore/persistence_offset_{k}', m['persistence_skill_score'], config.epoch)
        if test_accuracy_ud is not None:
            for i, test_acc in enumerate(test_accuracy_ud):
                writer.add_scalar('Accuracy/test_ud', test_acc, i+1)
        if test_accuracies is not None:
            for i, test_acc in enumerate(test_accuracies):
                writer.add_scalar('Accuracy/test_offset', test_acc, i+1)
        if error_ratios is not None:
            for i, error_ratio in enumerate(error_ratios):
                writer.add_scalar('Error Ratio/test_offset', error_ratio, i+1)
        if error_trends is not None:
            for i, error_trend in enumerate(error_trends):
                writer.add_scalar('Error Trend/test_offset', error_trend, i+1)

    if effective_log_path:
        append_run_log(
            log_path=effective_log_path,
            metrics=test_metrics,
            config=config,
            split_mode=effective_split_mode,
            split_name='test',
            checkpoint=checkpoint_path,
            extra={'train_loss_last': float(avg_loss), 'elapsed_seconds': float(elapsedTime)},
        )

    return model, test_accuracy


def validate_model(model, dataloader, freqs_cis, config):
    preds, targets = collect_predictions(model, dataloader, config, freqs_cis=freqs_cis)
    return _legacy_metrics_from_arrays(preds, targets, config.error_threshold)

def set_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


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
    if config.seed:
        set_seed(config.seed)

    print("Start reading data")
    train_dl, valid_dl, test_dl = load_data(paths=args.data, config=config)
    print("Data loaded successfully")

    model_save_path = args.out or default_checkpoint_path(args.data)
    writer = None
    if not args.no_tensorboard:
        writer = SummaryWriter(log_dir=f"logs/seed_{config.seed}/window_{config.window_size}/")

    model = TransformerModel(config).to(config.device)
    model.train()
    trained_model, _ = train_model(
        model, train_dl, valid_dl, test_dl, config, writer, checkpoint_path=model_save_path,
    )

    # self-describing checkpoint (weights + config + feature list + train-only scaler)
    save_checkpoint(model_save_path, trained_model, config, get_preprocessor(train_dl))
    print(f"Model saved to {model_save_path}")
    if writer:
        writer.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

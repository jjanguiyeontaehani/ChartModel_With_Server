"""Self-describing checkpoints: weights + config + feature list + train-only scaler.

Format (``torch.save`` of a plain dict, loadable with ``weights_only=True``)::

    {
        'format': 'chartmodel-checkpoint',
        'format_version': 3,
        'state_dict': {...},
        'config': {...ModelConfig fields...},
        'feature_cols': [...],
        'preprocessor': {...FeaturePreprocessor.to_dict()...},
        'target': 'log_return',
        'symbol_vocab': [...],          # training symbols; embedding index = position + 1, 0 = UNK
        'architecture': {...},          # causal flags + embedding switches (see ARCH_KEYS)
    }

v3 = causal attention + causal input embedding (optional patching) + symbol / calendar embeddings.
Older checkpoints are rejected with ``IncompatibleCheckpointError``:

* bare ``state_dict`` (format v1, price-ratio target, raw-price features), and
* v2 (bidirectional attention, symmetric Conv1d that saw the next bar, no symbol/calendar
  embeddings). Their weights have the same tensor shapes for the shared layers, but loading them into
  the causal model would silently change every output, so they are NOT loaded with the new
  embeddings disabled; retrain instead.
"""

from __future__ import annotations

import dataclasses
import os
import threading

import torch

from data.features import FeaturePreprocessor
from model.config.config import ModelConfig

CHECKPOINT_FORMAT = 'chartmodel-checkpoint'
CHECKPOINT_VERSION = 3
TARGET_KIND = 'log_return'
ARCH_KEYS = ('patch_len', 'use_symbol_embedding', 'use_time_features', 'calendar_timezone')


class IncompatibleCheckpointError(RuntimeError):
    pass


def config_to_dict(config: ModelConfig) -> dict:
    out = {}
    for f in dataclasses.fields(config):
        v = getattr(config, f.name)
        out[f.name] = list(v) if isinstance(v, tuple) else v
    return out


def config_from_dict(data: dict, device: str | None = None) -> ModelConfig:
    names = {f.name for f in dataclasses.fields(ModelConfig)}
    kwargs = {k: v for k, v in data.items() if k in names}
    for k in ('split_ratios', 'split_dates'):
        if isinstance(kwargs.get(k), list):
            kwargs[k] = tuple(kwargs[k])
    if device is not None:
        kwargs['device'] = device
    elif 'device' in kwargs and kwargs['device'] != 'cpu' and not torch.cuda.is_available():
        kwargs['device'] = 'cpu'
    return ModelConfig(**kwargs)


def save_checkpoint(path, model: torch.nn.Module, config: ModelConfig, preprocessor: FeaturePreprocessor) -> None:
    if preprocessor is None:
        raise ValueError("save_checkpoint requires the train-fitted FeaturePreprocessor")
    preprocessor.check_config(config)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    payload = {
        'format': CHECKPOINT_FORMAT,
        'format_version': CHECKPOINT_VERSION,
        'state_dict': {k: v.detach().cpu() for k, v in model.state_dict().items()},
        'config': config_to_dict(config),
        'feature_cols': list(config.feature_cols),
        'preprocessor': preprocessor.to_dict(),
        'target': TARGET_KIND,
        'symbol_vocab': list(config.symbol_vocab or []),
        'architecture': {'causal': True, **{k: getattr(config, k) for k in ARCH_KEYS}},
    }
    torch.save(payload, path)


def _read_payload(path) -> dict:
    payload = torch.load(path, map_location='cpu', weights_only=True)
    if not isinstance(payload, dict) or payload.get('format') != CHECKPOINT_FORMAT:
        legacy_hint = ''
        if isinstance(payload, dict) and any(str(k).startswith('layer.') for k in payload):
            legacy_hint = " It uses the old shared-layer format ('layer.*' keys)."
        raise IncompatibleCheckpointError(
            f"Incompatible legacy checkpoint: {path} is a bare state_dict (format v1: raw-price "
            f"features, price-ratio target).{legacy_hint} Retrain the model with the current code "
            f"to get a self-describing v{CHECKPOINT_VERSION} checkpoint."
        )
    if payload.get('format_version') == 2:
        raise IncompatibleCheckpointError(
            f"Incompatible v2 checkpoint {path}: it was trained with bidirectional attention and a "
            f"non-causal input Conv1d (no symbol/calendar embeddings). The v{CHECKPOINT_VERSION} model is "
            f"causal, so these weights would give different outputs. Retrain the model."
        )
    if payload.get('format_version') != CHECKPOINT_VERSION or payload.get('target') != TARGET_KIND:
        raise IncompatibleCheckpointError(
            f"Unsupported checkpoint {path}: format_version={payload.get('format_version')!r}, "
            f"target={payload.get('target')!r}; expected v{CHECKPOINT_VERSION} / {TARGET_KIND!r}. Retrain."
        )
    if list(payload.get('symbol_vocab') or []) != list(payload['config'].get('symbol_vocab') or []):
        raise IncompatibleCheckpointError(f"Checkpoint {path} symbol_vocab disagrees with its config")
    return payload


def load_checkpoint(path, device: str | None = None):
    """Load ``(model[eval], config, preprocessor)`` from a v3 checkpoint (``config.symbol_vocab``
    holds the training symbols; map a symbol with ``data.features.symbol_index``)."""
    from model.transformer import TransformerModel

    payload = _read_payload(path)
    config = config_from_dict(payload['config'], device=device)
    if list(payload['feature_cols']) != list(config.feature_cols):
        raise IncompatibleCheckpointError(f"Checkpoint {path} feature_cols disagree with its config")
    preprocessor = FeaturePreprocessor.from_dict(payload['preprocessor'])
    preprocessor.check_config(config)

    model = TransformerModel(config)
    model.load_state_dict(payload['state_dict'])
    model.to(config.device)
    model.eval()
    return model, config, preprocessor


_CACHE_MAX = 8
_cache: dict = {}
_cache_lock = threading.Lock()


def load_checkpoint_cached(path, device: str | None = None):
    """``load_checkpoint`` memoized per process, keyed by (path, mtime, size, device).

    A retrained / replaced file changes its mtime or size and is reloaded automatically; the oldest
    entries are evicted beyond ``_CACHE_MAX``. The returned model is shared (eval mode): do not train it.
    """
    st = os.stat(path)
    key = (os.path.abspath(path), st.st_mtime_ns, st.st_size, device)
    with _cache_lock:
        hit = _cache.get(key)
    if hit is not None:
        return hit
    loaded = load_checkpoint(path, device=device)
    with _cache_lock:
        for stale in [k for k in _cache if k[0] == key[0]]:
            del _cache[stale]
        _cache[key] = loaded
        while len(_cache) > _CACHE_MAX:
            del _cache[next(iter(_cache))]
    return loaded


def clear_checkpoint_cache() -> None:
    with _cache_lock:
        _cache.clear()


def load_weights_into(model: torch.nn.Module, path, config: ModelConfig | None = None) -> torch.nn.Module:
    """Load v3 checkpoint weights into an existing model (optionally checking feature_cols)."""
    payload = _read_payload(path)
    if config is not None and list(payload['feature_cols']) != list(config.feature_cols):
        raise IncompatibleCheckpointError(
            f"Checkpoint {path} was trained with feature_cols={payload['feature_cols']}, "
            f"but config has {list(config.feature_cols)}"
        )
    model.load_state_dict(payload['state_dict'])
    model.eval()
    return model

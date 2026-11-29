"""Self-describing checkpoints: weights + config + feature list + train-only scaler.

Format (``torch.save`` of a plain dict, loadable with ``weights_only=True``)::

    {
        'format': 'chartmodel-checkpoint',
        'format_version': 2,
        'state_dict': {...},
        'config': {...ModelConfig fields...},
        'feature_cols': [...],
        'preprocessor': {...FeaturePreprocessor.to_dict()...},
        'target': 'log_return',
    }

Bare ``state_dict`` checkpoints (format v1, price-ratio target, raw-price features) are rejected:
their inputs/outputs are incompatible with the current model and must be retrained.
"""

from __future__ import annotations

import dataclasses
import os
import sys

import torch

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from data.features import FeaturePreprocessor
from model.config.config import ModelConfig

CHECKPOINT_FORMAT = 'chartmodel-checkpoint'
CHECKPOINT_VERSION = 2
TARGET_KIND = 'log_return'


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
    if payload.get('format_version') != CHECKPOINT_VERSION or payload.get('target') != TARGET_KIND:
        raise IncompatibleCheckpointError(
            f"Unsupported checkpoint {path}: format_version={payload.get('format_version')!r}, "
            f"target={payload.get('target')!r}; expected v{CHECKPOINT_VERSION} / {TARGET_KIND!r}. Retrain."
        )
    return payload


def load_checkpoint(path, device: str | None = None):
    """Load ``(model[eval], config, preprocessor)`` from a v2 checkpoint."""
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


def load_weights_into(model: torch.nn.Module, path, config: ModelConfig | None = None) -> torch.nn.Module:
    """Load v2 checkpoint weights into an existing model (optionally checking feature_cols)."""
    payload = _read_payload(path)
    if config is not None and list(payload['feature_cols']) != list(config.feature_cols):
        raise IncompatibleCheckpointError(
            f"Checkpoint {path} was trained with feature_cols={payload['feature_cols']}, "
            f"but config has {list(config.feature_cols)}"
        )
    model.load_state_dict(payload['state_dict'])
    model.eval()
    return model

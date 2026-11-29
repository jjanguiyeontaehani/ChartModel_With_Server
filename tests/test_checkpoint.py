import numpy as np
import pytest
import torch

from conftest import make_ohlcv_df
from data.features import FeaturePreprocessor, build_feature_frame, frame_to_numpy
from model.checkpoint import (
    IncompatibleCheckpointError,
    load_checkpoint,
    load_weights_into,
    save_checkpoint,
)
from model.predict import load_model
from model.transformer import TransformerModel


def _fitted_preprocessor(cfg):
    arr = frame_to_numpy(build_feature_frame(make_ohlcv_df(200, seed=3), cfg), cfg)
    return FeaturePreprocessor.fit([arr], cfg)


def test_checkpoint_roundtrip_includes_config_scaler_and_features(tiny_config, tmp_path):
    cfg = tiny_config
    torch.manual_seed(0)
    src = TransformerModel(cfg)
    prep = _fitted_preprocessor(cfg)
    path = tmp_path / 'new.pth'
    save_checkpoint(str(path), src, cfg, prep)

    model, cfg2, prep2 = load_checkpoint(str(path), device='cpu')

    for (k, a), (_, b) in zip(src.state_dict().items(), model.state_dict().items()):
        torch.testing.assert_close(a, b, msg=k)
    assert not model.training
    assert cfg2.feature_cols == cfg.feature_cols
    assert cfg2.window_size == cfg.window_size and cfg2.future_offset == cfg.future_offset
    assert cfg2.input_size == cfg.input_size and cfg2.dim_model == cfg.dim_model
    assert prep2.feature_cols == prep.feature_cols
    np.testing.assert_allclose(prep2.mean, prep.mean)
    np.testing.assert_allclose(prep2.std, prep.std)
    np.testing.assert_allclose(prep2.target_std, prep.target_std)
    assert prep2.horizon == max(cfg.future_offset)

    # load_model / load_weights_into on an existing model also accept the v2 format
    dst = load_model(TransformerModel(cfg), str(path), cfg)
    torch.testing.assert_close(dst.output_projection.weight, src.output_projection.weight)


def test_load_rejects_bare_state_dict(tiny_config, tmp_path):
    path = tmp_path / 'old.pth'
    torch.save(TransformerModel(tiny_config).state_dict(), path)
    with pytest.raises(IncompatibleCheckpointError, match='legacy checkpoint'):
        load_checkpoint(str(path))
    with pytest.raises(RuntimeError, match='legacy checkpoint'):
        load_model(TransformerModel(tiny_config), str(path))


def test_load_model_rejects_legacy_shared_layer_checkpoint(tiny_config, tmp_path):
    state = TransformerModel(tiny_config).state_dict()
    legacy = {}
    for k, v in state.items():
        if k.startswith('layers.0.'):
            legacy['layer.' + k[len('layers.0.'):]] = v
        elif not k.startswith('layers.'):
            legacy[k] = v
    path = tmp_path / 'legacy.pth'
    torch.save(legacy, path)

    with pytest.raises(RuntimeError, match="legacy checkpoint.*'layer"):
        load_model(TransformerModel(tiny_config), str(path))


def test_load_weights_rejects_feature_mismatch(tiny_config, tmp_path):
    cfg = tiny_config
    path = tmp_path / 'm.pth'
    save_checkpoint(str(path), TransformerModel(cfg), cfg, _fitted_preprocessor(cfg))
    from model.config.config import ModelConfig

    other = ModelConfig(window_size=8, dim_model=16, dim_ff=32, num_layers=2, num_heads=2,
                        device='cpu', feature_cols=['log_ret', 'open_close'])
    with pytest.raises(IncompatibleCheckpointError, match='feature_cols'):
        load_weights_into(TransformerModel(other), str(path), other)

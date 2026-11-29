import pytest
import torch

from model.predict import load_model
from model.transformer import TransformerModel


def test_load_model_roundtrip(tiny_config, tmp_path):
    src = TransformerModel(tiny_config)
    path = tmp_path / 'new.pth'
    torch.save(src.state_dict(), path)

    dst = load_model(TransformerModel(tiny_config), str(path))

    for (k, a), (_, b) in zip(src.state_dict().items(), dst.state_dict().items()):
        torch.testing.assert_close(a, b, msg=k)
    assert not dst.training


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

    with pytest.raises(RuntimeError, match='legacy checkpoint'):
        load_model(TransformerModel(tiny_config), str(path))

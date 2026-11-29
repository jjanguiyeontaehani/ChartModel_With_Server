import json

import pytest

from model.config.config import CONFIG_ENV_VAR, ModelConfig, load_config


def test_defaults_are_full_training_values():
    cfg = ModelConfig(device='cpu')
    assert cfg.epoch >= 50  # no test-only tiny epoch count in the defaults
    assert cfg.input_size == len(cfg.feature_cols)


def test_toml_file_then_overrides(tmp_path):
    f = tmp_path / 'exp.toml'
    f.write_text('epoch = 3\nbatch_size = 8\nsplit_ratios = [0.6, 0.2, 0.2]\ndevice = "cpu"\n', encoding='utf-8')
    cfg = load_config(str(f), {'batch_size': 16})
    assert (cfg.epoch, cfg.batch_size) == (3, 16)  # override wins over file, file over default
    assert cfg.split_ratios == (0.6, 0.2, 0.2)
    assert cfg.learning_rate == ModelConfig(device='cpu').learning_rate


def test_json_file_and_model_table(tmp_path):
    f = tmp_path / 'exp.json'
    f.write_text(json.dumps({'model': {'epoch': 2, 'device': 'cpu'}}), encoding='utf-8')
    assert load_config(str(f)).epoch == 2


def test_env_var_selects_config_file(tmp_path, monkeypatch):
    f = tmp_path / 'exp.toml'
    f.write_text('epoch = 4\ndevice = "cpu"\n', encoding='utf-8')
    monkeypatch.setenv(CONFIG_ENV_VAR, str(f))
    assert load_config().epoch == 4


def test_unknown_key_and_bad_extension_rejected(tmp_path):
    with pytest.raises(ValueError, match='Unknown config keys'):
        load_config(None, {'epochs': 3})
    f = tmp_path / 'exp.yaml'
    f.write_text('epoch: 3\n', encoding='utf-8')
    with pytest.raises(ValueError, match='Unsupported config file'):
        load_config(str(f))

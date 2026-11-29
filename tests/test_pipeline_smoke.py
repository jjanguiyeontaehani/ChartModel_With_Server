"""End-to-end tiny synthetic pipeline: CSV -> preprocess -> train -> checkpoint -> load -> evaluate -> predict.

CPU only, synthetic data, no network. Never trains on real data.
"""
import json

import numpy as np
import torch

from conftest import make_ohlcv_df
from model.checkpoint import load_checkpoint, save_checkpoint
from model.config.config import ModelConfig
from model.evaluate import evaluate_checkpoint, extract_targets
from model.predict import predict_prices
from model.train import get_preprocessor, load_data, main as train_main, train_model
from model.transformer import TransformerModel


def _tiny(**kw):
    base = dict(window_size=8, dim_model=16, dim_ff=32, num_layers=1, num_heads=2, dropout=0.0,
                batch_size=16, device='cpu', future_offset=[1, 3], epoch=1, seed=1)
    base.update(kw)
    return ModelConfig(**base)


def test_end_to_end_pipeline(tmp_path):
    csv = tmp_path / 'SYN_1h.csv'
    make_ohlcv_df(400, seed=7).to_csv(csv, index=False)
    log = tmp_path / 'runs' / 'metrics.jsonl'
    cfg = _tiny(metrics_log_path=str(log))

    # preprocess (features, warm-up drop, chronological split, train-only scaler) + 1 epoch
    train_dl, val_dl, test_dl = load_data([str(csv)], cfg, preprocessed_dir=str(tmp_path / 'pre'))
    torch.manual_seed(0)
    model = TransformerModel(cfg)
    model, _ = train_model(model, train_dl, val_dl, test_dl, cfg, writer=None,
                           checkpoint_path=str(tmp_path / 'm.pth'))
    ckpt = tmp_path / 'm.pth'
    save_checkpoint(str(ckpt), model, cfg, get_preprocessor(train_dl))

    # train_model appended one JSONL record
    assert len(log.read_text(encoding='utf-8').splitlines()) == 1

    # load + evaluate (scaler reused from the checkpoint, never refit)
    loaded, cfg2, prep = load_checkpoint(str(ckpt), device='cpu')
    _, _, test2 = load_data([str(csv)], cfg2, preprocessor=prep, preprocessed_dir=str(tmp_path / 'pre2'))
    metrics = evaluate_checkpoint(str(ckpt), test2, cfg2, train_targets=extract_targets(train_dl),
                                  log_path=str(log))
    assert set(metrics['per_offset']) == {'1', '3'}
    assert np.isfinite(metrics['aggregate']['mae'])
    assert len(log.read_text(encoding='utf-8').splitlines()) == 2
    json.loads(log.read_text(encoding='utf-8').splitlines()[-1])

    # predict from the latest window of raw bars
    raw = make_ohlcv_df(120, seed=8)
    out = predict_prices(loaded, raw, cfg2, prep)
    assert len(out['prices']) == max(cfg2.future_offset)
    assert np.all(np.isfinite(out['prices'])) and np.all(out['prices'] > 0)


def test_train_cli_with_config_file(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    csv = tmp_path / 'SYN_1h.csv'
    make_ohlcv_df(400, seed=9).to_csv(csv, index=False)
    cfg_file = tmp_path / 'exp.toml'
    cfg_file.write_text(
        'window_size = 8\ndim_model = 16\ndim_ff = 32\nnum_layers = 1\nnum_heads = 2\n'
        'dropout = 0.0\nbatch_size = 16\nfuture_offset = [1, 3]\nepoch = 1\n', encoding='utf-8')
    out = tmp_path / 'ckpt' / 'syn.pth'

    rc = train_main(['--data', str(csv), '--config', str(cfg_file), '--out', str(out), '--device', 'cpu',
                     '--set', 'seed=3', '--no-tensorboard'])

    assert rc == 0 and out.exists()
    _, cfg, _ = load_checkpoint(str(out), device='cpu')
    assert cfg.epoch == 1 and cfg.seed == 3 and cfg.future_offset == [1, 3]
    assert (tmp_path / 'runs' / 'metrics.jsonl').exists()

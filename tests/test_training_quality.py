"""R2/R3 training-quality and speed changes: best checkpoint + early stopping, LR schedule, AdamW
param groups, SDPA attention, device-resident batches, AMP, multi-seed / walk-forward aggregation.

CPU only, tiny synthetic data, no network. Never trains on real data.
"""
import json
import math

import pytest
import torch
import torch.nn.functional as F

from conftest import make_ohlcv_df
from model import train as train_mod
from model.checkpoint import load_checkpoint
from model.config.config import ModelConfig
from model.evaluate import aggregate_run_metrics, walk_forward_prefix_len
from model.train import (
    build_lr_scheduler, build_optimizer, fit, load_data, param_groups, train_model, train_one_epoch,
    warmup_cosine_factor,
)
from model.transformer import (
    MultiHeadAttention, RMSNorm, TransformerModel, apply_rotary_emb,
    precompute_freqs_cis,
)


def _cfg(**kw):
    base = dict(window_size=8, dim_model=16, dim_ff=32, num_layers=1, num_heads=2, dropout=0.0,
                batch_size=16, device='cpu', future_offset=[1, 3], epoch=1, seed=1,
                metrics_log_path=None)
    base.update(kw)
    return ModelConfig(**base)


def _csv(tmp_path, n=400, seed=7, name='SYN_1h.csv'):
    path = tmp_path / name
    make_ohlcv_df(n, seed=seed).to_csv(path, index=False)
    return str(path)


# ---------------------------------------------------------------------------
# Early stopping + best weights
# ---------------------------------------------------------------------------

def test_early_stopping_restores_and_saves_best_weights(tmp_path, monkeypatch):
    cfg = _cfg(epoch=30, early_stopping_patience=2, lr_schedule='constant', learning_rate=1e-2)
    train_dl, val_dl, test_dl = load_data([_csv(tmp_path)], cfg, preprocessed_dir=str(tmp_path / 'p'))

    # Scripted val objective: best at epoch 2, then 2 worse epochs -> stop after epoch 4.
    scripted = iter([1.0, 0.5, 0.7, 0.9, 0.1, 0.1])
    snapshots = []

    def fake_objective(model, dl, freqs_cis, config):
        snapshots.append({k: v.detach().clone() for k, v in model.state_dict().items()})
        return next(scripted)

    monkeypatch.setattr(train_mod, 'evaluate_objective', fake_objective)
    test_calls = []
    real_collect = train_mod.collect_predictions

    def counting_collect(*a, **kw):
        test_calls.append(1)
        return real_collect(*a, **kw)

    monkeypatch.setattr(train_mod, 'collect_predictions', counting_collect)

    torch.manual_seed(0)
    model = TransformerModel(cfg)
    ckpt = tmp_path / 'best.pth'
    model, result = train_model(model, train_dl, val_dl, test_dl, cfg, checkpoint_path=str(ckpt))

    assert result['stopped_early'] and result['epochs_run'] == 4
    assert result['best_epoch'] == 2 and result['best_val_loss'] == pytest.approx(0.5)
    assert len(test_calls) == 1, "test split must be evaluated exactly once"
    best = snapshots[1]  # state after epoch 2
    assert not all(torch.equal(best[k], snapshots[3][k]) for k in best), "weights kept changing"
    for k, v in model.state_dict().items():
        torch.testing.assert_close(v, best[k])
    saved, _, _ = load_checkpoint(str(ckpt), device='cpu')
    for k, v in saved.state_dict().items():
        torch.testing.assert_close(v, best[k])


def test_patience_zero_runs_all_epochs(tmp_path):
    cfg = _cfg(epoch=3, early_stopping_patience=0)
    train_dl, val_dl, test_dl = load_data([_csv(tmp_path)], cfg, preprocessed_dir=str(tmp_path / 'p'))
    torch.manual_seed(0)
    _, result = train_model(TransformerModel(cfg), train_dl, val_dl, test_dl, cfg)
    assert result['epochs_run'] == 3 and not result['stopped_early']
    assert len(result['val_loss_history']) == 3 and all(math.isfinite(v) for v in result['val_loss_history'])


# ---------------------------------------------------------------------------
# Optimizer / schedule
# ---------------------------------------------------------------------------

def test_warmup_cosine_factor_values():
    f = lambda s: warmup_cosine_factor(s, total_steps=10, warmup_steps=2, min_ratio=0.1)  # noqa: E731
    assert f(0) == pytest.approx(0.5) and f(1) == pytest.approx(1.0)  # linear warmup
    assert f(2) == pytest.approx(1.0)  # cosine starts at the peak
    assert f(6) == pytest.approx(0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * 0.5)))  # midway = 0.55
    assert f(10) == pytest.approx(0.1) and f(50) == pytest.approx(0.1)  # floor
    vals = [f(s) for s in range(2, 11)]
    assert all(a >= b for a, b in zip(vals, vals[1:]))


def test_scheduler_is_step_based_and_reaches_min_lr():
    cfg = _cfg(epoch=2, learning_rate=1e-3, min_learning_rate=1e-4, warmup_ratio=0.2)
    model = TransformerModel(cfg)
    opt = build_optimizer(model, cfg)
    sched, kind = build_lr_scheduler(opt, cfg, steps_per_epoch=5)  # 10 steps, 2 warmup
    assert kind == 'step'
    lrs = []
    for _ in range(10):
        lrs.append(opt.param_groups[0]['lr'])
        opt.step()
        sched.step()
    assert lrs[0] == pytest.approx(5e-4) and lrs[1] == pytest.approx(1e-3)
    assert lrs[-1] < 2e-4 and opt.param_groups[0]['lr'] == pytest.approx(1e-4)
    assert all(g['lr'] == opt.param_groups[0]['lr'] for g in opt.param_groups)
    assert build_lr_scheduler(opt, _cfg(lr_schedule='plateau'), 5)[1] == 'val'
    assert build_lr_scheduler(opt, _cfg(lr_schedule='constant'), 5) == (None, None)


def test_no_decay_param_groups():
    model = TransformerModel(_cfg(num_layers=2))
    groups = param_groups(model, weight_decay=0.05)
    decay, no_decay = groups[0], groups[1]
    assert decay['weight_decay'] == 0.05 and no_decay['weight_decay'] == 0.0
    decay_ids = {id(p) for p in decay['params']}
    no_decay_ids = {id(p) for p in no_decay['params']}
    assert not decay_ids & no_decay_ids
    assert decay_ids | no_decay_ids == {id(p) for p in model.parameters()}
    for name, p in model.named_parameters():
        if name.endswith('.bias'):
            assert id(p) in no_decay_ids, name
    for m in model.modules():
        if isinstance(m, RMSNorm):
            assert id(m.weight) in no_decay_ids
        if isinstance(m, torch.nn.Linear):
            assert id(m.weight) in decay_ids
    assert id(model.conv1d.conv.weight) in decay_ids
    opt = build_optimizer(model, _cfg(weight_decay=0.05))
    assert [g['weight_decay'] for g in opt.param_groups] == [0.05, 0.0]


# ---------------------------------------------------------------------------
# SDPA attention == previous manual attention
# ---------------------------------------------------------------------------

def _manual_attention(mha, x, freqs_cis, mask=None):
    """The pre-R3 implementation (matmul + masked_fill(-inf) + softmax), dropout off. Attention is
    always causal now, so without an explicit mask the reference uses the causal mask."""
    B, T, _ = x.shape
    if mask is None:
        mask = torch.ones(T, T, dtype=torch.bool).triu(1)
    xq, xk, xv = (t.view(B, T, mha.num_heads, mha.dim_head).transpose(1, 2)
                  for t in mha.qkv_proj(x).chunk(3, dim=-1))
    q, k = apply_rotary_emb(xq, freqs_cis), apply_rotary_emb(xk, freqs_cis)
    scores = torch.matmul(q, k.transpose(-2, -1)) * mha.scale
    if mask is not None:
        scores = scores.masked_fill(mask, float('-inf'))
    out = torch.matmul(F.softmax(scores, dim=-1), xv)
    return mha.out_proj(out.transpose(1, 2).contiguous().view(B, T, mha.dim_model))


@pytest.mark.parametrize('use_mask', [False, True])
def test_sdpa_matches_manual_attention(use_mask):
    cfg = _cfg(dim_model=32, num_heads=4)
    torch.manual_seed(0)
    mha = MultiHeadAttention(cfg).eval()
    x = torch.randn(3, cfg.window_size, cfg.dim_model)
    freqs = precompute_freqs_cis(cfg.window_size, cfg.dim_head)
    mask = None
    if use_mask:
        inp = torch.randn(3, cfg.window_size, 5)
        inp[0, :2] = 0.0  # padded leading rows exercise the padding part of the mask
        causal = torch.triu(torch.ones(inp.size(1), inp.size(1), dtype=torch.bool), diagonal=1)
        mask = (inp == 0).all(dim=-1)[:, None, None, :] | causal[None, None]  # True = masked
    with torch.no_grad():
        got, ref = mha(x, freqs, mask=mask), _manual_attention(mha, x, freqs, mask)
    # Query rows whose keys are ALL masked (padded leading rows under the causal mask) were NaN in
    # the old code (and tripped its NaN assert); SDPA returns finite values there. Training and
    # inference never pass a mask, so only the non-degenerate rows must match.
    ok = torch.isfinite(ref).all(dim=-1)
    assert ok.sum() >= ok.numel() - 2
    torch.testing.assert_close(got[ok], ref[ok], atol=1e-5, rtol=1e-5)


def test_debug_checks_flag_controls_nan_assert():
    x = torch.full((1, 8, 16), float('nan'))
    freqs = precompute_freqs_cis(8, 8)
    with torch.no_grad():
        MultiHeadAttention(_cfg())(x, freqs)  # default: no per-forward check (no host sync)
        with pytest.raises(AssertionError):
            MultiHeadAttention(_cfg(debug_checks=True))(x, freqs)


# ---------------------------------------------------------------------------
# Data feeding / AMP
# ---------------------------------------------------------------------------

def test_device_loader_matches_dataloader(tmp_path):
    csv_a, csv_b = _csv(tmp_path, seed=1, name='A.csv'), _csv(tmp_path, seed=2, name='B.csv')
    dev = load_data([csv_a, csv_b], _cfg(batch_size=7), preprocessed_dir=str(tmp_path / 'p1'))
    ref = load_data([csv_a, csv_b], _cfg(batch_size=7, preload_to_device=False),
                    preprocessed_dir=str(tmp_path / 'p2'))
    for d, r in zip(dev[1:], ref[1:]):  # val/test are unshuffled -> identical order
        assert len(d) == len(r)
        for bd, br in zip(d, r):
            torch.testing.assert_close(bd['input'], br['input'])
            torch.testing.assert_close(bd['labels']['target'], br['labels']['target'])
            torch.testing.assert_close(bd['labels']['price'], br['labels']['price'])
            torch.testing.assert_close(bd['target_scale'], br['target_scale'])
    n_train = sum(b['input'].shape[0] for b in dev[0])
    assert n_train == len(dev[0].dataset)


def test_amp_bf16_train_step_runs_on_cpu(tmp_path):
    cfg = _cfg(amp=True)
    train_dl, _, _ = load_data([_csv(tmp_path)], cfg, preprocessed_dir=str(tmp_path / 'p'))
    torch.manual_seed(0)
    model = TransformerModel(cfg)
    loss = train_one_epoch(model, train_dl, build_optimizer(model, cfg),
                           precompute_freqs_cis(cfg.window_size, cfg.dim_head), cfg)
    assert math.isfinite(loss)


# ---------------------------------------------------------------------------
# Multi-seed / walk-forward
# ---------------------------------------------------------------------------

def test_walk_forward_prefix_lengths():
    cfg = _cfg(split_ratios=(0.7, 0.15, 0.15))
    assert [walk_forward_prefix_len(1000, cfg, f, 3) for f in range(3)] == [700, 850, 1000]
    assert walk_forward_prefix_len(1000, cfg, 0, 1) == 1000
    with pytest.raises(ValueError):
        walk_forward_prefix_len(1000, _cfg(split_dates=('2024-01-05', '2024-01-10')), 0, 2)


def test_multi_seed_walk_forward_logs_mean_std(tmp_path):
    log = tmp_path / 'runs' / 'metrics.jsonl'
    cfg = _cfg(num_seeds=2, walk_forward_folds=2, epoch=1, metrics_log_path=str(log))
    ckpt = tmp_path / 'm.pth'
    out = fit([_csv(tmp_path, n=600)], cfg, checkpoint_path=str(ckpt), preprocessed_dir=str(tmp_path / 'p'))

    assert [(r['fold'], r['seed']) for r in out['runs']] == [(0, 1), (0, 2), (1, 1), (1, 2)]
    # expanding folds: fold 1 has more training windows than fold 0
    records = [json.loads(line) for line in log.read_text(encoding='utf-8').splitlines()]
    assert len(records) == 5
    runs, summary = records[:4], records[4]
    assert [(r['extra']['fold'], r['extra']['seed']) for r in runs] == [(0, 1), (0, 2), (1, 1), (1, 2)]
    assert summary['record_type'] == 'multi_run_summary' and summary['n_runs'] == 4
    for key in ('mse', 'mae', 'directional_accuracy', 'persistence_skill_score'):
        assert set(summary['aggregate'][key]) == {'mean', 'std', 'n'}
    assert set(summary['per_offset']) == {'1', '3'}
    assert set(summary['per_offset']['3']['mse']) == {'mean', 'std', 'n'}
    assert len(summary['runs']) == 4 and {'seed', 'fold', 'best_epoch', 'best_val_loss'} <= set(summary['runs'][0])
    mses = [r['aggregate']['mse'] for r in runs]
    assert summary['aggregate']['mse']['mean'] == pytest.approx(sum(mses) / 4)

    # saved checkpoint = selected run of the last fold
    assert out['selected']['fold'] == 1 and ckpt.exists()
    _, ckpt_cfg, _ = load_checkpoint(str(ckpt), device='cpu')
    assert ckpt_cfg.seed == out['selected']['seed']


def test_aggregate_run_metrics_skips_none():
    m1 = {'aggregate': {'mse': 1.0, 'persistence_skill_score': None}, 'per_offset': {'1': {'mse': 2.0}}}
    m2 = {'aggregate': {'mse': 3.0, 'persistence_skill_score': 0.5}, 'per_offset': {'1': {'mse': 4.0}}}
    s = aggregate_run_metrics([m1, m2])
    assert s['aggregate']['mse'] == {'mean': 2.0, 'std': 1.0, 'n': 2}
    assert s['aggregate']['persistence_skill_score'] == {'mean': 0.5, 'std': 0.0, 'n': 1}
    assert s['per_offset']['1']['mse']['mean'] == 3.0

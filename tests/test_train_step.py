import math

import torch
import torch.optim as optim

from model.train import train_one_epoch
from model.transformer import TransformerModel, precompute_freqs_cis


def _random_batches(cfg, n_batches=2, batch_size=4):
    g = torch.Generator().manual_seed(0)
    batches = []
    for _ in range(n_batches):
        batches.append({
            'input': torch.randn(batch_size, cfg.window_size, cfg.input_size, generator=g),
            # targets are price ratios around 1.0 (inside the model's 0.3..2.0 clamp)
            'labels': {'price': 1.0 + 0.05 * torch.randn(batch_size, max(cfg.future_offset), generator=g)},
        })
    return batches


def test_one_optimizer_step_per_batch_changes_parameters(tiny_config):
    cfg = tiny_config
    torch.manual_seed(0)
    model = TransformerModel(cfg)
    optimizer = optim.AdamW(model.parameters(), lr=1e-3)
    freqs_cis = precompute_freqs_cis(cfg.window_size, cfg.dim_head)
    batches = _random_batches(cfg, n_batches=2)

    snapshots = [[p.detach().clone() for p in model.parameters()]]
    orig_step = optimizer.step

    def recording_step(*args, **kwargs):
        result = orig_step(*args, **kwargs)
        snapshots.append([p.detach().clone() for p in model.parameters()])
        return result

    optimizer.step = recording_step

    avg_loss = train_one_epoch(model, batches, optimizer, freqs_cis, cfg)

    assert len(snapshots) == 1 + len(batches), "optimizer.step must run once per batch"
    for before, after in zip(snapshots, snapshots[1:]):
        assert any(not torch.equal(b, a) for b, a in zip(before, after)), "parameters did not change"
    assert math.isfinite(avg_loss) and avg_loss >= 0.0


def test_gradients_do_not_accumulate_across_batches(tiny_config):
    cfg = tiny_config
    torch.manual_seed(0)
    model = TransformerModel(cfg)
    # lr=0 -> parameters stay fixed, so per-batch grads can be compared with fresh ones.
    optimizer = optim.SGD(model.parameters(), lr=0.0)
    freqs_cis = precompute_freqs_cis(cfg.window_size, cfg.dim_head)
    batches = _random_batches(cfg, n_batches=2)

    train_one_epoch(model, batches, optimizer, freqs_cis, cfg)
    grad_after_epoch = model.output_projection.weight.grad.clone()

    # Expected: gradient of the last batch only (after clipping), not the sum over batches.
    model.zero_grad()
    last = _random_batches(cfg, n_batches=2)[-1]
    out = model(last['input'], freqs_cis=freqs_cis)
    loss = torch.nn.functional.mse_loss(out.view(-1), last['labels']['price'].view(-1))
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

    torch.testing.assert_close(grad_after_epoch, model.output_projection.weight.grad)

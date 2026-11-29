import pytest
import torch

from model.transformer import TransformerModel, apply_rotary_emb, precompute_freqs_cis


def test_rope_rotates_along_time_axis_not_heads():
    B, H, T, D = 1, 3, 6, 8
    freqs_cis = precompute_freqs_cis(T, D)
    vec = torch.randn(D)
    # Same vector at every (head, time) position; attention layout is (B, H, T, D).
    x = vec.expand(B, H, T, D).clone()

    out = apply_rotary_emb(x, freqs_cis)

    assert out.shape == x.shape
    # Position 0 has angle 0 -> unchanged.
    torch.testing.assert_close(out[:, :, 0], x[:, :, 0])
    # Rotation must not depend on the head index ...
    for h in range(1, H):
        torch.testing.assert_close(out[:, h], out[:, 0])
    # ... but must depend on the time position.
    for t in range(1, T):
        assert not torch.allclose(out[:, :, t], out[:, :, 0])
    # Rotation preserves the norm.
    torch.testing.assert_close(out.norm(dim=-1), x.norm(dim=-1))


def test_rope_dot_product_depends_only_on_relative_offset():
    H, T, D = 2, 10, 16
    freqs_cis = precompute_freqs_cis(T, D)
    q_vec = torch.randn(H, 1, D)
    k_vec = torch.randn(H, 1, D)
    q = apply_rotary_emb(q_vec.expand(H, T, D).unsqueeze(0).clone(), freqs_cis)[0]
    k = apply_rotary_emb(k_vec.expand(H, T, D).unsqueeze(0).clone(), freqs_cis)[0]

    scores = q @ k.transpose(-2, -1)  # (H, T, T): scores[h, m, n] = <R_m q, R_n k>

    for m in range(T - 1):
        for n in range(T - 1):
            torch.testing.assert_close(scores[:, m, n], scores[:, m + 1, n + 1], atol=1e-4, rtol=1e-4)
    # And it really varies with the offset (not a constant).
    assert not torch.allclose(scores[:, 0, 0], scores[:, 0, 3])


def test_rope_accepts_2d_freqs_and_rejects_too_short():
    T, D = 5, 8
    x = torch.randn(2, 2, T, D)
    f3 = precompute_freqs_cis(T, D)
    torch.testing.assert_close(apply_rotary_emb(x, f3), apply_rotary_emb(x, f3[0]))
    with pytest.raises(AssertionError):
        apply_rotary_emb(x, precompute_freqs_cis(T - 1, D))


def test_forward_shape_tiny_config(tiny_config):
    cfg = tiny_config
    torch.manual_seed(0)
    model = TransformerModel(cfg).eval()
    x = torch.randn(3, cfg.window_size, cfg.input_size)

    with torch.no_grad():
        out_default = model(x)
        out_explicit = model(x, freqs_cis=precompute_freqs_cis(cfg.window_size, cfg.dim_head))

    assert out_default.shape == (3, max(cfg.future_offset))
    assert torch.isfinite(out_default).all()
    torch.testing.assert_close(out_default, out_explicit)


def test_layers_are_independent(tiny_config):
    model = TransformerModel(tiny_config)
    assert len(model.layers) == tiny_config.num_layers
    ptrs = {layer.attention.qkv_proj.weight.data_ptr() for layer in model.layers}
    assert len(ptrs) == tiny_config.num_layers
    keys = model.state_dict().keys()
    assert any(k.startswith('layers.1.') for k in keys)
    assert not any(k.startswith('layer.') for k in keys)

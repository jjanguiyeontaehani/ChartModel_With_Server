import torch
import torch.nn as nn
import torch.nn.functional as F

from data.features import NUM_DOWS, NUM_HOURS
from model.config.config import ModelConfig


class Conv1d(nn.Module):
    """Conv1d over the time axis of ``(B, T, C)`` inputs. ``causal=True`` pads ``kernel_size - 1``
    zeros on the LEFT only, so output ``t`` depends on inputs ``<= t`` (``padding`` is then ignored)."""

    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0,
                 causal: bool = False):
        super().__init__()
        self.causal = bool(causal)
        self.left_pad = kernel_size - 1 if self.causal else 0
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride,
                              padding=0 if self.causal else padding)

    def forward(self, x):
        x = x.transpose(1, 2)
        if self.left_pad:
            x = F.pad(x, (self.left_pad, 0))
        return self.conv(x).transpose(1, 2)
    
def precompute_freqs_cis(max_len: int, dim_head: int, device: str = 'cpu') -> torch.Tensor:
    freqs = torch.arange(0, dim_head // 2, dtype=torch.float32, device=device)
    freqs = 1.0 / (10000 ** (freqs / (dim_head // 2)))
    freqs = freqs.unsqueeze(0).unsqueeze(0)

    positions = torch.arange(max_len, dtype=torch.float32, device=device).unsqueeze(1)
    theta = positions * freqs

    freqs_cis = torch.polar(torch.ones_like(theta), theta)

    return freqs_cis

def apply_rotary_emb(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    """Apply RoPE along the time axis.

    x: (batch, num_heads, seq_len, dim_head) -- MultiHeadAttention calls this after
       transpose(1, 2), so the time axis is dim 2 (not dim 1).
    freqs_cis: complex tensor from precompute_freqs_cis, shape (1, max_len, dim_head // 2)
       (a plain (max_len, dim_head // 2) tensor is accepted too).
    """
    batch_size, num_heads, seq_len, dim_head = x.size()

    freqs_cis = freqs_cis.reshape(-1, freqs_cis.size(-1))
    assert freqs_cis.size(0) >= seq_len, f"freqs_cis covers {freqs_cis.size(0)} positions, need {seq_len}"
    assert freqs_cis.size(1) == dim_head // 2, "freqs_cis last dim must be dim_head // 2"
    # (seq_len, dim_head//2) -> (1, 1, seq_len, dim_head//2): broadcast over batch and heads
    freqs_cis_reshaped = freqs_cis[:seq_len].view(1, 1, seq_len, dim_head // 2)

    # Rotate in fp32 (complex bf16 does not exist, so this also keeps bf16 autocast working).
    xf = x.float()
    real = xf[..., :dim_head // 2]
    imag = xf[..., dim_head // 2:]

    x_complex = torch.view_as_complex(torch.stack((real, imag), dim=-1))

    x_rotated_complex = x_complex * freqs_cis_reshaped

    x_rotated_real = x_rotated_complex.real
    x_rotated_imag = x_rotated_complex.imag

    return torch.cat((x_rotated_real, x_rotated_imag), dim=-1).type_as(x)
    
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor):
        # normalize in fp32 (also under bf16 autocast), return in the input dtype
        return F.rms_norm(x.float(), (self.dim,), self.weight, self.eps).type_as(x)

class MultiHeadAttention(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        assert config.dim_model % config.num_heads == 0, "dim_model must be divisible by num_heads"
        
        self.num_heads = config.num_heads
        self.dim_model = config.dim_model
        self.dim_head = config.dim_head
        self.scale = self.dim_head ** -0.5
        self.dropout_p = float(config.dropout)
        self.debug_checks = bool(getattr(config, 'debug_checks', False))

        self.qkv_proj = nn.Linear(config.dim_model, config.dim_model * 3)
        self.out_proj = nn.Linear(config.dim_model, config.dim_model)

    def forward(self, x, freqs_cis, mask=None):
        """``mask``: optional bool tensor broadcastable to (B, H, T, T); True = masked OUT (same
        convention as ``create_attention_mask``). Converted to SDPA's True = attend convention."""
        batch_size, seq_len, _ = x.size()

        xqkv = self.qkv_proj(x).chunk(3, dim=-1)
        xq, xk, xv = map(lambda t: t.view(batch_size, seq_len, self.num_heads, self.dim_head).transpose(1, 2), xqkv)

        q = apply_rotary_emb(xq, freqs_cis)
        k = apply_rotary_emb(xk, freqs_cis)

        # Always causal: position t attends to positions <= t only (dense loss and last-position
        # inference both rely on it). An extra mask (e.g. padding) is combined with the causal one.
        if mask is None:
            attn_mask, is_causal = None, True
        else:
            causal = torch.ones(seq_len, seq_len, dtype=torch.bool, device=x.device).tril()
            attn_mask, is_causal = causal & ~mask.to(torch.bool), False
        out = F.scaled_dot_product_attention(
            q, k, xv,
            attn_mask=attn_mask,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=is_causal,
            scale=self.scale,
        )

        if self.debug_checks:  # forces a host sync; only for debugging
            assert torch.isfinite(out).all(), "attention output has NaN/Inf"

        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, self.dim_model)

        return self.out_proj(out)
    
class TransformerLayer(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.attention = MultiHeadAttention(config)
        self.feed_forward = nn.Sequential(
            nn.Linear(config.dim_model, config.dim_ff),
            nn.GELU(),
            nn.Linear(config.dim_ff, config.dim_model)
        )

        self.input_layernorm = RMSNorm(config.dim_model, eps=1e-6)
        self.post_attention_layernorm = RMSNorm(config.dim_model, eps=1e-6)

        self.peri_norm1 = RMSNorm(config.dim_model, eps=1e-6)
        self.peri_norm2 = RMSNorm(config.dim_model, eps=1e-6)
        
        self.residual_multiplier = 1.0

        self.dropout1 = nn.Dropout(config.dropout)
        self.dropout2 = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor, freqs_cis: torch.Tensor, mask: torch.Tensor = None):
        residual = x
        norm_x_for_attention = self.input_layernorm(x)

        attn_out = self.attention(norm_x_for_attention, freqs_cis=freqs_cis, mask=mask)
        attn_out = self.peri_norm1(attn_out)
        
        x = residual + self.dropout1(attn_out) * self.residual_multiplier
        residual = x
        
        norm_x_for_mlp = self.post_attention_layernorm(x)
        ff_out = self.feed_forward(norm_x_for_mlp)
        ff_out = self.peri_norm2(ff_out)
            
        x = residual + self.dropout2(ff_out) * self.residual_multiplier
        
        return x
    

class TransformerModel(nn.Module):
    """Causal decoder over ``window_size`` bars (or ``window_size / patch_len`` patch tokens).

    Token embedding = causal input projection (+ symbol embedding) (+ hour/day-of-week embeddings and a
    projected log gap since the previous bar). Every token only sees bars at or before its own end,
    so the head output at token j is a valid forecast from bar ``(j+1)*patch_len - 1``:
    ``forward(..., return_all=True)`` returns all positions (dense training loss); the default returns
    the LAST position only (inference / evaluation, same meaning as before).
    """

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.max_len = config.window_size * config.input_feature_variants
        self.dim_head = config.dim_head
        self.input_size = config.input_size
        self.layer_count = config.num_layers
        self.patch_len = int(getattr(config, 'patch_len', 1))
        self.use_symbol_embedding = bool(getattr(config, 'use_symbol_embedding', False))
        self.use_time_features = bool(getattr(config, 'use_time_features', False))
        self.symbol_dropout = float(getattr(config, 'symbol_dropout', 0.0))
        self.symbol_vocab = list(getattr(config, 'symbol_vocab', None) or [])

        if self.patch_len == 1:
            # Causal: left padding only, token t sees bars t-2..t (no next bar, no right zero-pad).
            self.conv1d = Conv1d(config.input_size, config.dim_model, kernel_size=3, causal=True)
        else:
            # One token per non-overlapping patch [j*P, (j+1)*P); causal at patch granularity.
            self.patch_embed = nn.Linear(config.input_size * self.patch_len, config.dim_model)

        if self.use_symbol_embedding:
            self.symbol_embedding = nn.Embedding(len(self.symbol_vocab) + 1, config.dim_model)  # 0 = UNK
        if self.use_time_features:
            self.hour_embedding = nn.Embedding(NUM_HOURS, config.dim_model)
            self.dow_embedding = nn.Embedding(NUM_DOWS, config.dim_model)
            self.gap_projection = nn.Linear(1, config.dim_model, bias=False)

        self.embedding_dropout = nn.Dropout(config.dropout)

        # num_layers independent layers (previously one shared layer was applied num_layers times).
        # NOTE: state_dict keys are now "layers.{i}.*" instead of "layer.*"; checkpoints saved
        # before this change are incompatible (see model/predict.py load_model).
        self.layers = nn.ModuleList([TransformerLayer(config) for _ in range(config.num_layers)])

        self.norm = RMSNorm(config.dim_model, eps=1e-6)
        self.output_projection = nn.Linear(config.dim_model, max(config.future_offset))

        self._init_parameters()

    def _init_parameters(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_normal_(p)

        # Additive side embeddings start small so they do not swamp the price-feature embedding.
        for name in ('symbol_embedding', 'hour_embedding', 'dow_embedding', 'gap_projection'):
            mod = getattr(self, name, None)
            if mod is not None:
                nn.init.normal_(mod.weight, std=0.02)

        nn.init.xavier_uniform_(self.output_projection.weight)
        if self.output_projection.bias is not None:
            nn.init.zeros_(self.output_projection.bias)

    def token_end_offsets(self, window_size: int) -> torch.Tensor:
        """Bar offset (within the window) that each token's output is aligned to: its last bar."""
        return torch.arange(self.patch_len - 1, window_size, self.patch_len)

    def _embed(self, x, symbol=None, calendar=None):
        B, W, _ = x.shape
        P = self.patch_len
        if P == 1:
            h = self.conv1d(x)
        else:
            if W % P:
                raise ValueError(f"window length {W} is not divisible by patch_len {P}")
            h = self.patch_embed(x.reshape(B, W // P, P * x.size(-1)))

        if self.use_symbol_embedding:
            if symbol is None:
                symbol = torch.zeros(B, dtype=torch.long, device=x.device)  # UNK
            symbol = torch.as_tensor(symbol, device=x.device).long().reshape(B)
            if self.training and self.symbol_dropout > 0:
                drop = torch.rand(B, device=x.device) < self.symbol_dropout
                symbol = symbol.masked_fill(drop, 0)
            h = h + self.symbol_embedding(symbol).unsqueeze(1)

        # Without a calendar tensor the time embeddings are skipped (bare-tensor tests / callers);
        # train, evaluate and predict always pass one.
        if self.use_time_features and calendar is not None:
            cal = calendar.to(device=x.device, dtype=torch.float32)
            if P > 1:
                cal = cal.reshape(B, W // P, P, cal.size(-1))
                # hour / day of the patch's last bar; the largest gap inside the patch
                cal = torch.cat([cal[:, :, -1, :2], cal[:, :, :, 2:3].amax(dim=2)], dim=-1)
            hour = cal[..., 0].long().clamp_(0, NUM_HOURS - 1)
            dow = cal[..., 1].long().clamp_(0, NUM_DOWS - 1)
            h = h + self.hour_embedding(hour) + self.dow_embedding(dow) + self.gap_projection(cal[..., 2:3]).to(h.dtype)
        return h

    def forward(self, x, freqs_cis=None, attention_mask=None, symbol=None, calendar=None, return_all=False):
        """``x``: (B, window, F) scaled features; ``symbol``: (B,) vocab indices (0 = UNK; None = UNK);
        ``calendar``: (B, window, 3) from ``data.features.calendar_features`` (None = no time features).

        Returns std-normalized log returns ``log(close_{t+k}/close_t)/train_std_k`` for k = 1..max
        (future_offset): ``(B, H)`` for the last position, or ``(B, tokens, H)`` with ``return_all``.
        No exp/clamp: convert back with data.features (log_returns_to_ratios / _to_prices).
        """
        if freqs_cis is None:
            freqs_cis = precompute_freqs_cis(self.max_len, self.dim_head, device=x.device)

        x = self._embed(x, symbol=symbol, calendar=calendar)
        x = self.embedding_dropout(x)

        for layer in self.layers:
            x = layer(x, freqs_cis=freqs_cis, mask=attention_mask)

        if return_all:
            return self.output_projection(self.norm(x))
        return self.output_projection(self.norm(x[:, -1, :]))

def create_attention_mask(input, pad_token_id=0):
    B, T, D = input.shape

    is_pad = (input == pad_token_id).all(dim=-1)
    padding_mask = is_pad.unsqueeze(1).unsqueeze(2)

    causal_mask = torch.triu(
        torch.ones((T, T), dtype=torch.bool, device=input.device),
        diagonal=1
    ).unsqueeze(0).unsqueeze(0)

    combined_mask = torch.logical_or(padding_mask, causal_mask)

    return combined_mask
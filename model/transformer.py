import torch
import torch.nn as nn
import torch.nn.functional as F

from model.config.config import ModelConfig


class Conv1d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1, padding: int = 0):
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding)

    def forward(self, x):
        return self.conv(x.transpose(1, 2)).transpose(1, 2)
    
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

        attn_mask = None if mask is None else ~mask.to(torch.bool)
        out = F.scaled_dot_product_attention(
            q, k, xv,
            attn_mask=attn_mask,
            dropout_p=self.dropout_p if self.training else 0.0,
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
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.max_len = config.window_size * config.input_feature_variants
        self.dim_head = config.dim_head
        self.input_size = config.input_size
        self.layer_count = config.num_layers

        self.conv1d = Conv1d(config.input_size, config.dim_model, kernel_size=3, padding=1)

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
        
        nn.init.xavier_uniform_(self.output_projection.weight)
        if self.output_projection.bias is not None:
            nn.init.zeros_(self.output_projection.bias)
        
    def forward(self, x, freqs_cis=None, attention_mask=None):
        if freqs_cis is None:
            freqs_cis = precompute_freqs_cis(self.max_len, self.dim_head, device=x.device)

        x = self.conv1d(x)

        x = self.embedding_dropout(x)

        for layer in self.layers:
            x = layer(x, freqs_cis=freqs_cis, mask=attention_mask)

        x = self.norm(x)
        last_hidden = x[:, -1, :]
        # Plain linear head: (batch, max(future_offset)) std-normalized log returns
        # log(close_{t+k} / close_t) / train_std_k for k = 1..max(future_offset).
        # No exp/clamp: convert back with data.features (log_returns_to_ratios / _to_prices).
        return self.output_projection(last_hidden)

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
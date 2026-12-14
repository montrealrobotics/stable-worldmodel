"""RoboJEPA-style action-conditioned predictor over frozen encoder patch tokens.

Written from the RoboJEPA paper (Zholus et al., arXiv 2610.10515, Sec. 3 and
App. A); no upstream code is copied (its license is CC BY-NC-SA 4.0).

Each timestep contributes its ``H x W`` patch tokens and one action token.
Pre-norm transformer blocks (RMSNorm, grouped-query attention with QK RMSNorm,
GELU MLP) attend jointly over space and time under a block-causal mask with a
local temporal window. Rotary embeddings factorize the head dimension over
(time, row, column); the action token is rotated along time only. The output
token at time ``t`` predicts the patch token of frame ``t + 1``; it is
projected back to the encoder width and layer-normalized without affine
parameters, matching the normalized targets.
"""

import math

import torch
import torch.nn.functional as F
from torch import nn


def _rope(x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """Rotate pairs of the last axis of ``x`` ``(..., N, D)`` by ``pos`` ``(N,)``."""
    D = x.size(-1)
    omega = 1.0 / 10000 ** (
        torch.arange(D // 2, device=x.device, dtype=torch.float32) / (D / 2)
    )
    freq = pos.float()[:, None] * omega[None]  # (N, D/2)
    cos = freq.cos().repeat_interleave(2, dim=-1).to(x.dtype)
    sin = freq.sin().repeat_interleave(2, dim=-1).to(x.dtype)
    x1, x2 = x.unflatten(-1, (-1, 2)).unbind(dim=-1)
    rot = torch.stack((-x2, x1), dim=-1).flatten(-2)
    return x * cos + rot * sin


class Attention(nn.Module):
    """Grouped-query self-attention with QK RMSNorm and 3-axis RoPE."""

    def __init__(self, dim: int, num_heads: int, num_kv_heads: int):
        super().__init__()
        if dim % num_heads or num_heads % num_kv_heads:
            raise ValueError(
                'dim must divide into num_heads, num_heads into num_kv_heads'
            )
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = hd = dim // num_heads
        self.q = nn.Linear(dim, num_heads * hd, bias=False)
        self.kv = nn.Linear(dim, 2 * num_kv_heads * hd, bias=False)
        self.proj = nn.Linear(num_heads * hd, dim, bias=False)
        self.q_norm = nn.RMSNorm(hd, eps=1e-6)
        self.k_norm = nn.RMSNorm(hd, eps=1e-6)
        # head dim split into (time, row, column) chunks; the rest is unrotated
        self.rope_dim = 2 * ((hd // 3) // 2)

    def _rotate(self, x, pos):
        s, r = 0, self.rope_dim
        parts = []
        for p in pos:
            parts.append(_rope(x[..., s : s + r], p))
            s += r
        parts.append(x[..., s:])
        return torch.cat(parts, dim=-1)

    def forward(self, x, pos, mask):
        B, N, _ = x.shape
        q = self.q(x).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)
        k, v = (
            self.kv(x)
            .view(B, N, 2, self.num_kv_heads, self.head_dim)
            .permute(2, 0, 3, 1, 4)
        )
        q = self._rotate(self.q_norm(q), pos)
        k = self._rotate(self.k_norm(k), pos)
        if self.num_kv_heads != self.num_heads:
            rep = self.num_heads // self.num_kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.proj(out.transpose(1, 2).reshape(B, N, -1))


class Block(nn.Module):
    def __init__(self, dim, num_heads, num_kv_heads, mlp_ratio):
        super().__init__()
        self.norm1 = nn.RMSNorm(dim, eps=1e-6)
        self.attn = Attention(dim, num_heads, num_kv_heads)
        self.norm2 = nn.RMSNorm(dim, eps=1e-6)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim)
        )

    def forward(self, x, pos, mask):
        x = x + self.attn(self.norm1(x), pos, mask)
        return x + self.mlp(self.norm2(x))


class RoboJEPAPredictor(nn.Module):
    """Predict next-frame encoder tokens from past tokens and actions.

    Args:
        embed_dim: Encoder token width (V-JEPA 2.1 ViT-B: 768).
        action_dim: Width of one action (after frameskip stacking).
        dim: Residual stream width.
        depth: Number of transformer blocks.
        num_heads: Query heads.
        num_kv_heads: Key/value heads (``None``: ``num_heads``).
        mlp_ratio: MLP hidden width over ``dim``.
        temporal_window: Frames each token attends to, itself included
            (RoboJEPA: 8). ``None`` attends to the whole past.
        output_layernorm: Layer-normalize outputs without affine parameters,
            as the targets are.
    """

    def __init__(
        self,
        embed_dim: int = 768,
        action_dim: int = 2,
        dim: int = 384,
        depth: int = 6,
        num_heads: int = 6,
        num_kv_heads: int | None = None,
        mlp_ratio: float = 4.0,
        temporal_window: int | None = 8,
        output_layernorm: bool = True,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.action_dim = action_dim
        self.temporal_window = temporal_window
        self.output_layernorm = output_layernorm
        self.in_proj = nn.Linear(embed_dim, dim)
        self.action_proj = nn.Linear(action_dim, dim)
        self.blocks = nn.ModuleList(
            [
                Block(dim, num_heads, num_kv_heads or num_heads, mlp_ratio)
                for _ in range(depth)
            ]
        )
        self.norm = nn.RMSNorm(dim, eps=1e-6)
        self.out_proj = nn.Linear(dim, embed_dim)
        self._mask_cache: dict = {}

        self.apply(self._init_weights)
        for i, blk in enumerate(self.blocks):
            # depth-scaled residual branches
            blk.attn.proj.weight.data.div_(math.sqrt(2.0 * (i + 1)))
            blk.mlp[2].weight.data.div_(math.sqrt(2.0 * (i + 1)))

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def _layout(self, T, H, W, device):
        """Per-token (time, row, column) positions and the attention mask."""
        key = (T, H, W, str(device))
        if key not in self._mask_cache:
            N = H * W + 1  # patches, then the action token
            t = torch.arange(T, device=device).repeat_interleave(N)
            rows = torch.arange(H, device=device).repeat_interleave(W)
            cols = torch.arange(W, device=device).repeat(H)
            zero = torch.zeros(1, dtype=torch.long, device=device)
            h = torch.cat([rows, zero]).repeat(T)
            w = torch.cat([cols, zero]).repeat(T)
            dt = t[:, None] - t[None, :]
            allowed = dt >= 0
            if self.temporal_window is not None:
                allowed &= dt < self.temporal_window
            self._mask_cache[key] = ((t, h, w), allowed)
        return self._mask_cache[key]

    def forward(self, tokens: torch.Tensor, actions: torch.Tensor):
        """``tokens`` ``(B, T, H, W, E)``, ``actions`` ``(B, T, A)`` -> ``(B, T, H, W, E)``.

        ``actions[:, t]`` is the action taken at frame ``t``; output ``t``
        predicts frame ``t + 1``.
        """
        B, T, H, W, E = tokens.shape
        x = self.in_proj(tokens.reshape(B, T, H * W, E))
        a = self.action_proj(actions.to(x.dtype)).unsqueeze(2)
        x = torch.cat([x, a], dim=2).reshape(B, T * (H * W + 1), -1)
        pos, mask = self._layout(T, H, W, x.device)
        for blk in self.blocks:
            x = blk(x, pos, mask)
        x = self.norm(x).reshape(B, T, H * W + 1, -1)[:, :, : H * W]
        x = self.out_proj(x)
        if self.output_layernorm:
            x = F.layer_norm(x, (E,))
        return x.reshape(B, T, H, W, E)


__all__ = ['RoboJEPAPredictor']

"""Spatio-temporal ViT: a causal video encoder for LeWM.

LeWM encodes every frame on its own and leaves time to the predictor. This
encoder mixes time into the tokens themselves, with "divided" attention
(TimeSformer, Genie): every block runs

1. spatial attention, among the tokens of one frame (exactly a ViT block's
   attention),
2. causal temporal attention, among the tokens at the same position (patch
   or CLS) in the current and earlier frames,
3. the MLP.

Temporal attention uses rotary positions over the frame index (attention
depends only on how far apart two frames are) and a causal local window of
``temporal_window`` frames, the frame itself included. After the last block,
frame t's CLS token is a *video token*: with one layer it has seen frames
t - window + 1 .. t; deeper stacks reach further back through earlier layers.

Consequences of the causal design:

* One pass over a T-frame clip gives a video token for every frame, so a
  training clip yields context tokens and their next-step targets together.
* A one-frame clip is a plain image encoding: a goal image needs no history.
* Encoding frames 0..t never depends on later frames, so a sliding planning
  window sees the same token a longer training clip produced (for a window at
  least as long as the encoder's reach).

The temporal output projection starts at zero (``zero_init_temporal``): at
initialization the model is a per-frame ViT and learns how much time to mix
in. Sizes follow the HF ViT-tiny LeWM uses (192 wide, 12 blocks, 3 heads,
MLP 768, pre-norm, GELU, final LayerNorm, LayerNorm eps 1e-12).
"""

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

from .rope_predictor import rope


def window_mask(T: int, window: int | None, device=None) -> torch.Tensor:
    """(T, T) bool mask: True where frame i may attend to frame j."""
    i = torch.arange(T, device=device)
    dt = i[:, None] - i[None, :]
    allowed = dt >= 0
    if window is not None:
        allowed &= dt < window
    return allowed


class Attention(nn.Module):
    """Multi-head self-attention over the second-to-last axis of (N, L, D)."""

    def __init__(self, dim: int, heads: int, qkv_bias: bool = True):
        super().__init__()
        if dim % heads:
            raise ValueError(f'dim {dim} not divisible by heads {heads}')
        self.heads = heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, pos=None, mask=None, rope_base=10000.0):
        q, k, v = rearrange(
            self.qkv(x),
            'n l (three h d) -> three n h l d',
            three=3,
            h=self.heads,
        )
        if pos is not None:
            q = rope(q, pos, rope_base)
            k = rope(k, pos, rope_base)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.proj(rearrange(out, 'n h l d -> n l (h d)'))


class STBlock(nn.Module):
    """Spatial attention, causal temporal attention, MLP (all pre-norm)."""

    def __init__(
        self,
        dim: int,
        heads: int,
        mlp_dim: int,
        eps: float = 1e-12,
        zero_init_temporal: bool = True,
    ):
        super().__init__()
        self.norm_s = nn.LayerNorm(dim, eps=eps)
        self.attn_s = Attention(dim, heads)
        self.norm_t = nn.LayerNorm(dim, eps=eps)
        self.attn_t = Attention(dim, heads)
        self.norm_mlp = nn.LayerNorm(dim, eps=eps)
        self.mlp = nn.Sequential(
            nn.Linear(dim, mlp_dim), nn.GELU(), nn.Linear(mlp_dim, dim)
        )
        self.zero_init_temporal = zero_init_temporal

    def forward(self, x, pos, mask, rope_base):
        """x: (B, T, N, D); pos: (T,) frame indices; mask: (T, T) bool."""
        B = x.size(0)
        # spatial: tokens of one frame
        h = rearrange(self.norm_s(x), 'b t n d -> (b t) n d')
        x = x + rearrange(self.attn_s(h), '(b t) n d -> b t n d', b=B)
        # temporal: one token position across frames
        h = rearrange(self.norm_t(x), 'b t n d -> (b n) t d')
        h = self.attn_t(h, pos=pos, mask=mask, rope_base=rope_base)
        x = x + rearrange(h, '(b n) t d -> b t n d', b=B)
        return x + self.mlp(self.norm_mlp(x))


class STVideoEncoder(nn.Module):
    """Causal spatio-temporal ViT.

    ``forward(pixels)`` takes (B, T, C, H, W) (or (B, C, H, W), a one-frame
    clip) and returns the final normalized tokens (B, T, 1 + P, D), CLS first;
    ``[:, :, 0]`` are the video tokens. ``pos`` optionally gives the frames'
    time indices (T,); only differences matter (RoPE).
    """

    def __init__(
        self,
        image_size: int = 128,
        patch_size: int = 16,
        in_chans: int = 3,
        dim: int = 192,
        depth: int = 12,
        heads: int = 3,
        mlp_dim: int = 768,
        temporal_window: int | None = 5,
        rope_base: float = 10000.0,
        zero_init_temporal: bool = True,
        eps: float = 1e-12,
        init_std: float = 0.02,
    ):
        super().__init__()
        if image_size % patch_size:
            raise ValueError(
                f'image_size {image_size} not divisible by patch {patch_size}'
            )
        if temporal_window is not None and (
            not isinstance(temporal_window, int) or temporal_window < 1
        ):
            raise ValueError(
                f'temporal_window must be a positive int or None, '
                f'got {temporal_window!r}'
            )
        self.image_size = image_size
        self.patch_size = patch_size
        self.dim = dim
        self.temporal_window = temporal_window
        self.rope_base = rope_base
        num_patches = (image_size // patch_size) ** 2

        self.patch_embed = nn.Conv2d(
            in_chans, dim, kernel_size=patch_size, stride=patch_size
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + num_patches, dim))
        self.blocks = nn.ModuleList(
            STBlock(dim, heads, mlp_dim, eps, zero_init_temporal)
            for _ in range(depth)
        )
        self.norm = nn.LayerNorm(dim, eps=eps)
        self._init_weights(init_std, zero_init_temporal)

    def _init_weights(self, std, zero_init_temporal):
        # as HF ViT: truncated normal (std 0.02) for linears / conv, zero bias
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Conv2d)):
                nn.init.trunc_normal_(m.weight, std=std)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.LayerNorm):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        nn.init.trunc_normal_(self.cls_token, std=std)
        nn.init.trunc_normal_(self.pos_embed, std=std)
        if zero_init_temporal:
            for block in self.blocks:
                nn.init.zeros_(block.attn_t.proj.weight)
                nn.init.zeros_(block.attn_t.proj.bias)

    def forward(self, pixels: torch.Tensor, pos: torch.Tensor | None = None):
        if pixels.dim() == 4:
            pixels = pixels.unsqueeze(1)
        B, T = pixels.shape[:2]
        x = self.patch_embed(rearrange(pixels, 'b t c h w -> (b t) c h w'))
        x = rearrange(x, 'n d h w -> n (h w) d')
        if x.size(1) + 1 != self.pos_embed.size(1):
            raise ValueError(
                f'expected {self.image_size}px frames '
                f'({self.pos_embed.size(1) - 1} patches), got {x.size(1)}'
            )
        x = torch.cat([self.cls_token.expand(x.size(0), -1, -1), x], dim=1)
        x = rearrange(x + self.pos_embed, '(b t) n d -> b t n d', b=B)
        if pos is None:
            pos = torch.arange(T, device=x.device)
        mask = window_mask(T, self.temporal_window, x.device)
        for block in self.blocks:
            x = block(x, pos, mask, self.rope_base)
        return self.norm(x)


__all__ = ['STVideoEncoder', 'window_mask']

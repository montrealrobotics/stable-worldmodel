# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the LICENSE file
# of https://github.com/facebookresearch/vjepa2.
#
# Trimmed copy of the V-JEPA 2.1 encoder (app/vjepa_2_1/models/
# vision_transformer.py, utils/modules.py, utils/patch_embed.py) and of the
# hub builder (src/hub/backbones.py), so the frozen encoder needs neither
# torch.hub nor network access on compute nodes. Changes: encoder only (no
# predictor, masks, SwiGLU, drop path or absolute position embeddings), the
# timm/src helpers replaced by torch's, and a loader for the released
# checkpoint files.
"""Frozen V-JEPA 2.1 image encoder (MIT, vendored from facebookresearch/vjepa2)."""

import math
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

VJEPA_BASE_URL = 'https://dl.fbaipublicfiles.com/vjepa2'

# name -> (architecture, checkpoint file, key of the encoder in the file)
VJEPA2_1_MODELS = {
    'vjepa2_1_vit_base_384': (
        'vit_base',
        'vjepa2_1_vitb_dist_vitG_384',
        'ema_encoder',
    ),
    'vjepa2_1_vit_large_384': (
        'vit_large',
        'vjepa2_1_vitl_dist_vitG_384',
        'ema_encoder',
    ),
    'vjepa2_1_vit_giant_384': (
        'vit_giant_xformers',
        'vjepa2_1_vitg_384',
        'target_encoder',
    ),
    'vjepa2_1_vit_gigantic_384': (
        'vit_gigantic_xformers',
        'vjepa2_1_vitG_384',
        'target_encoder',
    ),
}


def rotate_queries_or_keys(x, pos):
    """1D RoPE on the last axis of ``x`` ``(B, heads, N, D)`` at positions ``pos`` ``(N,)``."""
    D = x.size(-1)
    omega = torch.arange(D // 2, dtype=x.dtype, device=x.device)
    omega /= D / 2.0
    omega = 1.0 / 10000**omega
    freq = torch.einsum('..., f -> ... f', pos, omega)
    emb_sin = freq.sin().repeat_interleave(2, dim=-1)
    emb_cos = freq.cos().repeat_interleave(2, dim=-1)
    y = x.unflatten(-1, (-1, 2))
    y1, y2 = y.unbind(dim=-1)
    y = torch.stack((-y2, y1), dim=-1).flatten(-2)
    return (x * emb_cos) + (y * emb_sin)


class MLP(nn.Module):
    def __init__(self, in_features, hidden_features, act_layer=nn.GELU):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, in_features)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class RoPEAttention(nn.Module):
    """3D (time, height, width) RoPE self-attention, as in V-JEPA 2.1."""

    def __init__(
        self,
        dim,
        num_heads=8,
        qkv_bias=False,
        grid_size=14,
        interpolate_rope=False,
        patch_size=16,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.d_dim = self.h_dim = self.w_dim = int(2 * ((head_dim // 3) // 2))
        self.grid_size = grid_size
        self.interpolate_rope = interpolate_rope
        # RoPE positions are rescaled to the pretraining grid (256 px)
        self.pretrained_grid_size = int(256 / patch_size)

    def forward(self, x, T, H_patches, W_patches):
        B, N, C = x.size()
        qkv = (
            self.qkv(x)
            .unflatten(-1, (3, self.num_heads, -1))
            .permute(2, 0, 3, 1, 4)
        )
        q, k, v = qkv[0], qkv[1], qkv[2]

        ids = torch.arange(int(T * H_patches * W_patches), device=x.device)
        per_frame = H_patches * W_patches
        d_pos = ids // per_frame
        h_pos = (ids - per_frame * d_pos) // W_patches
        w_pos = (ids - per_frame * d_pos) - W_patches * h_pos
        d_pos, h_pos, w_pos = 1.0 * d_pos, 1.0 * h_pos, 1.0 * w_pos
        if self.interpolate_rope:
            h_pos = (
                h_pos * (self.pretrained_grid_size - 1) / max(H_patches - 1, 1)
            )
            w_pos = (
                w_pos * (self.pretrained_grid_size - 1) / max(W_patches - 1, 1)
            )

        parts_q, parts_k, s = [], [], 0
        for pos, width in (
            (d_pos, self.d_dim),
            (h_pos, self.h_dim),
            (w_pos, self.w_dim),
        ):
            parts_q.append(rotate_queries_or_keys(q[..., s : s + width], pos))
            parts_k.append(rotate_queries_or_keys(k[..., s : s + width], pos))
            s += width
        if s < self.head_dim:
            parts_q.append(q[..., s:])
            parts_k.append(k[..., s:])
        q = torch.cat(parts_q, dim=-1)
        k = torch.cat(parts_k, dim=-1)

        x = F.scaled_dot_product_attention(q, k, v)
        x = x.transpose(1, 2).reshape(B, N, C)
        return self.proj(x)


class Block(nn.Module):
    def __init__(
        self,
        dim,
        num_heads,
        mlp_ratio=4.0,
        qkv_bias=False,
        norm_layer=nn.LayerNorm,
        grid_size=16,
        interpolate_rope=False,
        patch_size=16,
    ):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = RoPEAttention(
            dim,
            num_heads=num_heads,
            qkv_bias=qkv_bias,
            grid_size=grid_size,
            interpolate_rope=interpolate_rope,
            patch_size=patch_size,
        )
        self.norm2 = norm_layer(dim)
        self.mlp = MLP(dim, int(dim * mlp_ratio))

    def forward(self, x, T, H_patches, W_patches):
        x = x + self.attn(self.norm1(x), T, H_patches, W_patches)
        return x + self.mlp(self.norm2(x))


class PatchEmbed3D(nn.Module):
    def __init__(
        self, patch_size=16, tubelet_size=2, in_chans=3, embed_dim=768
    ):
        super().__init__()
        self.patch_size = patch_size
        self.tubelet_size = tubelet_size
        self.proj = nn.Conv3d(
            in_channels=in_chans,
            out_channels=embed_dim,
            kernel_size=(tubelet_size, patch_size, patch_size),
            stride=(tubelet_size, patch_size, patch_size),
        )

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class VisionTransformer(nn.Module):
    """V-JEPA 2.1 encoder; ``forward`` returns the last layer's normed tokens."""

    def __init__(
        self,
        img_size=(384, 384),
        patch_size=16,
        num_frames=64,
        tubelet_size=2,
        in_chans=3,
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4.0,
        qkv_bias=True,
        norm_layer=nn.LayerNorm,
        img_temporal_dim_size=1,
        interpolate_rope=True,
    ):
        super().__init__()
        self.num_features = self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.tubelet_size = tubelet_size
        self.img_temporal_dim_size = img_temporal_dim_size
        if isinstance(img_size, int):
            img_size = (img_size, img_size)

        # video and single-image patch embeddings (both in the checkpoints)
        self.patch_embed = PatchEmbed3D(
            patch_size, tubelet_size, in_chans, embed_dim
        )
        self.patch_embed_img = PatchEmbed3D(patch_size, 1, in_chans, embed_dim)
        self.blocks = nn.ModuleList(
            [
                Block(
                    dim=embed_dim,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    norm_layer=norm_layer,
                    grid_size=img_size[0] // patch_size,
                    interpolate_rope=interpolate_rope,
                    patch_size=patch_size,
                )
                for _ in range(depth)
            ]
        )
        # one norm per hierarchical output; the last one normalizes the output
        self.norms_block = nn.ModuleList(
            [norm_layer(embed_dim) for _ in range(4)]
        )
        self.img_mod_embed = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.video_mod_embed = nn.Parameter(torch.zeros(1, 1, embed_dim))

        self.apply(self._init_weights)
        for layer_id, layer in enumerate(self.blocks):
            layer.attn.proj.weight.data.div_(math.sqrt(2.0 * (layer_id + 1)))
            layer.mlp.fc2.weight.data.div_(math.sqrt(2.0 * (layer_id + 1)))

    @staticmethod
    def _init_weights(m):
        if isinstance(m, nn.LayerNorm):
            nn.init.constant_(m.bias, 0)
            nn.init.constant_(m.weight, 1.0)
        elif isinstance(m, (nn.Linear, nn.Conv3d)):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        """``(B, C, T, H, W)`` video -> ``(B, T' * H/p * W/p, D)`` tokens.

        ``T == img_temporal_dim_size`` (1) uses the image patch embedding.
        """
        _, _, T, H, W = x.shape
        if T == self.img_temporal_dim_size:
            x = self.patch_embed_img(x) + self.img_mod_embed
        else:
            T = T // self.tubelet_size
            x = self.patch_embed(x) + self.video_mod_embed
        hp, wp = H // self.patch_size, W // self.patch_size
        for blk in self.blocks:
            x = blk(x, T, hp, wp)
        return self.norms_block[-1](x)


_LN = partial(nn.LayerNorm, eps=1e-6)
ARCHS = {
    'vit_base': dict(embed_dim=768, depth=12, num_heads=12, mlp_ratio=4),
    'vit_large': dict(embed_dim=1024, depth=24, num_heads=16, mlp_ratio=4),
    'vit_giant_xformers': dict(
        embed_dim=1408, depth=40, num_heads=22, mlp_ratio=48 / 11
    ),
    'vit_gigantic_xformers': dict(
        embed_dim=1664, depth=48, num_heads=26, mlp_ratio=64 / 13
    ),
}


def build_vjepa2_1(name: str = 'vjepa2_1_vit_base_384') -> VisionTransformer:
    """Randomly initialized V-JEPA 2.1 encoder with the hub's settings."""
    if name not in VJEPA2_1_MODELS:
        raise ValueError(
            f'unknown V-JEPA 2.1 model {name!r}; one of {sorted(VJEPA2_1_MODELS)}'
        )
    arch = VJEPA2_1_MODELS[name][0]
    return VisionTransformer(
        img_size=(384, 384),
        patch_size=16,
        num_frames=64,
        tubelet_size=2,
        qkv_bias=True,
        norm_layer=_LN,
        img_temporal_dim_size=1,
        interpolate_rope=True,
        **ARCHS[arch],
    )


def load_vjepa2_1_weights(
    encoder: nn.Module, name: str, path: str | Path | None = None
) -> None:
    """Load the released weights of ``name`` into ``encoder`` (strict).

    ``path`` is the downloaded ``.pt`` file; ``None`` downloads it through
    ``torch.hub`` (cached under ``$TORCH_HOME/hub/checkpoints``).
    """
    _, file, key = VJEPA2_1_MODELS[name]
    if path is None:
        state = torch.hub.load_state_dict_from_url(
            f'{VJEPA_BASE_URL}/{file}.pt', map_location='cpu'
        )
    else:
        state = torch.load(path, map_location='cpu', mmap=True)
    state = state[key]
    state = {
        k.replace('module.', '').replace('backbone.', ''): v
        for k, v in state.items()
    }
    encoder.load_state_dict(state, strict=True)


__all__ = ['VJEPA2_1_MODELS', 'build_vjepa2_1', 'load_vjepa2_1_weights']

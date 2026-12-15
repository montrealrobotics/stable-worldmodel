"""LeWM predictor with rotary time positions and a local causal window.

Drop-in alternative to :class:`stable_worldmodel.wm.lewm.module.Predictor`
(same constructor arguments and ``forward(x, c)``), selected by config only:

    model.predictor._target_=stable_worldmodel.wm.lewm.rope_predictor.RoPEPredictor

It keeps the LeWM design (one token per frame, AdaLN-zero action conditioning,
the same widths and depth) and changes only how time is encoded:

* Rotary position embeddings (RoPE) over the frame index replace the learned
  absolute slot embedding. Attention scores then depend only on the distance
  between frames, so a frame's keys and values do not change when a planning
  window slides past it (the basis for a KV cache), and clips longer than the
  history window can be trained.
* A causal local window (``temporal_window`` frames, the frame itself
  included) limits how far back each frame attends, as RoboJEPA does with its
  8-frame window. It defaults to ``num_frames`` (the history size the planner
  uses), so clips longer than the history train with the planning context;
  ``None`` (``null`` in a config) attends to the whole past (plain causal).

Optional changes, off by default so the first comparison isolates the above:
``qk_norm`` (RMSNorm on queries and keys per head) and ``norm='rms'``
(RMSNorm instead of LayerNorm everywhere). Attention width is set as before
through ``heads`` and ``dim_head``; dropout through ``dropout``.

Note: with ``depth > 1`` information can still reach a frame from further back
than the window, through earlier layers (as in RoboJEPA's full-sequence
training); a single-layer predictor sees exactly the window.
"""

import torch
import torch.nn.functional as F
from einops import rearrange
from torch import nn

from .module import modulate


def _norm(kind: str, dim: int, affine: bool = True) -> nn.Module:
    if kind == 'layer':
        return nn.LayerNorm(dim, elementwise_affine=affine, eps=1e-6)
    if kind == 'rms':
        return nn.RMSNorm(dim, eps=1e-6, elementwise_affine=affine)
    raise ValueError(f"norm must be 'layer' or 'rms', got {kind!r}")


def rope(x: torch.Tensor, pos: torch.Tensor, base: float = 10000.0):
    """Rotate pairs of the last axis of ``x`` (..., T, D) by positions ``pos`` (T,)."""
    D = x.size(-1)
    if D % 2:
        raise ValueError(f'RoPE needs an even head dim, got {D}')
    omega = 1.0 / base ** (
        torch.arange(D // 2, device=x.device, dtype=torch.float32) / (D // 2)
    )
    angle = pos.to(torch.float32)[:, None] * omega[None]  # (T, D/2)
    cos = angle.cos().repeat_interleave(2, dim=-1)
    sin = angle.sin().repeat_interleave(2, dim=-1)
    xf = x.float()
    x1, x2 = xf.unflatten(-1, (-1, 2)).unbind(dim=-1)
    rotated = torch.stack((-x2, x1), dim=-1).flatten(-2)
    return (xf * cos + rotated * sin).to(x.dtype)


class RoPEAttention(nn.Module):
    """LeWM's attention (``module.Attention``) with RoPE and optional QK-norm."""

    def __init__(
        self,
        dim,
        heads=8,
        dim_head=64,
        dropout=0.0,
        norm=True,
        norm_kind='layer',
        qk_norm=False,
        rope_base=10000.0,
    ):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.dropout = dropout
        self.rope_base = rope_base
        self.norm = _norm(norm_kind, dim) if norm else nn.Identity()
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.q_norm = _norm('rms', dim_head) if qk_norm else nn.Identity()
        self.k_norm = _norm('rms', dim_head) if qk_norm else nn.Identity()
        self.to_out = nn.Sequential(
            nn.Linear(inner_dim, dim), nn.Dropout(dropout)
        )

    def forward(self, x, pos, attn_mask):
        """``x`` (B, T, D), ``pos`` (T,) frame indices, ``attn_mask`` (T, T) bool."""
        x = self.norm(x)
        q, k, v = (
            rearrange(t, 'b t (h d) -> b h t d', h=self.heads)
            for t in self.to_qkv(x).chunk(3, dim=-1)
        )
        q = rope(self.q_norm(q), pos, self.rope_base)
        k = rope(self.k_norm(k), pos, self.rope_base)
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        return self.to_out(rearrange(out, 'b h t d -> b t (h d)'))


class FeedForward(nn.Module):
    """LeWM's ``module.FeedForward`` with a selectable inner norm."""

    def __init__(
        self, dim, hidden_dim, dropout=0.0, norm=True, norm_kind='layer'
    ):
        super().__init__()
        self.net = nn.Sequential(
            _norm(norm_kind, dim) if norm else nn.Identity(),
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return self.net(x)


class RoPEConditionalBlock(nn.Module):
    """LeWM's AdaLN-zero block (``module.ConditionalBlock``) with RoPE attention."""

    def __init__(
        self,
        dim,
        heads,
        dim_head,
        mlp_dim,
        dropout=0.0,
        inner_norm=True,
        norm_kind='layer',
        qk_norm=False,
        rope_base=10000.0,
    ):
        super().__init__()
        self.attn = RoPEAttention(
            dim,
            heads=heads,
            dim_head=dim_head,
            dropout=dropout,
            norm=inner_norm,
            norm_kind=norm_kind,
            qk_norm=qk_norm,
            rope_base=rope_base,
        )
        self.mlp = FeedForward(
            dim, mlp_dim, dropout=dropout, norm=inner_norm, norm_kind=norm_kind
        )
        self.norm1 = _norm(norm_kind, dim, affine=False)
        self.norm2 = _norm(norm_kind, dim, affine=False)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(), nn.Linear(dim, 6 * dim, bias=True)
        )
        nn.init.constant_(self.adaLN_modulation[-1].weight, 0)
        nn.init.constant_(self.adaLN_modulation[-1].bias, 0)

    def forward(self, x, c, pos, attn_mask):
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = (
            self.adaLN_modulation(c).chunk(6, dim=-1)
        )
        x = x + gate_msa * self.attn(
            modulate(self.norm1(x), shift_msa, scale_msa), pos, attn_mask
        )
        x = x + gate_mlp * self.mlp(
            modulate(self.norm2(x), shift_mlp, scale_mlp)
        )
        return x


class RoPEPredictor(nn.Module):
    """Autoregressive next-embedding predictor with RoPE time and a local window.

    Args (as ``module.Predictor``): num_frames (history length the planner
    uses; ``LeWM.rollout`` reads it), depth, heads, mlp_dim, input_dim,
    hidden_dim, output_dim, dim_head, dropout, emb_dropout, inner_norm.
    New:
        temporal_window: frames each frame attends to, itself included.
            Default: ``num_frames``. ``None`` attends to the whole past.
        qk_norm: RMSNorm on queries and keys per head.
        norm: ``'layer'`` (LeWM) or ``'rms'``.
        rope_base: RoPE frequency base.
    """

    def __init__(
        self,
        *,
        num_frames,
        depth,
        heads,
        mlp_dim,
        input_dim,
        hidden_dim,
        output_dim=None,
        dim_head=64,
        dropout=0.0,
        emb_dropout=0.0,
        inner_norm=True,
        temporal_window='num_frames',
        qk_norm=False,
        norm='layer',
        rope_base=10000.0,
    ):
        super().__init__()
        if temporal_window == 'num_frames':
            temporal_window = num_frames
        if temporal_window is not None and (
            not isinstance(temporal_window, int) or temporal_window < 1
        ):
            raise ValueError(
                f'temporal_window must be >= 1, got {temporal_window}'
            )
        self.num_frames = num_frames
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim or input_dim
        self.temporal_window = temporal_window
        self.dropout = nn.Dropout(emb_dropout)
        self.input_proj = (
            nn.Linear(input_dim, hidden_dim)
            if input_dim != hidden_dim
            else nn.Identity()
        )
        self.cond_proj = (
            nn.Linear(input_dim, hidden_dim)
            if input_dim != hidden_dim
            else nn.Identity()
        )
        self.layers = nn.ModuleList(
            RoPEConditionalBlock(
                hidden_dim,
                heads,
                dim_head,
                mlp_dim,
                dropout,
                inner_norm=inner_norm,
                norm_kind=norm,
                qk_norm=qk_norm,
                rope_base=rope_base,
            )
            for _ in range(depth)
        )
        self.norm = _norm(norm, hidden_dim)
        self.output_proj = (
            nn.Linear(hidden_dim, self.output_dim)
            if hidden_dim != self.output_dim
            else nn.Identity()
        )

    def attn_mask(self, T, device):
        """(T, T) bool mask: query frame i may attend to key frame j."""
        i = torch.arange(T, device=device)
        dt = i[:, None] - i[None, :]
        allowed = dt >= 0
        if self.temporal_window is not None:
            allowed &= dt < self.temporal_window
        return allowed

    def forward(self, x, c, pos=None):
        """
        x: (B, T, input_dim) frame embeddings
        c: (B, T, input_dim) action embeddings (AdaLN condition)
        pos: (T,) frame indices; default ``0..T-1``. Only differences between
            positions matter, so any offset gives the same output.
        """
        T = x.size(1)
        if pos is None:
            pos = torch.arange(T, device=x.device)
        mask = self.attn_mask(T, x.device)
        x = self.input_proj(self.dropout(x))
        c = self.cond_proj(c)
        for block in self.layers:
            x = block(x, c, pos, mask)
        return self.output_proj(self.norm(x))


__all__ = ['RoPEPredictor', 'rope']

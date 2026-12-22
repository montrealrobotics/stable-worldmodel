"""LeWM over several camera views of the same frame (late fusion)."""

import torch
from einops import rearrange
from torch import nn

from .lewm import LeWM
from .lewm_res import LeWMRes


class LeWMMultiView(LeWM):
    """Encode each view with the shared encoder and fuse the CLS tokens.

    ``views`` names the image columns, e.g. ``[pixels, pixels_base]``. Every
    view goes through the same ViT (one call, views stacked on the batch axis);
    the CLS tokens are concatenated in ``views`` order and ``projector`` (input
    ``len(views) * encoder width``) maps them to one latent per frame.
    Prediction, rollout and planning costs are shared with LeWM. Planning goals
    need every view: ``goal`` for ``pixels`` and ``goal_<column>`` for the
    others (``goal_pixels_base``), which flat_goal_encode maps back.

    With ``view_projector`` (an MLP shared by the views), encode also returns
    one embedding per view, ``view_emb`` (V, B, T, D), for a LeJEPA-style
    cross-view loss (scripts/train/lewm.py, loss.cross_view). With the default
    ``fusion='projector'`` the fused latent is unchanged (projector over the
    concatenated CLS tokens). ``fusion='concat_views'`` drops that projector:
    the latent is the concatenation of the per-view embeddings (``len(views) *
    D``), so the cross-view SIGReg regularizes the latent itself.
    """

    FUSIONS = ('projector', 'concat_views')

    def __init__(
        self, *args, views, view_projector=None, fusion='projector', **kwargs
    ):
        super().__init__(*args, **kwargs)
        if fusion not in self.FUSIONS:
            raise ValueError(f'fusion must be one of {self.FUSIONS}: {fusion}')
        if fusion == 'concat_views' and view_projector is None:
            raise ValueError("fusion='concat_views' needs a view_projector")
        self.view_projector = view_projector
        self.fusion = fusion
        if fusion == 'concat_views':
            self.projector = nn.Identity()  # unused: no dead parameters
        if len(views) < 2:
            raise ValueError('LeWMMultiView needs at least two views')
        if views[0] != 'pixels':
            raise ValueError("the first view must be 'pixels'")
        self.views = list(views)

    def encode(self, info):
        """Encode every view of each frame into one fused latent."""
        dtype = next(self.encoder.parameters()).dtype
        first = info[self.views[0]]
        b, t = first.shape[:2]
        pixels = torch.cat(
            [
                rearrange(info[v].to(dtype), 'b t ... -> (b t) ...')
                for v in self.views
            ]
        )
        output = self.encoder(pixels, interpolate_pos_encoding=True)
        cls = output.last_hidden_state[:, 0]  # (V * b * t, D)
        if self.view_projector is not None:
            view_emb = self.view_projector(cls)
            info['view_emb'] = rearrange(
                view_emb, '(v b t) d -> v b t d', v=len(self.views), b=b, t=t
            )
        if self.fusion == 'concat_views':
            info['emb'] = rearrange(info['view_emb'], 'v b t d -> b t (v d)')
        else:
            cls = rearrange(cls, '(v n) d -> n (v d)', v=len(self.views))
            emb = self.projector(cls)
            info['emb'] = rearrange(emb, '(b t) d -> b t d', b=b, t=t)

        if 'action' in info:
            info['act_emb'] = self.action_encoder(info['action'])

        return info


class LeWMMultiViewRes(LeWMRes, LeWMMultiView):
    """Multi-view LeWM predicting residual changes in the embedding space."""


__all__ = ['LeWMMultiView', 'LeWMMultiViewRes']

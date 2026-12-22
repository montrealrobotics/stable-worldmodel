"""LeWM over several camera views of the same frame (late fusion)."""

import torch
from einops import rearrange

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
    """

    def __init__(self, *args, views, **kwargs):
        super().__init__(*args, **kwargs)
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
        cls = rearrange(cls, '(v n) d -> n (v d)', v=len(self.views))
        emb = self.projector(cls)
        info['emb'] = rearrange(emb, '(b t) d -> b t d', b=b, t=t)

        if 'action' in info:
            info['act_emb'] = self.action_encoder(info['action'])

        return info


class LeWMMultiViewRes(LeWMRes, LeWMMultiView):
    """Multi-view LeWM predicting residual changes in the embedding space."""


__all__ = ['LeWMMultiView', 'LeWMMultiViewRes']

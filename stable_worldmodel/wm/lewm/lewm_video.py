"""LeWM on video tokens from a causal spatio-temporal encoder.

The encoder (:class:`~stable_worldmodel.wm.lewm.st_video_encoder.STVideoEncoder`)
sees a whole clip and returns one *video token* per frame: frame t's CLS after
causal temporal attention over frames t - window + 1 .. t. The predictor then
works on one token at a time: with ``RoPEPredictor(temporal_window=1)`` every
position attends only to itself, so v_t and the action leaving frame t
predict v_{t+1}. A clip of ``history_size + 1`` frames trains
``history_size`` such pairs at once, with the unchanged LeWM loss (MSE on the
next token + SIGReg on the tokens) and the unchanged rollout: the history
frames of a planning step are encoded together, and each predicted token
depends only on the token before it.

Goals: the evaluator encodes the goal through ``encode`` with no ``action``
key. Such inputs are encoded frame by frame as one-frame clips (``clip``
argument), so a goal image is a plain image encoding and repeated goal frames
do not read as a static video.
"""

from einops import rearrange

from .lewm_res import LeWMRes


class LeWMVideo(LeWMRes):
    """Residual LeWM whose encoder takes (B, T, C, H, W) clips."""

    def encode(self, info, clip: bool | None = None):
        """Encode observations into per-frame video tokens.

        clip: encode the time axis as one causal clip (True) or every frame
        on its own (False). Default: a clip when ``info`` carries actions
        (training batches, planning history), frame by frame otherwise
        (goals).
        """
        pixels = self.observation(info).to(
            next(self.encoder.parameters()).dtype
        )
        if clip is None:
            clip = 'action' in info
        b, t = pixels.shape[:2]
        if not clip:
            pixels = rearrange(pixels, 'b t ... -> (b t) 1 ...')
        tokens = self.encoder(pixels)[:, :, 0]  # CLS: (B, T, D) or (BT, 1, D)
        emb = self.projector(tokens.reshape(b * t, -1))
        info['emb'] = rearrange(emb, '(b t) d -> b t d', b=b)
        if 'action' in info:
            info['act_emb'] = self.action_encoder(info['action'])
        return info


__all__ = ['LeWMVideo']

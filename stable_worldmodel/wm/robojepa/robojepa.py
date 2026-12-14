"""RoboJEPA-style world model: frozen V-JEPA 2.1 encoder + trained predictor.

Follows RoboJEPA (Zholus et al., arXiv 2610.10515): a frozen V-JEPA 2.1
encoder maps each frame, alone, to patch tokens, which are layer-normalized
without affine parameters. A transformer predictor (``RoboJEPAPredictor``)
regresses the next frame's tokens with an L1 loss. Training mixes a
teacher-forced one-step loss with an autoregressive loss from a random prefix
whose rolled-out history is detached (``robojepa_loss``). Nothing else
prevents collapse: the targets come from the frozen encoder.

Planning uses the ``Dynamics`` protocol: ``encode`` fills ``info['emb']``
``(B, T, H, W, E)`` and ``rollout`` returns ``info['predicted_emb']``
``(B, S, H_ctx + T, H, W, E)`` for the stock goal-distance objectives.
"""

import torch
import torch.nn.functional as F
from torch import nn

from .predictor import RoboJEPAPredictor
from .vjepa2_1 import build_vjepa2_1, load_vjepa2_1_weights

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class RoboJEPA(nn.Module):
    """Frozen V-JEPA 2.1 encoder with an action-conditioned token predictor.

    Args:
        predictor: A ``RoboJEPAPredictor`` (or a config dict for one).
        encoder_name: V-JEPA 2.1 model, e.g. ``vjepa2_1_vit_base_384``.
        encoder_ckpt: Released checkpoint file to load the encoder from.
            ``None`` leaves it to the caller (training loads it; saved world
            models carry the encoder in their weights).
        action_dim: Width of one action, as the dataset provides it.
        img_size: Side the frames are resized to before encoding.
        input_norm: How float pixels are normalized: ``'imagenet'`` (the
            evaluator's convention) or ``'unit'`` ([0, 1]). uint8 pixels are
            always read as [0, 255].
        max_context: Most frames the predictor attends to during ``rollout``
            (``None``: all).
        encoder_layernorm: Layer-normalize encoder tokens (RoboJEPA: yes).
    """

    def __init__(
        self,
        predictor: nn.Module | dict,
        encoder_name: str = 'vjepa2_1_vit_base_384',
        encoder_ckpt: str | None = None,
        action_dim: int | None = None,
        img_size: int = 128,
        input_norm: str = 'imagenet',
        max_context: int | None = None,
        encoder_layernorm: bool = True,
    ):
        super().__init__()
        if input_norm not in ('imagenet', 'unit'):
            raise ValueError("input_norm must be 'imagenet' or 'unit'")
        self.encoder_name = encoder_name
        self.encoder = build_vjepa2_1(encoder_name)
        if encoder_ckpt is not None:
            load_vjepa2_1_weights(self.encoder, encoder_name, encoder_ckpt)
        self.encoder.requires_grad_(False)
        self.encoder.eval()
        if isinstance(predictor, dict):
            predictor = RoboJEPAPredictor(**predictor)
        self.predictor = predictor
        self.action_dim = action_dim or predictor.action_dim
        if self.action_dim != predictor.action_dim:
            raise ValueError(
                f'action_dim {self.action_dim} != predictor.action_dim {predictor.action_dim}'
            )
        self.img_size = img_size
        self.input_norm = input_norm
        self.max_context = max_context
        self.encoder_layernorm = encoder_layernorm
        self.patch_size = self.encoder.patch_size
        mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
        self.register_buffer('pixel_mean', mean, persistent=False)
        self.register_buffer('pixel_std', std, persistent=False)

    def train(self, mode: bool = True):
        super().train(mode)
        self.encoder.eval()  # frozen
        return self

    # -- encoding ----------------------------------------------------------

    def preprocess(self, pixels: torch.Tensor) -> torch.Tensor:
        """``(N, C, H, W)`` (or channel-last) pixels -> ImageNet-normalized at ``img_size``."""
        if pixels.shape[-1] == 3 and pixels.shape[1] != 3:
            pixels = pixels.permute(0, 3, 1, 2)
        if pixels.dtype == torch.uint8:
            x = pixels.float() / 255.0
        elif self.input_norm == 'imagenet':
            x = pixels.float() * self.pixel_std + self.pixel_mean
        else:
            x = pixels.float()
        if x.shape[-2:] != (self.img_size, self.img_size):
            x = F.interpolate(
                x,
                size=(self.img_size, self.img_size),
                mode='bilinear',
                antialias=True,
                align_corners=False,
            )
        x = x.clamp(0.0, 1.0)
        return (x - self.pixel_mean) / self.pixel_std

    @torch.no_grad()
    def encode_frames(self, pixels: torch.Tensor) -> torch.Tensor:
        """Pixels ``(B, T, C, H, W)`` -> tokens ``(B, T, h, w, E)``, each frame alone."""
        B, T = pixels.shape[:2]
        x = self.preprocess(pixels.reshape(B * T, *pixels.shape[2:]))
        param_dtype = self.encoder.patch_embed_img.proj.weight.dtype
        z = self.encoder(x.unsqueeze(2).to(param_dtype))  # one-frame videos
        z = z.float()
        if self.encoder_layernorm:
            z = F.layer_norm(z, (z.size(-1),))
        hw = self.img_size // self.patch_size
        return z.reshape(B, T, hw, hw, z.size(-1))

    def encode(self, info: dict) -> dict:
        """Fill ``info['emb']`` with the tokens of ``info['pixels']``."""
        pixels = info['pixels']
        if pixels.ndim == 4:
            pixels = pixels.unsqueeze(1)
        info['emb'] = self.encode_frames(pixels)
        return info

    # -- prediction --------------------------------------------------------

    def predict(
        self, emb: torch.Tensor, actions: torch.Tensor
    ) -> torch.Tensor:
        """Next-frame tokens for every input frame: ``(B, T, h, w, E)``."""
        actions = torch.nan_to_num(actions.float(), 0.0)
        return self.predictor(emb, actions).float()

    def imagine(
        self,
        context: torch.Tensor,
        actions: torch.Tensor,
        history_size: int | None = None,
    ) -> torch.Tensor:
        """Roll ``T`` frames forward from ``H`` context frames.

        Args:
            context: ``(N, H, h, w, E)`` encoded frames.
            actions: ``(N, H - 1 + T, A)``; index ``k`` is taken at frame ``k``.
            history_size: Most frames attended to per step; defaults to
                ``max_context``.

        Returns:
            ``(N, H + T, h, w, E)``: the context, then the predicted frames.
        """
        H = context.shape[1]
        T = actions.shape[1] - (H - 1)
        window = history_size or self.max_context
        frames = list(context.float().unbind(dim=1))
        for _ in range(T):
            n = len(frames)
            lo = 0 if window is None else max(0, n - int(window))
            past = torch.stack(frames[lo:], dim=1)
            frames.append(self.predict(past, actions[:, lo:n])[:, -1])
        return torch.stack(frames, dim=1)

    def rollout(
        self,
        info: dict,
        action_sequence: torch.Tensor,
        history_size: int | None = None,
    ) -> dict:
        """Roll candidate action sequences forward (the ``Dynamics`` protocol).

        ``info['pixels']``: ``(B, S, H, C, h, w)`` context frames;
        ``info['action_history']``: ``(B, S, H - 1, A)`` executed actions
        between them (required when ``H > 1``); ``action_sequence``:
        ``(B, S, T, A)``. Sets ``info['predicted_emb']`` to
        ``(B, S, H + T, h, w, E)``.
        """
        B, S, T = action_sequence.shape[:3]
        H = info['pixels'].size(2)
        act_past = info.get('action_history')
        if act_past is None:
            act_past = action_sequence.new_zeros(
                B, S, 0, action_sequence.size(-1)
            )
        if act_past.size(2) != H - 1:
            raise ValueError(
                f'action_history must hold H-1={H - 1} executed blocks, got {act_past.size(2)}'
            )
        if 'emb' not in info:
            init = self.encode({'pixels': info['pixels'][:, 0]})['emb']
            info['emb'] = init.unsqueeze(1).expand(B, S, *init.shape[1:])

        ctx = info['emb'].reshape(B * S, *info['emb'].shape[2:])
        acts = torch.cat([act_past, action_sequence], dim=2).reshape(
            B * S, H - 1 + T, -1
        )
        emb = self.imagine(ctx, acts, history_size=history_size)
        info['predicted_emb'] = emb.reshape(B, S, *emb.shape[1:])
        return info


def robojepa_loss(
    predictor: nn.Module,
    z: torch.Tensor,
    actions: torch.Tensor,
    rollout_steps: int = 2,
    tf_weight: float = 0.5,
    ar_weight: float = 0.25,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict]:
    """Teacher-forced + autoregressive L1 loss on frozen tokens, as RoboJEPA trains.

    Args:
        predictor: Maps ``(tokens (B, T, h, w, E), actions (B, T, A))`` to
            next-frame tokens.
        z: ``(B, L, h, w, E)`` encoded (normalized) clip.
        actions: ``(B, L, A)``; ``actions[:, k]`` is taken at frame ``k``
            (the last one is unused).
        rollout_steps: Prediction steps of the autoregressive term (RoboJEPA
            pretraining: 2). 1 disables it.
        tf_weight: Weight of the one-step teacher-forced loss.
        ar_weight: Weight of each autoregressive step beyond the first.
            Upstream's code weights a step ``1 / (2 * rollout_steps)`` (0.25
            for two steps); the paper writes the mix as 1/2 : 1/2.
        generator: RNG for the prefix (one per batch, as upstream).

    Returns:
        ``(loss, aux)``: the scalar loss and detached diagnostics.
    """
    L = z.shape[1]
    if L < 2:
        raise ValueError('need at least 2 frames per clip')
    pred = predictor(z[:, :-1], actions[:, : L - 1])
    loss_tf = (pred - z[:, 1:]).abs().mean()
    loss = tf_weight * loss_tf
    aux = {'l1_tf': loss_tf.detach()}

    K = min(rollout_steps, L - 1)
    if K >= 2:
        # prefix p: frames 0..p from the encoder, then the teacher-forced
        # prediction of frame p+1, then K-1 rolled-out frames (history detached)
        n_prefix = L - K
        p = int(
            torch.randint(
                0, n_prefix, (1,), generator=generator, device='cpu'
            ).item()
        )
        history = torch.cat([z[:, : p + 1], pred[:, p : p + 1]], dim=1)
        for h in range(K - 1):
            n = history.shape[1]
            out = predictor(history.detach(), actions[:, :n])[:, -1]
            step = (out - z[:, n]).abs().mean()
            loss = loss + ar_weight * step
            aux[f'l1_ar{h + 2}'] = step.detach()
            history = torch.cat([history, out.unsqueeze(1)], dim=1)
        aux['ar_prefix'] = torch.tensor(float(p + 1))
    return loss, aux


__all__ = ['RoboJEPA', 'robojepa_loss']

"""Dreamer 4 world model (tokenizer + shortcut-forcing dynamics).

Port of the MMBench2 implementation
(https://github.com/nicklashansen/mmbench2, MIT License, Copyright (c) 2026
Nicklas Hansen). The sampler and losses follow ``src/train_dynamics.py`` and
``src/train_tokenizer.py``; ``load_mmbench2`` reads the released checkpoints
(https://huggingface.co/nicklashansen/mmbench2-models).

Training has two stages (``scripts/train/dreamer4.py``):

1. ``Dreamer4Tokenizer``: a causal masked autoencoder that maps each frame to
   ``n_latents`` tanh-bounded tokens of width ``d_bottleneck``.
2. ``Dreamer4``: a block-causal transformer over the frozen tokenizer's
   latents, trained with shortcut forcing (flow matching plus a bootstrap
   term for coarse step sizes) and conditioned on actions.

For planning, ``Dreamer4`` implements the ``Dynamics`` protocol:
``encode`` fills ``info['emb']`` with packed latents ``(B, T, n_spatial,
d_spatial)`` and ``rollout`` fills ``info['predicted_emb']`` with
``(B, S, H + T, n_spatial, d_spatial)``, so ``ShootingCostEvaluator`` and
``GoalMSE`` score candidates by their distance to the goal latent.

Conventions: stable-worldmodel stores the action that *leaves* frame ``k`` at
index ``k``; Dreamer 4 conditions frame ``k`` on the action that *led to* it.
``led_to_actions`` converts between the two (zero action at position 0).
"""

import math
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from .module import (
    Decoder,
    Dynamics,
    EmaRms,
    Encoder,
    PolicyHeadMTP,
    RewardHeadMTP,
    dist_cross_entropy_from_symlog,
    lpips_on_mae_recon,
    pack_bottleneck_to_spatial,
    recon_loss_from_mae,
    symlog,
    temporal_patchify,
    temporal_unpatchify,
    unpack_spatial_to_bottleneck,
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


#####################
##    Tokenizer    ##
#####################


class Dreamer4Tokenizer(nn.Module):
    """Causal MAE video tokenizer.

    Parameter names match the upstream ``Tokenizer`` (``encoder.*`` and
    ``decoder.*``), so released tokenizer weights load directly.

    Args:
        img_size: Side of the square frames the tokenizer works at. Inputs of
            another size are resized.
        patch_size: Pixel patch side; must divide ``img_size``.
        input_norm: ``'imagenet'`` if pixels arrive ImageNet-normalized (the
            stable-worldmodel training and eval transforms), ``'unit'`` if
            they are already in [0, 1]. uint8 inputs are always divided by
            255 and not de-normalized.
        mae_p_min, mae_p_max: Range of the per-frame masking probability used
            in training.
    """

    def __init__(
        self,
        img_size: int = 128,
        patch_size: int = 8,
        channels: int = 3,
        d_model: int = 256,
        n_heads: int = 4,
        depth: int = 6,
        n_latents: int = 32,
        d_bottleneck: int = 32,
        dropout: float = 0.0,
        mlp_ratio: float = 4.0,
        time_every: int = 1,
        latents_only_time: bool = True,
        mae_p_min: float = 0.0,
        mae_p_max: float = 0.9,
        input_norm: str = 'imagenet',
    ):
        super().__init__()
        if img_size % patch_size != 0:
            raise ValueError('patch_size must divide img_size')
        if input_norm not in ('imagenet', 'unit'):
            raise ValueError("input_norm must be 'imagenet' or 'unit'")
        self.img_size = int(img_size)
        self.patch_size = int(patch_size)
        self.channels = int(channels)
        self.n_latents = int(n_latents)
        self.d_bottleneck = int(d_bottleneck)
        self.input_norm = input_norm

        n_patches = (img_size // patch_size) ** 2
        d_patch = patch_size * patch_size * channels
        common = dict(
            d_model=d_model,
            n_heads=n_heads,
            depth=depth,
            n_latents=n_latents,
            n_patches=n_patches,
            dropout=dropout,
            mlp_ratio=mlp_ratio,
            time_every=time_every,
            latents_only_time=latents_only_time,
        )
        self.encoder = Encoder(
            patch_dim=d_patch,
            d_bottleneck=d_bottleneck,
            mae_p_min=mae_p_min,
            mae_p_max=mae_p_max,
            **common,
        )
        self.decoder = Decoder(
            d_bottleneck=d_bottleneck, d_patch=d_patch, **common
        )

        mean = torch.tensor(IMAGENET_MEAN).view(1, 1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(1, 1, 3, 1, 1)
        self.register_buffer('pixel_mean', mean, persistent=False)
        self.register_buffer('pixel_std', std, persistent=False)

    def to_unit(self, pixels: torch.Tensor) -> torch.Tensor:
        """Map ``(B, T, C, H, W)`` (or channel-last) pixels to [0, 1] at ``img_size``."""
        if pixels.ndim != 5:
            raise ValueError(
                f'expected (B, T, C, H, W), got {tuple(pixels.shape)}'
            )
        if (
            pixels.shape[-1] == self.channels
            and pixels.shape[2] != self.channels
        ):
            pixels = pixels.permute(0, 1, 4, 2, 3)
        dtype = self.pixel_mean.dtype
        if pixels.dtype == torch.uint8:
            x = pixels.to(dtype) / 255.0
        elif self.input_norm == 'imagenet':
            x = pixels.to(dtype) * self.pixel_std + self.pixel_mean
        else:
            x = pixels.to(dtype)
        B, T, C, H, W = x.shape
        if (H, W) != (self.img_size, self.img_size):
            x = F.interpolate(
                x.reshape(B * T, C, H, W),
                size=(self.img_size, self.img_size),
                mode='bilinear',
                antialias=True,
                align_corners=False,
            ).reshape(B, T, C, self.img_size, self.img_size)
        return x.clamp(0.0, 1.0)

    def patchify(self, frames: torch.Tensor) -> torch.Tensor:
        return temporal_patchify(frames, self.patch_size)

    def unpatchify(self, patches: torch.Tensor) -> torch.Tensor:
        s = self.img_size
        return temporal_unpatchify(
            patches, s, s, self.channels, self.patch_size
        )

    def encode(
        self, frames: torch.Tensor, independent: bool = True
    ) -> torch.Tensor:
        """[0, 1] frames ``(B, T, C, H, W)`` -> latents ``(B, T, n_latents, d_bottleneck)``.

        ``independent=True`` encodes each frame alone (time folded into the
        batch), as the upstream planner does; ``False`` lets each frame's
        latent see the earlier frames of the clip through causal time
        attention.
        """
        B, T = frames.shape[:2]
        if independent:
            frames = frames.reshape(B * T, 1, *frames.shape[2:])
        param_dtype = self.encoder.patch_proj.weight.dtype
        z, _ = self.encoder(self.patchify(frames.to(param_dtype)), mae=False)
        return z.reshape(B, T, *z.shape[2:])

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Latents ``(B, T, n_latents, d_bottleneck)`` -> [0, 1] frames ``(B, T, C, H, W)``."""
        return self.unpatchify(self.decoder(z).float()).clamp(0.0, 1.0)

    def forward(self, patches: torch.Tensor):
        """MAE training pass: returns ``(pred_patches, mae_mask, keep_prob)``."""
        z, (mae_mask, keep_prob) = self.encoder(patches, mae=True)
        return self.decoder(z), mae_mask, keep_prob


def tokenizer_loss(
    tokenizer: Dreamer4Tokenizer,
    frames: torch.Tensor,
    *,
    rms_mse: EmaRms | None = None,
    lpips_fn=None,
    lpips_weight: float = 0.0,
    lpips_frac: float = 0.5,
    rms_lp: EmaRms | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """MAE reconstruction loss (+ optional LPIPS) on [0, 1] frames ``(B, T, C, H, W)``.

    Mirrors the upstream training loop: masked-patch MSE and LPIPS on the
    masked reconstruction, each divided by a running RMS.
    """
    patches = tokenizer.patchify(frames)
    pred, mae_mask, _ = tokenizer(patches)
    mse = recon_loss_from_mae(pred, patches, mae_mask)
    if rms_mse is not None:
        rms_mse.update(mse)
        loss = rms_mse.normalize(mse)
    else:
        loss = mse
    aux = {'mse': mse.detach()}

    if lpips_fn is not None and lpips_weight > 0.0:
        s = tokenizer.img_size
        lp = lpips_on_mae_recon(
            lpips_fn,
            pred,
            patches,
            mae_mask,
            H=s,
            W=s,
            C=tokenizer.channels,
            patch=tokenizer.patch_size,
            subsample_frac=lpips_frac,
        )
        if rms_lp is not None:
            rms_lp.update(lp)
            lp_term = rms_lp.normalize(lp)
        else:
            lp_term = lp
        loss = loss + lpips_weight * lp_term
        aux['lpips'] = lp.detach()

    with torch.no_grad():
        mse_val = mse.detach().float().clamp_min(1e-10)
        aux['psnr'] = -10.0 * torch.log10(mse_val)
    return loss, aux


#####################
##    Sampling     ##
#####################


def _is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def make_tau_schedule(
    *, k_max: int, schedule: str, d: float | None = None
) -> dict[str, Any]:
    """Integration grid for sampling: ``K`` Euler steps of size ``1/K``.

    ``schedule='finest'`` uses ``K = k_max``; ``'shortcut'`` uses ``K = 1/d``.
    """
    assert _is_pow2(k_max), 'k_max must be power of two'
    if schedule == 'finest':
        K = k_max
    elif schedule == 'shortcut':
        assert d is not None, 'shortcut schedule requires d'
        inv = int(round(1.0 / float(d)))
        assert _is_pow2(inv), 'd must be 1/(power of two)'
        assert inv <= k_max, 'd must be >= 1/k_max'
        K = inv
    else:
        raise ValueError(f'unknown schedule: {schedule}')

    e = int(round(math.log2(K)))
    scale = k_max // K
    tau = [i / K for i in range(K)] + [1.0]
    tau_idx = [i * scale for i in range(K)] + [k_max]
    return dict(K=K, e=e, scale=scale, tau=tau, tau_idx=tau_idx, dt=1.0 / K)


def sample_next_latent(
    dyn: Dynamics,
    *,
    past: torch.Tensor,
    sched: dict[str, Any],
    actions: torch.Tensor | None = None,
    act_mask: torch.Tensor | None = None,
    tau_ctx: float = 0.0,
    lang_emb: torch.Tensor | None = None,
    use_kv_cache: bool = True,
) -> torch.Tensor:
    """Denoise the next packed latent given ``t`` past latents.

    Args:
        past: ``(B, t, n_spatial, d_spatial)`` clean context latents, ``t >= 1``.
        actions: ``(B, t + 1, A)`` led-to actions; ``actions[:, k]`` produced
            frame ``k`` and the last one produces the new frame.
        act_mask: ``(B, t + 1, A)`` or ``(A,)`` per-dimension validity.
        tau_ctx: Noise fraction mixed into the context (0 keeps it clean).
        use_kv_cache: Prefill the context's time-attention keys/values once
            and reuse them for every denoising step (same output, faster).

    Returns:
        ``(B, n_spatial, d_spatial)``.
    """
    device, dtype = past.device, past.dtype
    B, t = past.shape[:2]
    k_max = dyn.k_max
    emax = int(round(math.log2(k_max)))
    K, e, dt = int(sched['K']), int(sched['e']), float(sched['dt'])

    z = torch.randn((B, 1, *past.shape[2:]), device=device, dtype=dtype)

    if tau_ctx > 0.0 and t > 0:
        noise = torch.randn_like(past)
        past_in = (
            (1.0 - tau_ctx) * past.float() + tau_ctx * noise.float()
        ).to(dtype)
        ctx_sig = min(int(round((1.0 - tau_ctx) * k_max)), k_max)
    else:
        past_in = past
        ctx_sig = k_max

    if act_mask is not None and act_mask.dim() == 1:
        act_mask = act_mask.view(1, 1, -1).expand(B, t + 1, -1)
    actions_in = None if actions is None else actions[:, : t + 1]
    mask_in = None if act_mask is None else act_mask[:, : t + 1]

    kv_cache = None
    if use_kv_cache and t > 0:
        _, _, kv_cache = dyn(
            None if actions_in is None else actions_in[:, :t],
            torch.full((B, t), emax, device=device, dtype=torch.long),
            torch.full((B, t), ctx_sig, device=device, dtype=torch.long),
            past_in,
            act_mask=None if mask_in is None else mask_in[:, :t],
            lang_emb=lang_emb,
            return_kv_cache=True,
        )

    step_full = torch.full((B, t + 1), emax, device=device, dtype=torch.long)
    step_full[:, -1] = e
    signal_full = torch.full(
        (B, t + 1), ctx_sig, device=device, dtype=torch.long
    )

    for i in range(K):
        tau_i = float(sched['tau'][i])
        sig_i = int(sched['tau_idx'][i])
        if kv_cache is not None:
            x1_hat, _ = dyn(
                None if actions_in is None else actions_in[:, -1:],
                torch.full((B, 1), e, device=device, dtype=torch.long),
                torch.full((B, 1), sig_i, device=device, dtype=torch.long),
                z,
                act_mask=None if mask_in is None else mask_in[:, -1:],
                lang_emb=lang_emb,
                kv_cache=kv_cache,
            )
        else:
            signal_full[:, -1] = sig_i
            x1_full, _ = dyn(
                actions_in,
                step_full,
                signal_full,
                torch.cat([past_in, z], dim=1),
                act_mask=mask_in,
                lang_emb=lang_emb,
            )
            x1_hat = x1_full[:, -1:]
        b = (x1_hat.float() - z.float()) / max(1e-4, 1.0 - tau_i)
        z = (z.float() + b * dt).to(dtype)

    return z[:, 0]


#####################
##   World model   ##
#####################


class Dreamer4(nn.Module):
    """Dreamer 4 world model: frozen tokenizer + shortcut-forcing dynamics.

    Args:
        tokenizer: A trained ``Dreamer4Tokenizer``.
        dynamics: ``Dynamics`` with ``n_spatial = tokenizer.n_latents //
            packing_factor`` and ``d_spatial = tokenizer.d_bottleneck *
            packing_factor``.
        packing_factor: Tokenizer latents packed into one spatial token.
        sampling_steps: Denoising steps per imagined frame (a power of two,
            at most ``dynamics.k_max``).
        tau_ctx: Context noise fraction during rollouts.
        max_context: Most frames the dynamics attends to during a rollout,
            the newest one included (``None``: unlimited). Set it to the
            training clip length.
        action_dim: Width of the actions this model is fed. Shorter than the
            dynamics' action input, they are zero-padded and masked.
        freeze_tokenizer: Keep the tokenizer frozen and in eval mode.
        reward_head, policy_head: Optional upstream reward / BC heads. They
            need ``dynamics.n_agent > 0`` and are unused by goal planning.
    """

    def __init__(
        self,
        tokenizer: Dreamer4Tokenizer,
        dynamics: Dynamics,
        packing_factor: int = 2,
        sampling_steps: int = 4,
        tau_ctx: float = 0.0,
        max_context: int | None = None,
        action_dim: int | None = None,
        freeze_tokenizer: bool = True,
        reward_head: RewardHeadMTP | None = None,
        policy_head: PolicyHeadMTP | None = None,
    ):
        super().__init__()
        self.tokenizer = tokenizer
        self.dynamics = dynamics
        self.reward_head = reward_head
        self.policy_head = policy_head
        self.packing_factor = int(packing_factor)
        self.tau_ctx = float(tau_ctx)
        self.max_context = None if max_context is None else int(max_context)
        self.freeze_tokenizer = bool(freeze_tokenizer)

        if tokenizer.n_latents % self.packing_factor:
            raise ValueError('packing_factor must divide tokenizer.n_latents')
        self.n_spatial = tokenizer.n_latents // self.packing_factor
        self.d_spatial = tokenizer.d_bottleneck * self.packing_factor
        if (dynamics.n_spatial, dynamics.d_spatial) != (
            self.n_spatial,
            self.d_spatial,
        ):
            raise ValueError(
                f'dynamics expects (n_spatial, d_spatial)=({dynamics.n_spatial}, '
                f'{dynamics.d_spatial}); the tokenizer with packing_factor='
                f'{self.packing_factor} gives ({self.n_spatial}, {self.d_spatial})'
            )

        self.model_action_dim = dynamics.action_encoder.action_dim
        self.action_dim = int(action_dim or self.model_action_dim)
        if self.action_dim > self.model_action_dim:
            raise ValueError(
                f'action_dim={self.action_dim} exceeds the dynamics action '
                f'input ({self.model_action_dim})'
            )
        mask = torch.zeros(self.model_action_dim)
        mask[: self.action_dim] = 1.0
        self.register_buffer('action_mask', mask, persistent=False)

        self.set_sampling_steps(sampling_steps)
        if self.freeze_tokenizer:
            self.tokenizer.requires_grad_(False)
            self.tokenizer.eval()

    @property
    def k_max(self) -> int:
        return self.dynamics.k_max

    def set_sampling_steps(self, steps: int) -> None:
        self.sampling_steps = int(steps)
        self.schedule = make_tau_schedule(
            k_max=self.k_max, schedule='shortcut', d=1.0 / self.sampling_steps
        )

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_tokenizer:
            self.tokenizer.eval()
        return self

    # -- latents -----------------------------------------------------------

    def encode_frames(
        self, pixels: torch.Tensor, independent: bool = True
    ) -> torch.Tensor:
        """Pixels ``(B, T, C, H, W)`` -> packed latents ``(B, T, n_spatial, d_spatial)``.

        ``independent=True`` (planning, as upstream's planner) encodes each
        frame alone; ``False`` (dynamics training, as upstream's trainer)
        encodes the clip through the tokenizer's causal time attention.
        """
        with torch.set_grad_enabled(
            torch.is_grad_enabled() and not self.freeze_tokenizer
        ):
            z = self.tokenizer.encode(
                self.tokenizer.to_unit(pixels), independent=independent
            )
        z = pack_bottleneck_to_spatial(
            z, n_spatial=self.n_spatial, k=self.packing_factor
        )
        return z.float()

    def decode(self, emb: torch.Tensor) -> torch.Tensor:
        """Packed latents ``(..., T, n_spatial, d_spatial)`` -> [0, 1] frames."""
        lead = emb.shape[:-3]
        z = emb.reshape(-1, *emb.shape[-3:])
        z = unpack_spatial_to_bottleneck(z, k=self.packing_factor)
        param_dtype = self.tokenizer.decoder.up_proj.weight.dtype
        frames = self.tokenizer.decode(z.to(param_dtype))
        return frames.reshape(*lead, *frames.shape[1:])

    def encode(self, info: dict) -> dict:
        """Fill ``info['emb']`` with packed latents of ``info['pixels']``."""
        pixels = info['pixels']
        if pixels.ndim == 4:
            pixels = pixels.unsqueeze(1)
        info['emb'] = self.encode_frames(pixels)
        return info

    # -- actions -----------------------------------------------------------

    def pad_actions(self, actions: torch.Tensor) -> torch.Tensor:
        """Zero NaNs and zero-pad the last axis to the dynamics' action width."""
        actions = torch.nan_to_num(actions.float(), 0.0)
        if actions.shape[-1] != self.action_dim:
            raise ValueError(
                f'expected actions of width {self.action_dim}, got {actions.shape[-1]}'
            )
        pad = self.model_action_dim - self.action_dim
        return F.pad(actions, (0, pad)) if pad else actions

    def led_to_actions(
        self, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Block-leaving actions ``(N, T, A)`` -> led-to actions and mask ``(N, T, A_model)``.

        ``out[:, k] = actions[:, k - 1]`` and ``out[:, 0] = 0`` with a zero
        mask, matching the upstream training batches.
        """
        a = self.pad_actions(actions)
        led = torch.zeros_like(a)
        led[:, 1:] = a[:, :-1]
        mask = self.action_mask.to(a).view(1, 1, -1).expand_as(a).clone()
        mask[:, 0] = 0.0
        return led * mask, mask

    # -- rollout -----------------------------------------------------------

    def imagine(
        self,
        context: torch.Tensor,
        actions: torch.Tensor,
        history_size: int | None = None,
    ) -> torch.Tensor:
        """Autoregressively imagine ``T`` frames after ``H`` context latents.

        Args:
            context: ``(N, H, n_spatial, d_spatial)`` encoded context frames.
            actions: ``(N, H - 1 + T, A)`` block-leaving actions; index ``k``
                leaves frame ``k``.
            history_size: Most frames attended to per step (new frame
                included); defaults to ``max_context``.

        Returns:
            ``(N, H + T, n_spatial, d_spatial)``: the context, then the
            imagined frames.
        """
        N, H = context.shape[:2]
        T = actions.shape[1] - (H - 1)
        window = history_size or self.max_context or (H + T)
        window = max(int(window), 2)

        # led[:, k] produced frame k, for all H + T frames
        a = self.pad_actions(actions) * self.action_mask
        led = F.pad(a, (0, 0, 1, 0))
        mask = self.action_mask.to(a).view(1, 1, -1).expand_as(led)

        frames = list(context.float().unbind(dim=1))
        for _ in range(T):
            n = len(frames)
            lo = max(0, n + 1 - window)
            past = torch.stack(frames[lo:], dim=1)
            act = led[:, lo : n + 1].clone()
            msk = mask[:, lo : n + 1].clone()
            # a window's first frame has no producing action, as in training
            act[:, 0] = 0.0
            msk[:, 0] = 0.0
            frames.append(
                sample_next_latent(
                    self.dynamics,
                    past=past,
                    sched=self.schedule,
                    actions=act,
                    act_mask=msk,
                    tau_ctx=self.tau_ctx,
                ).float()
            )
        return torch.stack(frames, dim=1)

    def rollout(
        self,
        info: dict,
        action_sequence: torch.Tensor,
        history_size: int | None = None,
    ) -> dict:
        """Roll candidate action sequences forward (the ``Dynamics`` protocol).

        ``info['pixels']``: ``(B, S, H, C, h, w)`` context frames;
        ``info['action_history']``: ``(B, S, H - 1, A)`` executed blocks
        between them (required when ``H > 1``); ``action_sequence``:
        ``(B, S, T, A)``. Sets ``info['predicted_emb']`` to
        ``(B, S, H + T, n_spatial, d_spatial)``.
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
            init = self.encode({'pixels': info['pixels'][:, 0]})[
                'emb'
            ].detach()
            info['emb'] = init.unsqueeze(1).expand(B, S, *init.shape[1:])

        ctx = info['emb'].reshape(B * S, *info['emb'].shape[2:])
        acts = torch.cat([act_past, action_sequence], dim=2).reshape(
            B * S, H - 1 + T, -1
        )
        emb = self.imagine(ctx, acts, history_size=history_size)
        info['predicted_emb'] = emb.reshape(B, S, *emb.shape[1:])
        return info


#####################
##     Losses      ##
#####################


def _sample_step_excluding_dmin(device, B: int, T: int, k_max: int):
    emax = int(round(math.log2(k_max)))
    step_idx = torch.randint(
        0, max(1, emax), (B, T), device=device, dtype=torch.long
    )
    d = 1.0 / (1 << step_idx).to(torch.float32)
    return d, step_idx


def _sample_tau_for_step(
    device, B: int, T: int, k_max: int, step_idx: torch.Tensor
):
    K = (1 << step_idx).to(torch.long)
    u = torch.rand((B, T), device=device, dtype=torch.float32)
    j_idx = torch.floor(u * K.to(torch.float32)).to(torch.long)
    tau = j_idx.to(torch.float32) / K.to(torch.float32)
    scale = torch.div(
        torch.tensor(k_max, device=device), K, rounding_mode='floor'
    )
    return tau, j_idx * scale


def _mtp_targets(x: torch.Tensor, L: int, shift: int) -> torch.Tensor:
    """``out[:, t, l] = x[:, t + shift + l]`` (zero past the end); x is ``(B, T, ...)``."""
    B, T = x.shape[:2]
    pad = torch.zeros(
        (B, shift + L, *x.shape[2:]), device=x.device, dtype=x.dtype
    )
    xp = torch.cat([x, pad], dim=1)
    return torch.stack(
        [xp[:, shift + i : shift + i + T] for i in range(L)], dim=2
    )


def shortcut_forcing_loss(
    dynamics: Dynamics,
    *,
    z1: torch.Tensor,
    actions: torch.Tensor | None,
    act_mask: torch.Tensor | None,
    B_self: int,
    step: int,
    bootstrap_start: int,
    lang_emb: torch.Tensor | None = None,
    reward_head: RewardHeadMTP | None = None,
    rewards: torch.Tensor | None = None,
    reward_weight: float = 0.0,
    policy_head: PolicyHeadMTP | None = None,
    bc_weight: float = 0.0,
    rms_flow: EmaRms | None = None,
    rms_rew: EmaRms | None = None,
    rms_bc: EmaRms | None = None,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Shortcut-forcing dynamics loss (port of upstream ``dynamics_pretrain_loss``).

    The first ``B - B_self`` rows train flow matching at the finest step
    size, predicting clean latents ``x1`` from noised ones; the last
    ``B_self`` rows train coarser step sizes to match two half steps of the
    model itself (bootstrap), once ``step >= bootstrap_start``.

    Args:
        z1: ``(B, T, n_spatial, d_spatial)`` clean packed latents.
        actions, act_mask: ``(B, T, A)`` led-to actions and validity mask
            (see ``Dreamer4.led_to_actions``).
        rewards: ``(B, T)`` with ``rewards[:, t]`` received for the action
            leaving frame ``t``. Used by the reward head only.
    """
    device = z1.device
    B, T = z1.shape[:2]
    assert 0 <= B_self < B
    B_emp = B - B_self
    k_max = dynamics.k_max
    emax = int(round(math.log2(k_max)))

    step_emp = torch.full((B_emp, T), emax, device=device, dtype=torch.long)
    if B_self > 0:
        d_self, step_self = _sample_step_excluding_dmin(
            device, B_self, T, k_max
        )
        step_full = torch.cat([step_emp, step_self], dim=0)
    else:
        d_self = step_self = None
        step_full = step_emp

    sigma_full, sigma_idx_full = _sample_tau_for_step(
        device, B, T, k_max, step_full
    )
    sigma_emp, sigma_self = sigma_full[:B_emp], sigma_full[B_emp:]
    sigma_idx_self = sigma_idx_full[B_emp:]

    z0 = torch.randn_like(z1)
    z_tilde = (1.0 - sigma_full)[..., None, None] * z0 + sigma_full[
        ..., None, None
    ] * z1
    z_tilde_self = z_tilde[B_emp:]

    w_emp = 0.9 * sigma_emp + 0.1
    w_self = 0.9 * sigma_self + 0.1

    actions_self = None if actions is None else actions[B_emp:]
    mask_self = None if act_mask is None else act_mask[B_emp:]
    lang_self = None if lang_emb is None else lang_emb[B_emp:]

    z1_hat, h_t = dynamics(
        actions,
        step_full,
        sigma_idx_full,
        z_tilde,
        act_mask=act_mask,
        lang_emb=lang_emb,
    )

    flow_per = (
        (z1_hat[:B_emp].float() - z1[:B_emp].float()).pow(2).mean(dim=(2, 3))
    )
    loss_emp = (flow_per * w_emp).mean()

    boot_mse = torch.zeros((), device=device)
    loss_self = torch.zeros((), device=device)
    if B_self > 0 and step >= bootstrap_start:
        d_half = d_self / 2.0
        step_half = step_self + 1
        sigma_plus = sigma_self + d_half
        sigma_idx_plus = (
            sigma_idx_self + (k_max * d_half).to(torch.long)
        ).clamp(0, k_max)
        one_minus = (1.0 - sigma_self).clamp_min(1e-6)[..., None, None]

        with torch.no_grad():
            h1, _ = dynamics(
                actions_self,
                step_half,
                sigma_idx_self,
                z_tilde_self,
                act_mask=mask_self,
                lang_emb=lang_self,
            )
            b1 = (h1.float() - z_tilde_self.float()) / one_minus
            z_prime = z_tilde_self.float() + b1 * d_half[..., None, None]
            h2, _ = dynamics(
                actions_self,
                step_half,
                sigma_idx_plus,
                z_prime.to(z_tilde_self.dtype),
                act_mask=mask_self,
                lang_emb=lang_self,
            )
            b2 = (h2.float() - z_prime) / (1.0 - sigma_plus).clamp_min(1e-6)[
                ..., None, None
            ]

        v_hat = (z1_hat[B_emp:].float() - z_tilde_self.float()) / one_minus
        boot_per = (1.0 - sigma_self).pow(2) * (v_hat - (b1 + b2) / 2.0).pow(
            2
        ).mean(dim=(2, 3))
        loss_self = (boot_per * w_self).mean()
        boot_mse = boot_per.mean()

    loss_flow = (loss_emp * B_emp + loss_self * B_self) / B

    loss_rew = torch.zeros((), device=device)
    if reward_head is not None and rewards is not None and reward_weight > 0.0:
        if h_t is None:
            raise RuntimeError(
                'reward loss needs agent tokens (dynamics.n_agent > 0)'
            )
        logits, centers = reward_head(h_t)
        L, K = logits.shape[-2:]
        # led-to convention: position t predicts r_{t-1}, the reward for
        # the action that led to frame t; position 0 has none
        rew_led = torch.zeros_like(rewards, dtype=torch.float32)
        rew_led[:, 1:] = torch.nan_to_num(rewards[:, :-1].float(), 0.0)
        valid = torch.ones((B, T), device=device, dtype=torch.bool)
        valid[:, 0] = False
        loss_rew = dist_cross_entropy_from_symlog(
            logits.float().reshape(-1, K),
            _mtp_targets(symlog(rew_led), L, 0).reshape(-1),
            centers,
            mask=_mtp_targets(valid, L, 0).reshape(-1),
        )

    loss_bc = torch.zeros((), device=device)
    if (
        policy_head is not None
        and bc_weight > 0.0
        and actions is not None
        and act_mask is not None
    ):
        if h_t is None:
            raise RuntimeError(
                'BC loss needs agent tokens (dynamics.n_agent > 0)'
            )
        L = policy_head.L
        # position t predicts the next action, actions[:, t + 1 + l];
        # detached so BC does not shape the dynamics (as upstream)
        tgt = _mtp_targets(actions, L, 1)
        dim_mask = _mtp_targets(act_mask, L, 1)
        pred = policy_head(h_t.detach())
        loss_bc = (
            (pred.float() - tgt.float()).pow(2) * dim_mask
        ).sum() / dim_mask.sum().clamp_min(1.0)

    # As upstream: the flow RMS always updates; the head RMS only once the
    # head loss is on (a zero loss would drag its running RMS toward 0).
    def _norm(rms, value, skip_zero=True):
        if rms is None or (skip_zero and float(value.detach()) <= 0.0):
            return value
        rms.update(value)
        return rms.normalize(value)

    loss = (
        _norm(rms_flow, loss_flow, skip_zero=False)
        + reward_weight * _norm(rms_rew, loss_rew)
        + bc_weight * _norm(rms_bc, loss_bc)
    )
    aux = {
        'flow_loss': loss_flow.detach(),
        'flow_mse': flow_per.mean().detach(),
        'bootstrap_mse': boot_mse.detach(),
        'reward_loss': loss_rew.detach(),
        'bc_loss': loss_bc.detach(),
    }
    return loss, aux


#####################
##    MMBench2     ##
#####################


def _strip(sd: dict, prefixes: tuple[str, ...]) -> dict:
    for p in prefixes:
        if sd and all(k.startswith(p) for k in sd):
            sd = {k[len(p) :]: v for k, v in sd.items()}
    return sd


def _find_state_dict(ckpt: dict, keys: tuple[str, ...]) -> dict | None:
    for k in keys:
        v = ckpt.get(k)
        if isinstance(v, dict) and isinstance(v.get('state_dict'), dict):
            v = v['state_dict']
        if (
            isinstance(v, dict)
            and v
            and all(torch.is_tensor(t) for t in v.values())
        ):
            return v
    return None


def mmbench2_config(
    tok_args: dict, dyn_args: dict, sampling_steps: int = 4
) -> dict:
    """Hydra config of a ``Dreamer4`` matching upstream checkpoint ``args``."""
    target = 'stable_worldmodel.wm.dreamer4'
    H = int(tok_args.get('H', 224))
    if int(tok_args.get('W', H)) != H:
        raise ValueError('only square tokenizers are supported')
    n_latents = int(tok_args.get('n_latents', 16))
    d_bottleneck = int(tok_args.get('d_bottleneck', 32))
    packing = int(dyn_args.get('packing_factor', 2))
    d_model = int(dyn_args.get('d_model_dyn', dyn_args.get('d_model', 256)))
    n_agent = int(dyn_args.get('n_agent', 0))
    cfg = {
        '_target_': f'{target}.Dreamer4',
        'packing_factor': packing,
        'sampling_steps': int(sampling_steps),
        'tau_ctx': 0.0,
        'max_context': int(dyn_args.get('seq_len', 24)),
        'action_dim': 16,
        'tokenizer': {
            '_target_': f'{target}.Dreamer4Tokenizer',
            'img_size': H,
            'patch_size': int(tok_args.get('patch', 4)),
            'channels': int(tok_args.get('C', 3)),
            'd_model': int(tok_args.get('d_model', 256)),
            'n_heads': int(tok_args.get('n_heads', 4)),
            'depth': int(tok_args.get('depth', 6)),
            'n_latents': n_latents,
            'd_bottleneck': d_bottleneck,
            'dropout': 0.0,
            'mlp_ratio': float(tok_args.get('mlp_ratio', 4.0)),
            'time_every': int(tok_args.get('time_every', 1)),
            'latents_only_time': bool(tok_args.get('latents_only_time', True)),
            'mae_p_min': 0.0,
            'mae_p_max': 0.0,
            'input_norm': 'imagenet',
        },
        'dynamics': {
            '_target_': f'{target}.module.Dynamics',
            'd_model': d_model,
            'd_bottleneck': d_bottleneck,
            'd_spatial': d_bottleneck * packing,
            'n_spatial': n_latents // packing,
            'n_register': int(dyn_args.get('n_register', 4)),
            'n_agent': n_agent,
            'n_heads': int(dyn_args.get('n_heads', 4)),
            'depth': int(dyn_args.get('dyn_depth', dyn_args.get('depth', 8))),
            'k_max': int(dyn_args.get('k_max', 8)),
            'dropout': 0.0,
            'mlp_ratio': float(dyn_args.get('mlp_ratio', 4.0)),
            'time_every': int(dyn_args.get('time_every', 4)),
            'lang_dim': int(dyn_args.get('lang_dim', 0)),
            'action_dim': 16,
            'action_clip': 1.0,
        },
    }
    if n_agent > 0:
        cfg['reward_head'] = {
            '_target_': f'{target}.module.RewardHeadMTP',
            'd_model': d_model,
            'L': int(dyn_args.get('reward_L', 8)),
            'num_bins': int(dyn_args.get('reward_num_bins', 101)),
            'mlp_ratio': float(dyn_args.get('reward_mlp_ratio', 2.0)),
            'log_low': float(dyn_args.get('reward_log_low', -8.0)),
            'log_high': float(dyn_args.get('reward_log_high', 8.0)),
            'pool_agent': str(dyn_args.get('reward_pool_agent', 'attn')),
        }
        cfg['policy_head'] = {
            '_target_': f'{target}.module.PolicyHeadMTP',
            'd_model': d_model,
            'L': int(dyn_args.get('bc_L', 8)),
            'act_dim_max': int(dyn_args.get('bc_act_dim', 16)),
            'mlp_ratio': float(dyn_args.get('bc_mlp_ratio', 2.0)),
            'pool_agent': str(dyn_args.get('bc_pool_agent', 'attn')),
        }
    return cfg


def load_mmbench2(
    tokenizer_ckpt: str,
    dynamics_ckpt: str,
    sampling_steps: int = 4,
) -> tuple['Dreamer4', dict]:
    """Build a ``Dreamer4`` from upstream ``tokenizer.pt`` / ``dynamics.pt``.

    Returns the model and its Hydra config, so ``save_pretrained(model,
    run_name, config=cfg)`` makes it loadable with ``load_pretrained``.
    Heads absent from the checkpoint are dropped from the config.
    """
    from hydra.utils import instantiate

    tok = torch.load(tokenizer_ckpt, map_location='cpu', weights_only=False)
    dyn = torch.load(dynamics_ckpt, map_location='cpu', weights_only=False)

    def _args(ckpt):
        a = ckpt.get('args') or {}
        return dict(a) if isinstance(a, dict) else dict(vars(a))

    tok_args, dyn_args = _args(tok), _args(dyn)

    tok_sd = _find_state_dict(tok, ('model', 'state_dict')) or tok
    dyn_sd = (
        _find_state_dict(
            dyn, ('dynamics', 'dyn_model', 'model', 'dyn', 'state_dict')
        )
        or dyn
    )
    rew_sd = _find_state_dict(dyn, ('rew_head', 'reward_head'))
    pol_sd = _find_state_dict(dyn, ('policy_head', 'bc_head'))

    cfg = mmbench2_config(tok_args, dyn_args, sampling_steps=sampling_steps)
    if rew_sd is None:
        cfg.pop('reward_head', None)
    if pol_sd is None:
        cfg.pop('policy_head', None)
    model = instantiate(cfg)

    model.tokenizer.load_state_dict(
        _strip(tok_sd, ('_orig_mod.', 'module.')), strict=True
    )
    model.dynamics.load_state_dict(
        _strip(dyn_sd, ('_orig_mod.', 'module.', 'dynamics.', 'dyn.')),
        strict=True,
    )
    if model.reward_head is not None:
        model.reward_head.load_state_dict(
            _strip(rew_sd, ('module.', 'rew_head.', 'reward_head.')),
            strict=True,
        )
    if model.policy_head is not None:
        model.policy_head.load_state_dict(
            _strip(pol_sd, ('module.', 'policy_head.', 'bc_head.')),
            strict=True,
        )
    return model.eval(), cfg


__all__ = [
    'Dreamer4',
    'Dreamer4Tokenizer',
    'load_mmbench2',
    'make_tau_schedule',
    'mmbench2_config',
    'sample_next_latent',
    'shortcut_forcing_loss',
    'tokenizer_loss',
]

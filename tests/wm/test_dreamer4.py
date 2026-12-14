"""Dreamer 4 (MMBench2 port): model, planning surface, checkpoints, training."""

import importlib.util
import sys
import types
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch

import stable_worldmodel as swm
from stable_worldmodel.wm.dreamer4 import (
    Dreamer4,
    Dreamer4Tokenizer,
    EmaRms,
    load_mmbench2,
    sample_next_latent,
    shortcut_forcing_loss,
    tokenizer_loss,
)
from stable_worldmodel.wm.dreamer4.module import (
    Dynamics,
    PolicyHeadMTP,
    RewardHeadMTP,
)

ROOT = Path(__file__).resolve().parents[2]

TOK_ARGS = dict(
    H=32,
    W=32,
    C=3,
    patch=8,
    d_model=32,
    n_heads=2,
    depth=2,
    n_latents=8,
    d_bottleneck=8,
    mlp_ratio=4.0,
    time_every=1,
)
DYN_ARGS = dict(
    d_model_dyn=32,
    n_heads=2,
    dyn_depth=2,
    mlp_ratio=4.0,
    time_every=1,
    k_max=8,
    n_register=2,
    n_agent=2,
    lang_dim=0,
    packing_factor=2,
    reward_L=2,
    reward_num_bins=11,
    bc_L=2,
    bc_act_dim=16,
    seq_len=6,
)


def _tokenizer(**kw):
    args = dict(
        img_size=32,
        patch_size=8,
        d_model=32,
        n_heads=2,
        depth=2,
        n_latents=8,
        d_bottleneck=8,
    )
    return Dreamer4Tokenizer(**{**args, **kw})


def _dynamics(**kw):
    args = dict(
        d_model=32,
        d_bottleneck=8,
        d_spatial=16,
        n_spatial=4,
        n_register=2,
        n_agent=0,
        n_heads=2,
        depth=2,
        k_max=8,
        time_every=1,
        action_dim=16,
        action_clip=None,
    )
    dyn = Dynamics(**{**args, **kw})
    # the zero-init flow head predicts 0 everywhere; make outputs depend on inputs
    torch.nn.init.normal_(dyn.flow_x_head.weight, std=0.1)
    return dyn


def _model(**kw):
    torch.manual_seed(0)
    args = dict(
        packing_factor=2, sampling_steps=4, max_context=6, action_dim=10
    )
    return Dreamer4(_tokenizer(), _dynamics(), **{**args, **kw}).eval()


def test_encode_rollout_shapes_and_context():
    model = _model()
    B, S, H, T = 2, 3, 2, 4
    info = {
        'pixels': torch.randn(B, S, H, 3, 64, 64),
        'action_history': torch.randn(B, S, H - 1, 10),
    }
    out = model.rollout(info, torch.randn(B, S, T, 10))
    pred = out['predicted_emb']
    assert pred.shape == (B, S, H + T, 4, 16)
    # the first H entries are the encoded context frames
    ctx = model.encode({'pixels': info['pixels'][:, 0]})['emb']
    torch.testing.assert_close(pred[:, 0, :H], ctx)
    assert torch.isfinite(pred).all()


def test_joint_clip_encoding_is_causal():
    """Training encodes clips jointly; frame 0 matches single-frame encoding."""
    model = _model()
    pixels = torch.randn(2, 4, 3, 32, 32)
    joint = model.encode_frames(pixels, independent=False)
    alone = model.encode_frames(pixels, independent=True)
    torch.testing.assert_close(joint[:, 0], alone[:, 0])
    assert not torch.allclose(joint[:, 1:], alone[:, 1:])
    # causal: changing a later frame leaves earlier latents unchanged
    edited = pixels.clone()
    edited[:, 3] += 1.0
    torch.testing.assert_close(
        model.encode_frames(edited, independent=False)[:, :3], joint[:, :3]
    )


def test_kv_cache_matches_full_sequence():
    model = _model()
    past = torch.randn(5, 3, 4, 16)
    acts = torch.randn(5, 4, 16)
    outs = []
    for cache in (True, False):
        torch.manual_seed(1)
        outs.append(
            sample_next_latent(
                model.dynamics,
                past=past,
                sched=model.schedule,
                actions=acts,
                use_kv_cache=cache,
            )
        )
    torch.testing.assert_close(outs[0], outs[1], atol=1e-5, rtol=1e-5)


def test_led_to_actions_convention():
    model = _model()
    a = torch.arange(3 * 10, dtype=torch.float32).view(1, 3, 10)
    a[0, 2, 0] = float('nan')
    led, mask = model.led_to_actions(a)
    assert led.shape == mask.shape == (1, 3, 16)
    assert (led[0, 0] == 0).all() and (mask[0, 0] == 0).all()
    torch.testing.assert_close(led[0, 1, :10], a[0, 0])
    torch.testing.assert_close(led[0, 2, :10], a[0, 1])
    # padded dimensions are masked out
    assert (mask[:, 1:, 10:] == 0).all() and (mask[:, 1:, :10] == 1).all()


def test_rollout_window_only_sees_recent_frames():
    """With max_context=2, imagined frames depend only on the latest frame."""
    model = _model(max_context=2)
    ctx = torch.randn(1, 3, 4, 16)
    ctx_other = ctx.clone()
    ctx_other[:, 0] += 5.0  # change a frame outside the window
    acts = torch.randn(1, 2 + 3, 10)
    torch.manual_seed(0)
    a = model.imagine(ctx, acts)
    torch.manual_seed(0)
    b = model.imagine(ctx_other, acts)
    torch.testing.assert_close(a[:, 3:], b[:, 3:])


def test_goal_planning_cost():
    model = _model()
    cost = swm.planning.ShootingCostEvaluator(model, swm.planning.GoalMSE())
    info = {
        'pixels': torch.randn(2, 3, 1, 3, 32, 32),
        'goal': torch.randn(2, 3, 1, 3, 32, 32),
    }
    with torch.no_grad():
        c = cost.get_cost(info, torch.randn(2, 3, 4, 10))
    assert c.shape == (2, 3) and torch.isfinite(c).all()


def test_losses_backprop_into_dynamics_only():
    model = _model().train()
    assert not model.tokenizer.training
    z1 = model.encode_frames(torch.randn(4, 5, 3, 32, 32))
    led, mask = model.led_to_actions(torch.randn(4, 5, 10))
    loss, aux = shortcut_forcing_loss(
        model.dynamics,
        z1=z1,
        actions=led,
        act_mask=mask,
        B_self=1,
        step=0,
        bootstrap_start=0,
        rms_flow=EmaRms(),
    )
    loss.backward()
    assert aux['bootstrap_mse'] > 0
    assert all(p.grad is None for p in model.tokenizer.parameters())
    assert model.dynamics.spatial_proj.weight.grad is not None

    tok = _tokenizer()
    loss, aux = tokenizer_loss(tok, tok.to_unit(torch.randn(2, 3, 3, 32, 32)))
    loss.backward()
    assert tok.encoder.patch_proj.weight.grad is not None


def test_reward_and_bc_heads():
    dyn = _dynamics(n_agent=2)
    rew = RewardHeadMTP(d_model=32, L=2, num_bins=11)
    pol = PolicyHeadMTP(d_model=32, L=2, act_dim_max=16)
    model = Dreamer4(
        _tokenizer(), dyn, action_dim=10, reward_head=rew, policy_head=pol
    )
    z1 = model.encode_frames(torch.randn(3, 4, 3, 32, 32))
    led, mask = model.led_to_actions(torch.randn(3, 4, 10))
    loss, aux = shortcut_forcing_loss(
        dyn,
        z1=z1,
        actions=led,
        act_mask=mask,
        B_self=0,
        step=0,
        bootstrap_start=0,
        reward_head=rew,
        rewards=torch.rand(3, 4),
        reward_weight=1.0,
        policy_head=pol,
        bc_weight=1.0,
    )
    loss.backward()
    assert aux['reward_loss'] > 0 and aux['bc_loss'] > 0
    assert pol.out.weight.grad is not None and rew.out.weight.grad is not None


def _upstream_checkpoints(tmp_path):
    """Write checkpoints in the upstream (MMBench2) format."""
    from stable_worldmodel.wm.dreamer4.module import Decoder, Encoder

    torch.manual_seed(0)
    common = dict(
        d_model=32,
        n_heads=2,
        depth=2,
        n_latents=8,
        n_patches=16,
        mlp_ratio=4.0,
        time_every=1,
    )
    enc = Encoder(patch_dim=192, d_bottleneck=8, **common)
    dec = Decoder(d_bottleneck=8, d_patch=192, **common)
    tok_sd = {f'_orig_mod.encoder.{k}': v for k, v in enc.state_dict().items()}
    tok_sd |= {
        f'_orig_mod.decoder.{k}': v for k, v in dec.state_dict().items()
    }
    torch.save({'model': tok_sd, 'args': TOK_ARGS}, tmp_path / 'tokenizer.pt')

    dyn = Dynamics(
        d_model=32,
        d_bottleneck=8,
        d_spatial=16,
        n_spatial=4,
        n_register=2,
        n_agent=2,
        n_heads=2,
        depth=2,
        k_max=8,
        time_every=1,
    )
    rew = RewardHeadMTP(d_model=32, L=2, num_bins=11)
    pol = PolicyHeadMTP(d_model=32, L=2, act_dim_max=16)
    torch.save(
        {
            'dynamics': dyn.state_dict(),
            'rew_head': rew.state_dict(),
            'policy_head': pol.state_dict(),
            'args': Namespace(**DYN_ARGS),
        },
        tmp_path / 'dynamics.pt',
    )
    return enc, dyn


def test_load_mmbench2_and_save_pretrained(tmp_path, monkeypatch):
    enc, dyn = _upstream_checkpoints(tmp_path)
    model, cfg = load_mmbench2(
        str(tmp_path / 'tokenizer.pt'), str(tmp_path / 'dynamics.pt')
    )
    assert model.reward_head is not None and model.policy_head is not None
    assert model.max_context == 6 and model.action_dim == 16
    torch.testing.assert_close(
        model.tokenizer.encoder.patch_proj.weight, enc.patch_proj.weight
    )
    torch.testing.assert_close(
        model.dynamics.spatial_proj.weight, dyn.spatial_proj.weight
    )

    monkeypatch.setenv('STABLEWM_HOME', str(tmp_path / 'home'))
    swm.wm.utils.save_pretrained(model, 'mmbench2_test', config=cfg)
    restored = swm.wm.utils.load_pretrained('mmbench2_test').eval()
    info = {'pixels': torch.rand(1, 2, 1, 3, 32, 32)}
    actions = torch.rand(1, 2, 3, 16) * 2 - 1
    outs = []
    for m in (model, restored):
        torch.manual_seed(0)
        with torch.no_grad():
            outs.append(m.rollout(dict(info), actions)['predicted_emb'])
    torch.testing.assert_close(outs[0], outs[1])


def _write_dataset(path):
    from stable_worldmodel.data import LanceWriter

    rng = np.random.default_rng(0)
    with LanceWriter(path) as w:
        for _ in range(4):
            n = 40
            w.write_episode(
                {
                    'pixels': [
                        rng.integers(0, 255, (32, 32, 3), dtype=np.uint8)
                        for _ in range(n)
                    ],
                    'action': [
                        rng.standard_normal(2).astype(np.float32)
                        for _ in range(n)
                    ],
                }
            )


# (tokenizer config, dynamics config, per-stage size overrides, clip frames)
TRAIN_CASES = {
    'upstream': (
        'dreamer4_tokenizer',
        'dreamer4',
        [
            'model.patch_size=8',
            'model.d_model=32',
            'model.n_heads=2',
            'model.depth=1',
            'model.n_latents=8',
            'model.d_bottleneck=8',
            'wm.num_preds=3',
        ],
        [
            'model.dynamics.d_model=32',
            'model.dynamics.n_heads=2',
            'model.dynamics.depth=2',
            'model.dynamics.k_max=8',
            'wm.num_preds=3',
        ],
        4,
    ),
    # the LeWM-matched configs at full model size, 2-frame clips
    'lewm_matched': ('dreamer4_lewm_tokenizer', 'dreamer4_lewm', [], [], 2),
}


@pytest.mark.parametrize('case', list(TRAIN_CASES))
def test_two_stage_training(tmp_path, monkeypatch, case):
    pytest.importorskip('lance')
    import hydra
    import stable_pretraining as spt

    tok_name, dyn_name, tok_over, dyn_over, frames = TRAIN_CASES[case]
    spec = importlib.util.spec_from_file_location(
        'dreamer4_train_test', ROOT / 'scripts/train/dreamer4.py'
    )
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    monkeypatch.setenv('STABLEWM_HOME', str(tmp_path))
    monkeypatch.setattr(spt.get_config(), 'cache_dir', str(tmp_path / 'spt'))
    data = tmp_path / 'toy.lance'
    _write_dataset(data)
    # stand-in for the lpips package: no AlexNet download in tests
    lpips_calls = []

    class _FakeLPIPS(torch.nn.Module):
        def __init__(self, net):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.ones(()))

        def forward(self, a, b):
            lpips_calls.append(a.shape)
            return self.scale * (a - b).abs().mean(dim=(1, 2, 3), keepdim=True)

    monkeypatch.setitem(
        sys.modules, 'lpips', types.SimpleNamespace(LPIPS=_FakeLPIPS)
    )

    common = [
        f'data.dataset.name={data}',
        'data.dataset.keys_to_load=[pixels,action]',
        'data.dataset.keys_to_cache=[action]',
        'data.dataset.frameskip=2',
        'img_size=32',
        'trainer.max_epochs=-1',
        'trainer.max_steps=3',
        'trainer.accelerator=cpu',
        'trainer.devices=1',
        'trainer.precision=32-true',
        '+trainer.limit_val_batches=1',
        '+trainer.enable_progress_bar=false',
        '+trainer.enable_model_summary=false',
        'loader.batch_size=4',
        'num_workers=0',
        'loader.persistent_workers=false',
        'loader.prefetch_factor=null',
        'wandb.enabled=false',
    ]
    config_dir = str(ROOT / 'scripts/train/config')
    with hydra.initialize_config_dir(version_base=None, config_dir=config_dir):
        tok_cfg = hydra.compose(
            tok_name,
            overrides=common
            + ['output_model_name=d4_tok', 'subdir=d4_tok']
            + tok_over,
        )
        dyn_cfg = hydra.compose(
            dyn_name,
            overrides=common
            + [
                'output_model_name=d4',
                'subdir=d4',
                'tokenizer_ckpt=d4_tok/weights_epoch_1.pt',
                'loss.bootstrap_start=0',
            ]
            + dyn_over,
        )
    torch.set_num_threads(1)
    assert tok_cfg.loss.lpips.weight == 0.2
    trainer.run.__wrapped__(tok_cfg)
    # LPIPS on every other frame of each clip
    assert lpips_calls and lpips_calls[0][0] == 4 * ((frames + 1) // 2)
    trainer.run.__wrapped__(dyn_cfg)

    # stopped mid-epoch by max_steps: the final export is weights_epoch_1.pt
    model = swm.wm.utils.load_pretrained('d4/weights_epoch_1.pt').eval()
    assert isinstance(model, Dreamer4)
    assert model.action_dim == 4 and model.max_context == frames
    cost = swm.planning.ShootingCostEvaluator(model, swm.planning.GoalMSE())
    info = {
        'pixels': torch.randn(1, 2, 1, 3, 32, 32),
        'goal': torch.randn(1, 2, 1, 3, 32, 32),
    }
    with torch.no_grad():
        c = cost.get_cost(info, torch.randn(1, 2, 3, 4))
    assert c.shape == (1, 2) and torch.isfinite(c).all()


def test_lewm_matched_configs():
    """The matched configs share LeWM's recipe and component sizes."""
    import hydra
    from omegaconf import OmegaConf

    config_dir = str(ROOT / 'scripts/train/config')
    with hydra.initialize_config_dir(version_base=None, config_dir=config_dir):
        tok_cfg = hydra.compose('dreamer4_lewm_tokenizer')
        dyn_cfg = hydra.compose('dreamer4_lewm')
        lewm = hydra.compose(
            'lewm',
            overrides=[
                'data=maniskill_vision',
                'img_size=128',
                'patch_size=16',
                'wm.history_size=1',
                'optimizer.lr=1e-4',
                'loader.batch_size=1024',
                'trainer.max_epochs=20',
            ],
        )
    for cfg in (tok_cfg, dyn_cfg):
        for key in (
            'img_size',
            'seed',
            'train_split',
            'warmup_ratio',
            'optimizer',
            'loader.batch_size',
            'trainer.max_epochs',
            'trainer.precision',
            'trainer.gradient_clip_val',
            'wm.history_size',
            'wm.num_preds',
            'data.dataset.frameskip',
            'data.dataset.keys_to_load',
        ):
            assert OmegaConf.select(cfg, key) == OmegaConf.select(lewm, key), (
                key
            )

    n = lambda m: sum(p.numel() for p in m.parameters()) / 1e6  # noqa: E731
    tok = hydra.utils.instantiate(tok_cfg.model)
    dyn_cfg.model.tokenizer = tok_cfg.model
    dyn_cfg.model.action_dim = 10
    model = hydra.utils.instantiate(dyn_cfg.model)
    # LeWM: ViT-tiny encoder 5.50M, predictor 10.79M
    assert 5.5 <= n(tok.encoder) <= 6.1
    assert 9.7 <= n(model.dynamics) <= 11.3
    assert model.n_spatial * model.d_spatial == 256

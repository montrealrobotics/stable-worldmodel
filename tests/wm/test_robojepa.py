"""Tests for the RoboJEPA-style world model (frozen V-JEPA 2.1 + L1 predictor)."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

import stable_worldmodel as swm
from stable_worldmodel.wm.robojepa import (
    RoboJEPA,
    RoboJEPAPredictor,
    build_vjepa2_1,
    load_vjepa2_1_weights,
    robojepa_loss,
)

ROOT = Path(__file__).resolve().parents[2]
E = 16  # token width of the small predictor tests


def _predictor(**kw):
    args = dict(
        embed_dim=E, action_dim=3, dim=24, depth=2, num_heads=2, mlp_ratio=2.0
    )
    args.update(kw)
    torch.manual_seed(0)
    return RoboJEPAPredictor(**args)


def test_predictor_is_causal_in_time():
    p = _predictor().eval()
    z = torch.randn(2, 4, 2, 3, E)
    a = torch.randn(2, 4, 3)
    out = p(z, a)
    assert out.shape == z.shape
    z2, a2 = z.clone(), a.clone()
    z2[:, 2:] = torch.randn_like(z2[:, 2:])
    a2[:, 2:] = torch.randn_like(a2[:, 2:])
    out2 = p(z2, a2)
    torch.testing.assert_close(out[:, :2], out2[:, :2])
    assert not torch.allclose(out[:, 2:], out2[:, 2:])
    # the action at frame t conditions output t
    a3 = a.clone()
    a3[:, 1] += 1.0
    out3 = p(z, a3)
    torch.testing.assert_close(out[:, :1], out3[:, :1])
    assert not torch.allclose(out[:, 1], out3[:, 1])
    # outputs are layer-normalized like the targets
    torch.testing.assert_close(
        out.mean(-1), torch.zeros_like(out.mean(-1)), atol=1e-5, rtol=0
    )


def test_predictor_temporal_window():
    p = _predictor(temporal_window=2).eval()
    z = torch.randn(1, 4, 2, 2, E)
    a = torch.randn(1, 4, 3)
    z2 = z.clone()
    z2[:, 0] = torch.randn_like(z2[:, 0])
    out, out2 = p(z, a), p(z2, a)
    # frame 1 attends to frame 0
    assert not torch.allclose(out[:, 1], out2[:, 1])
    # with one layer, frames 2-3 attend to frames 1-3 only
    p1 = _predictor(temporal_window=2, depth=1).eval()
    torch.testing.assert_close(p1(z, a)[:, 2:], p1(z2, a)[:, 2:])


def test_grouped_query_attention():
    p = _predictor(dim=32, num_heads=4, num_kv_heads=2)
    out = p(torch.randn(1, 2, 2, 2, E), torch.randn(1, 2, 3))
    assert out.shape == (1, 2, 2, 2, E)


def test_loss_terms_and_gradients():
    p = _predictor()
    z = torch.randn(3, 4, 2, 2, E)
    a = torch.randn(3, 4, 3)
    tf_only, aux1 = robojepa_loss(p, z, a, rollout_steps=1)
    with torch.no_grad():
        expect = (p(z[:, :3], a[:, :3]) - z[:, 1:]).abs().mean()
    torch.testing.assert_close(aux1['l1_tf'], expect)
    torch.testing.assert_close(tf_only, 0.5 * expect)
    assert set(aux1) == {'l1_tf'}

    g = torch.Generator().manual_seed(0)
    loss, aux = robojepa_loss(p, z, a, rollout_steps=2, generator=g)
    assert set(aux) == {'l1_tf', 'l1_ar2', 'ar_prefix'}
    assert 1 <= aux['ar_prefix'].item() <= 2
    torch.testing.assert_close(loss, 0.5 * aux['l1_tf'] + 0.25 * aux['l1_ar2'])
    loss.backward()
    assert all(q.grad is not None for q in p.parameters())

    # 2-frame clips: no rollout target, teacher forcing only
    _, aux2 = robojepa_loss(p, z[:, :2], a[:, :2], rollout_steps=2)
    assert set(aux2) == {'l1_tf'}


def test_autoregressive_history_is_detached():
    """The rolled-out step does not backpropagate into the first prediction."""
    p = _predictor()
    z = torch.randn(2, 3, 2, 2, E)
    a = torch.randn(2, 3, 3)
    z.requires_grad_(True)
    # tf_weight 0: only the rollout step, whose input history is detached
    loss, _ = robojepa_loss(p, z, a, rollout_steps=2, tf_weight=0.0)
    (gz,) = torch.autograd.grad(loss, z)
    # L=3, K=2: history = frame 0 + the prediction of frame 1, target frame 2
    assert gz[:, :2].abs().sum() == 0
    assert gz[:, 2].abs().sum() > 0


def _model(**kw):
    torch.manual_seed(0)
    args = dict(
        predictor=_predictor(embed_dim=768),
        action_dim=3,
        img_size=32,
        max_context=2,
    )
    args.update(kw)
    return RoboJEPA(**args).eval()


def test_encode_rollout_shapes_and_window():
    m = _model()
    assert not any(p.requires_grad for p in m.encoder.parameters())
    m.train()
    assert not m.encoder.training and m.predictor.training
    m.eval()

    pix = torch.randint(0, 255, (2, 3, 3, 40, 40), dtype=torch.uint8)
    z = m.encode_frames(pix)
    assert z.shape == (2, 3, 2, 2, 768)
    torch.testing.assert_close(
        z.std(-1, unbiased=False), torch.ones(2, 3, 2, 2), atol=1e-3, rtol=0
    )
    # channel-last and ImageNet-normalized inputs encode the same frames
    x = pix.float() / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 1, 3, 1, 1)
    torch.testing.assert_close(
        m.encode_frames((x - mean) / std), z, atol=1e-4, rtol=0
    )
    torch.testing.assert_close(
        m.encode_frames(pix.permute(0, 1, 3, 4, 2)), z, atol=0, rtol=0
    )

    B, S, H, T = 2, 3, 2, 4
    info = {
        'pixels': torch.randn(B, S, H, 3, 32, 32),
        'action_history': torch.randn(B, S, H - 1, 3),
    }
    acts = torch.randn(B, S, T, 3)
    with torch.no_grad():
        out = m.rollout(dict(info), acts)['predicted_emb']
    assert out.shape == (B, S, H + T, 2, 2, 768)
    # step by step with a 2-frame window
    ctx = m.encode_frames(info['pixels'][:, 0])
    all_a = torch.cat([info['action_history'][:, 0], acts[:, 0]], dim=1)
    frames = list(ctx.unbind(1))
    with torch.no_grad():
        for t in range(T):
            n = len(frames)
            past = torch.stack(frames[n - 2 :], 1)
            frames.append(m.predict(past, all_a[:, n - 2 : n])[:, -1])
    torch.testing.assert_close(out[:, 0], torch.stack(frames, 1))
    # every sample shares the context, so the context rows match
    torch.testing.assert_close(out[:, 1, :H], out[:, 0, :H])

    with pytest.raises(ValueError, match='action_history'):
        m.rollout({'pixels': info['pixels']}, acts)


def test_goal_planning_cost():
    m = _model()
    cost = swm.planning.ShootingCostEvaluator(m, swm.planning.GoalMSE())
    info = {
        'pixels': torch.randn(1, 2, 1, 3, 32, 32),
        'goal': torch.randn(1, 2, 1, 3, 32, 32),
    }
    with torch.no_grad():
        c = cost.get_cost(info, torch.randn(1, 5, 3, 3))
    assert c.shape == (1, 5) and torch.isfinite(c).all()


def test_load_encoder_weights(tmp_path, monkeypatch):
    from stable_worldmodel.wm.robojepa import vjepa2_1

    # a 2-layer stand-in for ViT-B keeps the file small
    small = dict(embed_dim=48, depth=2, num_heads=2, mlp_ratio=2)
    monkeypatch.setitem(vjepa2_1.ARCHS, 'vit_base', small)
    enc = build_vjepa2_1('vjepa2_1_vit_base_384')
    state = {
        f'module.backbone.{k}': v + 1.0 for k, v in enc.state_dict().items()
    }
    path = tmp_path / 'enc.pt'
    torch.save({'ema_encoder': state, 'predictor': {}}, path)
    load_vjepa2_1_weights(enc, 'vjepa2_1_vit_base_384', path)
    k = 'blocks.0.attn.qkv.weight'
    torch.testing.assert_close(
        enc.state_dict()[k], state[f'module.backbone.{k}']
    )
    with pytest.raises(ValueError, match='unknown'):
        build_vjepa2_1('vjepa2_1_vit_tiny')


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


def test_training_and_planning(tmp_path, monkeypatch):
    pytest.importorskip('lance')
    import hydra
    import stable_pretraining as spt

    spec = importlib.util.spec_from_file_location(
        'robojepa_train_test', ROOT / 'scripts/train/robojepa.py'
    )
    trainer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(trainer)
    loaded = []
    monkeypatch.setattr(
        trainer,
        'load_vjepa2_1_weights',
        lambda enc, name, path: loaded.append((name, path)),
    )
    monkeypatch.setenv('STABLEWM_HOME', str(tmp_path))
    monkeypatch.setattr(spt.get_config(), 'cache_dir', str(tmp_path / 'spt'))
    data = tmp_path / 'toy.lance'
    _write_dataset(data)

    overrides = [
        f'data.dataset.name={data}',
        'data.dataset.keys_to_load=[pixels,action]',
        'data.dataset.keys_to_cache=[action]',
        'data.dataset.frameskip=2',
        'img_size=32',
        'encoder_ckpt=/nonexistent/enc.pt',
        'model.predictor.dim=24',
        'model.predictor.num_heads=2',
        'model.predictor.depth=1',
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
        'output_model_name=rj',
        'subdir=rj',
    ]
    config_dir = str(ROOT / 'scripts/train/config')
    with hydra.initialize_config_dir(version_base=None, config_dir=config_dir):
        cfg = hydra.compose('robojepa_lewm', overrides=overrides)
    torch.set_num_threads(1)
    trainer.run.__wrapped__(cfg)
    assert loaded == [('vjepa2_1_vit_base_384', '/nonexistent/enc.pt')]

    model = swm.wm.utils.load_pretrained('rj/weights_epoch_1.pt').eval()
    assert isinstance(model, RoboJEPA)
    # 4-frame clips: frameskip 2 x 2-dim actions, 3 context frames in rollouts
    assert model.action_dim == 4 and model.max_context == 3
    cost = swm.planning.ShootingCostEvaluator(model, swm.planning.GoalMSE())
    info = {
        'pixels': torch.randn(1, 2, 1, 3, 32, 32),
        'goal': torch.randn(1, 2, 1, 3, 32, 32),
    }
    with torch.no_grad():
        c = cost.get_cost(info, torch.randn(1, 2, 3, 4))
    assert c.shape == (1, 2) and torch.isfinite(c).all()


def test_lewm_matched_config():
    """The matched config shares LeWM's recipe; the predictor is LeWM-sized."""
    import hydra
    from omegaconf import OmegaConf

    config_dir = str(ROOT / 'scripts/train/config')
    with hydra.initialize_config_dir(version_base=None, config_dir=config_dir):
        cfg = hydra.compose('robojepa_lewm')
        lewm = hydra.compose(
            'lewm',
            overrides=[
                'data=maniskill_vision',
                'img_size=128',
                'wm.history_size=1',
                'optimizer.lr=1e-4',
                'loader.batch_size=1024',
                'trainer.max_epochs=20',
            ],
        )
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
        'data.dataset.frameskip',
        'data.dataset.keys_to_load',
    ):
        assert OmegaConf.select(cfg, key) == OmegaConf.select(lewm, key), key
    assert cfg.data.dataset.num_steps == 4

    cfg.model.action_dim = 10
    pred = hydra.utils.instantiate(cfg.model.predictor)
    n = sum(p.numel() for p in pred.parameters()) / 1e6
    # LeWM's predictor: 10.79M
    assert 10.0 <= n <= 11.5

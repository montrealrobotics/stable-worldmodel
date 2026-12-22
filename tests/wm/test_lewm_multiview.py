"""Multi-view LeWM: config, late fusion, residual prediction and planning goals."""

import importlib.util
import sys
from pathlib import Path

import hydra
import pytest
import torch

from stable_worldmodel.planning import GoalMSE, ShootingCostEvaluator
from stable_worldmodel.wm.lewm import LeWMMultiView, LeWMMultiViewRes

ROOT = Path(__file__).resolve().parents[2]


def load_train_script():
    spec = importlib.util.spec_from_file_location(
        'lewm_train_script_mv', ROOT / 'scripts/train/lewm.py'
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


TRAIN = load_train_script()


def tiny_model(target='LeWMMultiView', config='lewm_multiview', extra=()):
    with hydra.initialize_config_dir(
        version_base=None, config_dir=str(ROOT / 'scripts/train/config')
    ):
        cfg = hydra.compose(
            config_name=config,
            overrides=[
                f'model._target_=stable_worldmodel.wm.lewm.{target}',
                'img_size=16',
                'patch_size=8',
                'wm.history_size=2',
                'model.action_encoder.input_dim=2',
                'model.predictor.depth=1',
                'model.predictor.heads=2',
                'model.predictor.dim_head=8',
                'model.predictor.mlp_dim=32',
                'model.projector.hidden_dim=32',
                'model.pred_proj.hidden_dim=32',
                *extra,
            ],
        )
    assert cfg.model.projector.input_dim == 2 * cfg.embed_dim
    return hydra.utils.instantiate(cfg.model).eval()


def batch(b=2, t=3):
    return {
        'pixels': torch.randn(b, t, 3, 16, 16),
        'pixels_base': torch.randn(b, t, 3, 16, 16),
        'action': torch.randn(b, t, 2),
    }


@pytest.mark.parametrize(
    'target,cls',
    [('LeWMMultiView', LeWMMultiView), ('LeWMMultiViewRes', LeWMMultiViewRes)],
)
def test_both_views_change_latent(target, cls):
    model = tiny_model(target)
    assert isinstance(model, cls)
    data = batch()
    emb = model.encode(dict(data))['emb']
    assert emb.shape == (2, 3, 192)
    for view in ('pixels', 'pixels_base'):
        moved = dict(data)
        moved[view] = data[view] + 1
        assert not torch.allclose(model.encode(moved)['emb'], emb)


def test_fusion_matches_per_view_encoding():
    """One stacked encoder call == encoding each view separately."""
    model = tiny_model()
    data = batch()
    emb = model.encode(dict(data))['emb']
    cls = [
        model.encoder(
            data[v].flatten(0, 1), interpolate_pos_encoding=True
        ).last_hidden_state[:, 0]
        for v in ('pixels', 'pixels_base')
    ]
    ref = model.projector(torch.cat(cls, -1)).view(2, 3, -1)
    assert torch.allclose(emb, ref, atol=1e-5)
    # Frames stay separate: changing one frame only changes its own latent.
    moved = dict(data)
    moved['pixels_base'] = data['pixels_base'].clone()
    moved['pixels_base'][1, 2] += 1
    diff = (model.encode(moved)['emb'] - emb).abs().amax(-1)
    assert diff[1, 2] > 0 and diff.sum() == diff[1, 2]


def test_trains_and_plans_with_goal_views():
    model = tiny_model('LeWMMultiViewRes').train()
    info = model.encode(batch())
    preds = model.predict(
        {'emb': info['emb'][:, :2], 'act_emb': info['act_emb'][:, :2]}
    )['preds']
    loss = (preds - info['emb'][:, 1:].detach()).pow(2).mean()
    loss.backward()
    assert (
        model.encoder.embeddings.patch_embeddings.projection.weight.grad
        is not None
    )

    model.eval()
    cost = ShootingCostEvaluator(model, GoalMSE())
    b, s, h, t = 1, 4, 2, 3
    info = {
        'pixels': torch.randn(b, s, h, 3, 16, 16),
        'pixels_base': torch.randn(b, s, h, 3, 16, 16),
        'goal': torch.randn(b, s, 1, 3, 16, 16),
        'goal_pixels_base': torch.randn(b, s, 1, 3, 16, 16),
        'action_history': torch.randn(b, s, h - 1, 2),
    }
    with torch.no_grad():
        costs = cost.get_cost(info, torch.randn(b, s, t, 2))
    assert costs.shape == (b, s)
    assert torch.isfinite(costs).all()


def test_needs_two_views_starting_with_pixels():
    with pytest.raises(ValueError):
        LeWMMultiView(None, None, None, views=['pixels'])
    with pytest.raises(ValueError):
        LeWMMultiView(None, None, None, views=['pixels_base', 'pixels'])


def compose(config):
    with hydra.initialize_config_dir(
        version_base=None, config_dir=str(ROOT / 'scripts/train/config')
    ):
        return hydra.compose(config_name=config)


def test_cross_view_is_an_ablation_flag():
    """Off in lewm_multiview, on (with a view projector) in lewm_multiview_xview."""
    base, xview = compose('lewm_multiview'), compose('lewm_multiview_xview')
    assert (
        base.loss.cross_view.weight == 0 and base.model.view_projector is None
    )
    assert xview.loss.cross_view.weight > 0
    assert xview.model.view_projector.norm_fn == xview.model.projector.norm_fn
    # Everything the latent depends on is the same in both arms.
    for key in ('views', 'projector', 'predictor', 'pred_proj'):
        assert base.model[key] == xview.model[key]


def test_view_embeddings_only_with_projector():
    data = batch()
    assert 'view_emb' not in tiny_model().encode(dict(data))
    model = tiny_model('LeWMMultiViewRes', 'lewm_multiview_xview')
    out = model.encode(dict(data))
    assert out['view_emb'].shape == (2, 2, 3, 192)  # (V, B, T, D)
    ref = tiny_model('LeWMMultiViewRes', 'lewm_multiview_xview')
    ref.load_state_dict(model.state_dict())
    # The projector does not change the fused latent.
    assert torch.allclose(out['emb'], ref.encode(dict(data))['emb'])


def test_cross_view_loss():
    from stable_worldmodel.wm.loss import SIGReg

    torch.manual_seed(0)
    sigreg = SIGReg(num_proj=64)
    z = torch.randn(1, 256, 2, 8)
    same = z.expand(2, -1, -1, -1)
    loss, inv, reg = TRAIN.cross_view_loss(same, sigreg, lambd=0.05)
    assert inv == 0 and torch.isclose(loss, 0.05 * reg)
    apart = torch.cat([z, z + 1.0])
    _, inv_apart, _ = TRAIN.cross_view_loss(apart, sigreg)
    assert torch.isclose(
        inv_apart, torch.tensor(0.25)
    )  # each view 0.5 from the mean
    # Collapsed embeddings are penalised by SIGReg even when the views agree.
    collapsed = torch.zeros(2, 256, 2, 8)
    _, _, reg_collapsed = TRAIN.cross_view_loss(collapsed, sigreg)
    assert reg_collapsed > 10 * reg
    # Gradients reach the per-view embeddings.
    apart.requires_grad_(True)
    TRAIN.cross_view_loss(apart, sigreg)[0].backward()
    assert apart.grad.abs().sum() > 0


@pytest.mark.parametrize(
    'config',
    ['lewm_multiview', 'lewm_multiview_xview', 'lewm_multiview_xview_concat'],
)
def test_training_step(config):
    """lejepa_forward on both ablation arms: the cross-view loss only in xview,
    and every parameter (the view projector included) gets a gradient."""
    from types import SimpleNamespace

    with hydra.initialize_config_dir(
        version_base=None, config_dir=str(ROOT / 'scripts/train/config')
    ):
        cfg = hydra.compose(
            config,
            overrides=[
                'model._target_=stable_worldmodel.wm.lewm.LeWMMultiViewRes',
                'img_size=16',
                'patch_size=8',
                'wm.history_size=2',
                'model.projector.norm_fn=null',
                'model.pred_proj.norm_fn=null',
                'model.action_encoder.input_dim=2',
                'model.predictor.depth=1',
                'model.predictor.heads=2',
                'model.predictor.dim_head=8',
                'model.predictor.mlp_dim=32',
                'loss.sigreg.kwargs.num_proj=64',
                'gradient_diagnostics_interval=0',
            ],
        )
    model = hydra.utils.instantiate(cfg.model)
    for m in model.predictor.modules():  # AdaLN-zero gates start closed
        if hasattr(m, 'adaLN_modulation'):
            torch.nn.init.normal_(m.adaLN_modulation[-1].weight, std=0.02)
    module = SimpleNamespace(
        model=model,
        sigreg=TRAIN.SIGReg(**cfg.loss.sigreg.kwargs),
        log_dict=lambda *a, **k: None,
        global_step=0,
    )
    b = {
        k: torch.randint(0, 255, (4, 3, 3, 16, 16), dtype=torch.uint8)
        for k in ('pixels', 'pixels_base')
    }
    b['action'] = torch.randn(4, 3, 2)
    out = TRAIN.lejepa_forward(module, b, 'fit', cfg)
    xview = 'xview' in config
    assert ('cross_view_loss' in out) == xview
    if xview:
        expected = (
            out['pred_loss']
            + cfg.loss.sigreg.weight * out['sigreg_loss']
            + out['cross_view_loss']
        )
        assert torch.isclose(out['loss'], expected)
    out['loss'].backward()
    missing = [
        n
        for n, p in model.named_parameters()
        if p.requires_grad and (p.grad is None or not p.grad.any())
    ]
    assert not missing, missing


def test_concat_views_latent_is_the_view_embeddings():
    cfg = compose('lewm_multiview_xview_concat')
    assert cfg.loss.sigreg.weight == 0  # only the cross-view SIGReg
    assert cfg.loss.cross_view.weight > 0
    model = tiny_model('LeWMMultiViewRes', 'lewm_multiview_xview_concat')
    assert model.fusion == 'concat_views'
    assert isinstance(model.projector, torch.nn.Identity)
    out = model.encode(batch())
    assert out['emb'].shape == (2, 3, 2 * 192)
    v = out['view_emb']
    assert torch.equal(out['emb'], torch.cat([v[0], v[1]], -1))
    preds = model.predict(
        {'emb': out['emb'][:, :2], 'act_emb': out['act_emb'][:, :2]}
    )['preds']
    assert preds.shape == (2, 2, 2 * 192)


def test_concat_views_needs_view_projector():
    with pytest.raises(ValueError):
        LeWMMultiView(
            None,
            None,
            None,
            views=['pixels', 'pixels_base'],
            fusion='concat_views',
        )
    with pytest.raises(ValueError):
        LeWMMultiView(
            None, None, None, views=['pixels', 'pixels_base'], fusion='mean'
        )


@pytest.mark.parametrize('config', ['lewm_multiview', 'lewm_multiview_xview'])
def test_latent_dim_option(config):
    """Default latent = embed_dim; latent_dim=384 keeps the projector output as
    wide as its input (2 x 192), like the concat arm."""
    data = batch()
    assert (
        tiny_model('LeWMMultiViewRes', config)
        .encode(dict(data))['emb']
        .shape[-1]
        == 192
    )
    model = tiny_model('LeWMMultiViewRes', config, extra=['latent_dim=384'])
    out = model.encode(dict(data))
    assert out['emb'].shape == (2, 3, 384)
    preds = model.predict(
        {'emb': out['emb'][:, :2], 'act_emb': out['act_emb'][:, :2]}
    )['preds']
    assert preds.shape == (2, 2, 384)
    if 'view_emb' in out:  # per-view embeddings keep embed_dim
        assert out['view_emb'].shape[-1] == 192


def test_concat_latent_matches_wide_projector_arms():
    cfg = compose('lewm_multiview_xview_concat')
    wide = compose('lewm_multiview_xview')
    assert (
        cfg.latent_dim == 2 * cfg.embed_dim
        and wide.latent_dim == wide.embed_dim
    )

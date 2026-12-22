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


load_train_script()


def tiny_model(target='LeWMMultiView'):
    with hydra.initialize_config_dir(
        version_base=None, config_dir=str(ROOT / 'scripts/train/config')
    ):
        cfg = hydra.compose(
            config_name='lewm_multiview',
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

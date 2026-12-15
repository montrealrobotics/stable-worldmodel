"""Tests for the RoPE / local-window LeWM predictor (rope_predictor.py)."""

import pytest
import torch
from torch import nn

from stable_worldmodel.wm.lewm.lewm_res import LeWMRes
from stable_worldmodel.wm.lewm.module import Embedder, Predictor
from stable_worldmodel.wm.lewm.rope_predictor import RoPEPredictor, rope

D = 16


def _predictor(**kw):
    args = dict(
        num_frames=5,
        depth=2,
        heads=2,
        mlp_dim=32,
        input_dim=D,
        hidden_dim=D,
        dim_head=8,
        dropout=0.0,
    )
    args.update(kw)
    torch.manual_seed(0)
    p = RoPEPredictor(**args).eval()
    # AdaLN-zero starts as an identity block; randomize it so tests see attention.
    for blk in p.layers:
        nn.init.normal_(blk.adaLN_modulation[-1].weight, std=0.2)
        nn.init.normal_(blk.adaLN_modulation[-1].bias, std=0.2)
    return p


def _inputs(T, B=3, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, T, D, generator=g), torch.randn(B, T, D, generator=g)


def test_same_constructor_and_call_as_lewm_predictor():
    """Every lewm.yaml predictor argument is accepted, and forward(x, c) keeps shapes."""
    kw = dict(
        num_frames=3,
        depth=2,
        heads=4,
        mlp_dim=32,
        input_dim=D,
        hidden_dim=24,
        output_dim=D,
        dim_head=8,
        dropout=0.1,
        emb_dropout=0.0,
        inner_norm=True,
    )
    old, new = Predictor(**kw), RoPEPredictor(**kw)
    x, c = _inputs(3)
    assert new(x, c).shape == old(x, c).shape == (3, 3, D)
    assert new.num_frames == 3  # LeWM.rollout reads it as the history size


def test_causal():
    p = _predictor()
    x, c = _inputs(6)
    out = p(x, c)
    x2, c2 = x.clone(), c.clone()
    x2[:, 4:] += 3.0 * torch.randn_like(x2[:, 4:])
    c2[:, 4:] += 3.0 * torch.randn_like(c2[:, 4:])
    out2 = p(x2, c2)
    assert torch.allclose(out[:, :4], out2[:, :4], atol=1e-6)
    assert not torch.allclose(out[:, 4:], out2[:, 4:], atol=1e-3)


def test_window_limits_reach_of_one_layer():
    """depth 1, window 3: frame t sees frames t-2..t only."""
    p = _predictor(depth=1, temporal_window=3)
    x, c = _inputs(7)
    x2 = x.clone()
    x2[:, 0] += 3.0 * torch.randn_like(
        x2[:, 0]
    )  # random: LayerNorm hides a uniform shift
    out, out2 = p(x, c), p(x2, c)
    assert not torch.allclose(out[:, 2], out2[:, 2], atol=1e-4)
    assert torch.allclose(out[:, 3:], out2[:, 3:], atol=1e-6)


def test_window_reach_grows_with_depth():
    """depth 2, window 3: frame 0 reaches frame 4 through layer 1 (documented)."""
    p = _predictor(depth=2, temporal_window=3)
    x, c = _inputs(7)
    x2 = x.clone()
    x2[:, 0] += 3.0 * torch.randn_like(
        x2[:, 0]
    )  # random: LayerNorm hides a uniform shift
    out, out2 = p(x, c), p(x2, c)
    assert not torch.allclose(out[:, 4], out2[:, 4], atol=1e-4)
    assert torch.allclose(out[:, 5:], out2[:, 5:], atol=1e-6)


def test_window_defaults_to_num_frames():
    """Unset window = history size; explicit None = whole past."""
    assert _predictor(num_frames=5).temporal_window == 5
    assert _predictor(num_frames=3).temporal_window == 3
    assert _predictor(temporal_window=None).temporal_window is None
    x, c = _inputs(9)
    assert torch.allclose(
        _predictor(num_frames=4)(x, c),
        _predictor(num_frames=4, temporal_window=4)(x, c),
        atol=1e-6,
    )
    assert not torch.allclose(
        _predictor(num_frames=4)(x, c),
        _predictor(num_frames=4, temporal_window=None)(x, c),
        atol=1e-4,
    )


def test_window_none_is_plain_causal():
    x, c = _inputs(6)
    assert torch.allclose(
        _predictor(temporal_window=None)(x, c),
        _predictor(temporal_window=6)(x, c),
        atol=1e-6,
    )


@pytest.mark.parametrize('offset', [1, 7, 250])
def test_output_does_not_depend_on_position_offset(offset):
    """RoPE: only frame distances matter, so a sliding window can keep its keys."""
    p = _predictor(temporal_window=4, qk_norm=True)
    x, c = _inputs(6)
    base = p(x, c)
    shifted = p(x, c, pos=torch.arange(6) + offset)
    assert torch.allclose(base, shifted, atol=1e-4)


def test_long_clip_matches_planning_window_for_one_layer():
    """depth 1: the last output of a long clip equals the planner's window of the last frames."""
    p = _predictor(depth=1, temporal_window=5)
    x, c = _inputs(9)
    full = p(x, c)[:, -1]
    window = p(x[:, -5:], c[:, -5:])[:, -1]
    assert torch.allclose(full, window, atol=1e-5)


def test_order_matters():
    """Unlike no positions at all, RoPE tells frames apart by time."""
    p = _predictor(depth=1)
    x, c = _inputs(4)
    perm = torch.tensor([1, 0, 2, 3])
    assert not torch.allclose(
        p(x, c)[:, -1], p(x[:, perm], c[:, perm])[:, -1], atol=1e-4
    )


def test_rope_preserves_norm_and_is_relative():
    g = torch.Generator().manual_seed(0)
    q, k = torch.randn(2, 5, 8, generator=g), torch.randn(2, 5, 8, generator=g)
    pos = torch.arange(5)
    assert torch.allclose(rope(q, pos).norm(dim=-1), q.norm(dim=-1), atol=1e-5)
    s1 = rope(q, pos) @ rope(k, pos).transpose(-1, -2)
    s2 = rope(q, pos + 13) @ rope(k, pos + 13).transpose(-1, -2)
    assert torch.allclose(s1, s2, atol=1e-4)


@pytest.mark.parametrize(
    'kw', [{'norm': 'rms'}, {'qk_norm': True}, {'inner_norm': False}]
)
def test_options_build_and_run(kw):
    p = _predictor(temporal_window=3, **kw)
    x, c = _inputs(5)
    assert torch.isfinite(p(x, c)).all()


def test_rejects_bad_options():
    with pytest.raises(ValueError):
        _predictor(temporal_window=0)
    with pytest.raises(ValueError):
        _predictor(norm='batch')
    with pytest.raises(ValueError):
        _predictor(temporal_window='5')


def test_gradients_reach_all_parameters():
    p = _predictor(temporal_window=3, qk_norm=True).train()
    x, c = _inputs(5)
    p(x, c).pow(2).mean().backward()
    missing = [n for n, w in p.named_parameters() if w.grad is None]
    assert not missing


def test_lewm_res_predict_and_rollout_with_rope_predictor():
    """Plugs into LeWMRes like module.Predictor: predict shapes and a history-5 rollout."""
    torch.manual_seed(0)

    class Enc(nn.Module):
        """Stand-in for the HF ViT: returns a CLS-like token from pixels."""

        def __init__(self):
            super().__init__()
            self.lin = nn.Linear(3 * 4 * 4, D)

        def forward(self, pixels, interpolate_pos_encoding=True):
            out = self.lin(pixels.flatten(1))[:, None]

            class Output:
                last_hidden_state = out

            return Output

    model = LeWMRes(
        encoder=Enc(),
        predictor=_predictor(num_frames=5, temporal_window=5),
        action_encoder=Embedder(input_dim=2, smoothed_dim=2, emb_dim=D),
    ).eval()
    B, S, H, T = 2, 3, 5, 4
    info = {
        'pixels': torch.randn(B, S, H, 3, 4, 4),
        'action_history': torch.randn(B, S, H - 1, 2),
    }
    with torch.no_grad():
        out = model.rollout(info, torch.randn(B, S, T, 2), history_size=5)
    assert out['predicted_emb'].shape == (B, S, H + T, D)
    assert torch.isfinite(out['predicted_emb']).all()

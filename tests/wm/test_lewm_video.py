import os
import sys
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from stable_worldmodel.wm.lewm import LeWMVideo
from stable_worldmodel.wm.lewm.module import Embedder
from stable_worldmodel.wm.lewm.rope_predictor import RoPEPredictor
from stable_worldmodel.wm.lewm.st_video_encoder import STVideoEncoder

D = 32


def _model(history=5, seed=0):
    torch.manual_seed(seed)
    enc = STVideoEncoder(
        image_size=32,
        patch_size=8,
        dim=D,
        depth=2,
        heads=2,
        mlp_dim=64,
        temporal_window=5,
    )
    for block in enc.blocks:  # activate time mixing (zero at init)
        nn.init.normal_(block.attn_t.proj.weight, std=0.2)
    pred = RoPEPredictor(
        num_frames=history,
        depth=2,
        heads=2,
        mlp_dim=64,
        input_dim=D,
        hidden_dim=D,
        output_dim=D,
        dim_head=16,
        temporal_window=1,
    )
    for block in pred.layers:  # AdaLN-zero: make the blocks do something
        nn.init.normal_(block.adaLN_modulation[-1].weight, std=0.2)
    return LeWMVideo(
        encoder=enc,
        predictor=pred,
        action_encoder=Embedder(input_dim=2, emb_dim=D),
    ).eval()


def _pixels(B=2, T=6, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, T, 3, 32, 32, generator=g)


def test_clip_vs_frames():
    m = _model()
    px = _pixels()
    act = torch.randn(2, 6, 2)
    clip = m.encode({'pixels': px, 'action': act})['emb']
    assert clip.shape == (2, 6, D)
    frames = m.encode({'pixels': px})['emb']  # goal path: frame by frame
    torch.testing.assert_close(frames[:, 0], clip[:, 0])  # 1-frame clip
    assert (frames[:, 1:] - clip[:, 1:]).abs().max() > 1e-4  # time mixed
    per = torch.cat(
        [m.encode({'pixels': px[:, t : t + 1]})['emb'] for t in range(6)], 1
    )
    torch.testing.assert_close(frames, per)
    explicit = m.encode({'pixels': px, 'action': act}, clip=False)['emb']
    torch.testing.assert_close(explicit, frames)


def test_repeated_goal_frames_equal_single_goal():
    m = _model()
    goal = _pixels(T=1)
    one = m.encode({'pixels': goal})['emb']
    rep = m.encode({'pixels': goal.expand(-1, 3, -1, -1, -1)})['emb']
    torch.testing.assert_close(rep[:, -1], one[:, 0])


def test_predictor_uses_one_token():
    """Window 1: prediction t depends only on token t and action t."""
    m = _model()
    emb = torch.randn(2, 5, D)
    act = torch.randn(2, 5, D)
    out = m.predict({'emb': emb, 'act_emb': act})['preds']
    emb2 = emb.clone()
    emb2[:, 2] += torch.randn_like(emb2[:, 2])
    out2 = m.predict({'emb': emb2, 'act_emb': act})['preds']
    changed = (out - out2).abs().amax(dim=(0, 2)) > 1e-5
    assert changed.tolist() == [False, False, True, False, False]
    single = m.predict({'emb': emb[:, 3:4], 'act_emb': act[:, 3:4]})['preds']
    torch.testing.assert_close(single[:, 0], out[:, 3], atol=1e-5, rtol=1e-5)


def test_rollout_chains_single_steps():
    m = _model()
    B, S, H, T = 2, 3, 5, 4
    px = _pixels(B=B, T=H).unsqueeze(1).expand(B, S, H, 3, 32, 32)
    info = {'pixels': px, 'action_history': torch.randn(B, S, H - 1, 2)}
    plan = torch.randn(B, S, T, 2)
    with torch.no_grad():
        out = m.rollout(dict(info), plan)['predicted_emb']
    assert out.shape == (B, S, H + T, D)
    # context = the clip's video tokens (history encoded jointly)
    ctx = m.encode({'pixels': px[:, 0], 'action': torch.zeros(B, H, 2)})
    torch.testing.assert_close(out[:, 0, :H], ctx['emb'])
    # each step = predictor on the previous token alone
    acts = m.action_encoder(
        torch.cat([info['action_history'], plan], 2).flatten(0, 1)
    ).unflatten(0, (B, S))
    tok = out[:, :, H - 1]
    for t in range(T):
        a = acts[:, :, H - 1 + t]
        nxt = m.predict(
            {
                'emb': tok.reshape(B * S, 1, D),
                'act_emb': a.reshape(B * S, 1, D),
            }
        )['preds']
        tok = nxt.reshape(B, S, D)
        torch.testing.assert_close(out[:, :, H + t], tok, atol=1e-5, rtol=1e-5)


def test_training_step_with_config():
    """lewm_video.yaml builds, and lejepa_forward trains all parameters."""
    import hydra
    from hydra import compose, initialize_config_dir

    root = os.path.join(os.path.dirname(__file__), '..', '..')
    sys.path.insert(0, os.path.join(root, 'scripts', 'train'))
    try:
        import lewm as train_lewm
    finally:
        sys.path.pop(0)
    conf = os.path.abspath(os.path.join(root, 'scripts', 'train', 'config'))
    with initialize_config_dir(config_dir=conf, version_base=None):
        cfg = compose(
            'lewm_video',
            overrides=[
                'img_size=32',
                'patch_size=8',
                'wm.history_size=1',
                'data.dataset.frameskip=1',
                'wm.history_size=5',
                'model.projector.norm_fn=null',
                'model.pred_proj.norm_fn=null',
                'model.action_encoder.input_dim=2',
                'model.encoder.depth=2',
                'model.predictor.depth=2',
                'loss.sigreg.kwargs.num_proj=64',
                'gradient_diagnostics_interval=0',
            ],
        )
    model = hydra.utils.instantiate(cfg.model)
    assert isinstance(model, LeWMVideo)
    assert model.predictor.temporal_window == 1
    assert model.encoder.temporal_window == 5
    for block in model.encoder.blocks:
        nn.init.normal_(block.attn_t.proj.weight, std=0.02)
    for block in model.predictor.layers:  # AdaLN-zero gates start closed
        nn.init.normal_(block.adaLN_modulation[-1].weight, std=0.02)
    module = SimpleNamespace(
        model=model,
        sigreg=train_lewm.SIGReg(**cfg.loss.sigreg.kwargs),
        log_dict=lambda *a, **k: None,
        global_step=0,
    )
    batch = {
        'pixels': torch.randint(0, 255, (4, 6, 3, 32, 32), dtype=torch.uint8),
        'action': torch.randn(4, 6, 2),
    }
    out = train_lewm.lejepa_forward(module, batch, 'fit', cfg)
    assert out['emb'].shape == (4, 6, 192)
    out['loss'].backward()
    missing = [
        n
        for n, p in model.named_parameters()
        if p.requires_grad and (p.grad is None or not p.grad.any())
    ]
    assert not missing, missing


@pytest.mark.parametrize('clip', [True, False])
def test_encode_dtype_and_keys(clip):
    m = _model()
    info = m.encode(
        {'pixels': _pixels(), 'action': torch.randn(2, 6, 2)}, clip=clip
    )
    assert set(info) >= {'emb', 'act_emb'}

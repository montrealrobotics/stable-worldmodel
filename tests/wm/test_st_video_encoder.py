import pytest
import torch
from torch import nn

from stable_worldmodel.wm.lewm.st_video_encoder import (
    STVideoEncoder,
    window_mask,
)


def _encoder(depth=2, window=5, temporal=True, seed=0, **kw):
    """Small encoder; ``temporal`` gives the temporal projections random
    weights (they start at zero), so time mixing is active."""
    torch.manual_seed(seed)
    enc = STVideoEncoder(
        image_size=32,
        patch_size=8,
        dim=64,
        depth=depth,
        heads=2,
        mlp_dim=128,
        temporal_window=window,
        **kw,
    ).eval()
    if temporal:
        for block in enc.blocks:
            nn.init.normal_(block.attn_t.proj.weight, std=0.2)
    return enc


def _clip(B=2, T=6, size=32, seed=1):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, T, 3, size, size, generator=g)


def test_shapes_and_single_image():
    enc = _encoder()
    out = enc(_clip())
    assert out.shape == (2, 6, 1 + 16, 64)
    image = _clip(T=1)[:, 0]
    assert enc(image).shape == (2, 1, 17, 64)


def test_init_is_per_frame_vit():
    """Zero-init temporal output: every frame is encoded on its own."""
    enc = _encoder(temporal=False)
    clip = _clip()
    joint = enc(clip)
    per_frame = torch.stack([enc(clip[:, t])[:, 0] for t in range(6)], 1)
    torch.testing.assert_close(joint, per_frame, atol=1e-5, rtol=1e-5)


def test_spatial_path_matches_hf_vit():
    """With zero temporal output the encoder is the HF ViT LeWM uses."""
    from stable_pretraining.backbone.utils import vit_hf

    hf = vit_hf(
        'tiny', patch_size=16, image_size=128, use_mask_token=False
    ).eval()
    enc = STVideoEncoder(image_size=128, patch_size=16).eval()
    e = hf.embeddings
    with torch.no_grad():
        enc.patch_embed.load_state_dict(
            e.patch_embeddings.projection.state_dict()
        )
        enc.cls_token.copy_(e.cls_token)
        enc.pos_embed.copy_(e.position_embeddings)
        for blk, layer in zip(enc.blocks, hf.layers):
            att = layer.attention
            qkv = [att.q_proj, att.k_proj, att.v_proj]
            blk.attn_s.qkv.weight.copy_(torch.cat([m.weight for m in qkv]))
            blk.attn_s.qkv.bias.copy_(torch.cat([m.bias for m in qkv]))
            blk.attn_s.proj.load_state_dict(att.o_proj.state_dict())
            blk.norm_s.load_state_dict(layer.layernorm_before.state_dict())
            blk.norm_mlp.load_state_dict(layer.layernorm_after.state_dict())
            blk.mlp[0].load_state_dict(layer.mlp.fc1.state_dict())
            blk.mlp[2].load_state_dict(layer.mlp.fc2.state_dict())
        enc.norm.load_state_dict(hf.layernorm.state_dict())
    clip = _clip(B=2, T=3, size=128)
    ref = hf(clip.flatten(0, 1)).last_hidden_state.unflatten(0, (2, 3))
    torch.testing.assert_close(enc(clip), ref, atol=1e-4, rtol=1e-4)


def test_param_count_close_to_vit_tiny():
    enc = STVideoEncoder()
    n = sum(p.numel() for p in enc.parameters())
    # ViT-tiny at 128 px ~5.5M; each block adds a 192-wide attention (~148k)
    assert 7.0e6 < n < 7.5e6, n


def test_causal():
    enc = _encoder(depth=3, window=None)
    clip = _clip()
    out = enc(clip)
    changed = clip.clone()
    changed[:, 3] += torch.randn_like(changed[:, 3])
    out2 = enc(changed)
    torch.testing.assert_close(out[:, :3], out2[:, :3])
    assert (out[:, 3:] - out2[:, 3:]).abs().amax(dim=(0, 2, 3)).min() > 1e-4


def test_one_frame_clip_is_first_token():
    enc = _encoder(depth=3)
    clip = _clip()
    torch.testing.assert_close(enc(clip[:, :1]), enc(clip)[:, :1])
    torch.testing.assert_close(enc(clip[:, 0]), enc(clip)[:, :1])


def _reach(enc, T=8, t=7):
    """Earliest frame whose change moves frame t's video token."""
    clip = _clip(T=T)
    base = enc(clip)[:, t, 0]
    for s in range(T):
        changed = clip.clone()
        changed[:, s] += torch.randn_like(changed[:, s])
        if (enc(changed)[:, t, 0] - base).abs().max() > 1e-5:
            return s
    return None


def test_window_reach():
    assert _reach(_encoder(depth=1, window=3)) == 5  # frames 5, 6, 7
    assert _reach(_encoder(depth=2, window=3)) == 3  # 2 hops of 2 frames
    assert _reach(_encoder(depth=1, window=None)) == 0


def test_window_one_is_per_frame():
    enc = _encoder(depth=2, window=1)
    clip = _clip()
    per_frame = torch.cat([enc(clip[:, t]) for t in range(6)], 1)
    torch.testing.assert_close(enc(clip), per_frame, atol=1e-5, rtol=1e-5)


def test_sliding_window_matches_long_clip_depth1():
    """Depth 1: frame t of a long clip equals the last frame of its window."""
    enc = _encoder(depth=1, window=5)
    clip = _clip(T=12)
    long = enc(clip)
    for t in (4, 8, 11):
        short = enc(clip[:, t - 4 : t + 1])
        torch.testing.assert_close(
            long[:, t], short[:, -1], atol=1e-5, rtol=1e-5
        )


def test_pos_offset_invariance():
    enc = _encoder(depth=2)
    clip = _clip()
    out = enc(clip)
    for offset in (1, 250):
        shifted = enc(clip, pos=torch.arange(6) + offset)
        torch.testing.assert_close(out, shifted, atol=1e-4, rtol=1e-4)


def test_frame_order_matters():
    enc = _encoder(depth=2)
    clip = _clip()
    swapped = clip[:, [1, 0, 2, 3, 4, 5]]
    assert (enc(clip)[:, -1] - enc(swapped)[:, -1]).abs().max() > 1e-4


def test_window_mask():
    m = window_mask(4, 2)
    expected = torch.tensor(
        [[1, 0, 0, 0], [1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1]],
        dtype=torch.bool,
    )
    assert torch.equal(m, expected)
    assert torch.equal(window_mask(3, None), torch.ones(3, 3).bool().tril())


@pytest.mark.parametrize('window', [0, -1, '5', 2.0])
def test_bad_window_rejected(window):
    with pytest.raises(ValueError):
        STVideoEncoder(temporal_window=window)


def test_bad_image_size_rejected():
    with pytest.raises(ValueError):
        STVideoEncoder(image_size=100, patch_size=16)
    enc = _encoder()
    with pytest.raises(ValueError):
        enc(_clip(size=40))


def test_gradients():
    enc = _encoder(temporal=False).train()
    enc(_clip()).pow(2).mean().backward()
    # zero-init: the temporal projection learns first
    assert enc.blocks[0].attn_t.proj.weight.grad.abs().max() > 0
    enc = _encoder(temporal=True).train()
    enc(_clip()).pow(2).mean().backward()
    missing = [
        n
        for n, p in enc.named_parameters()
        if p.grad is None or p.grad.abs().max() == 0
    ]
    assert not missing, missing

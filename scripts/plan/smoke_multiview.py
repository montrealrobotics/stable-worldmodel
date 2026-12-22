"""Smoke test of the multi-view pipeline on real ManiSkill (needs a GPU / Vulkan).

1. env: OverheadPushT through PushTSWMEnv with extra_views (base camera, fov
   1.0), no expert: reset + a few steps; checks pixels / pixels_base / goal /
   goal_pixels_base shapes, that the two views differ and that the goal view
   differs from the current one.
2. model: a tiny LeWMMultiViewRes (lewm_multiview config) encodes those real
   frames and scores random plans with the planning cost (goal views included).
3. data (with --dataset): reads a --add-column pixels_base dataset and checks
   that pixels_base re-renders from the saved state like the env renders it.

Writes <out>/env_views.png (rows: reset + steps; columns: pixels, pixels_base,
goal, goal_pixels_base) and, with --dataset, <out>/dataset_views.png.

    python scripts/plan/smoke_multiview.py --out smoke [--dataset mv_test.lance]
"""

import argparse
import io
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
KEYS = ('pixels', 'pixels_base', 'goal', 'goal_pixels_base')


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--dataset', type=Path, default=None)
    p.add_argument('--steps', type=int, default=3)
    p.add_argument('--image-size', type=int, default=128)
    p.add_argument(
        '--checks',
        default='env,model',
        help='Comma list of env, model, dataset. ManiSkill cannot enable GPU '
        'PhysX (dataset) after CPU PhysX (env) in one process: run dataset '
        'in its own call.',
    )
    return p.parse_args()


def grid(rows, path):
    from PIL import Image

    img = np.concatenate([np.concatenate(r, axis=1) for r in rows], axis=0)
    Image.fromarray(img).save(path)


def check_env(args):
    from stable_worldmodel.envs.maniskill.pusht import PushTSWMEnv

    env = PushTSWMEnv(
        image_size=args.image_size,
        camera_name='overhead_camera',
        env_id='OverheadPushT-v1',
        control_mode='pd_ee_delta_xy',
        sim_backend='physx_cpu',
        extra_views={'pixels_base': {'camera': 'base_camera', 'fov': 1.0}},
    )
    # In evals the world's AddPixelsWrapper puts render() into info['pixels'].
    _, info = env.reset(seed=0)
    infos = [{**info, 'pixels': env.render()}]
    for _ in range(args.steps):
        info = env.step(env.action_space.sample())[-1]
        infos.append({**info, 'pixels': env.render()})
    env.close()
    shape = (args.image_size, args.image_size, 3)
    for i, info in enumerate(infos):
        for key in KEYS:
            assert info[key].shape == shape, (i, key, info[key].shape)
            assert info[key].dtype == np.uint8, (i, key, info[key].dtype)
        diff = np.abs(info['pixels'].astype(int) - info['pixels_base']).mean()
        assert diff > 5, f'step {i}: overhead and base views look the same'
    goal_diff = np.abs(
        infos[0]['pixels_base'].astype(int) - infos[0]['goal_pixels_base']
    ).mean()
    assert goal_diff > 0.5, 'goal base view equals the current base view'
    grid(
        [[info[k] for k in KEYS] for info in infos], args.out / 'env_views.png'
    )
    print(f'[env] ok: {len(infos)} frames, goal view diff {goal_diff:.1f}')
    return infos


def check_model(infos):
    import hydra
    import torch

    sys.path.insert(0, str(ROOT / 'scripts' / 'train'))
    import lewm  # noqa: F401  (registers config resolvers)

    from stable_worldmodel.planning import GoalMSE, ShootingCostEvaluator

    with hydra.initialize_config_dir(
        version_base=None, config_dir=str(ROOT / 'scripts/train/config')
    ):
        cfg = hydra.compose(
            config_name='lewm_multiview',
            overrides=[
                'model._target_=stable_worldmodel.wm.lewm.LeWMMultiViewRes',
                'img_size=128',
                'wm.history_size=1',
                'model.action_encoder.input_dim=2',
                'model.predictor.depth=1',
            ],
        )
    model = hydra.utils.instantiate(cfg.model).eval()
    # AdaLN-zero gates start closed, so an untrained predictor ignores actions
    # and every plan costs the same; open them to check actions reach the cost.
    for m in model.predictor.modules():
        if hasattr(m, 'adaLN_modulation'):
            torch.nn.init.normal_(m.adaLN_modulation[-1].weight, std=0.02)

    def img(key):
        x = torch.from_numpy(infos[0][key]).permute(2, 0, 1).float() / 255
        return x[None, None, None]  # (B=1, S=1, T=1, C, H, W)

    s = 8
    info = {k: img(k).expand(1, s, 1, -1, -1, -1).contiguous() for k in KEYS}
    info['goal'] = img('goal').expand(1, s, 1, -1, -1, -1).contiguous()
    with torch.no_grad():
        costs = ShootingCostEvaluator(model, GoalMSE()).get_cost(
            info, torch.randn(1, s, 3, 2)
        )
    assert costs.shape == (1, s) and torch.isfinite(costs).all()
    assert costs.std() > 0, (
        'all plans got the same cost: actions do not reach it'
    )
    print(f'[model] ok: costs {costs.squeeze(0).tolist()}')


def check_dataset(args):
    import json

    import gymnasium as gym
    import lance
    import torch
    from PIL import Image

    from stable_worldmodel.envs.maniskill import overhead_pusht  # noqa: F401

    meta = json.loads(args.dataset.with_suffix('.collection.json').read_text())
    view = meta['views']['pixels_base']
    tab = lance.dataset(str(args.dataset)).take(
        list(range(0, 200, 25)), columns=['pixels', 'pixels_base', 'state']
    )

    def decode(b):
        return np.array(Image.open(io.BytesIO(b)).convert('RGB'))

    pixels = [decode(b) for b in tab.column('pixels').to_pylist()]
    base = [decode(b) for b in tab.column('pixels_base').to_pylist()]
    states = np.stack(tab.column('state').to_pylist()).astype(np.float32)
    camera = {'width': view['image_size'], 'height': view['image_size']}
    if view.get('camera_fov') is not None:
        camera['fov'] = view['camera_fov']
    env = gym.make(
        'OverheadPushT-v1',
        num_envs=len(states),
        obs_mode='rgb',
        sim_backend='physx_cuda',
        control_mode='pd_ee_delta_xy',
        include_base_camera=True,
        sensor_configs={'base_camera': camera},
    ).unwrapped
    env.reset(seed=0)
    env.set_state(torch.as_tensor(states, device=env.device))
    env.scene._gpu_apply_all()
    env.scene.px.gpu_update_articulation_kinematics()
    env.scene._gpu_fetch_all()
    sensors = env._get_obs_sensor_data()
    rendered = sensors['base_camera']['rgb'].cpu().numpy()
    mae = float(np.abs(rendered.astype(int) - np.stack(base)).mean())
    assert mae < 3, f'pixels_base does not match the saved states (MAE {mae})'
    over = sensors['overhead_camera']['rgb'].cpu().numpy()
    mae_o = float(np.abs(over.astype(int) - np.stack(pixels)).mean())
    assert mae_o < 3, f'pixels does not match the saved states (MAE {mae_o})'
    grid(
        [[p, b] for p, b in zip(pixels, base)], args.out / 'dataset_views.png'
    )
    print(f'[data] ok: pixels_base MAE {mae:.2f}, pixels MAE {mae_o:.2f}')


def main():
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    checks = set(args.checks.split(','))
    if checks - {'env', 'model', 'dataset'}:
        raise ValueError(f'unknown checks: {checks}')
    if 'env' in checks or 'model' in checks:
        infos = check_env(args)
        if 'model' in checks:
            check_model(infos)
    if 'dataset' in checks:
        if args.dataset is None:
            raise ValueError('the dataset check needs --dataset')
        check_dataset(args)
    print(f'smoke ok: {sorted(checks)}')


if __name__ == '__main__':
    main()

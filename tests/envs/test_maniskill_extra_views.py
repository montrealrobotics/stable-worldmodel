"""ManiSkillSWMEnv extra_views (multi-view eval) with a fake ManiSkill scene."""

import gymnasium as gym
import numpy as np
import pytest
import torch

from stable_worldmodel.envs.maniskill import wrapper as wrapper_module
from stable_worldmodel.envs.maniskill.wrapper import (
    ManiSkillSWMEnv,
    ManiSkillTask,
)

SIZE = 8
TARGET_X = 9.0


def value(obj_x, camera):
    """Fake render: overhead shows obj_x * 10, the base camera 255 minus it."""
    v = int(obj_x * 10)
    return v if camera == 'overhead_camera' else 255 - v


class FakeBase:
    device = 'cpu'
    gpu_sim_enabled = False

    def __init__(self, cameras):
        self.cameras = cameras
        self.single_action_space = gym.spaces.Box(-1, 1, (2,), np.float32)
        self.obj_x = 1.0
        self.agent = type(
            'Agent',
            (),
            {'controller': type('C', (), {'reset': lambda self: None})()},
        )()

    def get_obs(self):
        return {
            'agent': {'qpos': torch.zeros(1, 3)},
            'extra': {'obj_x': torch.tensor([[self.obj_x]])},
            'sensor_data': {
                c: {
                    'rgb': torch.full(
                        (1, SIZE, SIZE, 3),
                        value(self.obj_x, c),
                        dtype=torch.uint8,
                    )
                }
                for c in self.cameras
            },
        }

    def get_state(self):
        return torch.tensor([[self.obj_x]])

    def set_state(self, state):
        self.obj_x = float(state[0, 0])


class FakeEnv:
    def __init__(self, cameras):
        self.unwrapped = FakeBase(cameras)

    def reset(self, seed=None, options=None):
        self.unwrapped.obj_x = 1.0
        return self.unwrapped.get_obs(), {'success': torch.tensor([False])}

    def step(self, action):
        self.unwrapped.obj_x += 1.0
        info = {'success': torch.tensor([False])}
        f = torch.tensor([False])
        return self.unwrapped.get_obs(), torch.tensor([0.0]), f, f, info

    def close(self):
        pass


class FakeTask(ManiSkillTask):
    def object_pose(self, base):
        return torch.tensor([[base.obj_x]])

    def set_object_pose(self, base, raw_pose):
        base.obj_x = float(raw_pose[0, 0])

    def target_object_pose(self, base):
        return torch.tensor([[TARGET_X]])

    def eef_position(self, base):
        return torch.zeros(1, 3)

    def errors(self, base, goal_pose, goal_eef_position):
        return {'object_position_error': 0.0}

    def reached(self, errors):
        return False


class FakeSWMEnv(ManiSkillSWMEnv):
    task_cls = FakeTask


@pytest.fixture
def make(monkeypatch):
    calls = {}

    def fake_make(env_id, **kwargs):
        calls.update(kwargs)
        cameras = ['overhead_camera']
        if kwargs.get('include_base_camera'):
            cameras.append('base_camera')
        return FakeEnv(cameras)

    monkeypatch.setattr(wrapper_module.gym, 'make', fake_make)

    def build(**kwargs):
        env = FakeSWMEnv(
            image_size=SIZE,
            camera_name='overhead_camera',
            env_id='OverheadPushT-v1',
            control_mode='pd_ee_delta_xy',
            **kwargs,
        )
        return env, calls

    monkeypatch.setattr(wrapper_module, 'overhead_pusht', None, raising=False)
    return build


@pytest.fixture(autouse=True)
def no_overhead_import(monkeypatch):
    import sys
    import types

    name = 'stable_worldmodel.envs.maniskill.overhead_pusht'
    monkeypatch.setitem(sys.modules, name, types.ModuleType(name))


def test_extra_view_cameras_and_native_goal(make):
    env, calls = make(
        extra_views={'pixels_base': {'camera': 'base_camera', 'fov': 1.0}}
    )
    assert calls['include_base_camera'] is True
    assert calls['sensor_configs'] == {
        'overhead_camera': {'width': SIZE, 'height': SIZE},
        'base_camera': {'width': SIZE, 'height': SIZE, 'fov': 1.0},
    }
    _, info = env.reset(seed=0)
    assert (info['pixels_base'] == value(1.0, 'base_camera')).all()
    assert (info['goal'] == value(TARGET_X, 'overhead_camera')).all()
    assert (info['goal_pixels_base'] == value(TARGET_X, 'base_camera')).all()
    assert info['pixels_base'].shape == (SIZE, SIZE, 3)
    assert (env.render() == value(1.0, 'overhead_camera')).all()

    _, _, _, _, info = env.step(np.zeros(2, np.float32))
    assert (info['pixels_base'] == value(2.0, 'base_camera')).all()
    assert (info['goal_pixels_base'] == value(TARGET_X, 'base_camera')).all()


def test_dataset_goal_state_sets_goal_view(make):
    env, _ = make(extra_views={'pixels_base': {'camera': 'base_camera'}})
    env.reset(seed=0)
    env._set_state(np.array([3.0], np.float32))
    env._set_goal_state(np.array([5.0], np.float32))
    assert (env._goal_views['pixels_base'] == value(5.0, 'base_camera')).all()
    # the live view is restored to the planning start
    assert (env._views['pixels_base'] == value(3.0, 'base_camera')).all()
    info = env._view_info()
    assert set(info) == {'pixels_base', 'goal_pixels_base'}


def test_no_extra_views_adds_nothing(make):
    env, calls = make()
    assert calls['sensor_configs'] == {'width': SIZE, 'height': SIZE}
    _, info = env.reset(seed=0)
    assert not any(k.endswith('pixels_base') for k in info)


@pytest.mark.parametrize(
    'views',
    [
        {'base': {'camera': 'base_camera'}},
        {'pixels_base': {'camera': 'overhead_camera'}},
    ],
)
def test_bad_extra_views(make, views):
    with pytest.raises(ValueError):
        make(extra_views=views)


def test_goal_cache_key_ignores_extra_views(make):
    """Multi-view evals reuse the goal cache of the same eval without them."""
    plain, _ = make()
    plain_kwargs = plain.goal_cache_env_kwargs()
    multi, _ = make(
        extra_views={'pixels_base': {'camera': 'base_camera', 'fov': 1.0}}
    )
    assert multi._planning_env_kwargs != plain._planning_env_kwargs
    assert multi.goal_cache_env_kwargs() == plain_kwargs

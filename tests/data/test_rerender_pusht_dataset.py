"""rerender_pusht_dataset.py with a fake ManiSkill env (no simulator needed)."""

import io
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

lance = pytest.importorskip('lance')
pa = pytest.importorskip('pyarrow')

SCRIPT = Path(__file__).parents[2] / 'scripts' / 'data'
STATE = 4
SIZE = 8


def frame(value, camera):
    """Fake render: overhead = state value, base camera = 255 - value."""
    v = value if camera == 'overhead_camera' else 255 - value
    return np.full((SIZE, SIZE, 3), v, np.uint8)


class FakeEnv:
    def __init__(self, num_envs, cameras):
        self.num_envs = num_envs
        self.cameras = cameras
        self.device = 'cpu'
        self.state = torch.zeros(num_envs, STATE)
        px = types.SimpleNamespace(
            gpu_update_articulation_kinematics=lambda: None
        )
        self.scene = types.SimpleNamespace(
            _gpu_apply_all=lambda: None, _gpu_fetch_all=lambda: None, px=px
        )

    def reset(self, seed=None):
        pass

    def get_state(self):
        return self.state

    def set_state(self, state):
        self.state = state.clone()

    def _get_obs_sensor_data(self):
        values = self.state[:, 0].round().to(torch.uint8).numpy()
        return {
            c: {
                'rgb': torch.from_numpy(
                    np.stack([frame(v, c) for v in values])
                )
            }
            for c in self.cameras
        }


def fake_make(env_id, num_envs, include_base_camera=False, **kwargs):
    cameras = ['overhead_camera'] + (
        ['base_camera'] if include_base_camera else []
    )
    return types.SimpleNamespace(unwrapped=FakeEnv(num_envs, cameras))


def jpeg(a):
    buf = io.BytesIO()
    Image.fromarray(a).save(buf, format='JPEG', quality=95)
    return buf.getvalue()


def decode(b):
    return np.array(Image.open(io.BytesIO(b)).convert('RGB'))


@pytest.fixture
def source(tmp_path, monkeypatch):
    n = 10
    values = np.arange(n) * 20 + 10
    states = np.zeros((n, STATE), np.float32)
    states[:, 0] = values
    table = pa.table(
        {
            'episode_idx': pa.array([0] * 5 + [1] * 5, pa.int64()),
            'step_idx': pa.array(list(range(5)) * 2, pa.int64()),
            'pixels': pa.array(
                [jpeg(frame(v, 'overhead_camera')) for v in values],
                pa.binary(),
            ),
            'state': pa.FixedSizeListArray.from_arrays(
                pa.array(states.reshape(-1)), STATE
            ),
        }
    )
    path = tmp_path / 'src.lance'
    lance.write_dataset(table, str(path))
    eps = pa.table({'episode_idx': pa.array([0, 1], pa.int64())})
    lance.write_dataset(eps, str(tmp_path / 'src_episodes.lance'))
    (tmp_path / 'src.collection.json').write_text(
        json.dumps({'camera_name': 'overhead_camera', 'image_size': SIZE})
    )

    import gymnasium

    monkeypatch.setattr(gymnasium, 'make', fake_make)
    pkg = 'stable_worldmodel.envs.maniskill'
    fake = types.ModuleType(f'{pkg}.overhead_pusht')
    monkeypatch.setitem(sys.modules, f'{pkg}.overhead_pusht', fake)
    if pkg in sys.modules:
        monkeypatch.setattr(
            sys.modules[pkg], 'overhead_pusht', fake, raising=False
        )
    monkeypatch.syspath_prepend(str(SCRIPT))
    return path, values


def run(monkeypatch, *argv):
    import rerender_pusht_dataset as script

    monkeypatch.setattr(sys, 'argv', ['rerender', *argv])
    script.main()


def test_add_column_keeps_pixels(source, tmp_path, monkeypatch):
    path, values = source
    out = tmp_path / 'mv.lance'
    run(
        monkeypatch,
        '--source',
        str(path),
        '--output',
        str(out),
        '--image-size',
        str(SIZE),
        '--num-envs',
        '4',
        '--add-column',
        'pixels_base',
    )
    t = lance.dataset(str(out)).to_table()
    assert t.column_names == [
        'episode_idx',
        'step_idx',
        'pixels',
        'state',
        'pixels_base',
    ]
    assert (
        t.column('pixels').to_pylist()
        == lance.dataset(str(path)).to_table().column('pixels').to_pylist()
    )
    base = np.stack([decode(b) for b in t.column('pixels_base').to_pylist()])
    assert np.abs(base[:, 0, 0, 0].astype(int) - (255 - values)).max() <= 2
    meta = json.loads(out.with_suffix('.collection.json').read_text())
    assert meta['camera_name'] == 'overhead_camera'  # pixels' camera unchanged
    view = meta['views']['pixels_base']
    assert view['camera_name'] == 'base_camera'
    assert (
        max(view['verify_mae']) < 2
    )  # overhead re-render matched saved pixels
    assert (tmp_path / 'mv_episodes.lance').exists()


def test_replace_pixels(source, tmp_path, monkeypatch):
    path, values = source
    out = tmp_path / 'base.lance'
    run(
        monkeypatch,
        '--source',
        str(path),
        '--output',
        str(out),
        '--image-size',
        str(SIZE),
        '--num-envs',
        '4',
    )
    t = lance.dataset(str(out)).to_table()
    assert t.column_names == ['episode_idx', 'step_idx', 'pixels', 'state']
    px = np.stack([decode(b) for b in t.column('pixels').to_pylist()])
    assert np.abs(px[:, 0, 0, 0].astype(int) - (255 - values)).max() <= 2
    meta = json.loads(out.with_suffix('.collection.json').read_text())
    assert meta['camera_name'] == 'base_camera'


def test_add_column_rejects_bad_name(source, tmp_path, monkeypatch):
    path, _ = source
    with pytest.raises(ValueError):
        run(
            monkeypatch,
            '--source',
            str(path),
            '--output',
            str(tmp_path / 'x.lance'),
            '--add-column',
            'pixels',
        )

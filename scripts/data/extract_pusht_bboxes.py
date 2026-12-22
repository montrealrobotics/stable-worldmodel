"""Add per-object segmentation masks and boxes to an OverheadPushT dataset.

Like rerender_pusht_dataset.py, this loads every row's saved simulator state
(`state`) into a batched GPU OverheadPushT-v1 env (no physics steps), but it
renders the dataset's camera with ManiSkill's segmentation texture. Segmentation
ids are grouped into objects through `env.segmentation_id_map`:

    robot      all articulation links (panda + stick)
    <name>     every other actor by its name, e.g. the pushed `tee` and the
               visual-only `goal_tee` (exact names are printed at start)

Table and ground actors are dropped (background).

The output is a copy of the source dataset (every column, same row order, same
`_episodes` side table) with these columns added:
    mask           PNG uint8 label map, 0 = background, k + 1 = objects[k].
                   Not named pixels_* on purpose, so image transforms that
                   touch every pixels* column leave it alone.
    bbox_<obj>     int16[4] visible box (x0, y0, x1, y1) in pixels, x1/y1
                   exclusive; all -1 when the object is not visible
    area_<obj>     int32 visible pixel count
The collection JSON is copied with an `objects` list (mask value k + 1 =
objects[k]) and an `object_masks` entry. Masks/boxes are VISIBLE (modal): an
object behind the arm loses those pixels.

Use stable_worldmodel.data.objects.object_images to turn (pixels, mask) into
per-object images for encoding.

Check: the first --verify-batches batches compare the re-rendered RGB with the
saved pixels (MAE ~1 = JPEG noise), as in rerender_pusht_dataset.py.

Example:
    python scripts/data/extract_pusht_bboxes.py \
        --source $SCRATCH/le-wm/datasets/overhead_rgb_noisy_replay_100k.lance \
        --output $SCRATCH/le-wm/datasets/overhead_rgb_noisy_replay_100k_objmask.lance
"""

import argparse
import io
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

DROP = ('table', 'ground')


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--num-envs', type=int, default=256)
    p.add_argument('--verify-batches', type=int, default=2)
    p.add_argument('--limit', type=int, default=None, help='Rows (for tests).')
    p.add_argument('--control-mode', default='pd_ee_delta_xy')
    p.add_argument('--encode-threads', type=int, default=8)
    return p.parse_args()


def object_groups(env):
    """Map segmentation ids to object names: links -> robot, actors by name."""
    from mani_skill.utils.structs import Link

    groups = {}
    for seg_id, obj in env.segmentation_id_map.items():
        name = 'robot' if isinstance(obj, Link) else obj.name
        if any(d in name.lower() for d in DROP):
            continue
        groups.setdefault(name, []).append(int(seg_id))
    return groups


def boxes_from_labels(labels, num_objects):
    """labels (N, H, W) int, 0 = background, k = object k-1.

    Returns boxes (N, K, 4) int16 (x0, y0, x1, y1; -1 if absent), areas (N, K).
    """
    import torch

    n, h, w = labels.shape
    boxes = torch.full((n, num_objects, 4), -1, dtype=torch.int16)
    areas = torch.zeros((n, num_objects), dtype=torch.int32)
    for k in range(num_objects):
        m = labels == k + 1
        rows, cols = m.any(2), m.any(1)  # (N, H), (N, W)
        present = rows.any(1)
        y0 = rows.int().argmax(1)
        y1 = h - rows.flip(1).int().argmax(1)
        x0 = cols.int().argmax(1)
        x1 = w - cols.flip(1).int().argmax(1)
        b = torch.stack([x0, y0, x1, y1], 1).to(torch.int16)
        b[~present] = -1
        boxes[:, k] = b.cpu()
        areas[:, k] = m.sum((1, 2)).int().cpu()
    return boxes.numpy(), areas.numpy()


def main():
    args = parse_args()
    import gymnasium as gym
    import lance
    import pyarrow as pa
    import torch
    from PIL import Image

    from stable_worldmodel.envs.maniskill import overhead_pusht  # noqa: F401

    if args.output.exists():
        raise FileExistsError(args.output)
    src = lance.dataset(str(args.source))
    schema = src.schema
    if 'state' not in schema.names or 'pixels' not in schema.names:
        raise ValueError('source needs `state` and `pixels` columns')
    total = src.count_rows() if args.limit is None else args.limit

    meta_src = args.source.with_suffix('.collection.json')
    meta = json.loads(meta_src.read_text()) if meta_src.exists() else {}
    camera_name = meta.get('camera_name', 'overhead_camera')
    image_size = meta.get('image_size', 128)
    camera = {'width': image_size, 'height': image_size}
    fov = (meta.get('rerender') or {}).get('camera_fov')
    if fov is not None:
        camera['fov'] = fov
    print(f'camera {camera_name} {camera}', flush=True)

    env = gym.make(
        'OverheadPushT-v1',
        num_envs=args.num_envs,
        obs_mode='rgb+segmentation',
        render_mode='rgb_array',
        sim_backend='physx_cuda',
        control_mode=args.control_mode,
        include_base_camera=camera_name == 'base_camera',
        include_overhead_hr=camera_name == 'overhead_camera_hr',
        sensor_configs={camera_name: camera},
    ).unwrapped
    env.reset(seed=0)
    state_size = env.get_state().shape[-1]
    if state_size != schema.field('state').type.list_size:
        raise ValueError(
            f'env state size {state_size} != dataset '
            f'{schema.field("state").type.list_size}'
        )

    groups = object_groups(env)
    objects = sorted(groups)
    print(f'objects (segmentation ids): {groups}', flush=True)
    lut = torch.zeros(
        max(env.segmentation_id_map) + 1, dtype=torch.uint8, device=env.device
    )
    for k, name in enumerate(objects):
        lut[groups[name]] = k + 1

    def render(states):
        n = len(states)
        batch = torch.as_tensor(states, device=env.device)
        if n < args.num_envs:  # pad the last batch with copies
            pad = batch[-1:].expand(args.num_envs - n, -1)
            batch = torch.cat([batch, pad])
        env.set_state(batch)
        # Push poses/joints to PhysX, refresh link poses from qpos, read back.
        env.scene._gpu_apply_all()
        env.scene.px.gpu_update_articulation_kinematics()
        env.scene._gpu_fetch_all()
        cam = env._get_obs_sensor_data()[camera_name]
        seg = cam['segmentation'][:n, ..., 0].long()
        return cam['rgb'][:n], lut[seg]

    new_fields = [pa.field('mask', pa.binary())]
    for name in objects:
        new_fields.append(pa.field(f'bbox_{name}', pa.list_(pa.int16(), 4)))
        new_fields.append(pa.field(f'area_{name}', pa.int32()))
    out_schema = pa.schema(list(schema) + new_fields)

    def png(label):
        buf = io.BytesIO()
        Image.fromarray(label).save(buf, format='PNG')
        return buf.getvalue()

    def decode(blob):
        return np.array(Image.open(io.BytesIO(blob)).convert('RGB'))

    encoder = ThreadPoolExecutor(args.encode_threads)
    stats = {'rows': 0, 'verify_mae': []}
    visible = np.zeros(len(objects))
    started = time.perf_counter()

    def batches():
        done = 0
        for index, rb in enumerate(src.to_batches(batch_size=args.num_envs)):
            if done >= total:
                break
            rb = rb.slice(0, min(rb.num_rows, total - done))
            states = (
                rb.column('state')
                .flatten()
                .to_numpy()
                .reshape(rb.num_rows, -1)
            )
            rgb, labels = render(states.astype(np.float32))
            if index < args.verify_batches:
                saved = np.stack(
                    list(encoder.map(decode, rb.column('pixels').to_pylist()))
                )
                mae = float(
                    np.abs(
                        rgb.cpu().numpy().astype(int) - saved.astype(int)
                    ).mean()
                )
                stats['verify_mae'].append(mae)
                print(
                    f'verify batch {index}: RGB MAE {mae:.3f} (JPEG ~1)',
                    flush=True,
                )
            boxes, areas = boxes_from_labels(labels, len(objects))
            visible[:] += (areas > 0).sum(0)
            cols = [rb.column(n) for n in schema.names]
            masks = list(encoder.map(png, labels.cpu().numpy()))
            cols.append(pa.array(masks, pa.binary()))
            for k in range(len(objects)):
                cols.append(
                    pa.FixedSizeListArray.from_arrays(
                        pa.array(boxes[:, k].reshape(-1), pa.int16()), 4
                    )
                )
                cols.append(pa.array(areas[:, k], pa.int32()))
            done += rb.num_rows
            stats['rows'] = done
            if index % 50 == 0:
                rate = done / (time.perf_counter() - started)
                print(
                    f'{done}/{total} rows, {rate:.0f} rows/s, '
                    f'ETA {(total - done) / rate / 3600:.2f}h',
                    flush=True,
                )
            yield pa.record_batch(cols, schema=out_schema)

    reader = pa.RecordBatchReader.from_batches(out_schema, batches())
    lance.write_dataset(
        reader, str(args.output), schema=out_schema, mode='create'
    )

    episodes = args.source.with_name(args.source.stem + '_episodes.lance')
    if episodes.exists():
        ep = lance.dataset(str(episodes)).to_table()
        if args.limit is not None:  # keep only episodes present in the output
            import pyarrow.compute as pc

            present = pa.array(
                np.unique(
                    lance.dataset(str(args.output))
                    .to_table(columns=['episode_idx'])
                    .column('episode_idx')
                    .to_numpy()
                )
            )
            ep = ep.filter(
                pc.is_in(ep.column('episode_idx'), value_set=present)
            )
        lance.write_dataset(
            ep,
            str(args.output.with_name(args.output.stem + '_episodes.lance')),
            mode='create',
        )

    meta['objects'] = objects
    meta['object_masks'] = {
        'source': str(args.source),
        'segmentation_ids': groups,
        'mask_values': '0 background, k + 1 = objects[k]',
        'bbox_format': 'x0, y0, x1, y1 pixels, x1/y1 exclusive, -1 = hidden',
        'visible_frac': {
            name: float(visible[k] / max(stats['rows'], 1))
            for k, name in enumerate(objects)
        },
        'seconds': time.perf_counter() - started,
        **stats,
    }
    args.output.with_suffix('.collection.json').write_text(
        json.dumps(meta, indent=2) + '\n'
    )
    print(f'Wrote {stats["rows"]} rows to {args.output}')
    print(f'visible fraction: {meta["object_masks"]["visible_frac"]}')


if __name__ == '__main__':
    main()

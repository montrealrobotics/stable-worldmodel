"""Plot frames, object masks, boxes and per-object crops of an objmask dataset.

Reads a dataset written by scripts/data/extract_pusht_bboxes.py and saves one
PNG: a row per sampled frame with
    frame + visible boxes | label mask | one crop per object (object_images)

Example:
    python scripts/visualization/show_object_masks.py \
        --dataset overhead_rgb_noisy_replay_100k_objmask_test.lance \
        --out objmask_test.png --rows 8
"""

import argparse
import io
import json
from pathlib import Path

import numpy as np


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--rows', type=int, default=8)
    p.add_argument('--crop-size', type=int, default=64)
    p.add_argument('--seed', type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    import lance
    import matplotlib

    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import torch
    from matplotlib import patches
    from PIL import Image

    from stable_worldmodel.data.objects import object_images

    meta = json.loads(args.dataset.with_suffix('.collection.json').read_text())
    objects = meta['objects']
    ds = lance.dataset(str(args.dataset))
    n = ds.count_rows()
    rng = np.random.default_rng(args.seed)
    rows = np.sort(rng.choice(n, size=min(args.rows, n), replace=False))
    tab = ds.take(rows.tolist(), columns=['pixels', 'mask'])

    def decode(blob, mode):
        return np.array(Image.open(io.BytesIO(blob)).convert(mode))

    pixels = np.stack(
        [decode(b, 'RGB') for b in tab.column('pixels').to_pylist()]
    )
    labels = np.stack([decode(b, 'L') for b in tab.column('mask').to_pylist()])
    ids = list(range(1, len(objects) + 1))
    out = object_images(
        torch.from_numpy(pixels).permute(0, 3, 1, 2).float() / 255,
        torch.from_numpy(labels).long(),
        ids,
        mode='crop',
        crop_size=args.crop_size,
    )
    crops = out['images'].permute(0, 1, 3, 4, 2).clamp(0, 1).numpy()
    boxes = out['boxes'].numpy() * pixels.shape[1]

    colors = plt.cm.tab10(np.arange(len(objects)) % 10)
    cmap = matplotlib.colors.ListedColormap(
        np.concatenate([[[0, 0, 0, 1]], colors])
    )
    ncols = 2 + len(objects)
    fig, axes = plt.subplots(
        len(rows), ncols, figsize=(2.2 * ncols, 2.2 * len(rows)), squeeze=False
    )
    for i, row in enumerate(rows):
        ax = axes[i, 0]
        ax.imshow(pixels[i])
        for k in range(len(objects)):
            if out['visible'][i, k]:
                x0, y0, x1, y1 = boxes[i, k]
                ax.add_patch(
                    patches.Rectangle(
                        (x0 - 0.5, y0 - 0.5),
                        x1 - x0,
                        y1 - y0,
                        fill=False,
                        edgecolor=colors[k],
                        linewidth=1.5,
                    )
                )
        ax.set_ylabel(f'row {row}', fontsize=8)
        axes[i, 1].imshow(
            labels[i],
            cmap=cmap,
            vmin=0,
            vmax=len(objects),
            interpolation='nearest',
        )
        for k, name in enumerate(objects):
            ax = axes[i, 2 + k]
            ax.imshow(crops[i, k])
            if i == 0:
                ax.set_title(name, fontsize=9, color=colors[k])
    axes[0, 0].set_title('frame + boxes', fontsize=9)
    axes[0, 1].set_title('mask', fontsize=9)
    for ax in axes.flat:
        ax.set_xticks([])
        ax.set_yticks([])
    fig.tight_layout()
    fig.savefig(args.out, dpi=120)
    print(f'saved {args.out} ({len(rows)} frames, objects {objects})')


if __name__ == '__main__':
    main()

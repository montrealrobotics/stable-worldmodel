"""Per-object images from frames and segmentation label masks.

Datasets made by scripts/data/extract_pusht_bboxes.py carry a `mask` column (a
PNG label map, 0 = background, k + 1 = objects[k], with `objects` in the
collection JSON). Load it next to `pixels` (keys_to_load: [pixels, mask, ...]);
LanceDataset decodes it like any image, to (T, 3, H, W) uint8 with the label in
every channel. Then, on the batch:

    labels = mask_labels(batch['mask'])
    ids = object_ids(meta['objects'], ['tee', 'robot'])
    out = object_images(batch['pixels'], labels, ids, mode='crop', crop_size=64)
    out['images']   # (B, T, K, C, 64, 64)

Masks are visible (modal) masks: pixels of an object hidden behind another are
not part of it, and a fully hidden object has visible False and a blank image.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn.functional as F


def mask_labels(mask: torch.Tensor) -> torch.Tensor:
    """Decoded mask column (..., C, H, W) or (..., H, W) -> labels (..., H, W) long."""
    if mask.ndim >= 3 and mask.shape[-3] in (1, 3, 4):
        mask = mask[..., 0, :, :]
    return mask.long()


def object_ids(objects: Sequence[str], names: Sequence[str]) -> list[int]:
    """Label values of `names`, given the dataset's `objects` list."""
    missing = [n for n in names if n not in objects]
    if missing:
        raise KeyError(f'{missing} not in dataset objects {list(objects)}')
    return [list(objects).index(n) + 1 for n in names]


def object_boxes(labels: torch.Tensor, ids: Sequence[int]):
    """Visible boxes of each object.

    Args:
        labels: (..., H, W) label map.
        ids: K label values.

    Returns:
        boxes (..., K, 4) float pixel (x0, y0, x1, y1), x1/y1 exclusive, zeros
        where hidden; visible (..., K) bool.
    """
    h, w = labels.shape[-2:]
    ids_t = torch.as_tensor(list(ids), device=labels.device)
    m = labels.unsqueeze(-3) == ids_t.view(-1, 1, 1)  # (..., K, H, W)
    rows, cols = m.any(-1), m.any(-2)  # (..., K, H), (..., K, W)
    visible = rows.any(-1)
    y0 = rows.int().argmax(-1)
    y1 = h - rows.flip(-1).int().argmax(-1)
    x0 = cols.int().argmax(-1)
    x1 = w - cols.flip(-1).int().argmax(-1)
    boxes = torch.stack([x0, y0, x1, y1], -1).float()
    return boxes * visible.unsqueeze(-1), visible


def object_images(
    pixels: torch.Tensor,
    labels: torch.Tensor,
    ids: Sequence[int],
    *,
    mode: str = 'masked',
    crop_size: int = 64,
    pad: float = 0.15,
    min_size: float = 8.0,
    background: float = 0.0,
) -> dict[str, torch.Tensor]:
    """Split frames into one image per object.

    Args:
        pixels: (..., C, H, W) frames, uint8 or float (normalised is fine).
        labels: (..., H', W') label map; resized (nearest) to H, W if needed.
        ids: K label values to extract (see object_ids).
        mode: 'masked' keeps the full frame and blanks every pixel that is not
            the object; 'crop' also cuts a square around the object's visible
            box (side = longest box side * (1 + 2 * pad), at least min_size
            pixels) and resizes it to crop_size.
        background: value for blanked pixels (and crop area outside the frame).

    Returns:
        images (..., K, C, S, S) in pixels' dtype (float for 'crop'),
        visible (..., K) bool, boxes (..., K, 4) visible boxes in [0, 1]
        (x0, y0, x1, y1), crop_boxes (..., K, 4) the cropped squares in [0, 1]
        ('crop' only). Hidden objects get a background-only image.
    """
    if mode not in ('masked', 'crop'):
        raise ValueError(f'mode must be masked or crop, got {mode!r}')
    *lead, c, h, w = pixels.shape
    if labels.shape[-2:] != (h, w):
        flat = labels.reshape(-1, 1, *labels.shape[-2:]).float()
        labels = F.interpolate(flat, size=(h, w), mode='nearest')
        labels = labels.long().reshape(*lead, h, w)
    ids_t = torch.as_tensor(list(ids), device=labels.device)
    k = len(ids_t)
    keep = (labels.unsqueeze(-3) == ids_t.view(-1, 1, 1)).unsqueeze(-3)
    # keep: (..., K, 1, H, W); frames: (..., 1, C, H, W)
    frames = pixels.unsqueeze(-4)
    fill = torch.tensor(background, dtype=pixels.dtype, device=pixels.device)
    masked = torch.where(keep, frames, fill)  # (..., K, C, H, W)

    boxes, visible = object_boxes(labels, ids)
    scale = torch.tensor([w, h, w, h], device=boxes.device, dtype=boxes.dtype)
    out = {'visible': visible, 'boxes': boxes / scale}
    if mode == 'masked':
        out['images'] = masked
        return out

    # Square crop around each visible box, via an affine sampling grid.
    centre_x = (boxes[..., 0] + boxes[..., 2]) / 2
    centre_y = (boxes[..., 1] + boxes[..., 3]) / 2
    side = (boxes[..., 2:] - boxes[..., :2]).amax(-1) * (1 + 2 * pad)
    side = side.clamp(min=min_size)
    theta = torch.zeros(*side.shape, 2, 3, device=boxes.device)
    theta[..., 0, 0] = side / w
    theta[..., 1, 1] = side / h
    theta[..., 0, 2] = centre_x / w * 2 - 1
    theta[..., 1, 2] = centre_y / h * 2 - 1
    flat = masked.reshape(-1, c, h, w).float() - background
    grid = F.affine_grid(
        theta.reshape(-1, 2, 3),
        (flat.shape[0], c, crop_size, crop_size),
        align_corners=False,
    )
    crops = F.grid_sample(flat, grid, align_corners=False) + background
    crops = crops.reshape(*lead, k, c, crop_size, crop_size)
    crops = torch.where(
        visible[..., None, None, None],
        crops,
        torch.full_like(crops, background),
    )
    half = side / 2
    crop_boxes = torch.stack(
        [centre_x - half, centre_y - half, centre_x + half, centre_y + half],
        -1,
    )
    out['images'] = crops
    out['crop_boxes'] = crop_boxes / scale * visible.unsqueeze(-1)
    return out

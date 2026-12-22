import io

import numpy as np
import pytest
import torch
from PIL import Image

from stable_worldmodel.data.objects import (
    mask_labels,
    object_boxes,
    object_ids,
    object_images,
)


def _scene():
    """(B=2, T=1) frames 3x16x16 with object 1 at rows 2:6, cols 4:12; object 2
    only in batch 1 at rows 10:14, cols 0:2."""
    labels = torch.zeros(2, 1, 16, 16, dtype=torch.long)
    labels[:, :, 2:6, 4:12] = 1
    labels[1, :, 10:14, 0:2] = 2
    pixels = torch.arange(3 * 16 * 16, dtype=torch.float32).view(3, 16, 16)
    pixels = pixels.expand(2, 1, 3, 16, 16).clone()
    return pixels, labels


def test_mask_labels_from_decoded_png():
    label = np.zeros((8, 8), np.uint8)
    label[1:3, 2:5] = 2
    buf = io.BytesIO()
    Image.fromarray(label).save(buf, format='PNG')
    rgb = np.array(Image.open(io.BytesIO(buf.getvalue())).convert('RGB'))
    decoded = torch.from_numpy(rgb).permute(2, 0, 1)  # as LanceDataset does
    assert torch.equal(mask_labels(decoded), torch.from_numpy(label).long())


def test_object_ids():
    assert object_ids(['goal_tee', 'robot', 'tee'], ['tee', 'robot']) == [3, 2]
    with pytest.raises(KeyError):
        object_ids(['robot'], ['tee'])


def test_boxes_and_visibility():
    _, labels = _scene()
    boxes, visible = object_boxes(labels, [1, 2])
    assert boxes.shape == (2, 1, 2, 4)
    assert boxes[0, 0, 0].tolist() == [4, 2, 12, 6]
    assert boxes[1, 0, 1].tolist() == [0, 10, 2, 14]
    assert visible.tolist() == [[[True, False]], [[True, True]]]
    assert boxes[0, 0, 1].tolist() == [0, 0, 0, 0]


def test_masked_mode_blanks_other_pixels():
    pixels, labels = _scene()
    out = object_images(pixels, labels, [1, 2], background=-1.0)
    img = out['images']
    assert img.shape == (2, 1, 2, 3, 16, 16)
    inside = labels[0, 0] == 1
    assert torch.equal(img[0, 0, 0][:, inside], pixels[0, 0][:, inside])
    assert (img[0, 0, 0][:, ~inside] == -1).all()
    assert (img[0, 0, 1] == -1).all()  # hidden object
    assert torch.allclose(
        out['boxes'][0, 0, 0], torch.tensor([4, 2, 12, 6]) / 16
    )


def test_crop_mode_centres_object():
    pixels = torch.zeros(1, 3, 32, 32)
    labels = torch.zeros(1, 32, 32, dtype=torch.long)
    labels[0, 8:16, 8:16] = 1
    pixels[0, :, 8:16, 8:16] = 1.0
    out = object_images(
        pixels, labels, [1], mode='crop', crop_size=16, pad=0.5
    )
    crop = out['images'][0, 0, 0]
    assert crop.shape == (16, 16)
    # side = 8 * 2 = 16 px -> object fills the central half of the crop.
    assert crop[6:10, 6:10].min() > 0.99
    assert crop[:2].max() < 0.01 and crop[:, -2:].max() < 0.01
    assert torch.allclose(
        out['crop_boxes'][0, 0], torch.tensor([4, 4, 20, 20]) / 32
    )


def test_labels_resized_to_pixels():
    pixels = torch.ones(1, 3, 32, 32)
    labels = torch.zeros(1, 16, 16, dtype=torch.long)
    labels[0, 4:8, 4:8] = 1
    out = object_images(pixels, labels, [1])
    assert out['images'][0, 0, 0].sum() == 8 * 8

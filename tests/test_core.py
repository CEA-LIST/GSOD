"""CPU tests of the parts that do not need mmdetection.   uv run pytest tests"""
import json
import random
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gsod.attack import AttackConfig, gsod_attack  # noqa: E402
from gsod.data import choose_target, image_rng, load_targets, target_record  # noqa: E402
from gsod.transforms import grid_shuffle, random_resize_pad  # noqa: E402


def coord_image(h, w):
    """Image whose channels 0/1 hold the original x/y of each pixel."""
    ys, xs = torch.meshgrid(torch.arange(h).float(), torch.arange(w).float(), indexing='ij')
    return torch.stack([xs, ys, torch.zeros_like(xs)])[None]


@pytest.mark.parametrize('h,w,n', [(375, 500, 4), (480, 640, 3), (333, 517, 5)])
def test_grid_shuffle_moves_box_fragments_with_their_cells(h, w, n):
    torch.manual_seed(0)
    img = coord_image(h, w)
    boxes = torch.tensor([[10., 20., 300., 200.], [100., 150., 420., 330.]])
    out, frags, src = grid_shuffle(img, boxes, n)
    assert out.shape == img.shape
    assert len(frags) == len(src) > len(boxes)        # boxes are cut into fragments
    for f, k in zip(frags, src):
        x1, y1, x2, y2 = f.round().int().tolist()
        patch = out[0, :, y1 + 1:y2 - 1, x1 + 1:x2 - 1]
        bx1, by1, bx2, by2 = boxes[k].tolist()
        # every pixel of the fragment comes from inside its source box
        assert patch[0].min() >= bx1 - 1 and patch[0].max() <= bx2 + 1
        assert patch[1].min() >= by1 - 1 and patch[1].max() <= by2 + 1
    # fragments cover the boxes (up to dropped slivers and the cropped border)
    area = lambda b: float(((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])).sum())
    assert area(frags) == pytest.approx(area(boxes), rel=0.02)


def test_grid_shuffle_is_a_permutation_of_cells():
    torch.manual_seed(1)
    img = torch.rand(1, 3, 400, 400)
    out, _, _ = grid_shuffle(img, torch.zeros((0, 4)), 4)
    cells = lambda t: sorted(t[0, :, r:r + 100, c:c + 100].sum().item()
                             for r in range(0, 400, 100) for c in range(0, 400, 100))
    assert cells(out) == pytest.approx(cells(img))


def test_random_resize_pad_keeps_size_and_box_content():
    random.seed(0)
    img = coord_image(300, 400)
    boxes = torch.tensor([[50., 60., 250., 200.]])
    out, b = random_resize_pad(img, boxes)
    assert out.shape == img.shape
    x1, y1, x2, y2 = b[0].tolist()
    cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
    assert 50 <= out[0, 0, cy, cx] <= 250 and 60 <= out[0, 1, cy, cx] <= 200
    assert (x2 - x1) <= 200 + 1 and (x2 - x1) >= 200 / 1.1 - 2


def test_target_choice_is_deterministic_and_valid():
    objects = np.array([[0, 0, 10, 10, 14], [5, 5, 20, 20, 6], [1, 1, 4, 4, 14]], float)
    picks = [choose_target(objects, 'voc', image_rng('000001', 0)) for _ in range(3)]
    assert picks[0] == picks[1] == picks[2]
    idx, tgt = picks[0]
    assert tgt not in {14, 6} and 0 <= tgt < 20
    draws = {choose_target(objects, 'voc', image_rng(f'{i:06d}', 0)) for i in range(200)}
    assert len({d[0] for d in draws}) == 3            # every object can be attacked
    assert choose_target(objects, 'voc', image_rng('000001', 1)) is not None


def test_targets_roundtrip(tmp_path):
    rec = target_record('000001', 'voc', [1, 2, 3, 4], 14, 7, 0)
    p = tmp_path / 't.jsonl'
    p.write_text(json.dumps(rec) + '\n')
    assert load_targets(p)['000001']['target_class_name'] == 'cat'


class ToyDetector(torch.nn.Module):
    """Differentiable stand-in for a detector: loss depends on the image
    content inside the target boxes and on their labels."""
    def __init__(self, k):
        super().__init__()
        self.k = k
        self.device = 'cpu'

    def loss(self, im, pert, boxes, labels):
        x = (im + pert).clamp(0, 255)
        total = 0.
        for (x1, y1, x2, y2), l in zip(np.asarray(boxes), np.asarray(labels)):
            region = x[..., int(y1):max(int(y2), int(y1) + 1), int(x1):max(int(x2), int(x1) + 1)]
            total = total + ((region / 255. - (l % 7) / 7.) ** 2).mean() * self.k
        return total + 0. * x.sum()


def test_attack_respects_budget_and_is_reproducible():
    im = (np.random.default_rng(0).random((120, 160, 3)) * 255).astype(np.uint8)
    boxes, labels = np.array([[10, 10, 90, 80]]), np.array([15])
    cfg = AttackConfig(eps=8, iters=5, n_views=2)
    runs = []
    for _ in range(2):
        random.seed(3); torch.manual_seed(3)
        adv, w = gsod_attack(im, boxes, labels, [ToyDetector(1.), ToyDetector(2.)], cfg)
        runs.append(adv)
    assert np.abs(adv.astype(int) - im.astype(int)).max() <= 8
    assert (adv != im).any()
    assert np.array_equal(runs[0], runs[1])
    assert w.sum() == pytest.approx(1.0)

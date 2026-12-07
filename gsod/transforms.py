"""The GSOD input transformation: grid shuffle with boxes, then resize-and-pad.

Both functions take a (1,3,H,W) image tensor and an (N,4) xyxy box tensor and
return an image of the same size with the boxes moved accordingly.
"""
import random

import torch
import torch.nn.functional as F

MIN_FRAGMENT = 2.0  # box fragments thinner than this (pixels) are dropped


def grid_shuffle(img, boxes, n=4):
    """Cut the image into an n x n grid of equal cells and permute all cells.

    The image is first cropped to a multiple of n (the remainder strip on the
    right / bottom is set to 0 after shuffling). Every box is sliced at the
    grid lines and each fragment moves with its cell.

    Returns the shuffled image, the fragment boxes (M,4) and, for each
    fragment, the index of the box it comes from (M,), so that labels can be
    gathered with `labels[src]`.
    """
    _, _, h, w = img.shape
    device = img.device
    bh, bw = h // n, w // n
    ch, cw = n * bh, n * bw

    cells = []
    for strip in torch.split(img[:, :, :ch, :cw], bh, dim=2):
        cells.extend(torch.split(strip, bw, dim=3))
    perm = torch.randperm(n * n, device=device)      # new position k holds cell perm[k]
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(n * n, device=device)   # cell i goes to position inv[i]
    rows = [torch.cat([cells[i] for i in perm[r * n:(r + 1) * n]], dim=3) for r in range(n)]
    out = F.pad(torch.cat(rows, dim=2), (0, w - cw, 0, h - ch), 'constant', 0)

    ys = torch.arange(n + 1, device=device) * bh
    xs = torch.arange(n + 1, device=device) * bw
    new_boxes, src = [], []
    for k, (x1, y1, x2, y2) in enumerate(boxes):
        x1, x2 = x1.clamp(0, cw), x2.clamp(0, cw)
        y1, y2 = y1.clamp(0, ch), y2.clamp(0, ch)
        if x1 >= x2 or y1 >= y2:
            continue
        c0 = torch.searchsorted(xs, x1, right=True) - 1
        c1 = torch.searchsorted(xs, x2, right=True)
        r0 = torch.searchsorted(ys, y1, right=True) - 1
        r1 = torch.searchsorted(ys, y2, right=True)
        for r in range(r0.item(), min(r1.item(), n - 1) + 1):
            for c in range(c0.item(), min(c1.item(), n - 1) + 1):
                ix1, iy1 = torch.max(x1, xs[c]), torch.max(y1, ys[r])
                ix2, iy2 = torch.min(x2, xs[c + 1]), torch.min(y2, ys[r + 1])
                if ix2 - ix1 > MIN_FRAGMENT and iy2 - iy1 > MIN_FRAGMENT:
                    dest = inv[r * n + c].item()
                    dx = xs[dest % n] - xs[c]
                    dy = ys[dest // n] - ys[r]
                    new_boxes.append(torch.stack([ix1 + dx, iy1 + dy, ix2 + dx, iy2 + dy]))
                    src.append(k)

    if new_boxes:
        new_boxes = torch.stack(new_boxes).float()
        new_boxes[:, 0::2] = new_boxes[:, 0::2].clamp(0, w - 1.1)
        new_boxes[:, 1::2] = new_boxes[:, 1::2].clamp(0, h - 1.1)
    else:
        new_boxes = torch.empty((0, 4), device=device)
    return out, new_boxes, torch.tensor(src, dtype=torch.long, device=device)


def random_resize_pad(img, boxes, rho=0.8, s_max=1.1):
    """Random resize and pad, adapted to the size of one random box.

    The image is upscaled by a random factor in [1, s] per axis, where
    s = min(1 + rho * box_size / image_size, s_max) for a random box, placed at
    a random position on a canvas of size s * image, and the canvas is resized
    back to the original size (overall scale between 1/s and 1).
    """
    _, _, h, w = img.shape
    if len(boxes) == 0:
        return img, boxes
    b = boxes[random.randint(0, len(boxes) - 1)].tolist()
    s_h = min(1 + rho * (b[3] - b[1]) / h, s_max)
    s_w = min(1 + rho * (b[2] - b[0]) / w, s_max)
    new_h = random.randint(h, int(s_h * h))
    new_w = random.randint(w, int(s_w * w))
    pad_h, pad_w = int(s_h * h), int(s_w * w)
    rem_h, rem_w = pad_h - new_h, pad_w - new_w
    left = random.randint(0, rem_w) if rem_w > 0 else 0
    top = random.randint(0, rem_h) if rem_h > 0 else 0

    out = F.interpolate(img, size=(new_h, new_w), mode='bilinear', align_corners=False)
    out = F.pad(out, (left, rem_w - left, top, rem_h - top), mode='constant', value=0.)
    out = F.interpolate(out, size=(h, w), mode='bilinear', align_corners=False)

    t = boxes.new_tensor
    boxes = boxes * t([new_w / w, new_h / h, new_w / w, new_h / h])
    boxes = boxes + t([left, top, left, top])
    boxes = boxes * t([w / pad_w, h / pad_h, w / pad_w, h / pad_h])
    boxes[:, 0::2] = boxes[:, 0::2].clamp(0, w - 1)
    boxes[:, 1::2] = boxes[:, 1::2].clamp(0, h - 1)
    boxes[:, 2] = torch.max(boxes[:, 2], boxes[:, 0] + 1)
    boxes[:, 3] = torch.max(boxes[:, 3], boxes[:, 1] + 1)
    return out, boxes


def gsod_view(img, boxes, n=4, resize=True):
    """One stochastic GSOD view: grid shuffle, then (optionally) resize-and-pad."""
    img, boxes, src = grid_shuffle(img, boxes, n)
    if resize:
        img, boxes = random_resize_pad(img, boxes)
    return img, boxes, src

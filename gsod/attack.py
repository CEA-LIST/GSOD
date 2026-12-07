"""GSOD attack: MI-FGSM on an ensemble of surrogate detectors, with the
gradient averaged over K stochastic GSOD views at every step."""
from dataclasses import dataclass

import numpy as np
import torch

from .transforms import grid_shuffle, random_resize_pad


@dataclass
class AttackConfig:
    eps: float = 20.0          # L_inf budget, pixel scale [0, 255]
    iters: int = 50            # T
    alpha_mult: float = 3.0    # step size alpha = alpha_mult * eps / iters (1.2 for the paper)
    momentum: float = 1.0      # mu (0 disables momentum)
    n_views: int = 3           # K
    grid: int = 4              # N (N x N grid)
    shuffle: bool = True       # ablation switch: grid shuffle in each view
    resize: bool = True        # ablation switch: resize-and-pad in each view
    resize_first_view: bool = True   # False: view 0 is shuffle only (as in the research code)
    balance_weights: bool = True     # EBAD-style 1/loss weighting of the surrogates

    @property
    def alpha(self):
        return self.alpha_mult * self.eps / self.iters


def _views(cfg):
    """Which transformations each view uses, as (shuffle, resize) pairs."""
    if not cfg.shuffle and not cfg.resize:
        return [(False, False)]                     # plain MI-FGSM, one pass
    if not cfg.shuffle:
        # research code: view 0 is the original image, the others are resized
        return [(False, v > 0) for v in range(cfg.n_views)]
    return [(True, cfg.resize and (v > 0 or cfg.resize_first_view)) for v in range(cfg.n_views)]


def _step_losses(im, pert, boxes, labels, surrogates, weights, cfg):
    """Forward/backward every view on every surrogate; gradients accumulate
    in pert.grad. Returns the mean loss of each surrogate."""
    views = _views(cfg)
    norm = 1.0 / len(views)
    boxes_t = torch.as_tensor(boxes, dtype=torch.float32, device=im.device)
    labels = np.asarray(labels)
    means = []
    for model, w in zip(surrogates, weights):
        values = []
        for do_shuffle, do_resize in views:
            adv = (im + pert).clamp(0, 255)
            b, l = boxes_t, labels
            if do_shuffle:
                adv, b, src = grid_shuffle(adv, b, cfg.grid)
                l = labels[src.cpu().numpy()]
            if do_resize:
                adv, b = random_resize_pad(adv, b)
            if do_shuffle or do_resize:
                loss = model.loss(im, adv - im, b.detach().cpu().numpy(), l)
            else:
                loss = model.loss(im, pert, boxes, labels)
            (loss * w * norm).backward()
            values.append(loss.item())
        means.append(sum(values) / len(values))
    return means


def _run(im, boxes, labels, surrogates, weights, cfg, iters):
    pert = torch.zeros_like(im)
    grad = torch.zeros_like(im)
    first_losses = None
    for _ in range(iters):
        pert.requires_grad_(True)
        losses = _step_losses(im, pert, boxes, labels, surrogates, weights, cfg)
        if first_losses is None:
            first_losses = losses
        with torch.no_grad():
            g = pert.grad.clone()
            if cfg.momentum > 0:
                g = g / torch.mean(torch.abs(g), dim=[1, 2, 3], keepdim=True)
                grad = cfg.momentum * grad + g
                g = grad
            pert = (pert - cfg.alpha * torch.sign(g)).clamp(-cfg.eps, cfg.eps)
    adv = (im + pert).clamp(0, 255)
    return adv, first_losses


def gsod_attack(im_np, boxes, labels, surrogates, cfg: AttackConfig):
    """Targeted GSOD attack on one image.

    im_np: (H,W,3) uint8 RGB. boxes: (N,4) xyxy target boxes. labels: (N,) target
    labels as COCO indices (the attacked object carries the target class).
    Returns the adversarial image (H,W,3) uint8 and the surrogate weights.
    """
    device = surrogates[0].device
    im = torch.from_numpy(np.ascontiguousarray(im_np)).permute(2, 0, 1)[None].float().to(device)
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    labels = np.asarray(labels, dtype=np.int64)

    if cfg.balance_weights and len(surrogates) > 1:
        # one step with unit weights; weight each model by 1 / its loss
        _, first = _run(im, boxes, labels, surrogates, np.ones(len(surrogates)), cfg, 1)
        inv = 1.0 / np.array(first)
        weights = inv / inv.sum()
    else:
        weights = np.ones(len(surrogates)) / len(surrogates)

    adv, _ = _run(im, boxes, labels, surrogates, weights, cfg, cfg.iters)
    adv_np = adv[0].permute(1, 2, 0).detach().cpu().numpy().astype(np.uint8)
    return adv_np, weights

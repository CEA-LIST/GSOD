"""Draw a victim's detections on a clean image and on its adversarial version.

    uv run python scripts/visualize.py --dataset voc --victim detr \
        --clean data/VOCdevkit/VOC2007/JPEGImages/000001.jpg \
        --adv results/gsod_voc_eps20/advs/000001.png --out vis_000001.png
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gsod.labels import COCO2VOC, class_names  # noqa: E402
from gsod.models import MODEL_ZOO, Detector  # noqa: E402


def draw(ax, path, model, dataset, thr):
    ax.imshow(Image.open(path).convert('RGB'))
    ax.axis('off')
    names = class_names(dataset)
    bboxes, labels, scores = model.predict(str(path))
    for b, l, s in zip(bboxes, labels, scores):
        l = int(l)
        if s < thr or (dataset == 'voc' and l not in COCO2VOC):
            continue
        l = COCO2VOC[l] if dataset == 'voc' else l
        color = plt.cm.tab20(l % 20)
        ax.add_patch(plt.Rectangle((b[0], b[1]), b[2] - b[0], b[3] - b[1], fill=False, edgecolor=color, lw=2))
        ax.text(b[0], b[1], f'{names[l]} {s:.2f}', color='white', fontsize=8,
                bbox=dict(facecolor=color, edgecolor=color, pad=1, alpha=0.8))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset', choices=['voc', 'coco'], required=True)
    p.add_argument('--victim', default='detr', choices=list(MODEL_ZOO))
    p.add_argument('--clean', required=True)
    p.add_argument('--adv', required=True)
    p.add_argument('--thr', type=float, default=0.5, help='score threshold for display')
    p.add_argument('--out', default='vis.png')
    p.add_argument('--device', default='cuda:0')
    a = p.parse_args()

    model = Detector(a.victim, a.device)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, path, title in zip(axes, [a.clean, a.adv], ['clean', 'GSOD']):
        draw(ax, path, model, a.dataset, a.thr)
        ax.set_title(f'{title} ({a.victim})')
    fig.tight_layout()
    fig.savefig(a.out, dpi=150)
    print(f'saved {a.out}')


if __name__ == '__main__':
    np.set_printoptions(precision=2)
    main()

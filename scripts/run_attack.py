"""Generate GSOD adversarial images for a folder of images.

Example (paper setting, PASCAL VOC 2007 test):
    uv run python scripts/run_attack.py --dataset voc \
        --images data/VOCdevkit/VOC2007/JPEGImages \
        --ann_file data/voc07_test.json --out_dir results/gsod_voc_eps20

Writes <out_dir>/advs/<image_id>.png, <out_dir>/targets.jsonl (one line per
attacked image: attacked box, source and target class) and <out_dir>/run.json.
"""
import argparse
import json
import random
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gsod.attack import AttackConfig, gsod_attack  # noqa: E402
from gsod.data import (GroundTruth, box_iou, choose_target, image_rng,  # noqa: E402
                       list_images, load_targets, target_record)
from gsod.labels import to_coco_labels  # noqa: E402
from gsod.models import MODEL_ZOO, SURROGATES, Detector  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', choices=['voc', 'coco'], required=True)
    p.add_argument('--images', required=True, help='folder of clean images')
    p.add_argument('--ann_file', required=True, help='COCO-format annotations: the attacked object is one '
                   'of their boxes, and only the images they list are attacked')
    p.add_argument('--out_dir', required=True)
    p.add_argument('--start', type=int, default=0, help='index of the first image (sorted by name)')
    p.add_argument('--num', type=int, default=None, help='number of images (default: all)')
    p.add_argument('--shard', default=None, help='name of this part of the run when several jobs '
                   'share --out_dir: targets go to targets_<shard>.jsonl')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--targets_file', help='reuse the attacked objects / target classes of '
                   'another run (targets.jsonl) instead of drawing them')
    p.add_argument('--surrogates', nargs='+', default=SURROGATES, choices=list(MODEL_ZOO))
    p.add_argument('--eps', type=float, default=20)
    p.add_argument('--iters', type=int, default=50)
    p.add_argument('--alpha_mult', type=float, default=3, help='alpha = alpha_mult * eps / iters')
    p.add_argument('--momentum', type=float, default=1.0)
    p.add_argument('--views', type=int, default=3, help='stochastic views per iteration (K)')
    p.add_argument('--grid', type=int, default=4, help='grid size N (N x N cells)')
    p.add_argument('--no_shuffle', action='store_true', help='ablation: no grid shuffle')
    p.add_argument('--no_resize', action='store_true', help='ablation: no resize-and-pad')
    p.add_argument('--no_balancing', action='store_true', help='equal surrogate weights')
    p.add_argument('--device', default='cuda:0')
    return p.parse_args()


def seed_everything(image_id, seed):
    s = (zlib.crc32(str(image_id).encode()) + seed) % 2**32
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def main():
    args = parse_args()
    out = Path(args.out_dir)
    (out / 'advs').mkdir(parents=True, exist_ok=True)
    suffix = f'_{args.shard}' if args.shard else ''
    targets_path = out / f'targets{suffix}.jsonl'
    done = set(load_targets(targets_path)) if targets_path.exists() else set()
    skipped_path = out / f'skipped{suffix}.txt'
    if skipped_path.exists():
        done |= set(skipped_path.read_text().split())
    (out / f'run{suffix}.json').write_text(json.dumps(vars(args), indent=2))

    cfg = AttackConfig(eps=args.eps, iters=args.iters, alpha_mult=args.alpha_mult,
                       momentum=args.momentum, n_views=args.views, grid=args.grid,
                       shuffle=not args.no_shuffle, resize=not args.no_resize,
                       balance_weights=not args.no_balancing)
    print(f'eps={cfg.eps} iters={cfg.iters} alpha={cfg.alpha:.3f} '
          f'mu={cfg.momentum} K={cfg.n_views} N={cfg.grid} surrogates={args.surrogates}')

    surrogates = [Detector(n, args.device) for n in args.surrogates]
    gt = GroundTruth(args.ann_file, args.dataset)
    given = load_targets(args.targets_file) if args.targets_file else None

    ids, paths = list_images(args.images, args.start, args.num,
                             keep=set(gt.boxes))
    for image_id in tqdm(ids):
        if image_id in done:
            continue
        im = np.array(Image.open(paths[image_id]).convert('RGB'))
        adv_path = out / 'advs' / f'{image_id}.png'

        objects = gt.get(image_id)
        if given is not None and image_id not in given:
            objects = objects[:0]
        if len(objects) == 0:  # nothing to attack: keep the clean image
            Image.fromarray(im).save(adv_path)
            with open(skipped_path, 'a') as f:
                f.write(f'{image_id}\n')
            continue

        seed_everything(image_id, args.seed)
        if given is not None:
            rec = given[image_id]
            ious = box_iou(np.array(rec['victim_box']), objects[:, :4])
            idx, tgt = int(ious.argmax()), int(rec['target_class'])
            if ious[idx] < 0.99 or int(objects[idx, 4]) != int(rec['original_class']):
                print(f'[warn] {image_id}: given victim box matched with IoU {ious[idx]:.3f}')
        else:
            idx, tgt = choose_target(objects, args.dataset, image_rng(image_id, args.seed))

        # the attacked object, relabelled with the target class, is the only loss target
        boxes, labels = objects[idx:idx + 1, :4], np.array([tgt])

        t0 = time.time()
        adv, weights = gsod_attack(im, boxes, to_coco_labels(labels, args.dataset), surrogates, cfg)
        Image.fromarray(adv).save(adv_path)

        rec = target_record(image_id, args.dataset, objects[idx], objects[idx, 4], tgt, args.seed)
        rec.update(weights=[float(w) for w in weights], seconds=round(time.time() - t0, 1))
        with open(targets_path, 'a') as f:
            f.write(json.dumps(rec) + '\n')


if __name__ == '__main__':
    main()

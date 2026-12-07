"""Evaluate victims on a folder of (adversarial or clean) images.

Reports, for each victim:
  * mAP and mAR (COCO protocol, IoU 0.50:0.95) against the original ground
    truth. A drop means the victim no longer finds the objects with their
    original class.
  * ASR@t (if a targets.jsonl is given): % of attacked objects for which the
    victim predicts at least one box of the target class with IoU >= t with
    the attacked box. The paper reports ASR@0.3.

All predictions are kept (score > 0), as in the paper. On VOC, only the
predictions of the 20 VOC classes are kept.

Example:
    uv run python scripts/evaluate.py --dataset voc \
        --images results/gsod_voc_eps20/advs --ann_file data/voc07_test.json \
        --targets results/gsod_voc_eps20/targets.jsonl
"""
import argparse
import contextlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gsod.data import _VOC_ALIASES, box_iou, list_images, load_targets  # noqa: E402
from gsod.labels import COCO2VOC, class_names  # noqa: E402
from gsod.models import MODEL_ZOO, VICTIMS, Detector  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--dataset', choices=['voc', 'coco'], required=True)
    p.add_argument('--images', nargs='+', required=True,
                   help='folder(s) of images to evaluate (e.g. the advs/ of every shard of a run)')
    p.add_argument('--ann_file', required=True, help='COCO-format ground truth')
    p.add_argument('--targets', nargs='+', help='targets*.jsonl file(s) of the attack (enables ASR)')
    p.add_argument('--victims', nargs='+', default=VICTIMS, choices=list(MODEL_ZOO))
    p.add_argument('--out', help='output JSON (default: <images>/../eval.json; set it when '
                   'evaluating clean images). Predictions are cached next to it.')
    p.add_argument('--max_dets', type=int, default=None,
                   help='max detections per image for mAP/mAR. Default reproduces the paper '
                        'scripts: 100 on VOC (pycocotools defaults), 1000 on COCO (mmdet CocoMetric)')
    p.add_argument('--asr_iou', type=float, nargs='+', default=[0.1, 0.3, 0.5])
    p.add_argument('--device', default='cuda:0')
    return p.parse_args()


def predict_folder(name, paths, dataset, device, cache):
    """Predictions of one victim on every image, in dataset label indices.
    Cached in `cache` (npz) so that re-running the evaluation is cheap."""
    if cache.exists():
        data = np.load(cache, allow_pickle=True)
        return data['preds'].item()
    model = Detector(name, device)
    preds = {}
    for image_id, path in tqdm(paths.items(), desc=name):
        w, h = Image.open(path).size
        bboxes, labels, scores = model.predict(str(path))
        if dataset == 'voc':
            keep = np.array([int(l) in COCO2VOC for l in labels], dtype=bool)
            bboxes, labels, scores = bboxes[keep], labels[keep], scores[keep]
            labels = np.array([COCO2VOC[int(l)] for l in labels], dtype=np.int64)
        keep = scores > 0
        bboxes, labels, scores = bboxes[keep], labels[keep], scores[keep]
        bboxes[:, [0, 2]] = bboxes[:, [0, 2]].clip(0, w)
        bboxes[:, [1, 3]] = bboxes[:, [1, 3]].clip(0, h)
        preds[image_id] = (bboxes.astype(np.float32), labels.astype(np.int64), scores.astype(np.float32))
    del model
    torch.cuda.empty_cache()
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez(cache, preds=np.array(preds, dtype=object))
    return preds


def coco_metrics(coco_gt, preds, dataset, max_dets):
    from pycocotools.cocoeval import COCOeval
    names = class_names(dataset)
    label2cat = {}
    for c in coco_gt.dataset['categories']:
        n = _VOC_ALIASES.get(c['name'], c['name']) if dataset == 'voc' else c['name']
        if n in names:
            label2cat[names.index(n)] = c['id']
    stem2id = {Path(im['file_name']).stem: im['id'] for im in coco_gt.dataset['images']}

    dets, img_ids = [], []
    for stem, (bboxes, labels, scores) in preds.items():
        if stem not in stem2id:
            continue
        img_ids.append(stem2id[stem])
        for b, l, s in zip(bboxes, labels, scores):
            dets.append(dict(image_id=stem2id[stem], category_id=label2cat[int(l)],
                             bbox=[float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])],
                             score=float(s)))
    if not dets:
        return dict(mAP=0.0, mAP50=0.0, mAR=0.0, n_images=len(img_ids))
    with contextlib.redirect_stdout(io.StringIO()):
        coco_dt = coco_gt.loadRes(dets)
        ev = COCOeval(coco_gt, coco_dt, 'bbox')
        ev.params.imgIds = sorted(img_ids)
        ev.params.maxDets = [1, 10, 100] if max_dets == 100 else [100, 300, max_dets]
        ev.evaluate(); ev.accumulate(); ev.summarize()
    # stats[0] / stats[8] are AP and AR at maxDets[2]
    return dict(mAP=100 * ev.stats[0], mAP50=100 * ev.stats[1], mAR=100 * ev.stats[8],
                n_images=len(img_ids))


def attack_success_rate(preds, targets, thresholds):
    hits = {t: 0 for t in thresholds}
    n = 0
    for image_id, rec in targets.items():
        if image_id not in preds:
            continue
        n += 1
        bboxes, labels, _ = preds[image_id]
        ious = box_iou(np.array(rec['victim_box'], dtype=np.float64), bboxes)
        is_tgt = labels == int(rec['target_class'])
        for t in thresholds:
            hits[t] += bool(np.any(is_tgt & (ious >= t)))
    return {f'ASR@{t}': (100 * hits[t] / n if n else 0.0) for t in thresholds} | {'n_targets': n}


def main():
    args = parse_args()
    from pycocotools.coco import COCO
    max_dets = args.max_dets or (100 if args.dataset == 'voc' else 1000)
    images = [Path(p) for p in args.images]
    out = Path(args.out) if args.out else images[0].parent / 'eval.json'
    with contextlib.redirect_stdout(io.StringIO()):
        coco_gt = COCO(args.ann_file)
    paths = {}
    for folder in images:
        paths.update(list_images(folder)[1])
    print(f'{len(paths)} images in {len(images)} folder(s)')
    targets = None
    if args.targets:
        targets = {}
        for t in args.targets:
            targets.update(load_targets(t))
        print(f'{len(targets)} attacked objects from {len(args.targets)} targets file(s)')

    results = {}
    for name in args.victims:
        cache = out.parent / f'{out.stem}_predictions' / f'{name}.npz'
        preds = predict_folder(name, paths, args.dataset, args.device, cache)
        r = coco_metrics(coco_gt, preds, args.dataset, max_dets)
        if targets is not None:
            r |= attack_success_rate(preds, targets, args.asr_iou)
        results[name] = r
        print(f'{name:12s} ' + ' '.join(f'{k}={v:.1f}' for k, v in r.items() if isinstance(v, float)))

    keys = [k for k in next(iter(results.values())) if not k.startswith('n_')]
    results['mean'] = {k: float(np.mean([results[v][k] for v in args.victims])) for k in keys}
    out.write_text(json.dumps(dict(args=vars(args), max_dets=max_dets, results=results), indent=2))

    head = ['victim'] + keys
    print('\n| ' + ' | '.join(head) + ' |\n|' + '---|' * len(head))
    for v, r in results.items():
        print(f'| {v} | ' + ' | '.join(f'{r[k]:.1f}' for k in keys) + ' |')
    print(f'\nsaved to {out}')


if __name__ == '__main__':
    main()

"""Image listing, ground truth, and deterministic choice of the attacked object
and of its target class."""
import json
import zlib
from pathlib import Path

import numpy as np

from .labels import COCO_CLASSES, VOC_CLASSES, class_names

IMG_EXTS = ('.jpg', '.jpeg', '.png')

# Names used by some VOC->COCO conversions for the VOC classes
_VOC_ALIASES = {'airplane': 'aeroplane', 'motorcycle': 'motorbike',
                'potted plant': 'pottedplant', 'dining table': 'diningtable',
                'couch': 'sofa', 'tv': 'tvmonitor'}


def list_images(images_dir, start=0, num=None, keep=None):
    """Sorted image ids (file stems) of a folder, optionally restricted to the
    ids in `keep` (e.g. the images of an annotation file), then sliced."""
    files = sorted(p for p in Path(images_dir).iterdir() if p.suffix.lower() in IMG_EXTS)
    if keep is not None:
        files = [p for p in files if p.stem in keep]
    files = files[start:None if num is None else start + num]
    return [p.stem for p in files], {p.stem: p for p in files}


class GroundTruth:
    """Boxes of a COCO-format annotation file (VOC converted with mmdetection's
    tools/dataset_converters/pascal_voc.py, or COCO instances_val2017.json),
    indexed by image file stem. Crowd / difficult boxes are skipped."""

    def __init__(self, ann_file, dataset):
        with open(ann_file) as f:
            ann = json.load(f)
        names = class_names(dataset)
        cat2label = {}
        for c in ann['categories']:
            name = _VOC_ALIASES.get(c['name'], c['name']) if dataset == 'voc' else c['name']
            if name in names:
                cat2label[c['id']] = names.index(name)
        id2stem = {im['id']: Path(im['file_name']).stem for im in ann['images']}
        self.boxes = {stem: [] for stem in id2stem.values()}
        for a in ann['annotations']:
            if a.get('iscrowd', 0) or a['category_id'] not in cat2label:
                continue
            x, y, w, h = a['bbox']
            self.boxes[id2stem[a['image_id']]].append([x, y, x + w, y + h, cat2label[a['category_id']]])

    def get(self, stem):
        """(N,5) array [x1,y1,x2,y2,label] with dataset label indices."""
        return np.array(self.boxes.get(stem, []), dtype=np.float64).reshape(-1, 5)


def image_rng(image_id, seed):
    """Per-image generator: the same image gets the same draw in every run and
    for every method, whatever the order or subset of images."""
    return np.random.default_rng([seed, zlib.crc32(str(image_id).encode())])


def choose_target(objects, dataset, rng):
    """Pick the attacked object and its target class.

    objects: (N,>=5) array [x1,y1,x2,y2,label,...]. One object is drawn
    uniformly; the target class is drawn uniformly among the classes that are
    absent from `objects` (so it differs from the source class and cannot come
    from another object of the image). Returns (index, target_class).
    """
    n_cls = len(class_names(dataset))
    idx = int(rng.integers(len(objects)))
    present = set(objects[:, 4].astype(int).tolist())
    pool = sorted(set(range(n_cls)) - present)
    if not pool:  # every class is present: fall back to any other class
        pool = sorted(set(range(n_cls)) - {int(objects[idx, 4])})
    return idx, int(rng.choice(pool))


def target_record(image_id, dataset, box, src, tgt, seed):
    names = VOC_CLASSES if dataset == 'voc' else COCO_CLASSES
    return dict(image_id=image_id, dataset=dataset,
                victim_box=[float(v) for v in box[:4]],
                original_class=int(src), target_class=int(tgt),
                original_class_name=names[int(src)], target_class_name=names[int(tgt)],
                seed=seed)


def load_targets(path):
    """JSON-lines targets file (also reads the files of the research code)."""
    out = {}
    with open(path) as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                if 'victim_box' in r:
                    out[str(r['image_id'])] = r
    return out


def box_iou(a, b):
    """IoU between one box a (4,) and boxes b (N,4)."""
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    ix1 = np.maximum(a[0], b[:, 0]); iy1 = np.maximum(a[1], b[:, 1])
    ix2 = np.minimum(a[2], b[:, 2]); iy2 = np.minimum(a[3], b[:, 3])
    inter = np.clip(ix2 - ix1, 0, None) * np.clip(iy2 - iy1, 0, None)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]) - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)

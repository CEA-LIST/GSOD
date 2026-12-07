"""Class names for PASCAL VOC and MS COCO, and the VOC -> COCO index map.

All detectors are trained on COCO (80 classes). On VOC, detections are
restricted to the 20 VOC classes and labels are expressed as VOC indices.
"""

VOC_CLASSES = (
    'aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus', 'car', 'cat',
    'chair', 'cow', 'diningtable', 'dog', 'horse', 'motorbike', 'person',
    'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor')

COCO_CLASSES = (
    'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train',
    'truck', 'boat', 'traffic light', 'fire hydrant', 'stop sign',
    'parking meter', 'bench', 'bird', 'cat', 'dog', 'horse', 'sheep', 'cow',
    'elephant', 'bear', 'zebra', 'giraffe', 'backpack', 'umbrella', 'handbag',
    'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball', 'kite',
    'baseball bat', 'baseball glove', 'skateboard', 'surfboard',
    'tennis racket', 'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon',
    'bowl', 'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot',
    'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch', 'potted plant',
    'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote',
    'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
    'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear',
    'hair drier', 'toothbrush')

# VOC index -> COCO index
VOC2COCO = (4, 1, 14, 8, 39, 5, 2, 15, 56, 19, 60, 16, 17, 3, 0, 58, 18, 57, 6, 62)
# COCO index -> VOC index (absent classes are not in the dict)
COCO2VOC = {c: v for v, c in enumerate(VOC2COCO)}


def class_names(dataset):
    return VOC_CLASSES if dataset == 'voc' else COCO_CLASSES


def num_classes(dataset):
    return len(class_names(dataset))


def to_coco_labels(labels, dataset):
    """Dataset label indices -> COCO indices (what the detectors are trained on)."""
    if dataset == 'voc':
        return [VOC2COCO[int(l)] for l in labels]
    return [int(l) for l in labels]

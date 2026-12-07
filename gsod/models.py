"""MMDetection model zoo used in the paper, and a small wrapper exposing
`loss` (differentiable training loss for the attack) and `detect`.

All models are COCO-pretrained MMDetection 3.3.0 models. Configs are read
from the mmdetection clone (see scripts/setup_mmdetection.sh), checkpoints
from `checkpoints/` (see scripts/download_checkpoints.py).
"""
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
MMDET_ROOT = Path(os.environ.get('GSOD_MMDET_ROOT', REPO_ROOT / 'mmdetection'))
CHECKPOINT_DIR = Path(os.environ.get('GSOD_CHECKPOINT_DIR', REPO_ROOT / 'checkpoints'))

_V2 = 'https://download.openmmlab.com/mmdetection/v2.0'
_V3 = 'https://download.openmmlab.com/mmdetection/v3.0'

# name -> config (relative to the mmdetection root) and checkpoint URL.
MODEL_ZOO = {
    'faster_rcnn': dict(
        config='configs/faster_rcnn/faster-rcnn_r50_fpn_1x_coco.py',
        url=f'{_V2}/faster_rcnn/faster_rcnn_r50_fpn_1x_coco/faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth'),
    'yolov3': dict(
        config='configs/yolo/yolov3_d53_8xb8-ms-416-273e_coco.py',
        url=f'{_V2}/yolo/yolov3_d53_mstrain-416_273e_coco/yolov3_d53_mstrain-416_273e_coco-2b60fcd9.pth'),
    'fcos': dict(
        config='configs/fcos/fcos_r50-dcn-caffe_fpn_gn-head-center-normbbox-centeronreg-giou_1x_coco.py',
        url=f'{_V2}/fcos/fcos_center-normbbox-centeronreg-giou_r50_caffe_fpn_gn-head_dcn_1x_coco/fcos_center-normbbox-centeronreg-giou_r50_caffe_fpn_gn-head_dcn_1x_coco-ae4d8b3d.pth'),
    'sparse_rcnn': dict(
        config='configs/sparse_rcnn/sparse-rcnn_r101_fpn_ms-480-800-3x_coco.py',
        url=f'{_V2}/sparse_rcnn/sparse_rcnn_r101_fpn_mstrain_480-800_3x_coco/sparse_rcnn_r101_fpn_mstrain_480-800_3x_coco_20201223_121552-6c46c9d6.pth'),
    'yolox': dict(
        config='configs/yolox/yolox_l_8xb8-300e_coco.py',
        url=f'{_V2}/yolox/yolox_l_8x8_300e_coco/yolox_l_8x8_300e_coco_20211126_140236-d3bd2b23.pth'),
    'detr': dict(
        config='configs/detr/detr_r50_8xb2-150e_coco.py',
        url=f'{_V3}/detr/detr_r50_8xb2-150e_coco/detr_r50_8xb2-150e_coco_20221023_153551-436d03e8.pth'),
    'dino': dict(
        config='configs/dino/dino-5scale_swin-l_8xb2-12e_coco.py',
        url=f'{_V3}/dino/dino-5scale_swin-l_8xb2-12e_coco/dino-5scale_swin-l_8xb2-12e_coco_20230228_072924-a654145f.pth'),
    'swin': dict(
        config='configs/swin/mask-rcnn_swin-t-p4-w7_fpn_ms-crop-3x_coco.py',
        url=f'{_V2}/swin/mask_rcnn_swin-t-p4-w7_fpn_ms-crop-3x_coco/mask_rcnn_swin-t-p4-w7_fpn_ms-crop-3x_coco_20210906_131725-bacf6f7b.pth'),
    'convnext': dict(
        config='configs/convnext/mask-rcnn_convnext-t-p4-w7_fpn_amp-ms-crop-3x_coco.py',
        url=f'{_V2}/convnext/mask_rcnn_convnext-t_p4_w7_fpn_fp16_ms-crop_3x_coco/mask_rcnn_convnext-t_p4_w7_fpn_fp16_ms-crop_3x_coco_20220426_154953-050731f4.pth'),
    'vitdet': dict(
        config='projects/ViTDet/configs/vitdet_mask-rcnn_vit-b-mae_lsj-100e.py',
        url=f'{_V3}/vitdet/vitdet_mask-rcnn_vit-b-mae_lsj-100e/vitdet_mask-rcnn_vit-b-mae_lsj-100e_20230328_153519-e15fe294.pth'),
}
# Mask-free variants of the Mask R-CNN models, for use as surrogates
# (configs shipped in mmdet_overlay/, same checkpoints).
for _name in ('swin', 'convnext', 'vitdet'):
    MODEL_ZOO[f'{_name}_nomask'] = dict(
        MODEL_ZOO[_name], config=MODEL_ZOO[_name]['config'].replace('.py', '_no_mask.py'))

# The 10 victims of the paper, in the order of its tables.
VICTIMS = ['faster_rcnn', 'yolov3', 'fcos', 'sparse_rcnn', 'yolox', 'detr',
           'convnext', 'swin', 'vitdet', 'dino']
# Surrogate ensemble of the paper (the order of the original code).
SURROGATES = ['yolov3', 'faster_rcnn']


def checkpoint_path(name):
    return CHECKPOINT_DIR / MODEL_ZOO[name]['url'].rsplit('/', 1)[-1]


def config_path(name):
    return MMDET_ROOT / MODEL_ZOO[name]['config']


def _ensure_mmdet_on_path():
    # ViTDet's config imports `projects.ViTDet.vitdet`, which lives in the clone.
    root = str(MMDET_ROOT)
    if root not in sys.path:
        sys.path.insert(0, root)


def init_model(name, device='cuda:0'):
    from mmdet.apis import init_detector
    _ensure_mmdet_on_path()
    ckpt = checkpoint_path(name)
    if not ckpt.exists():
        raise FileNotFoundError(
            f'{ckpt} not found. Run `uv run python scripts/download_checkpoints.py`.')
    return init_detector(str(config_path(name)), str(ckpt), device=device)


def sum_losses(loss_dict):
    """Sum every term whose key contains 'loss' (lists are per-level terms).
    Accuracy entries such as Faster R-CNN's `acc` are left out."""
    total = 0.
    for key, value in loss_dict.items():
        if 'loss' not in key:
            continue
        if isinstance(value, (list, tuple)):
            total = total + sum(value)
        else:
            total = total + value
    return total


class Detector(torch.nn.Module):
    """A COCO-pretrained MMDetection model used as surrogate or victim."""

    def __init__(self, name, device='cuda:0'):
        super().__init__()
        self.name = name
        self.device = device
        self.model = init_model(name, device)
        pre = self.model.cfg.model.get('data_preprocessor', {})
        # Images are handled in RGB. Flip to BGR for models that expect it.
        self.flip_to_bgr = not pre.get('bgr_to_rgb', False)
        self._resize = self._find_test_resize()

    def _find_test_resize(self):
        for t in self.model.cfg.test_dataloader.dataset.pipeline:
            if t['type'] == 'Resize':
                return t
        raise RuntimeError(f'{self.name}: no Resize in the test pipeline')

    # ------------------------------------------------------------------ loss
    def _meta(self, h, w):
        scale = 1.0
        if self._resize['keep_ratio']:
            scale = min(self._resize['scale'][1] / h, self._resize['scale'][0] / w)
        h_r, w_r = int(h * scale), int(w * scale)
        div = getattr(self.model.data_preprocessor, 'pad_size_divisor', 1) or 1
        h_p = (h_r + div - 1) // div * div
        w_p = (w_r + div - 1) // div * div
        return dict(img_shape=(h_r, w_r), pad_shape=(h_p, w_p, 3),
                    scale_factor=np.array([scale] * 4, dtype=np.float32))

    def loss(self, im, pert, bboxes, labels):
        """Training loss of the model on `im + pert` with targets (bboxes, labels).

        im: (1,3,H,W) float tensor in [0,255], RGB. pert: same shape, requires grad.
        bboxes: (N,4) xyxy in image pixels. labels: (N,) COCO indices.
        The test-time resize / normalise / pad is replicated with differentiable
        ops so that gradients flow back to `pert`.
        """
        from mmdet.structures import DetDataSample
        from mmengine.structures import InstanceData

        is_dino = self.name == 'dino'
        if is_dino:  # DINO builds its denoising queries only in train mode
            self.model.train()
            for m in self.model.modules():
                if isinstance(m, (torch.nn.modules.batchnorm._BatchNorm, torch.nn.Dropout)):
                    m.eval()

        h, w = im.shape[-2:]
        meta = self._meta(h, w)
        img = (im.to(self.device) + pert.to(self.device)).clamp(0, 255)
        if self.flip_to_bgr:
            img = img.flip(1)

        boxes = np.asarray(bboxes, dtype=np.float32) * meta['scale_factor']
        boxes[:, 0::2] = np.clip(boxes[:, 0::2], 0, meta['img_shape'][1])
        boxes[:, 1::2] = np.clip(boxes[:, 1::2], 0, meta['img_shape'][0])

        img = F.interpolate(img, size=meta['img_shape'], mode='bilinear', align_corners=True)
        pre = self.model.data_preprocessor
        mean, std = getattr(pre, 'mean', None), getattr(pre, 'std', None)
        if mean is not None and std is not None:
            img = (img - mean.view(1, 3, 1, 1).to(img)) / std.view(1, 3, 1, 1).to(img)
        h_r, w_r = meta['img_shape']
        h_p, w_p = meta['pad_shape'][:2]
        pad_val = getattr(pre, 'pad_value', 0)
        img = F.pad(img, (0, w_p - w_r, 0, h_p - h_r), 'constant', float(pad_val))

        sample = DetDataSample()
        sample.gt_instances = InstanceData(
            bboxes=torch.from_numpy(boxes).to(self.device),
            labels=torch.as_tensor(np.asarray(labels), dtype=torch.long, device=self.device))
        sample.set_metainfo(meta)
        sample.batch_input_shape = tuple(img.shape[-2:])
        loss_dict = self.model.loss(img, [sample])
        if is_dino:
            self.model.eval()
        return sum_losses(loss_dict)

    # ------------------------------------------------------------ detection
    def predict(self, image):
        """Raw predictions (all scores) as numpy arrays, COCO label indices.
        `image` is a file path (read in BGR by mmdet, as at test time) or a
        numpy array, which mmdet treats as BGR."""
        from mmdet.apis import inference_detector
        res = inference_detector(self.model, image).pred_instances
        return (res.bboxes.cpu().numpy(), res.labels.cpu().numpy(),
                res.scores.cpu().numpy())

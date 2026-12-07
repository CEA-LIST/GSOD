# GSOD: Grid Shuffling for Object Detection

Code of *Enhancing Transferability of Targeted Adversarial Attacks for Object Detection*
(A. Winter, R. Audigier, A. Loesch, B. Luvison, CEA-List), Wild Vision Workshop, BMVC 2026.

GSOD is a targeted black-box attack on object detectors: one object is relabelled to a chosen class, with a
perturbation crafted on surrogate detectors that transfers to unseen ones. At each MI-FGSM step, the gradient is
averaged over views where the image is cut into an N×N grid, all cells are shuffled (boxes are cut and moved with
their cells), then randomly resized and padded.

![GSOD](assets/transforms.jpg)

## Install

Linux, NVIDIA GPU (CUDA 12.1), [uv](https://docs.astral.sh/uv/).

```bash
git clone https://github.com/CEA-LIST/GSOD.git && cd GSOD
bash scripts/setup_mmdetection.sh                 # MMDetection 3.3.0 into ./mmdetection
uv sync
uv run python scripts/download_checkpoints.py     # 10 COCO-pretrained detectors (~2.5 GB)
```

## Data

[PASCAL VOC 2007 test](http://host.robots.ox.ac.uk/pascal/VOC/voc2007/) in `data/VOCdevkit`, converted to COCO format:

```bash
uv run python mmdetection/tools/dataset_converters/pascal_voc.py data/VOCdevkit -o data --out-format coco
```

[MS COCO 2017 val](https://cocodataset.org/#download): `data/coco/val2017` and `data/coco/annotations/instances_val2017.json`.

## Attack

```bash
uv run python scripts/run_attack.py --dataset voc \
    --images data/VOCdevkit/VOC2007/JPEGImages --ann_file data/voc07_test.json --out_dir results/voc
```

Defaults are the paper setting: ε = 20, 50 iterations, α = 1.2, μ = 1, 3 views, 4×4 grid, surrogates YOLOv3 +
Faster R-CNN. In each image, one ground-truth object and a target class absent from the image are drawn with
`--seed`. Output: `advs/*.png` and `targets.jsonl`. About 1 min per image on one GPU; split large runs with
`--start`, `--num` and `--shard`.

Options: `--eps`, `--iters`, `--momentum`, `--views`, `--grid`, `--surrogates`, `--no_shuffle`, `--no_resize`.

## Evaluation

```bash
uv run python scripts/evaluate.py --dataset voc \
    --images results/voc/advs --ann_file data/voc07_test.json --targets results/voc/targets.jsonl
```

For 10 victims (Faster R-CNN, YOLOv3, FCOS, Sparse R-CNN, YOLOX, DETR, Mask R-CNN ConvNeXt-T and Swin-T, ViTDet,
DINO): mAP and mAR against the ground truth, and ASR@IoU, the share of attacked objects with a target-class
prediction overlapping the attacked box (the paper reports IoU 0.3).

## Citation

```bibtex
@misc{winter2026enhancingtransferabilitytargetedadversarial,
      title={Enhancing Transferability of Targeted Adversarial Attacks for Object Detection}, 
      author={Alexis Winter and Romaric Audigier and Angélique Loesch and Bertrand Luvison},
      year={2026},
      eprint={2612.02212},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2612.02212}, 
}
```

## License

[CeCILL v2.1](LICENSE.txt). Built on [MMDetection](https://github.com/open-mmlab/mmdetection) (Apache 2.0).

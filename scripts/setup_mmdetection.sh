#!/usr/bin/env bash
# Clone MMDetection v3.3.0 next to the code and add the few files GSOD needs:
#   - pyproject.toml so that uv can install it as a workspace member (editable),
#   - mask-free configs of the Mask R-CNN models (only for larger surrogate ensembles).
# mmdet itself is not modified.
set -euo pipefail
cd "$(dirname "$0")/.."

if [ ! -d mmdetection ]; then
    git clone --branch v3.3.0 --depth 1 https://github.com/open-mmlab/mmdetection.git mmdetection
fi
cp mmdet_overlay/pyproject.toml mmdetection/pyproject.toml
cp mmdet_overlay/configs/swin/*_no_mask.py mmdetection/configs/swin/
cp mmdet_overlay/configs/convnext/*_no_mask.py mmdetection/configs/convnext/
cp mmdet_overlay/projects/ViTDet/configs/*_no_mask.py mmdetection/projects/ViTDet/configs/
echo "mmdetection v3.3.0 ready in ./mmdetection"

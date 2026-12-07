"""Download the COCO-pretrained MMDetection checkpoints into checkpoints/.

    uv run python scripts/download_checkpoints.py            # the 10 models of the paper
    uv run python scripts/download_checkpoints.py yolov3 faster_rcnn
"""
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gsod.models import MODEL_ZOO, VICTIMS, checkpoint_path  # noqa: E402


def main():
    names = sys.argv[1:] or VICTIMS
    for name in names:
        dst = checkpoint_path(name)
        if dst.exists():
            print(f'[ok]   {name}: {dst.name}')
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        url = MODEL_ZOO[name]['url']
        print(f'[get]  {name}: {url}')
        tmp = dst.with_suffix('.part')
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(dst)


if __name__ == '__main__':
    main()

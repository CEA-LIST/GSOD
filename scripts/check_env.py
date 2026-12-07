"""Check the environment before a long run: every model config builds (on CPU,
without loading weights) and every checkpoint is present.

    uv run python scripts/check_env.py                # the 10 victims of the paper
    uv run python scripts/check_env.py yolov3 detr    # some models only
"""
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gsod.models import (MMDET_ROOT, MODEL_ZOO, VICTIMS, _ensure_mmdet_on_path,  # noqa: E402
                         checkpoint_path, config_path)


def main():
    import torch
    from mmdet.apis import init_detector
    _ensure_mmdet_on_path()
    names = sys.argv[1:] or VICTIMS
    print(f'torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}, mmdetection: {MMDET_ROOT}')
    failed = []
    for name in names:
        problems = []
        if not config_path(name).exists():
            problems.append(f'config missing: {config_path(name)}')
        if not checkpoint_path(name).exists():
            problems.append(f'checkpoint missing: {checkpoint_path(name)}')
        if config_path(name).exists():
            try:
                init_detector(str(config_path(name)), None, device='cpu')
            except Exception as e:  # noqa: BLE001
                problems.append(f'cannot build: {type(e).__name__}: {e}'.splitlines()[0])
                traceback.print_exc(limit=1)
        print(f'[{"ok" if not problems else "FAIL"}] {name}' + ''.join(f'\n       {p}' for p in problems))
        if problems:
            failed.append(name)
    if failed:
        sys.exit(f'\n{len(failed)} model(s) not usable: {", ".join(failed)}')
    print(f'\nall {len(names)} models OK')


if __name__ == '__main__':
    assert all(n in MODEL_ZOO for n in sys.argv[1:]), f'unknown model; choose from {list(MODEL_ZOO)}'
    main()

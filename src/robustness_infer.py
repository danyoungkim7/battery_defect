"""학습한 모델들에 같은 ±3% ROI 흔들기를 적용해 사진 점수를 저장한다 (Validation 전용).

상자와 난수는 12월 18일 실험(roi_jitter_infer.py)과 같다. 회차 0은 자동 ROI 그대로다.
중간에 끊겨도 다시 실행하면 이어서 한다. 기준: docs/robust_training_prereg.md

사용 예:
    python src/robustness_infer.py --exps exp08_smp_r34_v2_aug_608 exp09_smp_r34_v2_roi_jitter
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml

from auto_roi import find_battery_bbox
from dataset import preprocess
from flip_diagnosis_infer import components, jitter_box, jitter_params
from models import load_trained_model

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / 'reports/robust_training/scores'


def load_inputs(path, size, padding):
    """사진 한 장 → (상자 11개, 입력 텐서 11x3xHxW)"""
    img = cv2.imread(str(path))
    if img is None:
        raise FileNotFoundError(path)
    h, w = img.shape[:2]
    box = find_battery_bbox(img, padding=padding)
    boxes = [box] + [jitter_box(box, p, w, h) for p in jitter_params(path.name)]
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    blank = np.zeros(rgb.shape[:2], np.uint8)
    return boxes, torch.stack([preprocess(rgb[b[1]:b[3], b[0]:b[2]], blank[b[1]:b[3], b[0]:b[2]], size)[0] for b in boxes])


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exps', nargs='+', required=True)
    ap.add_argument('--img-dir', default=str(PROJECT_ROOT / 'data/raw/selected/images'))
    ap.add_argument('--out', default=str(OUT_DIR))
    ap.add_argument('--limit', type=int, help='동작 확인용')
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    v = pd.read_csv(PROJECT_ROOT / 'data/processed/splits/validation_v2.csv', keep_default_na=False)
    assert set(v['split']) == {'Validation'}
    names = v['image_name'].tolist()[:a.limit]

    cfgs = {e: yaml.safe_load((PROJECT_ROOT / 'checkpoints' / e / 'config.yaml').read_text(encoding='utf-8'))['data'] for e in a.exps}
    assert len({(tuple(c['size']), c['padding']) for c in cfgs.values()}) == 1, '입력 크기와 여백이 같은 모델끼리만 비교한다'
    cfg = cfgs[a.exps[0]]
    models = {e: load_trained_model(PROJECT_ROOT / 'checkpoints' / e, device) for e in a.exps}
    rows, done = {}, {}
    for e in a.exps:
        f = out / f'{e}.csv'
        old = pd.read_csv(f) if f.exists() else pd.DataFrame(columns=['image_name'])
        n = old.groupby('image_name').size()
        done[e] = set(n[n == 11].index)
        rows[e] = old[old['image_name'].isin(done[e])].to_dict('records')

    def save():
        for e in a.exps:
            pd.DataFrame(rows[e]).to_csv(out / f'{e}.csv', index=False)

    todo = [n for n in names if any(n not in done[e] for e in a.exps)]
    with ThreadPoolExecutor(4) as ex:
        for i in range(0, len(todo), 16):
            chunk = todo[i:i + 16]
            for name, (boxes, x) in zip(chunk, ex.map(lambda n: load_inputs(Path(a.img_dir) / n, cfg['size'], cfg['padding']), chunk)):
                x = x.to(device)
                for e, model in models.items():
                    if name in done[e]:
                        continue
                    probs = torch.sigmoid(model(x).float())
                    for j, b in enumerate(boxes):
                        p = F.interpolate(probs[j:j + 1], size=(b[3] - b[1], b[2] - b[0]), mode='bilinear',
                                          align_corners=False)[0, 0].cpu().numpy()
                        cc, total, n = components(p >= 0.5)
                        rows[e].append({'image_name': name, 'jitter': j, 'x1': b[0], 'y1': b[1], 'x2': b[2], 'y2': b[3],
                                        'cc_050': cc, 'total_050': total, 'n_050': n, 'max_prob': float(p.max())})
            if i % 160 == 0:
                save()
                print(f'{min(i + 16, len(todo))}/{len(todo)}', flush=True)
    save()
    print('저장:', out)


if __name__ == '__main__':
    main()

"""탐색 비교안 F: 평가 상자마다 주변을 4번 더 흔들어 사진 점수를 중앙값으로 바꾼다 (Validation 전용).

계획: docs/flip_diagnosis_exploratory_plan.md. 확인 실험 결과를 커밋한 뒤 실행한다.

사용 예:
    python src/flip_diagnosis_median.py infer --img-dir data/raw/selected/images --runs runs/flip_diagnosis --out runs/median --shard 0/4 --threads 1
    python src/flip_diagnosis_median.py time  --img-dir data/raw/selected/images --out runs/median
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch

from auto_roi import find_battery_bbox
from flip_diagnosis_infer import AMP, PROJECT_ROOT, append_csv, components, jitter_box, restore
from inspector import BatteryInspector

N_TTA, TTA_SEED = 4, 43


def tta_boxes(name, round_, box, width, height):
    """평가용 난수와 독립된 난수로, 주어진 상자 주변의 상자 4개"""
    rng = np.random.default_rng([TTA_SEED, int(name[21:25]), int(name[26:29]), round_])
    return [jitter_box(box, rng.uniform(-AMP, AMP, 4), width, height) for _ in range(N_TTA)]


@torch.inference_mode()
def scores(ins, rgb, boxes):
    x = torch.cat([ins.preprocess(rgb[b[1]:b[3], b[0]:b[2]]) for b in boxes]).to(ins.device)
    probs = torch.sigmoid(ins.model(x).float()).cpu()
    return [components(restore(probs[i:i + 1], b) >= 0.5)[0] for i, b in enumerate(boxes)]


def infer(a, ins, names):
    k, n = map(int, a.shard.split('/'))
    out = Path(a.out)
    f = out / f'median_{k}of{n}.csv'
    done = set()
    if f.exists():
        old = pd.read_csv(f)
        full = old.groupby('image_name').size() == 11 * N_TTA
        done = set(full[full].index)
        old[old['image_name'].isin(done)].to_csv(f, index=False)
    cond = pd.concat([pd.read_csv(p) for p in sorted(Path(a.runs).glob('conditions_*.csv'))])
    cond = cond[cond['cond'].isin(['base', 'both'])]
    todo = [x for x in names[k::n] if x not in done]
    for i, name in enumerate(todo):
        img = cv2.imread(str(Path(a.img_dir) / name))
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        g = cond[cond['image_name'] == name].sort_values('jitter')
        assert g['jitter'].tolist() == list(range(11)), name
        rows = []
        for r in g.itertuples():
            boxes = tta_boxes(name, r.jitter, (int(r.x1), int(r.y1), int(r.x2), int(r.y2)), img.shape[1], img.shape[0])
            for t, (b, s) in enumerate(zip(boxes, scores(ins, rgb, boxes)), 1):
                rows.append({'image_name': name, 'jitter': r.jitter, 'tta': t, **dict(zip(('x1', 'y1', 'x2', 'y2'), b)), 'cc_050': s})
        append_csv(f, rows)
        if i % 10 == 0:
            print(f'{i + 1}/{len(todo)} {name}', flush=True)


def timing(a, ins, names, n_photos=60):
    """사진 읽기를 뺀 검사 시간(ROI 찾기 ~ 점수). 두 방식을 번갈아 재서 온도·부하 변화가 한쪽에 몰리지 않게 한다."""
    pick = [names[i] for i in np.linspace(0, len(names) - 1, n_photos).astype(int)]
    rows = []

    def run(img, name, k):
        t0 = time.perf_counter()
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        box = find_battery_bbox(img, padding=ins.padding)
        boxes = [box] + (tta_boxes(name, 0, box, img.shape[1], img.shape[0]) if k == 5 else [])
        float(np.median(scores(ins, rgb, boxes)))
        return (time.perf_counter() - t0) * 1000

    imgs = {x: cv2.imread(str(Path(a.img_dir) / x)) for x in pick}
    for k in (1, 5):                                   # 예열
        run(imgs[pick[0]], pick[0], k)
    for i, x in enumerate(pick):
        for k in ((1, 5) if i % 2 == 0 else (5, 1)):
            rows.append({'image_name': x, 'passes': k, 'ms': run(imgs[x], x, k)})
    d = pd.DataFrame(rows)
    d.to_csv(Path(a.out) / 'timing.csv', index=False)
    print(d.groupby('passes')['ms'].describe(percentiles=[.5, .95]).round(1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('mode', choices=['infer', 'time'])
    ap.add_argument('--img-dir', required=True)
    ap.add_argument('--runs')
    ap.add_argument('--out', required=True)
    ap.add_argument('--shard', default='0/1')
    ap.add_argument('--threads', type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    cv2.setNumThreads(a.threads)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    v = pd.read_csv(PROJECT_ROOT / 'data/processed/splits/validation_v2.csv', keep_default_na=False)
    assert set(v['split']) == {'Validation'}
    (infer if a.mode == 'infer' else timing)(a, BatteryInspector(device='cpu'), v['image_name'].tolist())


if __name__ == '__main__':
    main()

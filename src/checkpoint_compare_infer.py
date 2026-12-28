"""Best와 Last 체크포인트의 예측을 저장한다 (Validation 전용, 추론만).

기준: docs/checkpoint_compare_prereg.md
상자(자동 ROI)와 점수 계산은 robustness_infer.py의 회차 0과 같다.
끊겨도 다시 실행하면 끝난 모델은 건너뛴다.

출력 (reports/checkpoint_compare/):
    models.csv                 모델별 체크포인트와 epoch
    images.csv                 사진별 상자, 라벨 픽셀 수
    labels.npz                 라벨 마스크 (608x224, 비트 압축)
    <모델>__<best|last>.csv     사진별 점수와 라벨 겹침 (원본 해상도)
    <모델>__<best|last>_cc.csv  결함 덩어리별 면적과 라벨 겹침 (원본 해상도)
    <모델>__<best|last>.npz     확률맵 (608x224, uint8)

사용 예:
    python src/checkpoint_compare_infer.py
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
from dataset import create_mask, preprocess
from models import build_model

PROJECT_ROOT = Path(__file__).resolve().parent.parent
EXPS = ['exp08_smp_r34_v2_aug_608', 'exp08_smp_r34_v2_aug_608_s43', 'exp08_smp_r34_v2_aug_608_s44',
        'exp09_smp_r34_v2_roi_jitter', 'exp09_smp_r34_v2_roi_jitter_s43', 'exp09_smp_r34_v2_roi_jitter_s44']
DILATE = 10     # 라벨 경계 오차 허용 폭 (원본 px)
KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * DILATE + 1, 2 * DILATE + 1))


def load_checkpoint(folder, kind, device):
    """(모델, epoch). best_model.pth에는 epoch이 없어 history.csv에서 찾는다."""
    cfg = yaml.safe_load((folder / 'config.yaml').read_text(encoding='utf-8'))
    state = torch.load(folder / f'{kind}_model.pth', map_location=device, weights_only=False)
    if kind == 'last':
        epoch, state = state['epoch'], state['model']
    else:
        history = pd.read_csv(PROJECT_ROOT / 'reports' / folder.name / 'history.csv')
        epoch = int(history.loc[history['dice'].idxmax(), 'epoch'])
    model = build_model(cfg['model'], pretrained=False).to(device)
    model.load_state_dict(state)
    return model.eval(), epoch


def load_photo(name, img_dir, label_dir, size, padding):
    img = cv2.imread(str(img_dir / name))
    if img is None:
        raise FileNotFoundError(img_dir / name)
    box = tuple(int(v) for v in find_battery_bbox(img, padding=padding))
    x1, y1, x2, y2 = box
    full = create_mask(label_dir / f'{name[:-4]}.json').astype(np.uint8)
    crop = full[y1:y2, x1:x2]
    x, small = preprocess(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)[y1:y2, x1:x2], crop, size)
    near = cv2.dilate(full, KERNEL)[y1:y2, x1:x2] if full.any() else crop
    return {'name': name, 'box': box, 'x': x, 'label': crop.astype(bool), 'near': near.astype(bool),
            'small': small[0].numpy().astype(bool), 'label_px': int(full.sum())}


def measure(prob, photo):
    """원본 해상도 확률맵 → (사진 한 줄, 덩어리 목록)"""
    pred = prob >= 0.5
    label, near = photo['label'], photo['near']
    n, cc, stats, center = cv2.connectedComponentsWithStats(pred.astype(np.uint8), connectivity=8)
    on_label = np.bincount(cc[label], minlength=n)
    on_near = np.bincount(cc[near], minlength=n)
    comps = [{'image_name': photo['name'], 'area': int(stats[k, cv2.CC_STAT_AREA]), 'on_label': int(on_label[k]),
              'on_near': int(on_near[k]), 'cx': float(center[k][0]), 'cy': float(center[k][1])} for k in range(1, n)]
    tp = int((pred & label).sum())
    row = {'image_name': photo['name'], 'cc_050': max((c['area'] for c in comps), default=0), 'total_050': int(pred.sum()),
           'n_050': n - 1, 'max_prob': float(prob.max()), 'max_prob_on_label': float(prob[label].max()) if label.any() else np.nan,
           'tp': tp, 'fp': int(pred.sum()) - tp, 'fn': photo['label_px'] - tp, 'far_px': int((pred & ~near).sum())}
    return row, comps


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exps', nargs='+', default=EXPS)
    ap.add_argument('--img-dir', default=str(PROJECT_ROOT / 'data/raw/selected/images'))
    ap.add_argument('--label-dir', default=str(PROJECT_ROOT / 'data/processed/labels'))
    ap.add_argument('--ckpt-dir', default=str(PROJECT_ROOT / 'checkpoints'))
    ap.add_argument('--out', default=str(PROJECT_ROOT / 'reports/checkpoint_compare'))
    ap.add_argument('--names', help='동작 확인용: 사진 이름이 한 줄에 하나씩 있는 파일')
    a = ap.parse_args()
    out, ckpt = Path(a.out), Path(a.ckpt_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    v = pd.read_csv(PROJECT_ROOT / 'data/processed/splits/validation_v2.csv', keep_default_na=False)
    assert set(v['split']) == {'Validation'}
    names = v['image_name'].tolist()
    if a.names:
        keep = set(Path(a.names).read_text(encoding='utf-8').split())
        names = [n for n in names if n in keep]

    todo, info, cfgs = {}, [], []
    for exp in a.exps:
        for kind in ('best', 'last'):
            key = f'{exp}__{kind}'
            if not (ckpt / exp / f'{kind}_model.pth').exists():
                print('없음, 건너뜀:', key)
                continue
            cfgs.append(yaml.safe_load((ckpt / exp / 'config.yaml').read_text(encoding='utf-8'))['data'])
            model, epoch = load_checkpoint(ckpt / exp, kind, device)
            info.append({'model': exp, 'kind': kind, 'epoch': epoch})
            print(f'{key}: {epoch} epoch', flush=True)
            if not (out / f'{key}.npz').exists():
                todo[key] = model
    assert len({(tuple(c['size']), c['padding']) for c in cfgs}) == 1, '입력 크기와 여백이 같은 모델끼리만 비교한다'
    pd.DataFrame(info).to_csv(out / 'models.csv', index=False)
    size, padding = cfgs[0]['size'], cfgs[0]['padding']

    rows, comps, maps = {k: [] for k in todo}, {k: [] for k in todo}, {k: [] for k in todo}
    images, labels = [], []
    load = lambda n: load_photo(n, Path(a.img_dir), Path(a.label_dir), size, padding)
    with ThreadPoolExecutor(4) as ex:
        for i in range(0, len(names) if todo else 0, 16):
            photos = list(ex.map(load, names[i:i + 16]))
            x = torch.stack([p['x'] for p in photos]).to(device)
            for p in photos:
                images.append({'image_name': p['name'], **dict(zip(('x1', 'y1', 'x2', 'y2'), p['box'])), 'label_px': p['label_px'],
                               'label_px_in_box': int(p['label'].sum())})
                labels.append(np.packbits(p['small']))
            for key, model in todo.items():
                probs = torch.sigmoid(model(x).float())
                maps[key].append((probs[:, 0] * 255).round().to(torch.uint8).cpu().numpy())
                for j, p in enumerate(photos):
                    full = F.interpolate(probs[j:j + 1], size=p['label'].shape, mode='bilinear', align_corners=False)[0, 0]
                    row, cc = measure(full.cpu().numpy(), p)
                    rows[key].append(row)
                    comps[key].extend(cc)
            if i % 160 == 0:
                print(f'{min(i + 16, len(names))}/{len(names)}', flush=True)
    if todo:
        pd.DataFrame(images).to_csv(out / 'images.csv', index=False)
        np.savez_compressed(out / 'labels.npz', names=np.array(names), bits=np.stack(labels), shape=np.array(size))
    for key in todo:
        pd.DataFrame(rows[key]).to_csv(out / f'{key}.csv', index=False)
        pd.DataFrame(comps[key], columns=['image_name', 'area', 'on_label', 'on_near', 'cx', 'cy']).to_csv(out / f'{key}_cc.csv', index=False)
        np.savez_compressed(out / f'{key}.npz', names=np.array(names), prob=np.concatenate(maps[key]))    # 이 파일이 있으면 끝난 모델
    print('저장:', out)


if __name__ == '__main__':
    main()

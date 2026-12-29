"""저장한 epoch별 가중치를 Validation 사진에 적용한다 (진단 A단계, 추론만). 기준: docs/checkpoint_diag_prereg.md

상자(자동 ROI)와 원본 해상도 점수 계산은 checkpoint_compare_infer.py와 같다.
사진: Validation 765장 + 같은 배터리의 다른 각도 313장 (data/diag_extra).
끊겨도 다시 실행하면 끝난 가중치는 건너뛴다.

종류
    raw, ema        저장한 그대로 (epoch 1~30)
    rawbn           원래 가중치 + BN 통계만 Train 사진으로 다시 계산 (21~30). 흔들림 중 BN 통계의 몫을 본다
    emabn           EMA 가중치 + BN 통계 다시 계산 (10, 20, 30). EMA의 BN 처리 방식 검증

출력 (reports/<이름>/photo/<종류>_e01.npz): 사진별
    score       가장 큰 덩어리 면적 (px)             located     라벨과 겹치는 덩어리 중 가장 큰 면적 (0이면 겹침 없음)
    near        라벨을 10px 넓혔을 때의 같은 값        cover       79px 이상 덩어리가 덮은 라벨 픽셀 수
    tp, fp, fn, far_px                              원본 해상도 픽셀 수 (far_px: 넓힌 라벨 밖)
    map_hit     608x224에서의 위치 일치 (미세 결함 사진만, 나머지는 nan)
    touch       미세 결함 사진 x 라벨 배터리: 그 배터리의 미세 결함 라벨 가운데 이 사진의 예측과 겹치는 개수 (자기 배터리 포함)
                우연히 겹칠 확률은 여기서 정하지 않는다. 분석할 때 고르는 쪽과 평가하는 쪽에서 각자의 배터리 라벨만으로 계산한다
    touch_batteries, touch_labels   touch의 열에 해당하는 배터리 번호와 라벨 수
emabn은 Dice 선택에 쓸 label_roi_emabn/e01.npz도 함께 저장한다

사용 예:
    python src/diag_infer.py --runs diag_a_s101 diag_a_s102
    python src/diag_infer.py --runs diag_a_s101 --ema-bn-all     # BN 차이가 기준을 넘었을 때: EMA의 모든 epoch을 BN 재계산으로 평가
"""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, TensorDataset

import train as T
from checkpoint_compare_infer import load_photo
from diag_common import guard, recompute_bn
from diag_train import photo_counts
from models import build_model

ROOT = T.PROJECT_ROOT
T0 = 79
BN_IMAGES = 1024
KINDS = {'raw': range(1, 31), 'ema': range(1, 31), 'rawbn': range(21, 31), 'emabn': (10, 20, 30)}
PIXEL = ['score', 'located', 'near', 'cover', 'tp', 'fp', 'fn', 'far_px']


def photo_table(extra_dir, extra_only=False):
    """평가 사진 목록. Validation 배터리만 허용한다."""
    v = pd.read_csv(T.SPLIT_DIR / 'validation_v2.csv', keep_default_na=False)
    assert set(v['split']) == {'Validation'}
    v = v.assign(folder='main')
    m = pd.read_csv(Path(extra_dir) / 'manifest.csv').assign(source='diag_extra', folder='extra')
    cols = ['image_name', 'battery_id', 'defect_ratio_pct', 'source', 'folder']
    p = pd.concat([m[cols]] if extra_only else [v[cols], m[cols]], ignore_index=True)
    p['small'] = (p['defect_ratio_pct'] > 0) & (p['defect_ratio_pct'] < 0.1)
    assert p['image_name'].is_unique
    guard(p['image_name'], v['battery_id'].astype(int))
    return p


def measure(pred, photo):
    label, near = photo['label'], photo['near']
    n, cc, stats, _ = cv2.connectedComponentsWithStats(pred, connectivity=8)
    area = stats[:, cv2.CC_STAT_AREA].copy()
    area[0] = 0
    on = np.bincount(cc[label], minlength=n) if label.any() else np.zeros(n, int)
    on_near = np.bincount(cc[near], minlength=n) if near.any() else np.zeros(n, int)
    total, tp = int(area.sum()), int(on[1:].sum())
    return (int(area.max()), int(area[on > 0].max(initial=0)), int(area[on_near > 0].max(initial=0)), int(on[area >= T0].sum()),
            tp, total - tp, photo['label_px'] - tp, total - int(on_near[1:].sum()))


def big_mask(pred, thr):
    n, cc, stats, _ = cv2.connectedComponentsWithStats(pred, connectivity=8)
    keep = stats[:, cv2.CC_STAT_AREA] >= thr
    keep[0] = False
    return keep[cc]


class Evaluator:

    def __init__(self, table, dirs, size, padding, device):
        """dirs: {folder: (사진 폴더, 라벨 폴더)}. 사진을 한 번만 읽어 메모리에 둔다."""
        self.table, self.device = table, device
        began = time.time()
        load = lambda r: load_photo(r.image_name, *dirs[r.folder], size, padding)
        with ThreadPoolExecutor(4) as ex:
            self.photos = list(ex.map(load, table.itertuples()))
        self.x = torch.stack([p.pop('x') for p in self.photos])
        self.small = np.flatnonzero(table['small'])
        h, w = self.x.shape[2:]
        self.thr = [T0 * h * w / self.photos[i]['label'].size for i in self.small]
        self.donor = torch.from_numpy(np.stack([self.photos[i]['small'].ravel() for i in self.small])).float().to(device)
        b = table['battery_id'].to_numpy()[self.small]
        self.donor_ids = np.unique(b)
        self.donor_onehot = torch.from_numpy((b[:, None] == self.donor_ids[None])).float().to(device)     # 라벨 x 배터리
        print(f'사진 {len(table)}장 읽음 ({time.time() - began:.0f}s), 미세 결함 {len(self.small)}장', flush=True)

    @torch.inference_mode()
    def __call__(self, model, batch=16):
        rows, big = [None] * len(self.photos), {}
        where = {i: k for k, i in enumerate(self.small)}
        with ThreadPoolExecutor(4) as ex:
            for i in range(0, len(self.x), batch):
                probs = torch.sigmoid(model(self.x[i:i + batch].to(self.device)).float())
                low = (((probs[:, 0] * 255).round() >= 128).to(torch.uint8)).cpu().numpy()
                preds = [(F.interpolate(probs[j:j + 1], size=self.photos[i + j]['label'].shape, mode='bilinear', align_corners=False)[0, 0] >= 0.5)
                         .to(torch.uint8).cpu().numpy() for j in range(len(probs))]
                idx = range(i, i + len(probs))
                for k, r in zip(idx, ex.map(measure, preds, [self.photos[k] for k in idx])):
                    rows[k] = r
                for k in idx:
                    if k in where:
                        big[where[k]] = big_mask(low[k - i], self.thr[where[k]]).ravel()
        out = {c: np.array([r[j] for r in rows], np.int32) for j, c in enumerate(PIXEL)}
        hit, touch_count = np.full(len(rows), np.nan, np.float32), np.zeros((0, 0), np.uint8)
        if len(self.small):
            b = torch.from_numpy(np.stack([big[k] for k in range(len(self.small))])).float().to(self.device)
            touch = ((b @ self.donor.T) > 0).float()
            hit[self.small] = touch.diagonal().cpu().numpy()
            touch_count = (touch @ self.donor_onehot).round().cpu().numpy().astype(np.uint8)
        return {**out, 'map_hit': hit, 'touch': touch_count, 'touch_batteries': self.donor_ids,
                'touch_labels': self.donor_onehot.sum(0).cpu().numpy().astype(np.int32)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True)
    ap.add_argument('--extra', default=str(ROOT / 'data/diag_extra'))
    ap.add_argument('--ema-bn-all', action='store_true', help='EMA의 1~30 epoch을 모두 BN 재계산으로 평가한다')
    ap.add_argument('--limit', type=int, help='동작 확인용')
    a = ap.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    amp = device.type == 'cuda'
    table = photo_table(a.extra)
    if a.limit:
        table = table.groupby(['folder', 'small'], group_keys=False).head(a.limit).reset_index(drop=True)
    jobs = []
    for run in a.runs:
        for kind, epochs in (KINDS | ({'emabn': range(1, 31)} if a.ema_bn_all else {})).items():
            for e in epochs:
                src = ROOT / 'checkpoints' / run / f"{kind[:3]}_e{e:02d}.pth"
                dst = ROOT / 'reports' / run / 'photo' / f'{kind}_e{e:02d}.npz'
                if src.exists() and not dst.exists():
                    jobs.append((run, kind, e, src, dst))
    print(f'평가할 가중치 {len(jobs)}개', flush=True)
    if not jobs:
        return
    cfg = yaml.safe_load((ROOT / 'checkpoints' / a.runs[0] / 'config.yaml').read_text(encoding='utf-8'))
    d = cfg['data']
    extra = Path(a.extra)
    ev = Evaluator(table, {'main': (T.IMAGE_DIR, T.LABEL_DIR), 'extra': (extra / 'images', extra / 'labels')}, d['size'], d['padding'], device)
    model = build_model(cfg['model'], pretrained=False).to(device).eval()
    bn_data, val_loader, began = None, None, time.time()
    for k, (run, kind, e, src, dst) in enumerate(jobs, 1):
        model.load_state_dict(torch.load(src, map_location=device, weights_only=True))
        if kind.endswith('bn'):
            if bn_data is None:
                tr = T.load_split('train', d['version'], d['size'], d['padding'], a.limit)
                pick = torch.randperm(len(tr[0]), generator=torch.Generator().manual_seed(0))[:BN_IMAGES]
                bn_data = tr[0][pick], tr[1][pick]
                del tr
            recompute_bn(model, *bn_data, T.augment, cfg.get('augment'), device, amp)
        model.eval()
        if kind == 'emabn':
            if val_loader is None:
                val_loader = DataLoader(TensorDataset(*T.load_split('validation', d['version'], d['size'], d['padding'])), batch_size=16)
            lr = dst.parent.parent / 'label_roi_emabn'
            lr.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(lr / f'e{e:02d}.npz', ema=photo_counts(model, val_loader, device, amp))
        dst.parent.mkdir(parents=True, exist_ok=True)
        table.drop(columns='folder').to_csv(dst.parent.parent / 'photos.csv', index=False)
        tmp = dst.with_suffix('.tmp.npz')
        np.savez_compressed(tmp, **ev(model))
        tmp.replace(dst)
        if k <= 3 or k % 20 == 0 or k == len(jobs):
            left = (time.time() - began) / k * (len(jobs) - k) / 60
            print(f'{k}/{len(jobs)} {run} {kind} e{e:02d} | 남은 시간 약 {left:.0f}분', flush=True)


if __name__ == '__main__':
    main()

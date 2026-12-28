"""판정 불안정성 7단계 진단: 추론과 단계별 측정값 저장 (Validation 전용, 재학습 없음).

사전 기준: docs/flip_diagnosis_prereg.md. 여기서는 측정값만 저장하고, 판정과 비교는 flip_diagnosis_analysis.py가 한다.

사진마다 만드는 조건 (난수는 roi_jitter_infer.py와 같은 순서로 뽑는다):
    base   원래 자동 ROI            both   위치와 크기 함께 (기존 ±3% 실험)
    pos    위치만                   size   크기만
    snap   위치 이동을 모델 입력의 정수 px로 반올림 (표본 격자 그대로)
    shift  넓게 한 번만 축소한 이미지에서 창을 0~32px 이동 (가로 h, 세로 v)

중간에 끊겨도 다시 실행하면 끝난 사진은 건너뛴다. 사진을 나눠 동시에 돌릴 수 있다.

사용 예:
    python src/flip_diagnosis_infer.py --img-dir data/raw/selected/images --out runs/flip_diagnosis
    python src/flip_diagnosis_infer.py ... --shard 0/4 --threads 1      # 4개로 나눠 실행할 때
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))

from auto_roi import find_battery_bbox  # noqa: E402
from inspector import BatteryInspector  # noqa: E402

AMP, N_JITTER, SEED = 0.03, 10, 42
MAX_SHIFT = 32
SHIFTS_NORMAL = list(range(MAX_SHIFT + 1))
SHIFTS_DEFECT = [0, 1, 2, 4, 8, 12, 16, 20, 24, 28, 31, 32]
BAND = 32                      # 가장자리로 볼 폭 (모델 입력 px)
STRIDES = [2, 4, 8, 16, 32]
BATCH = 11


# ---------------------------------------------------------------- 입력 만들기
def jitter_params(name):
    """roi_jitter_infer.py와 같은 난수: 회차마다 dx, dy, sw, sh"""
    rng = np.random.default_rng([SEED, int(name[21:25]), int(name[26:29])])
    return np.stack([rng.uniform(-AMP, AMP, 4) for _ in range(N_JITTER)])


def jitter_box(box, p, width, height):
    dx, dy, sw, sh = p
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    cx, cy = (x1 + x2) / 2 + dx * bw, (y1 + y2) / 2 + dy * bh
    nw, nh = bw * (1 + sw), bh * (1 + sh)
    return (max(0, int(round(cx - nw / 2))), max(0, int(round(cy - nh / 2))),
            min(width, int(round(cx + nw / 2))), min(height, int(round(cy + nh / 2))))


def render(pil, box, size, left=0, top=0, right=0, bottom=0):
    """box를 size로 축소하는 것과 같은 표본 격자로, 바깥쪽을 (모델 입력 px만큼) 더 포함해 그린다.
    여백이 사진 밖으로 나가면 None."""
    h, w = size
    x1, y1, x2, y2 = box
    sx, sy = (x2 - x1) / w, (y2 - y1) / h
    b = np.array([x1 - left * sx, y1 - top * sy, x2 + right * sx, y2 + bottom * sy])
    if b[0] < -1e-6 or b[1] < -1e-6 or b[2] > pil.width + 1e-6 or b[3] > pil.height + 1e-6:
        return None
    b = np.clip(b, 0, [pil.width, pil.height, pil.width, pil.height])
    return np.asarray(pil.resize((w + left + right, h + top + bottom), Image.Resampling.BILINEAR, box=tuple(b)))


def to_tensor(arr):
    return torch.from_numpy(np.asarray(arr, dtype=np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)


# ---------------------------------------------------------------- 측정
def components(mask):
    n, _, stats, _ = cv2.connectedComponentsWithStats(np.ascontiguousarray(mask, dtype=np.uint8), connectivity=8)
    a = stats[1:, cv2.CC_STAT_AREA]
    return (int(a.max()), int(a.sum()), n - 1) if n > 1 else (0, 0, 0)


def restore(prob, box, mode='bilinear'):
    """608x224 확률맵(1,1,h,w) → 상자 크기. inspector.py의 복원과 같다."""
    kw = {'align_corners': False} if mode == 'bilinear' else {}
    return F.interpolate(prob, size=(box[3] - box[1], box[2] - box[0]), mode=mode, **kw)[0, 0].numpy()


def measure(prob, box):
    """한 확률맵에서 ②-b, ④, ⑤에 필요한 모든 점수를 낸다. 반환: (점수 dict, 복원한 확률맵)"""
    full = restore(prob, box)
    out = {'max_prob': float(full.max())}
    for t in (0.3, 0.5, 0.7):
        cc, tot, n = components(full >= t)
        k = f'{int(t * 100):03d}'
        out.update({f'cc_{k}': cc, f'total_{k}': tot, f'n_{k}': n})
    out['soft'] = float(full.sum(dtype=np.float64))
    out['soft_p10'] = float(full[full >= 0.1].sum(dtype=np.float64))
    out['cc_nearest'], _, out['n_nearest'] = components(restore(prob, box, 'nearest') >= 0.5)
    small = prob[0, 0].numpy()
    cc, _, out['n_model'] = components(small >= 0.5)
    out['cc_model'] = cc * (box[2] - box[0]) * (box[3] - box[1]) / small.size
    return out, full


def pixel_flips(base, base_box, other, other_box):
    """원본 좌표에서 겹치는 영역의 픽셀 비교 (④)"""
    x1, y1 = max(base_box[0], other_box[0]), max(base_box[1], other_box[1])
    x2, y2 = min(base_box[2], other_box[2]), min(base_box[3], other_box[3])
    a = base[y1 - base_box[1]:y2 - base_box[1], x1 - base_box[0]:x2 - base_box[0]]
    b = other[y1 - other_box[1]:y2 - other_box[1], x1 - other_box[0]:x2 - other_box[0]]
    ma, mb = a >= 0.5, b >= 0.5
    f = ma != mb
    pa, d = a[f], np.abs(a[f] - b[f])
    s = int(ma.sum() + mb.sum())
    return {'px_flip': int(f.sum()), 'px_base_04_06': int(((pa >= 0.4) & (pa <= 0.6)).sum()),
            'px_base_lt01': int((pa < 0.1).sum()), 'px_base_gt09': int((pa > 0.9).sum()),
            'px_delta_gt05': int((d > 0.5).sum()), 'px_delta_sum': float(d.sum()),
            'mean_abs_diff': float(np.abs(a - b).mean()),
            'dice': 2 * int((ma & mb).sum()) / s if s else 1.0}


def aligned_views(p0, ps, off, axis):
    """창을 off px 옮긴 출력 ps를 원래 좌표에 맞춰 겹치는 부분만 돌려준다 (axis: -1 가로, -2 세로)."""
    n, k = p0.shape[axis], abs(off)
    lo, hi = (k, 0) if off >= 0 else (0, k)
    return np.take(p0, range(lo, n - hi), axis), np.take(ps, range(hi, n - lo), axis)


def split_diff(a, b, band):
    d = np.abs(a - b)
    inner = d[..., band:-band, band:-band]
    edge = (d.sum(dtype=np.float64) - inner.sum(dtype=np.float64)) / (d.size - inner.size)
    return {'diff_all': float(d.mean()), 'diff_inner': float(inner.mean()), 'diff_edge': float(edge),
            'diff_inner_max': float(inner.max())}


# ---------------------------------------------------------------- 사진 한 장
class Runner:

    def __init__(self, inspector):
        self.ins = inspector
        self.size = inspector.size

    @torch.inference_mode()
    def probs(self, tensors):
        out = []
        for i in range(0, len(tensors), BATCH):
            x = torch.cat(tensors[i:i + BATCH]).to(self.ins.device)
            out.append(torch.sigmoid(self.ins.model(x).float()).cpu())
        return torch.cat(out)

    def crop(self, rgb, box):
        x1, y1, x2, y2 = box
        return self.ins.preprocess(rgb[y1:y2, x1:x2])

    def run(self, name, img, is_normal_battery, layer_photo):
        """반환: (조건별 점수 행, 이동 실험 행, 층별 행, base·both 확률맵)"""
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        H, W = img.shape[:2]
        h, w = self.size
        box = find_battery_bbox(img, padding=self.ins.padding)
        params = jitter_params(name)
        rows = []

        # ①·②-b·④~⑦: 상자를 바꿔 다시 자르기
        boxes = [('base', 0, box)]
        for cond, keep in [('both', (1, 1, 1, 1)), ('pos', (1, 1, 0, 0)), ('size', (0, 0, 1, 1))]:
            boxes += [(cond, j + 1, jitter_box(box, p * np.array(keep), W, H)) for j, p in enumerate(params)]
        probs = self.probs([self.crop(rgb, b) for _, _, b in boxes])
        base_full = None
        for k, (cond, j, b) in enumerate(boxes):
            m, full = measure(probs[k:k + 1], b)
            if cond == 'base':
                base_full = full
            if cond == 'both':
                m.update(pixel_flips(base_full, box, full, b))
                area = lambda q: (q[2] - q[0]) * (q[3] - q[1])
                m['cc_base_resized'] = components(restore(probs[:1], b) >= 0.5)[0] * area(box) / area(b)
            rows.append({'image_name': name, 'cond': cond, 'jitter': j,
                         **dict(zip(('x1', 'y1', 'x2', 'y2'), b)), **m})
        saved = probs[:1 + N_JITTER].numpy().astype(np.float16)

        # ②-a 격자: 같은 이동을 모델 입력의 정수 px로 반올림
        pil = Image.fromarray(rgb)
        steps = [(0, 0)] + [(int(round(p[0] * w)), int(round(p[1] * h))) for p in params]
        l, r = max(0, -min(s[0] for s in steps)), max(0, max(s[0] for s in steps))
        t, d = max(0, -min(s[1] for s in steps)), max(0, max(s[1] for s in steps))
        canvas = render(pil, box, self.size, l, t, r, d)
        if canvas is not None:
            sx, sy = (box[2] - box[0]) / w, (box[3] - box[1]) / h
            xs = [to_tensor(canvas[t + ky:t + ky + h, l + kx:l + kx + w]) for kx, ky in steps]
            for j, (prob, (kx, ky)) in enumerate(zip(self.probs(xs), steps)):
                m, _ = measure(prob[None], box)
                rows.append({'image_name': name, 'cond': 'snap', 'jitter': j, 'x1': box[0] + kx * sx,
                             'y1': box[1] + ky * sy, 'x2': box[2] + kx * sx, 'y2': box[3] + ky * sy, **m})

        # ③ CNN: 픽셀값은 그대로 두고 창만 이동
        shift_rows, layer_rows = [], []
        shifts = SHIFTS_NORMAL if is_normal_battery else SHIFTS_DEFECT
        for axis_name, axis in (('h', -1), ('v', -2)):
            sign, canvas = 1, None
            for sign in (1, -1):
                pad = {('h', 1): 'right', ('h', -1): 'left', ('v', 1): 'bottom', ('v', -1): 'top'}[axis_name, sign]
                canvas = render(pil, box, self.size, **{pad: MAX_SHIFT})
                if canvas is not None:
                    break
            if canvas is None:
                continue
            start = 0 if sign == 1 else MAX_SHIFT
            window = lambda s: (canvas[:h, start + sign * s:start + sign * s + w] if axis_name == 'h'
                                else canvas[start + sign * s:start + sign * s + h, :w])
            xs = [to_tensor(window(s)) for s in shifts]
            ps = self.probs(xs).numpy()
            for s, p in zip(shifts, ps):
                full = restore(torch.from_numpy(p[None]), box)
                cc, tot, n = components(full >= 0.5)
                a, b = aligned_views(ps[0][0], p[0], sign * s, axis)
                shift_rows.append({'image_name': name, 'axis': axis_name, 'sign': sign, 'shift': s,
                                   'cc_050': cc, 'total_050': tot, 'n_050': n, 'max_prob': float(full.max()),
                                   'cc_overlap_base': components(a >= 0.5)[0], 'cc_overlap': components(b >= 0.5)[0],
                                   **split_diff(a, b, BAND)})
            if layer_photo and axis_name == 'h':
                layer_rows = self.layers(name, xs, shifts, sign)
        return rows, shift_rows, layer_rows, saved

    @torch.inference_mode()
    def layers(self, name, xs, shifts, sign):
        """인코더 단계별 특징이 입력 이동을 얼마나 그대로 따라가는지 (안쪽만)"""
        net = self.ins.model
        feats = [[f.cpu().numpy()[0] for f in net.model.encoder((x.to(self.ins.device) - net.mean) / net.std)[1:]]
                 for x in xs]
        rows = []
        for s, fs in zip(shifts, feats):
            for stride, f0, f in zip(STRIDES, feats[0], fs):
                a, b = aligned_views(f0, f, sign * int(round(s / stride)), -1)
                m = BAND // stride
                a, b = a[:, m:-m, m:-m], b[:, m:-m, m:-m]
                dist = np.linalg.norm(a - b) / (np.linalg.norm(a) + np.linalg.norm(b) + 1e-12)
                rows.append({'image_name': name, 'stride': stride, 'shift': s, 'rel_dist': float(dist)})
        return rows


def append_csv(path, rows):
    if rows:
        pd.DataFrame(rows).to_csv(path, mode='a', header=not path.exists(), index=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--img-dir', required=True)
    ap.add_argument('--out', required=True, help='측정값과 확률맵을 둘 폴더 (용량 약 2.5GB)')
    ap.add_argument('--shard', default='0/1')
    ap.add_argument('--threads', type=int, default=4)
    ap.add_argument('--names', help='동작 확인용: 쉼표로 구분한 사진 이름')
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    cv2.setNumThreads(a.threads)

    out = Path(a.out)
    (out / 'probs').mkdir(parents=True, exist_ok=True)
    k, n = map(int, a.shard.split('/'))
    v = pd.read_csv(PROJECT_ROOT / 'data/processed/splits/validation_v2.csv', keep_default_na=False)
    assert set(v['split']) == {'Validation'}
    v['normal_battery'] = (v['is_normal'].astype(str) == 'True').groupby(v['battery_group']).transform('all')
    first = set(v[v['normal_battery']].groupby('battery_group')['image_name'].first())

    files = {key: out / f'{key}_{k}of{n}.csv' for key in ('conditions', 'shifts', 'layers', 'done')}
    done = set()
    for f in out.glob('done_*.csv'):
        done |= set(pd.read_csv(f)['image_name'])
    # 저장 도중 끊긴 사진의 일부 행을 지운다
    for key in ('conditions', 'shifts', 'layers'):
        if files[key].exists():
            df = pd.read_csv(files[key])
            df[df['image_name'].isin(done)].to_csv(files[key], index=False)

    # 몫을 먼저 나누고 끝난 사진을 뺀다 (다시 실행해도 같은 사진을 두 곳에서 돌리지 않게)
    todo = v.iloc[k::n] if a.names is None else v[v['image_name'].isin(a.names.split(','))]
    todo = todo[~todo['image_name'].isin(done)]
    runner = Runner(BatteryInspector(device='cpu'))
    for i, r in enumerate(todo.itertuples()):
        img = cv2.imread(str(Path(a.img_dir) / r.image_name))
        assert img is not None, r.image_name
        rows, shift_rows, layer_rows, probs = runner.run(r.image_name, img, r.normal_battery, r.image_name in first)
        np.save(out / 'probs' / f'{Path(r.image_name).stem}.npy', probs)
        append_csv(files['conditions'], rows)
        append_csv(files['shifts'], shift_rows)
        append_csv(files['layers'], layer_rows)
        append_csv(files['done'], [{'image_name': r.image_name}])
        if i % 10 == 0:
            print(f'{i + 1}/{len(todo)} {r.image_name}', flush=True)


if __name__ == '__main__':
    main()

"""ROI 흔들기 재추론 (Validation 전용). 사전 기준: docs/recheck_policy_prereg.md "추가 3".

자동 ROI 상자의 중심·크기를 ±3% 안에서 무작위로 바꿔 사진마다 10회 추론한다 (j=0은 원래 상자).
중간에 끊겨도 다시 실행하면 이어서 한다.

사용 예:
    python src/roi_jitter_infer.py --img-dir data/raw/selected/images \
        --out reports/recheck_policy/roi_jitter/roi_jitter_scores.csv
    python src/roi_jitter_analysis.py --scores reports/recheck_policy/roi_jitter/roi_jitter_scores.csv
"""
import sys, argparse
from pathlib import Path
import numpy as np, pandas as pd, cv2, torch, torch.nn.functional as F
REPO = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(REPO / 'src'))
from inspector import BatteryInspector
from auto_roi import find_battery_bbox
from score_images import image_scores
ap = argparse.ArgumentParser(); ap.add_argument('--img-dir'); ap.add_argument('--out'); ap.add_argument('--names', default=None)
ap.add_argument('--n-jitter', type=int, default=10); ap.add_argument('--amp', type=float, default=0.03)
a = ap.parse_args()
torch.set_num_threads(4)
ins = BatteryInspector(device='cpu')
v = pd.read_csv(REPO / 'data/processed/splits/validation_v2.csv')
names = v.image_name.tolist() if a.names is None else a.names.split(',')
rows = []
out = Path(a.out); done = set()
if out.exists():
    old = pd.read_csv(out); rows = old.to_dict('records'); done = set(old.image_name)
for n, name in enumerate(names):
    p = Path(a.img_dir) / name
    if name in done or not p.exists():
        continue
    img = cv2.imread(str(p)); H, W = img.shape[:2]
    box = find_battery_bbox(img, padding=ins.padding)
    rng = np.random.default_rng([42, int(name[21:25]), int(name[26:29])])
    x1, y1, x2, y2 = box; bw, bh = x2 - x1, y2 - y1; cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    boxes = [box]
    for j in range(a.n_jitter):
        dx, dy, sw, sh = rng.uniform(-a.amp, a.amp, 4)
        nw, nh = bw * (1 + sw), bh * (1 + sh); ncx, ncy = cx + dx * bw, cy + dy * bh
        boxes.append((max(0, int(round(ncx - nw / 2))), max(0, int(round(ncy - nh / 2))),
                      min(W, int(round(ncx + nw / 2))), min(H, int(round(ncy + nh / 2)))))
    xs = []
    for (bx1, by1, bx2, by2) in boxes:
        roi = cv2.cvtColor(img[by1:by2, bx1:bx2], cv2.COLOR_BGR2RGB); xs.append(ins.preprocess(roi))
    with torch.inference_mode():
        logits = ins.model(torch.cat(xs))
    for j, (bx1, by1, bx2, by2) in enumerate(boxes):
        prob = F.interpolate(torch.sigmoid(logits[j:j+1].float()), size=(by2 - by1, bx2 - bx1), mode='bilinear', align_corners=False)[0, 0].numpy()
        s = image_scores(prob)
        rows.append({'image_name': name, 'jitter': j, 'x1': bx1, 'y1': by1, 'x2': bx2, 'y2': by2,
                     'largest_cc_050': s['largest_cc_050'], 'max_prob': s['max_prob']})
    if n % 20 == 0:
        pd.DataFrame(rows).to_csv(out, index=False); print(n, name, flush=True)
pd.DataFrame(rows).to_csv(out, index=False)

"""라벨 없이 사진에서 배터리 영역(ROI)을 찾는다.

왜 필요한가: 학습·평가에서는 라벨의 배터리 외곽선으로 ROI를 잘랐다. 실제 라인에는 라벨이 없으므로
추론 서버(데모)에서는 이 함수로 ROI를 찾아야 한다.

방법 (영상처리, 학습 없음):
  배경(흰색·밝은 회색·연보라 받침대)은 채도가 낮고 밝다. 배터리 피복은 채도가 높거나(색 피복) 어둡다(회색 피복).
  1) 1/4로 줄인 뒤 전경 점수 = max(채도, 주변 배경보다 어두운 정도)를 Otsu로 이진화 (너무 낮게 잡히지 않게 하한을 둔다)
     처음에는 채도만 썼는데, 회색 피복 배터리 29개에서 실패해서 어두운 정도를 추가했다.
  2) 세로로 긴 커널로 닫기 연산 → 인쇄 글자·테이프·흰 캡 때문에 끊긴 부분을 잇는다
  3) 가장 큰 덩어리를 고르고, 그와 가로 위치가 겹치는 덩어리를 합친다 (테이프로 위아래가 나뉜 배터리)
  4) 원래 크기로 되돌리고 라벨 ROI와 같은 비율(5%)로 여백을 준다

사용 예 (검증):
    python src/auto_roi.py            # 전체 사진에서 라벨 ROI와 IoU 비교 → reports/auto_roi/
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent

SCALE = 4
MIN_SAT_THRESHOLD = 60


def find_battery_bbox(image_bgr, padding=0.05, return_debug=False):
    """BGR 사진 → (x1, y1, x2, y2). 못 찾으면 None."""
    h, w = image_bgr.shape[:2]
    small = cv2.resize(image_bgr, (w // SCALE, h // SCALE), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    # 전경 점수 = max(채도, 어두운 정도). 색 있는 피복은 채도로, 회색 피복은 어두운 정도로 잡힌다.
    # 어두운 정도는 "주변 배경보다 얼마나 어두운가"로 잰다 (가로 방향 black-hat).
    # 배경 자체가 어두운 회색인 사진(10월 촬영)에서 배경 전체가 잡히지 않게 하려는 것.
    darkness = cv2.morphologyEx(hsv[..., 2], cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_RECT, (151, 1)))
    sat = np.maximum(hsv[..., 1], darkness)
    sat = cv2.GaussianBlur(sat, (5, 5), 0)
    otsu, _ = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    thr = max(otsu, MIN_SAT_THRESHOLD)
    mask = (sat > thr).astype(np.uint8)

    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 25)))

    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return (None, mask) if return_debug else None
    comps = stats[1:]
    main = comps[np.argmax(comps[:, cv2.CC_STAT_AREA])]
    mx1, mx2 = main[0], main[0] + main[2]
    x1, y1, x2, y2 = main[0], main[1], main[0] + main[2], main[1] + main[3]
    for c in comps:
        cx1, cx2 = c[0], c[0] + c[2]
        overlap = min(mx2, cx2) - max(mx1, cx1)
        if c[cv2.CC_STAT_AREA] >= 0.02 * main[cv2.CC_STAT_AREA] and overlap >= 0.5 * min(c[2], main[2]):
            x1, y1 = min(x1, c[0]), min(y1, c[1])
            x2, y2 = max(x2, c[0] + c[2]), max(y2, c[1] + c[3])

    x1, y1, x2, y2 = x1 * SCALE, y1 * SCALE, x2 * SCALE, y2 * SCALE
    pw, ph = (x2 - x1) * padding, (y2 - y1) * padding
    box = (max(0, int(x1 - pw)), max(0, int(y1 - ph)), min(w, int(np.ceil(x2 + pw))), min(h, int(np.ceil(y2 + ph))))
    return (box, mask) if return_debug else box


def box_iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def main():
    import pandas as pd
    sys.path.insert(0, str(SRC_DIR))
    from roi_dataset import get_battery_bbox

    parser = argparse.ArgumentParser()
    parser.add_argument('--splits', default='data/processed/splits/all_splits_v2.csv')
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()

    df = pd.read_csv(PROJECT_ROOT / args.splits, keep_default_na=False)
    if args.limit:
        df = df.sample(args.limit, random_state=0)
    out = PROJECT_ROOT / 'reports' / 'auto_roi'
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for k, r in enumerate(df.itertuples()):
        image = cv2.imread(str(PROJECT_ROOT / 'data/raw/selected/images' / r.image_name))
        label = json.loads((PROJECT_ROOT / 'data/processed/labels' / (r.image_name[:-4] + '.json')).read_text(encoding='utf-8'))
        gt = get_battery_bbox(label, padding=0.05)
        pred = find_battery_bbox(image)
        rows.append({'image_name': r.image_name, 'split': r.split, 'source': getattr(r, 'source', ''),
                     'category': r.category, 'iou': box_iou(gt, pred) if pred else 0.0,
                     'gt': gt, 'pred': pred})
        if (k + 1) % 500 == 0:
            print(f'{k + 1}/{len(df)}', flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(out / 'auto_roi_vs_label.csv', index=False)
    print(f"이미지 {len(res)} | IoU 평균 {res.iou.mean():.3f} 중앙값 {res.iou.median():.3f} | "
          f"IoU<0.9: {(res.iou < 0.9).mean():.1%} | IoU<0.8: {(res.iou < 0.8).mean():.1%} | IoU<0.5: {(res.iou < 0.5).mean():.1%}")
    print(res.groupby(['source', 'split'])['iou'].describe()[['count', 'mean', 'min']].round(3))
    print(res.nsmallest(10, 'iou')[['image_name', 'category', 'iou']].to_string(index=False))


if __name__ == '__main__':
    main()

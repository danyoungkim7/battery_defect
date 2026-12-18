"""불량 배터리를 같은 간격 6장으로 찍었을 때 결함이 몇 장에 보이는지 (라벨만 사용, 모델 없음).

배경: Validation 불량 배터리는 결함 유형별로 사진을 골라 만들어 모두 결함 사진이 2장 이상이다.
정상 배터리는 같은 간격 6장이라, "2장 이상 NG" 규칙(R2)의 실제 미검 위험을 지금 데이터로는 잴 수 없다.
공식 Validation 라벨(VL, 배터리당 약 30각도)로 같은 간격 6장 묶음을 만들어 결함이 보이는 장수를 센다.

사전 기준: docs/recheck_policy_prereg.md "추가 2". Test 배터리는 집계하지 않는다.

사용 예:
    python src/view_sampling_audit.py --vl-zip "data/raw/.../VL_Exterior_Img_Datasets_label.zip"
"""

import argparse
import json
import re
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
N_VIEWS = 6
SMALL = 0.1   # 결함 면적 비율(%) 기준: 배터리 영역 대비 0.1% 미만이면 미세 결함


def polygon_area(points):
    pts = np.array(points, dtype=np.float32).reshape(-1, 2)
    return float(cv2.contourArea(pts)) if len(pts) >= 3 else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--vl-zip', required=True)
    args = ap.parse_args()

    split = pd.read_csv(PROJECT_ROOT / 'data/processed/splits/validation_v2.csv')
    defect_ids = sorted(split.groupby('battery_id')['is_normal'].apply(lambda s: (~s).any())
                        .loc[lambda s: s].index.astype(int))

    z = zipfile.ZipFile(args.vl_zip)
    pat = re.compile(r'RGB_cell_cylindrical_(\d+)_(\d+)\.json$')
    by_battery = {}
    for name in z.namelist():
        m = pat.search(name)
        if m and int(m.group(1)) in defect_ids:
            by_battery.setdefault(int(m.group(1)), []).append((int(m.group(2)), name))

    view_rows, set_rows = [], []
    for bid in defect_ids:
        views = sorted(by_battery.get(bid, []))
        info = []
        for angle, name in views:
            d = json.loads(z.read(name))
            outline = (d.get('swelling') or {}).get('battery_outline') or []
            batt_area = polygon_area(outline) if outline else np.nan
            defects = d.get('defects') or []
            dar = sum(polygon_area(x['points']) for x in defects if x.get('points'))
            pct = 100 * dar / batt_area if batt_area and batt_area > 0 else np.nan
            info.append((angle, len(defects) > 0, pct))
            view_rows.append({'battery_id': bid, 'angle': angle, 'has_defect': len(defects) > 0,
                              'defect_area_pct': pct, 'date': d['data_info'].get('date')})
        n = len(info)
        step = n // N_VIEWS
        if step == 0:
            continue
        for start in range(step):
            pick = [info[start + i * step] for i in range(N_VIEWS)]
            k = sum(p[1] for p in pick)
            big = sum(1 for p in pick if p[1] and (p[2] >= SMALL))
            set_rows.append({'battery_id': bid, 'start': start, 'n_vl_views': n, 'step': step,
                             'defect_views': k, 'defect_views_ge_0p1pct': big})

    out = PROJECT_ROOT / 'reports' / 'recheck_policy' / 'view_sampling'
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(view_rows).to_csv(out / 'vl_views_defect_batteries.csv', index=False)
    sets = pd.DataFrame(set_rows)
    sets.to_csv(out / 'six_view_sets.csv', index=False)

    covered = sets['battery_id'].nunique()
    bucket = sets['defect_views'].clip(upper=3).map({0: '0', 1: '1', 2: '2', 3: '3+'})
    # 배터리마다 묶음 수가 같지 않을 수 있어 배터리 평균으로 낸다
    dist = (pd.crosstab(sets['battery_id'], bucket, normalize='index').mean() * 100).round(1)
    per_batt_any1 = sets.groupby('battery_id')['defect_views'].apply(lambda s: (s == 1).any())
    per_batt_any0 = sets.groupby('battery_id')['defect_views'].apply(lambda s: (s == 0).any())
    summary = {
        'defect_batteries_validation': len(defect_ids), 'covered_by_vl': int(covered),
        'six_view_sets': len(sets),
        'pct_sets_by_defect_views(battery_avg)': dist.to_dict(),
        'batteries_with_some_set_exactly1': int(per_batt_any1.sum()),
        'batteries_with_some_set_zero': int(per_batt_any0.sum()),
        'vl_views_per_battery': sets.groupby('battery_id')['n_vl_views'].first().describe().round(1).to_dict(),
    }
    (out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()

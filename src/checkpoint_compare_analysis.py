"""Best와 Last 체크포인트 비교. 기준: docs/checkpoint_compare_prereg.md

사용 예:
    python src/checkpoint_compare_analysis.py --pred <checkpoint_compare.zip을 푼 폴더>
"""

import argparse
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS = {'base42': 'exp08_smp_r34_v2_aug_608', 'base43': 'exp08_smp_r34_v2_aug_608_s43', 'base44': 'exp08_smp_r34_v2_aug_608_s44',
          'aug42': 'exp09_smp_r34_v2_roi_jitter', 'aug43': 'exp09_smp_r34_v2_roi_jitter_s43', 'aug44': 'exp09_smp_r34_v2_roi_jitter_s44'}
T0, K = 79, 2.0
SIZE_BINS, SIZE_NAMES = [0, 0.05, 0.1, 0.5, 1, 100], ['<=0.05%', '0.05-0.1%', '0.1-0.5%', '0.5-1%', '>1%']
MAX_FP = 5


def located(comps, names, t=T0, on='on_label', min_px=None):
    """사진마다 t px 이상이면서 라벨과 겹치는 덩어리가 있는지. min_px: 사진별로 필요한 겹친 픽셀 수(합)"""
    big = comps[comps['area'] >= t]
    overlap = big.groupby('image_name')[on].sum().reindex(names, fill_value=0)
    return overlap >= (1 if min_px is None else np.maximum(min_px, 1))


def map_detection(prob, labels, box_area, donors):
    """608x224에서 (실제 검출, 다른 배터리의 라벨로 바꿨을 때의 검출 비율). donors[i]: 사진 i에 쓸 라벨 번호들"""
    h, w = labels.shape[1:]
    hit, chance = [], []
    for i in range(len(prob)):
        n, cc, stats, _ = cv2.connectedComponentsWithStats((prob[i] >= 128).astype(np.uint8), connectivity=8)
        t = T0 * h * w / box_area[i]
        keep = np.zeros(n, bool)
        keep[1:] = stats[1:, cv2.CC_STAT_AREA] >= t
        big = keep[cc]
        hit.append(bool((big & labels[i]).any()))
        chance.append(float((labels[donors[i]] & big).any(axis=(1, 2)).mean()))
    return np.array(hit), np.array(chance)


def pooled(d):
    tp, fp, fn = d[['tp', 'fp', 'fn']].sum()
    return 2 * tp / (2 * tp + fp + fn), tp / (tp + fn)


def cluster_diff(x, groups, n=2000, seed=42):
    """사진별 차이 x의 평균과 배터리 bootstrap 95% 구간"""
    rng = np.random.default_rng(seed)
    idx = [np.flatnonzero(groups == g) for g in np.unique(groups)]
    s, c = np.array([x[i].sum() for i in idx]), np.array([len(i) for i in idx])
    pick = rng.integers(0, len(idx), (n, len(idx)))
    b = s[pick].sum(1) / c[pick].sum(1)
    return float(x.mean()), *np.percentile(b, [2.5, 97.5])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred', required=True)
    ap.add_argument('--out', default=str(PROJECT_ROOT / 'reports/checkpoint_compare'))
    a = ap.parse_args()
    pred, out = Path(a.pred), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    v = pd.read_csv(PROJECT_ROOT / 'data/processed/splits/validation_v2.csv', keep_default_na=False).set_index('image_name')
    assert set(v['split']) == {'Validation'}
    ratio, bat = v['defect_ratio_pct'], v['battery_group']
    small, defect = v.index[(ratio > 0) & (ratio < 0.1)], v.index[ratio > 0]
    clean = v.index[(ratio == 0) & (v['source'] == 'aihub_vs_normal')]
    worn = v.index[(ratio == 0) & (v['source'] == 'selected_3000')]
    size = pd.cut(ratio[defect], SIZE_BINS, labels=SIZE_NAMES, right=False)
    size[ratio[defect] == 0.05] = SIZE_NAMES[0]
    bad_battery = (ratio > 0).groupby(bat).any()
    label_px = v['defect_pixels']
    box = pd.read_csv(pred / 'images.csv').set_index('image_name')
    pos = v.index.get_indexer(small)
    z = np.load(pred / 'labels.npz')
    masks = np.unpackbits(z['bits'][pos], axis=1).reshape(-1, *z['shape']).astype(bool)
    area = ((box['x2'] - box['x1']) * (box['y2'] - box['y1'])).loc[small].to_numpy()
    g = bat[small].to_numpy()
    donors = [np.flatnonzero(g != g[i]) for i in range(len(g))]

    rows, size_rows, photo = [], [], pd.DataFrame({'battery': bat[small], 'defect_ratio_pct': ratio[small]})
    loc, scores = {}, {}
    epochs = pd.read_csv(pred / 'models.csv').set_index(['model', 'kind'])['epoch']
    for m, exp in MODELS.items():
        for kind in ('best', 'last'):
            key = f'{exp}__{kind}'
            d = pd.read_csv(pred / f'{key}.csv').set_index('image_name').loc[v.index]
            cc = pd.read_csv(pred / f'{key}_cc.csv')
            s = d['cc_050']
            hit = located(cc, small)
            loc[m, kind], scores[m, kind] = hit, s
            photo[f'{m}_{kind}_score'], photo[f'{m}_{kind}_located'] = s[small], hit
            real, chance = map_detection(np.load(pred / f'{key}.npz')['prob'][pos], masks, area, donors)
            t = next(t for t in range(1, 10 ** 6) if (s[clean] >= t).sum() <= MAX_FP)
            second = s.groupby(bat).apply(lambda x: x.nlargest(2).iloc[-1])
            top = s.groupby(bat).max()
            far_comps = cc[(cc['area'] >= T0) & (cc['on_near'] == 0) & cc['image_name'].isin(defect)]
            rows.append({'model': m, 'kind': kind, 'epoch': epochs[exp, kind],
                         'miss_79px': int((s[small] < T0).sum()), 'miss_located': int((~hit).sum()),
                         'miss_located_dilated': int((~located(cc, small, on='on_near')).sum()),
                         'miss_located_10pct': int((~located(cc, small, min_px=0.1 * label_px[small])).sum()),
                         'miss_located_le_0.05': int((~hit)[ratio[small] <= 0.05].sum()),
                         'map_detect': real.mean(), 'map_chance': chance.mean(), 'map_excess': real.mean() - chance.mean(),
                         'over_clean': int((s[clean] >= T0).sum()), 'over_worn': int((s[worn] >= T0).sum()),
                         'far_px_median': d.loc[defect, 'far_px'].median(), 'far_px_median_small': d.loc[small, 'far_px'].median(),
                         'far_comps_per_photo': len(far_comps) / len(defect), 'miss_79px_all_defect': int((s[defect] < T0).sum()),
                         'fp5_threshold': t, 'fp5_miss_located': int((~located(cc, small, t=t)).sum()),
                         'A_miss': int((top[bad_battery] < T0).sum()), 'A_over': int((top[~bad_battery] >= T0).sum()),
                         'D_miss': int((second[bad_battery] < T0 / K).sum()), 'D_over': int((second[~bad_battery] >= T0 * K).sum()),
                         'D_review': int(((second >= T0 / K) & (second < T0 * K)).sum())})
            for name in SIZE_NAMES + ['<0.1%', 'all']:
                q = d.loc[small if name == '<0.1%' else defect if name == 'all' else size.index[size == name]]
                dice, recall = pooled(q)
                size_rows.append({'model': m, 'kind': kind, 'size': name, 'photos': len(q), 'dice': dice, 'recall': recall,
                                  'dice_photo_mean': (2 * q['tp'] / (2 * q['tp'] + q['fp'] + q['fn'])).mean(),
                                  'recall_photo_mean': (q['tp'] / (q['tp'] + q['fn'])).mean()})
    r = pd.DataFrame(rows)
    r.to_csv(out / 'per_model.csv', index=False)
    pd.DataFrame(size_rows).to_csv(out / 'by_size.csv', index=False)
    photo.to_csv(out / 'small_defect_photos.csv', encoding='utf-8-sig')

    # 질문 1: 같은 학습 안의 차이와 seed 사이의 차이
    diffs = []

    def add(kind, x, y, mx, my):
        """x - y의 위치 일치 미검 차이"""
        e = cluster_diff((~loc[x]).to_numpy(float) - (~loc[y]).to_numpy(float), g)
        diffs.append({'comparison': kind, 'a': mx, 'b': my, 'diff_photos': int((~loc[x]).sum() - (~loc[y]).sum()),
                      'only_a_miss': int((~loc[x] & loc[y]).sum()), 'only_b_miss': int((loc[x] & ~loc[y]).sum()),
                      'diff': e[0], 'lo': e[1], 'hi': e[2]})

    for m in MODELS:
        if m != 'aug42':
            add('last-best', (m, 'last'), (m, 'best'), f'{m}_last', f'{m}_best')
    for kind in ('best', 'last'):
        for tr in ('base', 'aug'):
            for p, q in combinations((42, 43, 44), 2):
                add(f'seed_{kind}', (f'{tr}{q}', kind), (f'{tr}{p}', kind), f'{tr}{q}_{kind}', f'{tr}{p}_{kind}')
    d = pd.DataFrame(diffs)
    d.to_csv(out / 'differences.csv', index=False)
    pd.set_option('display.width', 250, 'display.max_columns', 40)
    print(r.round(3).T.to_string())
    print(d.round(3).to_string())
    print(d.groupby('comparison')['diff_photos'].apply(lambda x: x.abs().mean()))


if __name__ == '__main__':
    main()

"""탐색 비교안 E, F 집계 (Validation 전용). 계획: docs/flip_diagnosis_exploratory_plan.md

사용 예:
    python src/flip_diagnosis_explore.py --runs runs/flip_diagnosis --median runs/median
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from flip_diagnosis_analysis import (BASE_REVIEW_COST, K, NG, OK, PROJECT_ROOT, REVIEW, T0, Boot, battery_matrix, decide,
                                     expected_loss, flip_per_battery, load_images, pair_rates, summarize)

LABEL = {OK: 'OK', REVIEW: 'REVIEW', NG: 'NG'}


def rule_e(first, second):
    """D와 같되, 최고 점수 79px 이상이고 두 번째 점수가 재검 하한 미만이면 재검"""
    d = decide(second, k=K)
    return np.where((d == OK) & (first >= T0), REVIEW, d)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', required=True)
    ap.add_argument('--median', required=True)
    ap.add_argument('--out', default=str(PROJECT_ROOT / 'reports/diagnosis/exploratory'))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    meta, decision = load_images(label_roi=False)
    cost = decision['cost_assumption']
    meta['defect'] = (~meta['is_normal']).groupby(meta['battery_group']).transform('any')
    read = lambda d, key: pd.concat([pd.read_csv(f) for f in sorted(Path(d).glob(f'{key}_*.csv'))], ignore_index=True)
    cond = read(a.runs, 'conditions')
    own = cond[cond['cond'].isin(['base', 'both'])][['image_name', 'jitter', 'cc_050']].assign(tta=0)
    tta = read(a.median, 'median')[['image_name', 'jitter', 'tta', 'cc_050']]
    five = pd.concat([own, tta], ignore_index=True)
    size = five.groupby(['image_name', 'jitter']).size()
    assert len(size) == 765 * 11 and (size == 5).all()
    med = five.groupby(['image_name', 'jitter'])['cc_050'].median().rename('median').reset_index()
    df = own.merge(med, on=['image_name', 'jitter']).merge(meta[['image_name', 'battery_group', 'defect', 'is_normal']], on='image_name')
    df.drop(columns='tta').to_csv(out / 'F_photo_scores.csv', index=False)

    bat = df.groupby('battery_group')['defect'].first()
    bats, defect = bat.index, bat.to_numpy()
    normal = ~defect
    boot = Boot(defect)
    first, second = (battery_matrix(df, 'cc_050', h, bats) for h in ('max', 'second'))
    f_second = battery_matrix(df, 'median', 'second', bats)
    dec = {'A': decide(first), 'D': decide(second, k=K), 'E': rule_e(first, second), 'F': decide(f_second, k=K)}

    rows, change = [], []
    for name, d in dec.items():
        per = [{'auto_miss': int((r[defect] == OK).sum()), 'auto_over': int((r[normal] == NG).sum()),
                'rev_def': int((r[defect] == REVIEW).sum()), 'rev_norm': int((r[normal] == REVIEW).sum()),
                'n_def': int(defect.sum()), 'n_norm': int(normal.sum())} for r in d]
        q = {k: np.mean([p[k] for p in per]) for k in ('auto_miss', 'auto_over', 'rev_def', 'rev_norm')}
        q['review_rate_validation'] = (q['rev_def'] + q['rev_norm']) / len(bats)
        q['expected_loss'] = np.mean([expected_loss(p, cost, BASE_REVIEW_COST) for p in per])
        pr = pair_rates(d)
        for grp, mask in (('normal', normal), ('defect', defect)):
            rows.append({'rule': name, 'group': grp, 'flip_vs_round0': flip_per_battery(d)[mask].mean(),
                         'repeat_agreement': (d[:, mask] == d[0, mask]).all(axis=0).mean(),
                         **{f'pair_{k}': v[mask].mean() for k, v in pr.items()}, **q})
        if name in 'EF':
            ref_pr = pair_rates(dec['D'])
            items = [('miss', (d == OK).mean(axis=0) - (dec['D'] == OK).mean(axis=0), defect),
                     ('over', (d == NG).mean(axis=0) - (dec['D'] == NG).mean(axis=0), normal),
                     ('review_normal', (d == REVIEW).mean(axis=0) - (dec['D'] == REVIEW).mean(axis=0), normal),
                     ('review_defect', (d == REVIEW).mean(axis=0) - (dec['D'] == REVIEW).mean(axis=0), defect)]
            items += [(f'pair_{k}_{g}', pr[k] - ref_pr[k], m) for k in ('OK-NG', 'OK-REVIEW', 'NG-REVIEW')
                      for g, m in (('normal', normal), ('defect', defect))]
            for metric, x, mask in items:
                change.append({'from': 'D', 'to': name, 'metric': metric, 'mean_count_change': x[mask].sum(),
                               **{f'rate_change_{k}': v for k, v in summarize(*boot.means(x, mask)).items()}})
    pd.DataFrame(rows).to_csv(out / 'rules_ADEF.csv', index=False)
    pd.DataFrame(change).to_csv(out / 'change_vs_D.csv', index=False)

    # 판정이 흔들리거나 한 번이라도 놓친 불량 배터리의 회차별 결과
    unstable = [i for i in np.where(defect)[0] if any((d[:, i] != d[0, i]).any() or (d[:, i] == OK).any() for d in dec.values())]
    det = [{'battery_group': bats[i], 'jitter': j, 'max': first[j, i], 'second': second[j, i], 'F_second': f_second[j, i],
            **{r: LABEL[int(d[j, i])] for r, d in dec.items()}} for i in unstable for j in range(11)]
    pd.DataFrame(det).to_csv(out / 'unstable_defects.csv', index=False)

    # 작은 결함(면적 0.1% 미만) 사진 단위 미검: 점수 < 79px
    v = pd.read_csv(PROJECT_ROOT / 'data/processed/splits/validation_v2.csv').set_index('image_name')
    df['defect_ratio_pct'] = df['image_name'].map(v['defect_ratio_pct'])
    groups = {'small': (df['defect_ratio_pct'] > 0) & (df['defect_ratio_pct'] < 0.1), 'all_defect_photos': df['defect_ratio_pct'] > 0}
    photo = {g: {'photos': int(df.loc[m, 'image_name'].nunique()), 'miss_single': float((df.loc[m, 'cc_050'] < T0).mean()),
                 'miss_median': float((df.loc[m, 'median'] < T0).mean())} for g, m in groups.items()}
    p = df[groups['all_defect_photos']].assign(single=lambda x: x['cc_050'] < T0, med=lambda x: x['median'] < T0)
    p = p.groupby(['battery_group', 'image_name', 'defect_ratio_pct'])[['single', 'med']].sum().reset_index()
    p[p['single'] != p['med']].to_csv(out / 'F_defect_photo_miss_rounds.csv', index=False)

    # 사진 점수의 변화 폭과 판정 변경 (정상·불량)
    stab = {}
    for g, m in (('normal', ~df['defect']), ('defect', df['defect'])):
        for col in ('cc_050', 'median'):
            t = df[m].pivot(index='image_name', columns='jitter', values=col)
            stab[f'{g}_{col}'] = {'mean_sd': float(t.std(axis=1).mean()), 'photo_flip_rate_79': float(((t.iloc[:, 1:] >= T0).ne(t[0] >= T0, axis=0)).mean().mean())}
    res = {'photo_level_miss': photo, 'photo_stability': stab, 'n_unstable_defects': len(unstable)}
    tf = Path(a.median) / 'timing.csv'
    if tf.exists():
        t = pd.read_csv(tf)
        t.to_csv(out / 'timing.csv', index=False)
        res['timing_ms'] = {int(k): {'median': float(g.median()), 'p95': float(g.quantile(.95))} for k, g in t.groupby('passes')['ms']}
    (out / 'summary.json').write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding='utf-8')
    print(pd.DataFrame(rows).round(4).to_string(index=False))


if __name__ == '__main__':
    main()

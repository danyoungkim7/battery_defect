"""기존 학습과 ROI 증강 학습 비교. 기준: docs/robust_training_prereg.md

사용 예:
    python src/robustness_analysis.py
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from flip_diagnosis_analysis import (BASE_REVIEW_COST, K, NG, OK, PROJECT_ROOT, REVIEW, T0, Boot, battery_matrix, decide,
                                     expected_loss, flip_per_battery, load_images, matched_threshold, mean_miss,
                                     pair_rates, summarize)

BASE = {42: 'exp08_smp_r34_v2_aug_608', 43: 'exp08_smp_r34_v2_aug_608_s43', 44: 'exp08_smp_r34_v2_aug_608_s44'}
AUG = {42: 'exp09_smp_r34_v2_roi_jitter', 43: 'exp09_smp_r34_v2_roi_jitter_s43', 44: 'exp09_smp_r34_v2_roi_jitter_s44'}


def rules(first, second):
    return {'A': decide(first), 'B': decide(first, k=K), 'C': decide(second), 'D': decide(second, k=K)}


def battery_metrics(dec, defect):
    """배터리별 값. 불량 전용 지표는 정상에서 NaN, 정상 전용 지표는 불량에서 NaN"""
    only = lambda x, m: np.where(m, x, np.nan)
    pr = pair_rates(dec)
    out = {'miss': only((dec == OK).mean(0), defect), 'review_defect': only((dec == REVIEW).mean(0), defect),
           'over': only((dec == NG).mean(0), ~defect), 'review_normal': only((dec == REVIEW).mean(0), ~defect),
           'flip_normal': only(flip_per_battery(dec), ~defect), 'flip_defect': only(flip_per_battery(dec), defect),
           'agree_normal': only((dec == dec[0]).all(0).astype(float), ~defect),
           'agree_defect': only((dec == dec[0]).all(0).astype(float), defect)}
    for k in ('OK-NG', 'OK-REVIEW', 'NG-REVIEW'):
        out[f'pair_{k}_normal'], out[f'pair_{k}_defect'] = only(pr[k], ~defect), only(pr[k], defect)
    return out


def loss_from_rates(m, cost):
    """미검·과검·재검 비율(배터리 평균)에서 기대 손실"""
    r = {'auto_miss': m['miss'], 'auto_over': m['over'], 'rev_def': m['review_defect'], 'rev_norm': m['review_normal'], 'n_def': 1, 'n_norm': 1}
    return expected_loss(r, cost, BASE_REVIEW_COST)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scores', default=str(PROJECT_ROOT / 'reports/robust_training/scores'))
    ap.add_argument('--out', default=str(PROJECT_ROOT / 'reports/robust_training'))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    meta, decision = load_images(label_roi=False)
    cost = decision['cost_assumption']
    meta['defect'] = (~meta['is_normal']).groupby(meta['battery_group']).transform('any')
    v = pd.read_csv(PROJECT_ROOT / 'data/processed/splits/validation_v2.csv')
    ratio = v.set_index('image_name')['defect_ratio_pct']
    bat = meta.groupby('battery_group')['defect'].first()
    bats, defect = bat.index, bat.to_numpy()
    normal = ~defect
    boot = Boot(defect)

    per_model, rows, photo_miss = {}, [], []
    for group, exps in (('base', BASE), ('aug', AUG)):
        for seed, exp in exps.items():
            df = pd.read_csv(Path(a.scores) / f'{exp}.csv').merge(meta[['image_name', 'battery_group', 'defect']], on='image_name', validate='many_to_one')
            assert len(df) == 765 * 11, exp
            F, S = (battery_matrix(df, 'cc_050', h, bats) for h in ('max', 'second'))
            for rule, dec in rules(F, S).items():
                b = battery_metrics(dec, defect)
                per_model[group, seed, rule] = b
                m = {k: float(np.nanmean(x)) for k, x in b.items()}
                rows.append({'training': group, 'seed': seed, 'rule': rule, **m, 'mean_miss_count': m['miss'] * defect.sum(),
                             'mean_over_count': m['over'] * normal.sum(), 'expected_loss': loss_from_rates(m, cost)})
            # 미검 수준을 맞춘 기준 (A)
            t = matched_threshold(F, defect, 3 / 11)
            b = battery_metrics(decide(F, t), defect)
            per_model[group, seed, 'A_matched'] = b
            rows.append({'training': group, 'seed': seed, 'rule': 'A_matched', **{k: float(np.nanmean(x)) for k, x in b.items()},
                         'threshold': t, 'mean_miss_count': mean_miss(F, defect, t), 'mean_over_count': float(np.nanmean(b['over']) * normal.sum())})
            # 사진 점수의 변화 폭
            p = df.pivot(index='image_name', columns='jitter', values='cc_050')
            u, w = p[[0]].to_numpy(float), p.loc[:, 1:].to_numpy(float)
            rel = pd.Series((np.abs(w - u) / np.where(w + u > 0, w + u, 1)).mean(axis=1), index=p.index)
            g = rel.groupby(meta.set_index('image_name')['battery_group']).mean().reindex(bats).to_numpy()
            per_model[group, seed, 'score'] = {'rel_change_normal': np.where(normal, g, np.nan), 'rel_change_defect': np.where(defect, g, np.nan)}
            # 결함 사진 미검
            small = ratio.reindex(p.index)
            for name, mask in (('small_lt_0.1pct', (small > 0) & (small < 0.1)), ('all_defect_photos', small > 0)):
                q = (p[mask] < T0)
                photo_miss.append({'training': group, 'seed': seed, 'photos': name, 'n': int(mask.sum()),
                                   'miss_round0': int(q[0].sum()), 'miss_rate_11rounds': float(q.to_numpy().mean())})
                q.mean(axis=1).rename('miss_rate').reset_index().assign(training=group, seed=seed, group=name).to_csv(
                    out / f'photo_miss_{name}_{group}_{seed}.csv', index=False)
    pd.DataFrame(rows).to_csv(out / 'per_model.csv', index=False)
    pd.DataFrame(photo_miss).to_csv(out / 'photo_miss.csv', index=False)

    # 방식별 3개 평균의 차이 (증강 - 기존)
    diff = []
    for seeds, scope in (((42, 43, 44), 'all_seeds'), ((43, 44), 'without_seed42')):
        for rule in ('A', 'B', 'C', 'D', 'A_matched', 'score'):
            for metric in per_model['base', 42, rule]:
                mean = {g: np.mean([per_model[g, s, rule][metric] for s in seeds], axis=0) for g in ('base', 'aug')}
                x = mean['aug'] - mean['base']
                each = [float(np.nanmean(per_model['aug', s, rule][metric]) - np.nanmean(per_model['base', s, rule][metric])) for s in seeds]
                e = summarize(*boot.means(x, ~np.isnan(x)))
                diff.append({'scope': scope, 'rule': rule, 'metric': metric, 'base': float(np.nanmean(mean['base'])),
                             'aug': float(np.nanmean(mean['aug'])), 'diff': e['value'], 'lo': e['lo'], 'hi': e['hi'],
                             'seed_diffs': json.dumps([round(z, 5) for z in each])})
    d = pd.DataFrame(diff)
    d.to_csv(out / 'aug_vs_base.csv', index=False)
    keep = d[(d['scope'] == 'all_seeds') & d['rule'].isin(['A', 'D', 'score']) & d['metric'].isin(
        ['miss', 'over', 'review_normal', 'flip_normal', 'pair_OK-NG_normal', 'pair_OK-REVIEW_normal', 'rel_change_normal', 'rel_change_defect'])]
    print(keep.drop(columns='scope').round(4).to_string(index=False))


if __name__ == '__main__':
    main()

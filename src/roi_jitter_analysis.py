"""ROI 흔들기 재추론 결과 분석 — Validation 전용 (사전 기준: recheck_policy_prereg.md "추가 3").

입력: roi_jitter_scores.csv (사진 × 흔들기 번호 j=0~10, j=0은 원래 자동 ROI 상자)
- 회차 j마다 배터리 판정을 다시 낸다 (사진마다 독립적으로 흔들림)
- 후보: R1(사진 최댓값) T=79 + k ∈ K_GRID, R2(두 번째 점수) T ∈ {40, 58, 79} + k ∈ K_GRID
- 선택: 배터리 층화 bootstrap 200회 × 회차 11개 평균 기대 손실(재검 1,000원) 최소.
  1원 미만 차이는 재검률 낮은 쪽, 그다음 R1
- 신뢰구간은 배터리 bootstrap으로만 낸다 (회차는 서로 독립이 아님)

사용 예:
    python src/roi_jitter_analysis.py --scores reports/recheck_policy/roi_jitter/roi_jitter_scores.csv
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from recheck_policy import (K_GRID, BASE_REVIEW_COST, PROJECT_ROOT, SEED,
                            expected_loss, load_images, random_review, strat_boot_idx, three_way)

N_BOOT = 200
R2_T = [40, 58, 79]
SCORE = 'largest_cc_050'
BINS = [0, 1, 20, 40, 60, 79, 100, 150, 300, np.inf]


def battery_scores(img, j):
    """회차 j의 배터리별 최댓값·두 번째 점수"""
    d = img[img['jitter'] == j]
    g = d.groupby('battery_group')[SCORE]
    first = g.max().astype(float)
    second = g.apply(lambda s: np.sort(s.values)[-2] if len(s) > 1 else 0.0).astype(float)
    return first, second


def candidates():
    for k in K_GRID:
        yield ('R1', 79, k)
    for t in R2_T:
        for k in K_GRID:
            yield ('R2', t, k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--scores', required=True)
    ap.add_argument('--allow-partial', action='store_true', help='디버그용: 추론이 끝난 사진만 사용')
    ap.add_argument('--out', default=str(PROJECT_ROOT / 'reports/recheck_policy/roi_jitter'))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    meta, decision = load_images(label_roi=False)
    cost = decision['cost_assumption']
    jit = pd.read_csv(a.scores)
    if a.allow_partial:
        meta = meta[meta['image_name'].isin(jit['image_name'])]
    img = jit.merge(meta[['image_name', 'battery_group', 'is_normal']], on='image_name', how='inner')
    n_img = img['image_name'].nunique()
    assert n_img == len(meta), f'사진 수 불일치: {n_img} vs {len(meta)}'
    rounds = sorted(img['jitter'].unique())

    # 원래 상자(j=0)가 저장된 점수를 재현하는지 확인 (CPU·GPU 연산 차이로 1~수 px 차이는 생길 수 있다)
    chk = img[img['jitter'] == 0].merge(meta[['image_name', SCORE]], on='image_name', suffixes=('', '_ref'))
    reproduce = {'n_differs': int((chk[SCORE] != chk[f'{SCORE}_ref']).sum()),
                 'max_abs_diff_px': int((chk[SCORE] - chk[f'{SCORE}_ref']).abs().max()),
                 'decision_flips_at_79': int(((chk[SCORE] >= 79) != (chk[f'{SCORE}_ref'] >= 79)).sum())}

    # (a) 사진별 79px 판정 뒤집힘 비율, 원래 점수 구간별
    base = img[img['jitter'] == 0].set_index('image_name')[SCORE]
    other = img[img['jitter'] != 0].copy()
    other['base'] = other['image_name'].map(base)
    other['flip'] = (other[SCORE] >= 79) != (other['base'] >= 79)
    other['bin'] = pd.cut(other['base'], BINS, right=False)
    flip = other.groupby('bin', observed=True).agg(
        n_images=('image_name', 'nunique'), flip_rate=('flip', 'mean'),
        score_min=(SCORE, 'min'), score_max=(SCORE, 'max')).reset_index()
    flip['bin'] = flip['bin'].astype(str)
    flip.to_csv(out / 'flip_by_score_bin.csv', index=False)
    img_flip = other.groupby('image_name').agg(base=('base', 'first'), flip_rate=('flip', 'mean'),
                                               jit_min=(SCORE, 'min'), jit_max=(SCORE, 'max'))
    img_flip = img_flip[img_flip['flip_rate'] > 0].sort_values('base')
    img_flip.to_csv(out / 'flipping_images.csv')

    # 회차별 배터리 점수
    defect = meta.groupby('battery_group')['is_normal'].apply(lambda s: bool((~s).any()))
    bats = defect.index
    defect = defect.values
    F = np.stack([battery_scores(img, j)[0].reindex(bats).values for j in rounds])   # (rounds, batteries)
    S = np.stack([battery_scores(img, j)[1].reindex(bats).values for j in rounds])

    # (b) 불안정 배터리: 회차 간 NG 비율이 0과 1 사이
    unstable = []
    for name, arr, t in [('R1_T79', F, 79)] + [(f'R2_T{t}', S, t) for t in R2_T]:
        ng_rate = (arr >= t).mean(axis=0)
        for i in np.where((ng_rate > 0) & (ng_rate < 1))[0]:
            unstable.append({'rule': name, 'battery_group': bats[i], 'defect': bool(defect[i]),
                             'ng_rate': float(ng_rate[i]), 'score_r0': float(arr[0, i]),
                             'score_min': float(arr[:, i].min()), 'score_max': float(arr[:, i].max())})
    pd.DataFrame(unstable).to_csv(out / 'unstable_batteries.csv', index=False)

    # (c) 후보별 회차 평균 + bootstrap
    rng = np.random.default_rng(SEED)
    boot = [strat_boot_idx(defect, rng) for _ in range(N_BOOT)]
    rows = []
    for rule, t, k in candidates():
        arr = F if rule == 'R1' else S
        per_round = [three_way(arr[r], defect, t, k) for r in range(len(rounds))]
        loss_r = [expected_loss(x, cost, BASE_REVIEW_COST) for x in per_round]
        boot_loss = np.array([np.mean([expected_loss(three_way(arr[r][idx], defect[idx], t, k), cost, BASE_REVIEW_COST)
                                       for r in range(len(rounds))]) for idx in boot])
        n_def, n_norm = per_round[0]['n_def'], per_round[0]['n_norm']
        rev = np.mean([x['rev_def'] + x['rev_norm'] for x in per_round])
        rows.append({
            'rule': rule, 'T': t, 'k': k, 'L': round(t / k, 1) if k > 1 else t, 'H': round(t * k, 1) if k > 1 else t,
            'miss_mean': np.mean([x['auto_miss'] for x in per_round]),
            'over_mean': np.mean([x['auto_over'] for x in per_round]),
            'review_mean': rev, 'review_rate': rev / (n_def + n_norm),
            'errors_mean': np.mean([x['auto_miss'] + x['auto_over'] for x in per_round]),
            'errors_r0': per_round[0]['auto_miss'] + per_round[0]['auto_over'],
            'errors_min': min(x['auto_miss'] + x['auto_over'] for x in per_round),
            'errors_max': max(x['auto_miss'] + x['auto_over'] for x in per_round),
            'loss_mean': float(np.mean(loss_r)), 'loss_r0': loss_r[0],
            'boot_loss_mean': float(boot_loss.mean()),
            'boot_ci_lo': float(np.percentile(boot_loss, 2.5)), 'boot_ci_hi': float(np.percentile(boot_loss, 97.5)),
            '_boot': boot_loss,
        })
    tab = pd.DataFrame(rows)

    # 선택 규칙
    best_loss = tab['boot_loss_mean'].min()
    tied = tab[tab['boot_loss_mean'] < best_loss + 1].copy()
    tied['rule_order'] = (tied['rule'] != 'R1').astype(int)
    pick = tied.sort_values(['review_rate', 'rule_order', 'boot_loss_mean']).iloc[0]

    # 기준선 대비: R1 T=79 k=1 (현재 규칙)
    ref = tab[(tab['rule'] == 'R1') & (tab['k'] == 1.0)].iloc[0]
    diff = ref['_boot'] - pick['_boot']
    # 같은 재검량 무작위 배정
    rnd_miss, rnd_over = random_review({'auto_miss': ref['miss_mean'], 'auto_over': ref['over_mean']}, pick['review_rate'])

    tab.drop(columns='_boot').to_csv(out / 'candidates.csv', index=False)
    summary = {
        'n_images': n_img, 'n_batteries': len(bats), 'n_rounds': len(rounds),
        'round0_reproduction': reproduce,
        'picked': {c: (pick[c] if not isinstance(pick[c], np.generic) else pick[c].item())
                   for c in ['rule', 'T', 'k', 'L', 'H', 'miss_mean', 'over_mean', 'review_rate',
                             'errors_mean', 'boot_loss_mean', 'boot_ci_lo', 'boot_ci_hi']},
        'n_tied_within_1won': int(len(tied)),
        'baseline_R1_T79': {c: float(ref[c]) for c in ['miss_mean', 'over_mean', 'errors_mean',
                                                        'boot_loss_mean', 'boot_ci_lo', 'boot_ci_hi']},
        'picked_vs_baseline': {'mean_saving': float(diff.mean()),
                               'share_better': float((diff > 0).mean()),
                               'share_equal': float((diff == 0).mean()),
                               'ci_lo': float(np.percentile(diff, 2.5)), 'ci_hi': float(np.percentile(diff, 97.5))},
        'random_review_same_rate': {'miss': rnd_miss, 'over': rnd_over, 'errors': rnd_miss + rnd_over},
        'n_unstable_R1_T79': int(sum(u['rule'] == 'R1_T79' for u in unstable)),
    }
    (out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=float), encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2, default=float))
    print(flip.to_string(index=False))
    print(pd.DataFrame(unstable).to_string(index=False))
    print(tab.drop(columns='_boot').sort_values('boot_loss_mean').head(15).to_string(index=False))


if __name__ == '__main__':
    main()

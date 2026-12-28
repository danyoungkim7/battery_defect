"""판정 불안정성 7단계 진단: 단계별 영향 계산 (확인 실험, Validation 전용).

사전 기준: docs/flip_diagnosis_prereg.md. 이 파일의 계산은 모두 그 문서에 적힌 것이고,
결과를 본 뒤 생긴 분석은 여기에 넣지 않는다 (reports/diagnosis/exploratory/).

사용 예:
    python src/flip_diagnosis_analysis.py --runs runs/flip_diagnosis
"""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

from recheck_policy import BASE_REVIEW_COST, PROJECT_ROOT, SEED, expected_loss, load_images, random_review

T0 = 79.0
K = 2.0                        # B, D의 재검 구간 [79/2, 79*2)
N_BOOT = 2000
BINS = [0, 1, 20, 40, 60, 79, 100, 150, 300, np.inf]
OK, REVIEW, NG = 0, 1, 2


# ---------------------------------------------------------------- 판정과 지표
def aggregate(values, how):
    s = np.sort(np.asarray(values, float))
    if how == 'max':
        return s[-1]
    if how == 'second':
        return s[-2] if len(s) > 1 else 0.0
    return s.mean()


def battery_matrix(df, col, how, bats):
    """(회차, 배터리) 점수 행렬. 행 0은 회차 0. 사진이 없는 배터리는 NaN"""
    g = df.groupby(['jitter', 'battery_group'])[col].agg(lambda s: aggregate(s, how))
    return g.unstack().reindex(columns=bats).sort_index().to_numpy()


def decide(scores, t=T0, k=1.0):
    d = np.where(scores >= t * k, NG, OK)
    return np.where((scores >= t / k) & (scores < t * k), REVIEW, d) if k > 1 else d


def flip_per_battery(dec):
    """배터리별 변경률: 회차 1~의 판정이 회차 0과 다른 비율"""
    return (dec[1:] != dec[0]).mean(axis=0)


def pair_rates(dec):
    """배터리별 회차 쌍 비율: 전환 종류별, 둘 다 재검"""
    out = {k: np.zeros(dec.shape[1]) for k in ('OK-NG', 'OK-REVIEW', 'NG-REVIEW', 'both_REVIEW')}
    pairs = list(combinations(range(len(dec)), 2))
    for a, b in pairs:
        lo, hi = np.minimum(dec[a], dec[b]), np.maximum(dec[a], dec[b])
        out['OK-NG'] += (lo == OK) & (hi == NG)
        out['OK-REVIEW'] += (lo == OK) & (hi == REVIEW)
        out['NG-REVIEW'] += (lo == REVIEW) & (hi == NG)
        out['both_REVIEW'] += (lo == REVIEW) & (hi == REVIEW)
    return {k: v / len(pairs) for k, v in out.items()}


def mean_miss(scores, defect, t):
    return (scores[:, defect] < t).sum(axis=1).mean()


def matched_threshold(scores, defect, target):
    """회차 평균 미검이 target을 넘지 않는 가장 큰 기준. 미검은 점수 < 기준이므로 후보는 불량 배터리 점수 값"""
    cand = np.unique(scores[:, defect])
    ok = [t for t in cand if t > 0 and mean_miss(scores, defect, t) <= target + 1e-9]
    return float(max(ok)) if ok else float('nan')


class Boot:
    """배터리 층화 bootstrap. 통계량 f(가중치)는 배터리별 값의 가중 평균으로 계산한다."""

    def __init__(self, defect, n=N_BOOT, seed=SEED):
        rng = np.random.default_rng(seed)
        self.w = np.zeros((n, len(defect)))
        for cls in (True, False):
            idx = np.where(defect == cls)[0]
            draws = rng.choice(idx, (n, len(idx)))
            for i, d in enumerate(draws):
                np.add.at(self.w[i], d, 1)

    def means(self, x, mask):
        """배터리별 값 x의 (전체 평균, bootstrap 평균들). NaN 배터리는 제외"""
        m = mask & ~np.isnan(x)
        w = self.w[:, m]
        return x[m].mean(), w @ x[m] / w.sum(axis=1)

    @staticmethod
    def ci(b):
        b = b[np.isfinite(b)]
        if not len(b):                       # 분모가 모두 0이면 비율을 정의할 수 없다
            return [float('nan')] * 2
        return [float(v) for v in np.percentile(b, [2.5, 97.5])]


def summarize(point, boot):
    lo, hi = Boot.ci(boot)
    return {'value': float(point), 'lo': lo, 'hi': hi}


def ratio_reduction(new, ref):
    with np.errstate(divide='ignore', invalid='ignore'):
        return summarize(1 - new[0] / ref[0], 1 - new[1] / ref[1])


# ---------------------------------------------------------------- 본 계산
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', required=True)
    ap.add_argument('--out', default=str(PROJECT_ROOT / 'reports/diagnosis/confirmatory'))
    a = ap.parse_args()
    runs, out = Path(a.runs), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    meta, decision = load_images(label_roi=False)
    cost = decision['cost_assumption']
    meta['defect'] = (~meta['is_normal']).groupby(meta['battery_group']).transform('any')
    info = meta[['image_name', 'battery_group', 'defect']]
    read = lambda key: pd.concat([pd.read_csv(f) for f in sorted(runs.glob(f'{key}_*.csv'))], ignore_index=True)
    cond = read('conditions').merge(info, on='image_name', validate='many_to_one')
    shifts = read('shifts').merge(info, on='image_name', validate='many_to_one')
    layers = read('layers')
    assert cond['image_name'].nunique() == len(meta) == 765
    assert not cond.duplicated(['image_name', 'cond', 'jitter']).any()

    bat = info.groupby('battery_group')['defect'].first()
    bats, defect = bat.index, bat.to_numpy()
    normal = ~defect
    boot = Boot(defect)
    result = {'n_batteries': len(bats), 'n_defect': int(defect.sum()), 'n_boot': N_BOOT}

    base = cond[cond['cond'] == 'base']

    def rounds(name):
        """조건의 회차 0(원래 상자)~10"""
        d = cond[cond['cond'] == name]
        return d if name == 'snap' else pd.concat([base, d], ignore_index=True)

    both = rounds('both')

    # ---- 재현 확인: 기존 ±3% 결과와 같은 값인가
    old = pd.read_csv(PROJECT_ROOT / 'reports/recheck_policy/roi_jitter/roi_jitter_scores.csv')
    chk = both.merge(old, on=['image_name', 'jitter'], suffixes=('', '_old'))
    snap0 = cond[(cond['cond'] == 'snap') & (cond['jitter'] == 0)].merge(base, on='image_name', suffixes=('', '_base'))
    sh0 = shifts[(shifts['shift'] == 0) & (shifts['axis'] == 'h')].merge(base, on='image_name', suffixes=('', '_base'))
    result['check'] = {
        'rows_compared': len(chk), 'score_differs_from_dec18': int((chk['cc_050'] != chk['largest_cc_050']).sum()),
        'shift0_vs_base_decision_differs': int(((sh0['cc_050'] >= T0) != (sh0['cc_050_base'] >= T0)).sum()),
        'shift0_vs_base_photos': len(sh0), 'snap0_vs_base_photos': len(snap0),
        'snap0_vs_base_decision_differs': int(((snap0['cc_050'] >= T0) != (snap0['cc_050_base'] >= T0)).sum())}

    def fr(df, col='cc_050', how='max', t=T0, k=1.0):
        return flip_per_battery_nan(battery_matrix(df, col, how, bats), t, k)

    def flip_per_battery_nan(m, t, k=1.0):
        x = flip_per_battery(decide(m, t, k)).astype(float)
        x[np.isnan(m).any(axis=0)] = np.nan
        return x

    # ---- ① 위치와 크기
    rows, frs = [], {}
    for name in ('pos', 'size', 'both'):
        m = battery_matrix(rounds(name), 'cc_050', 'max', bats)
        x = flip_per_battery_nan(m, T0)
        dec = decide(m)
        frs[name] = boot.means(x, normal)
        pr = pair_rates(dec)['OK-NG']
        for grp, mask in (('normal', normal), ('defect', defect)):
            d = dec[:, mask]
            rows.append({'condition': name, 'group': grp, 'n': int(mask.sum()),
                         **{f'flip_{k}': v for k, v in summarize(*boot.means(x, mask)).items()},
                         'pair_disagreement': float(pr[mask].mean()), 'ever_changed': int((d != d[0]).any(axis=0).sum()),
                         'repeat_agreement': float((d == d[0]).all(axis=0).mean()),
                         'mean_miss_or_over': float(((d != NG) if grp == 'defect' else (d == NG)).sum(axis=1).mean())})
    pd.DataFrame(rows).to_csv(out / 's1_position_vs_size.csv', index=False)
    diff = lambda p, q: summarize(p[0] - q[0], p[1] - q[1])
    result['s1'] = {
        'pos_minus_size': diff(frs['pos'], frs['size']),
        'interaction': summarize(frs['both'][0] - frs['pos'][0] - frs['size'][0],
                                 frs['both'][1] - frs['pos'][1] - frs['size'][1])}
    # 상자가 사진 위·아래 끝에 닿은 사진은 따로 (사진 단위)
    touch = base.set_index('image_name').eval('y1 == 0 or y2 == 1080')
    b0 = base.set_index('image_name')['cc_050'] >= T0
    p = cond[cond['cond'].isin(['pos', 'size', 'both'])].copy()
    p['flip'] = (p['cc_050'] >= T0) != p['image_name'].map(b0)
    p['touch'] = p['image_name'].map(touch)
    (p.groupby(['defect', 'touch', 'cond']).agg(photos=('image_name', 'nunique'), photo_flip_rate=('flip', 'mean'))
     .reset_index().to_csv(out / 's1_photo_flip_by_edge.csv', index=False))

    # ---- ②-a 격자(snap)와 배율
    elig = set(cond.loc[cond['cond'] == 'snap', 'image_name'])
    f_snap = boot.means(fr(rounds('snap')), normal)
    pos_e = rounds('pos')
    f_pos_e = boot.means(fr(pos_e[pos_e['image_name'].isin(elig)]), normal)
    impact = {'2a_grid': ratio_reduction(f_snap, f_pos_e), '2a_scale': ratio_reduction(frs['pos'], frs['both'])}
    result['s2a'] = {'flip_snap': summarize(*f_snap), 'flip_pos_same_photos': summarize(*f_pos_e),
                     'eligible_photos': len(elig)}

    # ---- ③ 이동 실험
    sh_rows, f_axis = [], {}
    for axis in ('h', 'v'):
        d = shifts[(shifts['axis'] == axis) & ~shifts['defect']].rename(columns={'shift': 'jitter'})
        m = battery_matrix(d, 'cc_050', 'max', bats)
        dec = decide(m)
        x = (dec != dec[0]).astype(float)
        x[:, np.isnan(m).any(axis=0)] = np.nan
        f_axis[axis] = x                                   # (이동량 0~32, 배터리)
        for s in range(33):
            v = summarize(*boot.means(x[s], normal))
            sh_rows.append({'axis': axis, 'shift': s, **{f'flip_{k}': q for k, q in v.items()}})
    x = np.stack([f_axis['h'], f_axis['v']])
    avg = lambda ss: boot.means(x[:, ss].mean(axis=(0, 1)), normal)
    f_all, f32, f_near = avg(range(1, 32)), avg([32]), avg(range(28, 32))
    with np.errstate(divide='ignore', invalid='ignore'):
        to_real = (f_snap[0] / frs['both'][0], f_snap[1] / frs['both'][1])
        down = ((f_all[0] - f32[0]) / f_all[0], (f_all[1] - f32[1]) / f_all[1])
        pad = (f32[0] / f_all[0], f32[1] / f_all[1])
        impact['3_downsampling'] = summarize(down[0] * to_real[0], down[1] * to_real[1])
        impact['3_context_padding'] = summarize(pad[0] * to_real[0], pad[1] * to_real[1])
    result['s3'] = {'flip_shift_1_31': summarize(*f_all), 'flip_shift_32': summarize(*f32),
                    'share_downsampling_within_shift': summarize(*down), 'share_context_within_shift': summarize(*pad),
                    'snap_over_both': summarize(*to_real),
                    'flip_28_31_minus_32': diff(f_near, f32),
                    'photos_by_axis': {f'{k[0]}_{"defect" if k[1] else "normal"}': int(v) for k, v in
                                       shifts.groupby(['axis', 'defect'])['image_name'].nunique().items()}}
    cols = ['diff_all', 'diff_inner', 'diff_edge', 'diff_inner_max']
    per_bat = shifts.groupby(['defect', 'axis', 'shift', 'battery_group'])[cols].mean()
    prof = per_bat.groupby(['defect', 'axis', 'shift']).mean().reset_index()
    prof.merge(pd.DataFrame(sh_rows).assign(defect=False), on=['defect', 'axis', 'shift'], how='left').to_csv(
        out / 's3_shift_profile.csv', index=False)
    layers.groupby(['stride', 'shift'])['rel_dist'].agg(['mean', 'std', 'count']).reset_index().to_csv(
        out / 's3_layer_distance.csv', index=False)

    # ---- ②-b, ④, ⑤: 같은 확률맵에서 점수 정의만 교체 (미검 수준을 맞춘 기준)
    M = {c: battery_matrix(both, c, 'max', bats) for c in
         ('cc_050', 'cc_model', 'cc_nearest', 'soft', 'soft_p10', 'total_050', 'cc_030', 'cc_070')}
    target = mean_miss(M['cc_050'], defect, T0)
    alt_rows, f_star = [], None
    for c, m in M.items():
        t = matched_threshold(m, defect, target)
        f = boot.means(flip_per_battery_nan(m, t), normal)
        if c == 'cc_050':
            f_star = f
        row = {'score': c, 'threshold': t, 'mean_miss': mean_miss(m, defect, t),
               'mean_over': float((m[:, normal] >= t).sum(axis=1).mean()),
               **{f'flip_{k}': v for k, v in summarize(*f).items()},
               **{f'reduction_{k}': v for k, v in ratio_reduction(f, f_star).items()},
               'flip_at_79': float(flip_per_battery_nan(m, T0)[normal].mean()),
               'mean_miss_at_79': mean_miss(m, defect, T0)}
        alt_rows.append(row)
        key = {'cc_model': '2b_restore', 'soft': '4_binarize', 'total_050': '5_component'}.get(c)
        if key:
            impact[key] = ratio_reduction(f, f_star)
    pd.DataFrame(alt_rows).to_csv(out / 's2b_s4_s5_alternative_scores.csv', index=False)
    result['matched_target_mean_miss'] = target

    # 면적 변화 폭: 회차 0과의 |차이|/합, 그리고 표준편차
    j = both[both['jitter'] > 0].merge(base, on='image_name', suffixes=('', '_b'))
    sym = lambda u, v: np.where(u + v > 0, np.abs(u - v) / np.where(u + v > 0, u + v, 1), 0)
    for c in ('cc_050', 'cc_model', 'cc_nearest', 'total_050', 'soft_p10'):
        j[f'rel_{c}'] = sym(j[c], j[f'{c}_b'])
    j['rel_restore_size_only'] = sym(j['cc_base_resized'], j['cc_050_b'])
    j['restore_size_only_flip'] = (j['cc_base_resized'] >= T0) != (j['cc_050_b'] >= T0)
    j['n_changed'] = j['n_050'] != j['n_050_b']
    rel = [c for c in j if c.startswith('rel_')] + ['restore_size_only_flip', 'n_changed', 'dice', 'mean_abs_diff']
    active = (j['cc_050'] > 0) | (j['cc_050_b'] > 0)
    stab = pd.concat([j.groupby('defect')[rel].mean().assign(photos='all'),
                      j[active].groupby('defect')[rel].mean().assign(photos='any_component')])
    sd = both.groupby(['defect', 'image_name'])[['cc_050', 'total_050', 'cc_model']].std().groupby('defect').mean()
    stab.reset_index().merge(sd.add_prefix('sd_').reset_index(), on='defect').to_csv(out / 's2b_s5_score_stability.csv', index=False)

    # ---- ④ 뒤집힌 픽셀의 원래 확률
    j['photo_flip'] = (j['cc_050'] >= T0) != (j['cc_050_b'] >= T0)
    px = []
    for label, q in [('normal_all', j[~j['defect']]), ('normal_decision_flipped', j[~j['defect'] & j['photo_flip']]),
                     ('defect_all', j[j['defect']])]:
        s = q[['px_flip', 'px_base_04_06', 'px_base_lt01', 'px_base_gt09', 'px_delta_gt05', 'px_delta_sum']].sum()
        px.append({'group': label, 'photo_rounds': len(q), 'flipped_px': int(s['px_flip']),
                   **{c[3:] + '_share': s[c] / s['px_flip'] for c in ('px_base_04_06', 'px_base_lt01', 'px_base_gt09', 'px_delta_gt05')},
                   'mean_delta': s['px_delta_sum'] / s['px_flip']})
    pd.DataFrame(px).to_csv(out / 's4_flipped_pixels.csv', index=False)

    # ---- ⑥ 기준까지의 거리
    j['bin'] = pd.cut(j['cc_050_b'], BINS, right=False).astype(str)
    j['order'] = pd.cut(j['cc_050_b'], BINS, right=False, labels=False)
    j['abs_change'] = (j['cc_050'] - j['cc_050_b']).abs()
    (j.groupby(['defect', 'order', 'bin']).agg(photos=('image_name', 'nunique'), flips=('photo_flip', 'sum'),
                                             photo_flip_rate=('photo_flip', 'mean'), mean_abs_change=('abs_change', 'mean'))
     .reset_index().to_csv(out / 's6_flip_by_distance.csv', index=False))
    nf = j[~j['defect'] & j['photo_flip']]
    result['s6'] = {'normal_photo_flips': len(nf), 'normal_photo_flips_base_in_40_158': int(nf['cc_050_b'].between(39.5, 158, inclusive='left').sum()),
                    'normal_photo_flips_base_zero': int((nf['cc_050_b'] == 0).sum()),
                    'normal_photo_flips_base_max_prob_lt01': int((nf['max_prob_b'] < 0.1).sum())}

    # ---- ⑦ 사진 결합
    n_img = info.groupby('battery_group').size().reindex(bats).to_numpy()
    agg_rows = []
    for how in ('max', 'second', 'mean'):
        m = battery_matrix(both, 'cc_050', how, bats)
        for rule, t in (('matched', matched_threshold(m, defect, target)), ('79px', T0)):
            x = flip_per_battery_nan(m, t)
            jj = both[~both['defect']].copy()
            jj['ng'] = jj['cc_050'] >= t
            b0t = jj[jj['jitter'] == 0].set_index('image_name')['ng']
            jj['flip'] = jj['ng'] != jj['image_name'].map(b0t)
            photo = jj[jj['jitter'] > 0]
            few = photo['battery_group'].isin(bats[n_img <= 6])
            for scope, mask, pf in (('all', normal, photo['flip'].mean()),
                                    ('without_59_photo_battery', normal & (n_img <= 6), photo.loc[few, 'flip'].mean())):
                v = summarize(*boot.means(x, mask))
                agg_rows.append({'aggregation': how, 'threshold_rule': rule, 'threshold': t, 'scope': scope,
                                 **{f'flip_{k}': q for k, q in v.items()}, 'photo_flip_rate': pf,
                                 'amplification': v['value'] / pf if pf else np.nan,
                                 'mean_miss': mean_miss(m, defect, t), 'mean_over': float((m[:, normal] >= t).sum(axis=1).mean())})
    pd.DataFrame(agg_rows).to_csv(out / 's7_aggregation.csv', index=False)

    # ---- 전환 분석 A~D
    F, S = M['cc_050'], battery_matrix(both, 'cc_050', 'second', bats)
    D = {'A': decide(F), 'B': decide(F, k=K), 'C': decide(S), 'D': decide(S, k=K)}
    tr, pr = [], {}
    for name, dec in D.items():
        pr[name] = pair_rates(dec)
        per = [{'auto_miss': int((r[defect] == OK).sum()), 'auto_over': int((r[normal] == NG).sum()),
                'rev_def': int((r[defect] == REVIEW).sum()), 'rev_norm': int((r[normal] == REVIEW).sum()),
                'n_def': int(defect.sum()), 'n_norm': int(normal.sum())} for r in dec]
        extra = {k: np.mean([q[k] for q in per]) for k in ('auto_miss', 'auto_over', 'rev_def', 'rev_norm')}
        extra['expected_loss'] = np.mean([expected_loss(q, cost, BASE_REVIEW_COST) for q in per])
        for grp, mask in (('normal', normal), ('defect', defect)):
            x = flip_per_battery(dec)
            tr.append({'rule': name, 'group': grp, **{f'flip_{k}': v for k, v in summarize(*boot.means(x, mask)).items()},
                       **{f'pair_{t}{sfx}': q for t, v in pr[name].items() for sfx, q in
                          zip(('', '_lo', '_hi'), (lambda z: (z['value'], z['lo'], z['hi']))(summarize(*boot.means(v, mask))))},
                       'repeat_agreement': float((dec[:, mask] == dec[0, mask]).all(axis=0).mean()), **extra})
    pd.DataFrame(tr).to_csv(out / 'transitions_ABCD.csv', index=False)

    def pair_change(src, dst):
        """src에서 OK↔NG였던 쌍이 dst에서 무엇이 됐는가, 같은 판정이던 쌍에 새로 생긴 재검 전환"""
        res = {}
        for grp, mask in (('normal', normal), ('defect', defect)):
            a0, d0 = D[src][:, mask], D[dst][:, mask]
            i, k = np.array(list(combinations(range(len(a0)), 2))).T
            was = a0[i] != a0[k]
            rev = (d0[i] == REVIEW) | (d0[k] == REVIEW)
            res[grp] = {'pairs': int(was.size), 'OK-NG_before': int(was.sum()),
                        'to_review_pair': int((was & rev).sum()), 'still_OK-NG': int((was & ~rev & (d0[i] != d0[k])).sum()),
                        'to_same_auto': int((was & ~rev & (d0[i] == d0[k])).sum()),
                        'new_review_transition': int((~was & (d0[i] != d0[k]) & rev).sum())}
        return res
    okng = {n: boot.means(pr[n]['OK-NG'], normal) for n in D}
    result['transitions'] = {
        'normal_OK-NG_change': {f'{p}->{q}': diff(okng[q], okng[p]) for p, q in ('AC', 'CD', 'AB', 'BD', 'AD')},
        'C->D': pair_change('C', 'D'), 'A->B': pair_change('A', 'B')}
    # 미검·과검·재검 변화량 (수정 1의 4번: 변화량과 배터리 단위 95% 구간을 함께)
    ch = []
    for p, q in ('AB', 'AC', 'AD', 'CD', 'BD'):
        for metric, code, mask in (('miss', OK, defect), ('over', NG, normal),
                                   ('review_defect', REVIEW, defect), ('review_normal', REVIEW, normal)):
            x = (D[q] == code).mean(axis=0) - (D[p] == code).mean(axis=0)
            v = summarize(*boot.means(x, mask))
            ch.append({'from': p, 'to': q, 'metric': metric, 'mean_count_change': x[mask].sum(),
                       **{f'rate_change_{k}': z for k, z in v.items()}})
    pd.DataFrame(ch).to_csv(out / 'metric_change_ABCD.csv', index=False)
    rates = {n: (D[n] == REVIEW).sum(axis=1).mean() / len(bats) for n in ('B', 'D')}
    rand = {}
    for n, src in (('B', 'A'), ('D', 'C')):
        q = {'auto_miss': (D[src][:, defect] == OK).sum(axis=1).mean(), 'auto_over': (D[src][:, normal] == NG).sum(axis=1).mean()}
        mi, ov = random_review(q, rates[n])
        rand[n] = {'review_rate': rates[n], 'random_miss': mi, 'random_over': ov,
                   'random_expected_loss': cost['defect_rate'] * mi / defect.sum() * cost['cost_miss']
                   + (1 - cost['defect_rate']) * ov / normal.sum() * cost['cost_overkill'] + rates[n] * BASE_REVIEW_COST}
    result['random_review_same_rate'] = rand

    # ---- 단계별 영향
    imp = pd.DataFrame([{'cause': k, **v, 'candidate': v['lo'] > 0} for k, v in impact.items()])
    imp.to_csv(out / 'stage_impact.csv', index=False)
    result['impact'] = impact
    (out / 'summary.json').write_text(json.dumps(result, ensure_ascii=False, indent=2, default=float), encoding='utf-8')
    print(imp.round(3).to_string(index=False))


if __name__ == '__main__':
    main()

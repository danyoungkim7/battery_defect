"""재검 구간(OK / 재검 / NG 3단 판정) 정책과 배터리 집계 규칙 비교 — Validation 전용.

사전 기준: docs/recheck_policy_prereg.md (결과 계산 전에 고정)
- 모델·점수는 configs/final_decision.yaml 그대로 (EXP 08, largest_cc_050). 재학습 없음.
- 배터리 점수 s = 사진 점수 최댓값.  s < 79/k → OK, s >= 79*k → NG, 그 사이 → 작업자 재검
- k 후보는 {1, 1.25, 1.5, 2, 2.5, 3, 4}만 본다. 선택: 배터리 bootstrap 평균 기대 손실 최소, 동점이면 재검률 낮은 쪽
- 비교 기준: 같은 재검량을 기존 이진 규칙 위에 무작위로 배정 (기대 오류 = 오류 × (1 − 재검 비율))
- Test 데이터는 읽지 않는다.

사용 예:
    python src/recheck_policy.py                # 자동 ROI(배포 조건)
    python src/recheck_policy.py --label-roi    # 라벨 ROI (보조)
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent

K_GRID = [1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 4.0]
REVIEW_COSTS = [200, 1_000, 3_000]          # 재검 1건 비용 (가정)
BASE_REVIEW_COST = 1_000
AGG_T_GRID = [30 * 1.1 ** i for i in range(25)]  # 30 ~ 약 296px
N_BOOT = 2_000
SEED = 42


def load_images(label_roi):
    decision = yaml.safe_load((PROJECT_ROOT / 'configs/final_decision.yaml').read_text(encoding='utf-8'))
    exp = decision['model']
    sub = 'final_validation' if label_roi else 'final_validation_autoroi'
    path = PROJECT_ROOT / 'reports' / exp / sub / 'image_results.csv'
    df = pd.read_csv(path)
    assert 'test' not in str(path)
    return df, decision


def battery_frame(df, score):
    g = df.groupby('battery_group')
    return pd.DataFrame({
        'score': g[score].max().astype(float),
        'second': g[score].apply(lambda s: np.sort(s.values)[-2] if len(s) > 1 else 0).astype(float),
        'defect': g['is_normal'].apply(lambda s: bool((~s).any())),
    })


# ---------------------------------------------------------------- 3단 판정
def three_way(scores, defect, t, k):
    lo, hi = t / k, t * k
    review = (scores >= lo) & (scores < hi) if k > 1 else np.zeros_like(scores, bool)
    ng = scores >= (hi if k > 1 else t)
    ok = ~ng & ~review
    return {
        'n_def': int(defect.sum()), 'n_norm': int((~defect).sum()),
        'auto_miss': int((ok & defect).sum()), 'auto_over': int((ng & ~defect).sum()),
        'rev_def': int((review & defect).sum()), 'rev_norm': int((review & ~defect).sum()),
    }


def expected_loss(r, cost, review_cost, reviewer_err=0.0):
    p = cost['defect_rate']
    miss = (r['auto_miss'] + reviewer_err * r['rev_def']) / r['n_def']
    over = (r['auto_over'] + reviewer_err * r['rev_norm']) / r['n_norm']
    review_rate = p * r['rev_def'] / r['n_def'] + (1 - p) * r['rev_norm'] / r['n_norm']
    return p * miss * cost['cost_miss'] + (1 - p) * over * cost['cost_overkill'] + review_rate * review_cost


def random_review(binary, frac):
    """같은 재검 비율을 이진 규칙 위에 무작위로 배정했을 때의 기대 미검·과검 수"""
    return binary['auto_miss'] * (1 - frac), binary['auto_over'] * (1 - frac)


def strat_boot_idx(defect, rng):
    d, n = np.where(defect)[0], np.where(~defect)[0]
    return np.concatenate([rng.choice(d, len(d)), rng.choice(n, len(n))])


# ---------------------------------------------------------------- 집계 규칙
def agg_rule(b, rule, t):
    if rule == 'R1_any1':
        return b['score'].values >= t
    return b['second'].values >= t        # R2: 2장 이상 >= t  ⇔ 두 번째로 큰 점수 >= t


def binary_loss(ng, defect, cost):
    p = cost['defect_rate']
    miss = (~ng & defect).sum() / defect.sum()
    over = (ng & ~defect).sum() / (~defect).sum()
    return p * miss * cost['cost_miss'] + (1 - p) * over * cost['cost_overkill']


def choose_t(b, rule, cost, idx_sets):
    """후보 T 중 bootstrap 평균 손실 최소 (동점이면 낮은 T)"""
    best = None
    for t in AGG_T_GRID:
        losses = [binary_loss(agg_rule(b.iloc[i], rule, t), b['defect'].values[i], cost) for i in idx_sets]
        m = float(np.mean(losses))
        if best is None or m < best[1] - 1:
            best = (t, m)
    return best


def stratified_folds(defect, n_folds, rng):
    fold = np.empty(len(defect), int)
    for cls in (True, False):
        idx = np.where(defect == cls)[0]
        rng.shuffle(idx)
        fold[idx] = np.arange(len(idx)) % n_folds
    return fold


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--label-roi', action='store_true')
    args = ap.parse_args()

    df, decision = load_images(args.label_roi)
    cost = decision['cost_assumption']
    t0 = float(decision['decision']['threshold'])
    score = decision['decision']['score']
    b = battery_frame(df, score)
    s, defect = b['score'].values, b['defect'].values
    tag = 'label_roi' if args.label_roi else 'auto_roi'
    out = PROJECT_ROOT / 'reports' / 'recheck_policy' / tag
    out.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(SEED)
    boot = [strat_boot_idx(defect, rng) for _ in range(N_BOOT)]

    # ---- 1) k별 3단 판정
    binary = three_way(s, defect, t0, 1.0)
    bin_err = binary['auto_miss'] + binary['auto_over']
    rows = []
    boot_losses = {}
    for k in K_GRID:
        r = three_way(s, defect, t0, k)
        n_rev = r['rev_def'] + r['rev_norm']
        frac = n_rev / len(s)
        rm, ro = random_review(binary, frac)
        bl = np.array([expected_loss(three_way(s[i], defect[i], t0, k), cost, BASE_REVIEW_COST) for i in boot])
        boot_losses[k] = bl
        row = {
            'k': k, 'ok_below': round(t0 / k, 1) if k > 1 else t0, 'ng_from': round(t0 * k, 1) if k > 1 else t0,
            'review_batteries': n_rev, 'review_pct': round(100 * frac, 1),
            'review_defect': r['rev_def'], 'review_normal': r['rev_norm'],
            'auto_miss': r['auto_miss'], 'auto_overkill': r['auto_over'],
            'errors_after': r['auto_miss'] + r['auto_over'],
            'random_review_miss': round(rm, 2), 'random_review_overkill': round(ro, 2),
            'random_review_errors': round(rm + ro, 2),
            'error_reduction_policy_pct': round(100 * (1 - (r['auto_miss'] + r['auto_over']) / bin_err), 1) if bin_err else None,
            'error_reduction_random_pct': round(100 * frac, 1),
        }
        for rc in REVIEW_COSTS:
            row[f'loss_review{rc}'] = round(expected_loss(r, cost, rc), 1)
        row['loss_review1000_reviewer_err10'] = round(expected_loss(r, cost, BASE_REVIEW_COST, 0.10), 1)
        row['boot_mean_loss'] = round(float(bl.mean()), 1)
        row['boot_ci_low'] = round(float(np.percentile(bl, 2.5)), 1)
        row['boot_ci_high'] = round(float(np.percentile(bl, 97.5)), 1)
        rows.append(row)
    table = pd.DataFrame(rows)

    # 선택 규칙: 평균 최소, 1원 미만 차이는 재검률 낮은 쪽
    best_mean = table['boot_mean_loss'].min()
    cands = table[table['boot_mean_loss'] < best_mean + 1].sort_values('review_pct')
    k_star = float(cands.iloc[0]['k'])
    win_rate = float((boot_losses[k_star] < boot_losses[1.0]).mean())
    tie_rate = float((boot_losses[k_star] == boot_losses[1.0]).mean())
    table.to_csv(out / 'recheck_k_table.csv', index=False)

    # 재검 대상 배터리 목록 (선택된 k)
    lo, hi = t0 / k_star, t0 * k_star
    b_out = b.assign(decision=np.where(s >= hi, 'NG', np.where(s >= lo, 'RECHECK', 'OK')) if k_star > 1
                     else np.where(s >= t0, 'NG', 'OK'))
    b_out.sort_values('score').to_csv(out / 'battery_decisions_k_star.csv')

    # ---- 2) 집계 규칙 R1 vs R2 (전체 Validation에서 T 선택)
    agg_rows = []
    for rule in ['R1_any1', 'R2_two_or_more']:
        t_sel, m = choose_t(b, rule, cost, boot)
        for t, label in ([(t0, 'fixed_79'), (t_sel, 'reselected')] if rule == 'R1_any1' else [(t_sel, 'reselected')]):
            ng = agg_rule(b, rule, t)
            agg_rows.append({'rule': rule, 't_mode': label, 'T': round(t, 1),
                             'miss': int((~ng & defect).sum()), 'overkill': int((ng & ~defect).sum()),
                             'loss': round(binary_loss(ng, defect, cost), 1),
                             'boot_mean_loss': round(float(np.mean([binary_loss(agg_rule(b.iloc[i], rule, t), defect[i], cost) for i in boot])), 1)})

    # ---- 3) 배터리 단위 5-fold 교차검증 (선택 과정까지 포함한 일반화 추정)
    fold = stratified_folds(defect, 5, np.random.default_rng(SEED))
    cv = {'R1_any1': [], 'R2_two_or_more': [], 'recheck': []}
    cv_detail = []
    for f in range(5):
        tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
        btr = b.iloc[tr]
        rng_f = np.random.default_rng(SEED + f)
        boot_tr = [strat_boot_idx(defect[tr], rng_f) for _ in range(300)]
        for rule in ['R1_any1', 'R2_two_or_more']:
            t_sel, _ = choose_t(btr, rule, cost, boot_tr)
            ng = agg_rule(b.iloc[te], rule, t_sel)
            cv[rule].append((~ng & defect[te]).sum())
            cv_detail.append({'fold': f, 'policy': rule, 'param': round(t_sel, 1),
                              'miss': int((~ng & defect[te]).sum()), 'overkill': int((ng & ~defect[te]).sum()),
                              'review': 0, 'rev_def': 0, 'rev_norm': 0, 'n_def': int(defect[te].sum()), 'n_norm': int((~defect[te]).sum())})
        # 재검 k: 기준 79는 고정하고 k만 4 fold로 선택
        ml = []
        for k in K_GRID:
            ml.append((np.mean([expected_loss(three_way(s[tr][i], defect[tr][i], t0, k), cost, BASE_REVIEW_COST)
                                for i in boot_tr]), three_way(s[tr], defect[tr], t0, k), k))
        mmin = min(x[0] for x in ml)
        k_f = sorted([x for x in ml if x[0] < mmin + 1],
                     key=lambda x: (x[1]['rev_def'] + x[1]['rev_norm']))[0][2]
        r = three_way(s[te], defect[te], t0, k_f)
        cv_detail.append({'fold': f, 'policy': 'recheck_k', 'param': k_f, 'miss': r['auto_miss'],
                          'overkill': r['auto_over'], 'review': r['rev_def'] + r['rev_norm'],
                          'rev_def': r['rev_def'], 'rev_norm': r['rev_norm'],
                          'n_def': r['n_def'], 'n_norm': r['n_norm']})
    cv_df = pd.DataFrame(cv_detail)
    cv_df.to_csv(out / 'cv_folds.csv', index=False)
    cv_sum = cv_df.groupby('policy')[['miss', 'overkill', 'review', 'rev_def', 'rev_norm', 'n_def', 'n_norm']].sum()
    cv_sum['loss'] = [round(expected_loss({'n_def': r.n_def, 'n_norm': r.n_norm, 'auto_miss': r.miss,
                                           'auto_over': r.overkill, 'rev_def': r.rev_def, 'rev_norm': r.rev_norm},
                                          cost, BASE_REVIEW_COST), 1) for r in cv_sum.itertuples()]
    cv_sum.to_csv(out / 'cv_summary.csv')
    pd.DataFrame(agg_rows).to_csv(out / 'aggregation_rules.csv', index=False)

    summary = {
        'roi': tag, 'batteries': len(s), 'defect': int(defect.sum()), 'normal': int((~defect).sum()),
        'k_star': k_star, 'band_px': [round(lo, 1), round(hi, 1)],
        'k_star_beats_binary_boot': round(win_rate, 3), 'k_star_ties_binary_boot': round(tie_rate, 3),
    }
    (out / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')

    pd.set_option('display.width', 250)
    print(json.dumps(summary, ensure_ascii=False))
    print(table.to_string(index=False))
    print(pd.DataFrame(agg_rows).to_string(index=False))
    print(cv_df.to_string(index=False))
    print(cv_sum.to_string())


if __name__ == '__main__':
    main()

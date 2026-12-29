"""진단 실험(A·B단계)의 검정력 모의실험. 기준과 해석: docs/checkpoint_diag_prereg.md

검출 여부를 로짓 모형으로 만든다. 괄호는 표준편차.
    기본 난이도 + 배터리(sb) + 사진(sp) + 학습 seed(ss) + epoch(sq, 자기상관 rho) + 배터리x학습·epoch(sbq)
sb, sp, 체크포인트 사이의 편차, sbq는 이미 있는 체크포인트 12개 x 미세 결함 39장(위치 일치 검출)의 통계에 맞춘다.
seed와 epoch의 비율, rho, Dice와의 상관은 자료가 부족해 여러 값으로 계산한다.

사용 예:
    python src/diag_power.py --fit      # 모수 맞추기
    python src/diag_power.py            # 시나리오별 결과 → reports/checkpoint_diag/power.csv
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'reports/checkpoint_diag'
T975 = {5: 2.571, 7: 2.365, 9: 2.262, 11: 2.201, 15: 2.131, 19: 2.093}
OLD = [2, 3, 4, 1, 2, 1, 5, 2, 4, 1, 2, 4, 1, 1, 1, 3, 2]                      # 39장, 배터리 17개
ALL = [34, 27, 26, 19, 23, 19, 20, 18, 21, 18, 12, 14, 10, 10, 11, 9, 7, 4, 3, 2, 2, 2, 2, 2, 1, 1, 1]   # 317장, 27개


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def moments(x, bat):
    """x: (체크포인트, 사진) 0/1 → 평균, 체크포인트 평균의 SD, 사진 평균의 분산, 같은 배터리 상관, 잔차의 같은 배터리 상관"""
    same = np.triu(bat[:, None] == bat[None], 1)
    g = x - x.mean(0).mean()
    r = x - x.mean(0) - x.mean(1, keepdims=True) + x.mean()
    cov, cor = (g.T @ g / len(x))[same].mean(), (r.T @ r / len(x))[same].mean()
    return np.array([x.mean(), x.mean(1).std(ddof=1), x.mean(0).var(ddof=1), cov / g.var(), cor / max(r.var(), 1e-9)])


def fit():
    """모의 자료의 통계 5개가 실제와 같아지는 모수를 찾는다 (무작위 탐색 뒤 좁히기)."""
    d = pd.read_csv(ROOT / 'reports/checkpoint_compare/small_defect_photos.csv', index_col=0)
    x = d[[c for c in d if c.endswith('_located') and c != 'aug42_last_located']].to_numpy(float).T
    bat = pd.factorize(d['battery'])[0]
    target = moments(x, bat)
    tol = np.array([.02, .02, .02, .06, .05])

    def stat(p, rng, n=150):
        mu, sb, sp, sc, sbq = p
        out = []
        for _ in range(n):
            z = mu + rng.normal(0, sb, 17)[bat] + rng.normal(0, sp, 39) + rng.normal(0, sc, (11, 1)) + rng.normal(0, sbq, (11, 17))[:, bat]
            out.append(moments((rng.random(z.shape) < sigmoid(z)).astype(float), bat))
        return np.nanmean(out, 0)

    rng = np.random.default_rng(0)
    best, loss = np.array([2., 1.5, 1.5, .6, 1.]), np.inf
    for step in np.r_[np.full(60, .6), np.full(60, .3), np.full(60, .12)]:
        p = best + rng.normal(0, step, 5) * (loss < np.inf)
        p[1:] = np.clip(np.abs(p[1:]), 0, 4)
        l = (((stat(p, np.random.default_rng(1)) - target) / tol) ** 2).sum()
        if l < loss:
            best, loss = p, l
    print('실제', target.round(3), '\n모의', stat(best, np.random.default_rng(2), 400).round(3), '\n모수 mu, sb, sp, sc, sbq =', best.round(2), '손실', round(loss, 2))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / 'power_params.json').write_text(json.dumps(dict(zip(['mu', 'sb', 'sp', 'sc', 'sbq'], best.round(3).tolist())), indent=1))


def ar1(rng, shape, rho, sd):
    """축 1이 epoch인 자기상관 잡음"""
    x = rng.normal(0, 1, shape)
    for t in range(1, shape[1]):
        x[:, t] = rho * x[:, t - 1] + np.sqrt(1 - rho ** 2) * x[:, t]
    return sd * x


def simulate(rng, p, counts, runs, rho, seed_share, dice_corr, scale=1.0, epochs=20, splits=40, design='A'):
    """실험 한 번 → 학습별 이득(새 지표로 고른 epoch - Dice로 고른 epoch), 반분 신뢰도"""
    counts = np.array(counts)
    nb, bat = len(counts), np.repeat(np.arange(len(counts)), counts)
    sq, ss = p['sc'] * np.sqrt(1 - seed_share) * scale, p['sc'] * np.sqrt(seed_share)
    q = ar1(rng, (runs, epochs), rho, 1.0)
    z = p['mu'] + rng.normal(0, p['sb'], nb)[bat] + rng.normal(0, p['sp'], len(bat)) + rng.normal(0, ss, (runs, 1, 1)) \
        + (sq * q)[..., None] + (ar1(rng, (runs, epochs, nb), rho, p['sbq'] * np.sqrt(1 - seed_share) * scale)
                                 + rng.normal(0, p['sbq'] * np.sqrt(seed_share), (runs, 1, nb)))[..., bat]
    prob = sigmoid(z)
    hit = rng.random(prob.shape) < prob
    start = np.r_[0, np.cumsum(counts)[:-1]]
    m = np.add.reduceat(hit, start, axis=2, dtype=float) / counts           # 배터리별 평균 (runs, epochs, nb)
    dice = dice_corr * q + np.sqrt(1 - dice_corr ** 2) * rng.normal(size=q.shape)
    barred = rng.random(q.shape) < 0.1 * (1 + (q > 0))                       # 과검 제한에 걸리는 epoch (민감한 epoch일수록 자주)
    gains, rel = np.zeros((runs, splits)), np.full((runs, splits), np.nan)
    for s in range(splits):
        pick = rng.permutation(nb) < nb // 2 if design == 'A' else np.arange(nb) % 2 == 1
        a, b = m[..., pick].mean(-1), m[..., ~pick].mean(-1)
        new, old = np.where(barred, -1, a).argmax(1), dice.argmax(1)
        r = np.arange(runs)
        gains[:, s] = b[r, new] - b[r, old]
        ac, bc = a - a.mean(1, keepdims=True), b - b.mean(1, keepdims=True)
        rel[:, s] = (ac * bc).sum(1) / np.sqrt((ac ** 2).sum(1) * (bc ** 2).sum(1) + 1e-12)
    rr = np.nanmean(rel)
    return gains.mean(1), 2 * rr / (1 + rr) if rr > 0 else 0.0


def scenario(a):
    k, s, reps = a
    p = json.loads((OUT / 'power_params.json').read_text())
    p = {**p, **s.get('params', {})}
    rng = np.random.default_rng([7, k])
    res = []
    for _ in range(reps):
        g, rel = simulate(rng, p, OLD if s['photos'] == 39 else ALL, s['runs'], s['rho'], s['seed_share'], s['dice_corr'],
                          s.get('scale', 1.0), design=s['design'], splits=40 if s['design'] == 'A' else 1)
        se = g.std(ddof=1) / np.sqrt(len(g))
        lo = g.mean() - T975[len(g) - 1] * se
        res.append((g.mean(), g.std(ddof=1), lo > 0, lo > 0 and g.mean() >= .05, rel, rel >= .5, (g > 0).mean() >= .8))
    r = np.array(res, float)
    return {k: v for k, v in s.items() if k != 'params'} | {
        'true_gain': r[:, 0].mean(), 'run_sd': r[:, 1].mean(), 'ci_above_0': r[:, 2].mean(), 'support': r[:, 3].mean(),
        'reliability': r[:, 4].mean(), 'reliable': r[:, 5].mean(), 'support_and_reliable': (r[:, 3] * r[:, 5]).mean(),
        'support_and_8of10': (r[:, 3] * r[:, 6]).mean()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fit', action='store_true')
    ap.add_argument('--reps', type=int, default=300)
    a = ap.parse_args()
    if a.fit:
        return fit()
    base = {'design': 'A', 'photos': 317, 'runs': 10, 'rho': 0.0, 'seed_share': 0.15, 'dice_corr': 0.0}
    grid = [('기본', {}), ('39장', {'photos': 39}), ('학습 8회', {'runs': 8}), ('학습 12회', {'runs': 12}), ('학습 20회', {'runs': 20}),
            ('epoch 상관 0.5', {'rho': .5}), ('epoch 상관 0.8', {'rho': .8}), ('seed 몫 0', {'seed_share': 0.}), ('seed 몫 0.5', {'seed_share': .5}),
            ('Dice 상관 0.3', {'dice_corr': .3}), ('Dice 상관 0.5', {'dice_corr': .5}), ('셋 다 불리', {'rho': .5, 'seed_share': .5, 'dice_corr': .5}),
            ('차이 없음 (epoch 변화 0)', {'scale': 0.}), ('epoch 변화 절반', {'scale': .5})]
    jobs = [{'name': n, **base, **c} for n, c in grid]
    jobs += [{'name': f'B 고정 분할: {n}', **base, 'design': 'B', **c} for n, c in grid if n != '39장']
    jobs += [{'name': 'B 고정 분할: 학습 16회' + n, **base, 'design': 'B', 'runs': 16, **c} for n, c in (('', {}), (', Dice 상관 0.3', {'dice_corr': .3}))]
    with ProcessPoolExecutor() as ex:
        r = pd.DataFrame(ex.map(scenario, [(k, s, a.reps) for k, s in enumerate(jobs)]))
    r.to_csv(OUT / 'power.csv', index=False)
    pd.set_option('display.width', 250, 'display.max_columns', 40)
    print(r.round(3).to_string())


if __name__ == '__main__':
    main()

"""체크포인트 진단(A단계) 분석. 기준: docs/checkpoint_diag_prereg.md (학습 전에 고정)

고르는 배터리와 평가하는 배터리를 200번 다르게 나눈다. 과검 제한은 고르는 쪽의 새 정상 사진으로만 적용한다.
주 지표: 배터리별로 평균한 초과 검출률 = 위치 일치 검출 - 우연히 겹칠 확률 (608x224)

출력 (reports/checkpoint_diag/): contrasts.csv, contrasts_by_run.csv, epoch_curves.csv, by_size.csv, verdict.txt

사용 예:
    python src/diag_analysis.py                          # seed 101~110이 모두 끝났을 때만 실행된다
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RUNS = [f'diag_a_s{s}' for s in range(101, 111)]
T0, SPLITS, EPOCHS = 79, 200, np.arange(1, 31)
LATE, MIDDLE, WINDOW = slice(20, 30), slice(10, 20), slice(10, 30)      # 21~30, 11~20, 11~30 epoch
FP_LIMIT = 5 / 282              # 고르는 쪽 새 정상 사진의 과검률 상한
MIN_GAIN, NI, FP_ADD, RELIABLE, HALVED, BN_TOL = .05, -.03, .01, .5, 8, .02
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179,
        13: 2.160, 14: 2.145, 15: 2.131}
SIZE_BINS, SIZE_NAMES = [0, 0.05, 0.1, 0.5, 1, 100], ['<=0.05%', '0.05-0.1%', '0.1-0.5%', '0.5-1%', '>1%']


def ci(x):
    """학습을 표본으로 한 평균과 95% t 구간"""
    x = np.asarray(x, float)
    half = T975[len(x) - 1] * x.std(ddof=1) / np.sqrt(len(x))
    return x.mean(), x.mean() - half, x.mean() + half


def verdict(x):
    """세 가지로 읽는다. 지지되지 않은 것과 효과가 없는 것을 구분한다."""
    m, lo, hi = ci(x)
    return '지지' if lo > 0 and m >= MIN_GAIN else '5%p 이상의 이득은 없음' if hi < MIN_GAIN else '판단 보류'


def runs_needed(x, shrink=0.75, widen=1.15, power=0.8, reps=20000):
    """B단계에서 95% 구간이 0보다 클 확률이 80%인 학습 횟수 (10~16, 넘으면 0).
    고른 후보의 이득은 부풀려지기 쉬워 0.75배로, 한 번만 나누는 B의 편차는 모의실험에서처럼 1.15배로 잡는다"""
    d, sd, rng = np.mean(x) * shrink, np.std(x, ddof=1) * widen, np.random.default_rng(0)
    for n in range(10, 17):
        t = (rng.standard_normal(reps) + d / (sd / np.sqrt(n))) / np.sqrt(rng.chisquare(n - 1, reps) / (n - 1))
        if (t > T975[n - 1]).mean() >= power:
            return n
    return 0


def by_battery(x, bat):
    """마지막 축(사진)을 배터리 평균으로. (값, 배터리 번호)"""
    ids = np.unique(bat)
    return np.stack([x[..., bat == b].mean(-1) for b in ids], -1), ids


def load(root, run):
    p = pd.read_csv(root / run / 'photos.csv')
    out = {}
    for kind, epochs in (('raw', EPOCHS), ('ema', EPOCHS), ('rawbn', EPOCHS[LATE]), ('emabn', (10, 20, 30))):
        z = [np.load(root / run / 'photo' / f'{kind}_e{e:02d}.npz') for e in epochs]
        out[kind] = {k: np.stack([a[k] for a in z]) for k in z[0].files}
    z = [np.load(root / run / 'label_roi' / f'e{e:02d}.npz') for e in EPOCHS]
    return p, out, {k: np.stack([a[k] for a in z]) for k in ('raw', 'ema')}


def splits(strata, n, seed=42):
    """strata: {이름: 배터리 번호들}. 층마다 절반씩 무작위로 나눈 고르는 쪽 배터리 집합 n개"""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        s = set()
        for ids in strata.values():
            k = len(ids) // 2 + (len(ids) % 2) * (i % 2)
            s |= set(rng.permutation(ids)[:k].tolist())
        out.append(s)
    return out


def analyse_run(p, d, label_roi, halves):
    bat, small = p['battery_id'].to_numpy(), p['small'].to_numpy()
    clean = (p['source'] == 'aihub_vs_normal').to_numpy()
    main = (p['source'] != 'diag_extra').to_numpy()
    ex = {k: by_battery(v['map_hit'][:, small] - v['chance'][:, small], bat[small]) for k, v in d.items()}
    ids = ex['raw'][1]
    ex = {k: v[0] for k, v in ex.items()}
    fp = {k: (v['score'][:, clean] >= T0) for k, v in d.items()}
    rec, rel = [], []
    for s in halves:
        a = np.isin(ids, list(s))
        ca, da = np.isin(bat[clean], list(s)), np.isin(bat[main], list(s))
        r = {}
        for k in ('raw', 'ema'):
            tp, fpx, fn = label_roi[k][:, da].sum(1).T
            by_dice = int((2 * tp / (2 * tp + fpx + fn + 1e-8)).argmax())
            rate = fp[k][:, ca].mean(1)
            score = ex[k][:, a].mean(1)
            by_small = int(np.where(rate <= max(FP_LIMIT, rate.min()), score, -np.inf).argmax())
            y, f = ex[k][:, ~a].mean(1), fp[k][:, ~ca].mean(1)
            r |= {f'{k}_dice': y[by_dice], f'{k}_small': y[by_small], f'{k}_last': y[-1], f'{k}_mean': y[WINDOW].mean(),
                  f'fp_{k}_dice': f[by_dice], f'fp_{k}_small': f[by_small], f'fp_{k}_last': f[-1],
                  f'epoch_{k}_dice': by_dice + 1, f'epoch_{k}_small': by_small + 1}
        rec.append(r)
        u, v = ex['raw'][WINDOW][:, a].mean(1), ex['raw'][WINDOW][:, ~a].mean(1)
        if u.std() > 0 and v.std() > 0:
            rel.append(np.corrcoef(u, v)[0, 1])
    m = pd.DataFrame(rec).mean().to_dict()
    rr = float(np.mean(rel)) if rel else 0.0
    curve = {k: v.mean(1) for k, v in ex.items()}
    step = lambda c: np.abs(np.diff(c)).mean()
    hit = lambda k: by_battery((d[k]['located'][:, small] >= T0).astype(float), bat[small])[0].mean(1)
    fpr = {k: v.mean(1) for k, v in fp.items()}
    m |= {'reliability': 2 * rr / (1 + rr) if rr > 0 else 0.0,
          'step_raw': step(curve['raw'][WINDOW]), 'step_ema': step(curve['ema'][WINDOW]),
          'step_raw_middle': step(curve['raw'][MIDDLE]), 'step_raw_late': step(curve['raw'][LATE]), 'step_rawbn_late': step(curve['rawbn']),
          'late_raw': curve['raw'][LATE].mean(), 'late_ema': curve['ema'][LATE].mean(), 'middle_raw': curve['raw'][MIDDLE].mean(),
          'fp_late_raw': fpr['raw'][LATE].mean(), 'fp_late_ema': fpr['ema'][LATE].mean(),
          'bn_gap': float(np.abs(hit('emabn') - hit('ema')[[9, 19, 29]]).mean())}
    return m, curve, fpr


def size_table(p, d, run):
    ratio, rows = p['defect_ratio_pct'], []
    group = pd.cut(ratio, SIZE_BINS, labels=SIZE_NAMES)
    for k in ('raw', 'ema'):
        for name in SIZE_NAMES:
            q = ((ratio > 0) & (group == name)).to_numpy()
            tp, fp, fn = (d[k][c][:, q].sum(1) for c in ('tp', 'fp', 'fn'))
            loc, hit = d[k]['located'][:, q] >= T0, d[k]['score'][:, q] >= T0
            rows += [{'run': run, 'kind': k, 'size': name, 'photos': int(q.sum()), 'epoch': e, 'dice': 2 * tp[i] / max(2 * tp[i] + fp[i] + fn[i], 1),
                      'recall': tp[i] / max(tp[i] + fn[i], 1), 'located': loc[i].mean(), 'flagged_elsewhere': (hit[i] & ~loc[i]).mean(),
                      'far_px_median': float(np.median(d[k]['far_px'][i, q]))} for i, e in enumerate(EPOCHS)]
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=str(ROOT / 'reports'))
    ap.add_argument('--out', default=str(ROOT / 'reports/checkpoint_diag'))
    ap.add_argument('--runs', nargs='+', default=RUNS)
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    missing = [f'{r}/{k}_e{e:02d}' for r in a.runs for k, es in (('raw', EPOCHS), ('ema', EPOCHS), ('rawbn', EPOCHS[LATE]), ('emabn', (10, 20, 30)))
               for e in es if not (root / r / 'photo' / f'{k}_e{e:02d}.npz').exists()]
    if missing:
        raise SystemExit(f'중단: 평가가 끝나지 않았다 ({len(missing)}개, 예: {missing[:3]}). 일부 결과만 보고 판단하지 않는다')

    rows, curves, sizes, halves = [], [], [], None
    for run in a.runs:
        p, d, lr = load(root, run)
        if halves is None:
            clean = set(p.loc[p['source'] == 'aihub_vs_normal', 'battery_id'])
            small = set(p.loc[p['small'], 'battery_id'])
            strata = {'small': sorted(small), 'clean': sorted(clean), 'other': sorted(set(p['battery_id']) - small - clean)}
            halves = splits(strata, SPLITS)
        m, curve, fpr = analyse_run(p, d, lr, halves)
        rows.append({'run': run, **m})
        curves += [{'run': run, 'kind': k, 'epoch': e, 'excess': curve[k][i], 'clean_fp_rate': fpr[k][i]}
                   for k in ('raw', 'ema') for i, e in enumerate(EPOCHS)]
        sizes += size_table(p, d, run)
    r = pd.DataFrame(rows)
    r['step_ratio'] = r['step_ema'] / r['step_raw']
    c = {'선택 이득 (원래 가중치): 미세 지표 - Dice': r['raw_small'] - r['raw_dice'],
         '선택 이득 (EMA 가중치): 미세 지표 - Dice': r['ema_small'] - r['ema_dice'],
         'EMA 이득 (Dice로 선택)': r['ema_dice'] - r['raw_dice'],
         'EMA 이득 (미세 지표로 선택)': r['ema_small'] - r['raw_small'],
         '상호작용: 선택 이득의 차이 (EMA - 원래)': (r['ema_small'] - r['ema_dice']) - (r['raw_small'] - r['raw_dice']),
         '후보 1: 원래 가중치 + 미세 지표 - 기존 방식': r['raw_small'] - r['raw_dice'],
         '후보 2: EMA 마지막 epoch - 기존 방식': r['ema_last'] - r['raw_dice'],
         '후보 3: EMA + 미세 지표 - 기존 방식': r['ema_small'] - r['raw_dice'],
         'Dice 선택 - 11~30 epoch 평균 (원래)': r['raw_dice'] - r['raw_mean'],
         'Dice 선택 - 마지막 epoch (원래)': r['raw_dice'] - r['raw_last'],
         'EMA - 원래 (21~30 epoch 평균)': r['late_ema'] - r['late_raw'],
         '이웃 epoch 변화: 21~30 - 11~20 (원래)': r['step_raw_late'] - r['step_raw_middle'],
         '수준: 21~30 - 11~20 epoch 평균 (원래)': r['late_raw'] - r['middle_raw'],
         '이웃 epoch 변화: BN 재계산 - 원래 (21~30)': r['step_rawbn_late'] - r['step_raw_late'],
         '새 정상 과검률: 미세 지표 - Dice (원래)': r['fp_raw_small'] - r['fp_raw_dice'],
         '새 정상 과검률: 미세 지표 - Dice (EMA)': r['fp_ema_small'] - r['fp_ema_dice'],
         '새 정상 과검률: EMA - 원래 (21~30)': r['fp_late_ema'] - r['fp_late_raw'],
         '새 정상 과검률: 후보 2 - 기존 방식': r['fp_ema_last'] - r['fp_raw_dice'],
         '새 정상 과검률: 후보 3 - 기존 방식': r['fp_ema_small'] - r['fp_raw_dice']}
    t = pd.DataFrame([{'contrast': k, **dict(zip(('mean', 'lo', 'hi'), ci(v))), 'run_sd': v.std(ddof=1), 'positive_runs': int((v > 0).sum())}
                      for k, v in c.items()])
    r.to_csv(out / 'contrasts_by_run.csv', index=False)
    t.to_csv(out / 'contrasts.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(curves).to_csv(out / 'epoch_curves.csv', index=False)
    pd.DataFrame(sizes).to_csv(out / 'by_size.csv', index=False)

    k = list(c)
    ok = r['reliability'].mean() >= RELIABLE
    h1, h1e = verdict(c[k[0]]), verdict(c[k[1]])
    fp1, fp1e, fp2 = (c[x].mean() <= FP_ADD for x in (k[14], k[15], k[16]))
    halved = int((r['step_ratio'] <= .5).sum())
    need = int(np.ceil(HALVED / 10 * len(r)))
    level = ci(c[k[10]])
    h2 = halved >= need and level[1] > NI
    lines = [f"측정 가능: 반분 신뢰도 {r['reliability'].mean():.2f} (기준 {RELIABLE} 이상) → {'통과' if ok else '미달, 아래 판정을 쓰지 않는다'}",
             f"EMA의 BN 처리: 재계산과의 검출률 차이 {r['bn_gap'].mean():.1%} (기준 {BN_TOL:.0%} 이하) → "
             + ('EMA로 평균한 BN 통계를 쓴다' if r['bn_gap'].mean() <= BN_TOL else 'EMA의 모든 epoch을 BN 재계산으로 다시 평가한 뒤 판정한다'),
             f"선택 지표의 이득, 원래 가중치: {h1}" + ('' if fp1 else ' (과검 조건 위반)'),
             f"선택 지표의 이득, EMA 가중치: {h1e}" + ('' if fp1e else ' (과검 조건 위반)'),
             f"EMA로 줄일 수 있는 흔들림: 절반 이하로 준 학습 {halved}/{len(r)} (기준 {need}), 수준 차이 하한 {level[1]:+.1%} (기준 {NI:+.0%} 초과) → "
             + ('지지' if h2 else '지지되지 않음') + ('' if fp2 else ' (과검 조건 위반)'),
             '참고: EMA에서 선택 이득이 줄어도 불안정성이 근본 원인이라고 쓰지 않는다. 상호작용의 구간과 함께 보고한다']
    s1, s1e, s2 = h1 == '지지' and fp1, h1e == '지지' and fp1e, h2 and fp2
    order = [x for x, y in ((k[7], s2 and s1e), (k[6], s2), (k[5], s1)) if y]      # 근거가 있는 후보만
    pick = next((x for x in order if ok and c[x].mean() >= MIN_GAIN), None)     # 기존 방식보다 5%p 이상 좋아야 한다
    if pick:
        n = runs_needed(c[pick])
        lines.append(f'B단계 후보: {pick.split(" - 기존")[0]} | 필요한 학습 ' + (f'{n}회' if n else '16회 초과. 진행 여부를 다시 정한다'))
    else:
        lines.append('B단계로 가지 않는다')
    (out / 'verdict.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    pd.set_option('display.width', 200, 'display.max_colwidth', 60)
    print(t.round(3).to_string(index=False), '\n')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()

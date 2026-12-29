"""B단계 분석: A단계에서 고른 방법과 기존 방식(raw + Dice) 비교
기준: docs/checkpoint_diag_prereg.md

epoch은 선택용 배터리로 고르고, 결과는 평가용 배터리로 계산
출력: reports/stage_b/{by_run.csv, summary.csv, verdict.txt}
"""

import json

import numpy as np
import pandas as pd

from diag_analysis import FP_ADD, MIN_GAIN, T0, by_battery, choose, ci, excess, judge
from stage_b_infer import ALL, ROOT, dice_epoch, load_split

OUT = ROOT / 'reports/stage_b'
MIN_RUNS = 10


def load_scores(run, kind, epochs, photos):
    """epoch별 사진 점수, 배터리별 검출률, 배터리별 겹침 비율"""
    small = photos['small'].to_numpy()
    battery = photos['battery_id'].to_numpy()[small]

    score, hit, touch = [], [], []
    for epoch in epochs:
        z = np.load(ROOT / 'reports' / run / 'photo' / f'{kind}_e{epoch:02d}.npz')
        rate, ids = by_battery(z['map_hit'][small], battery)
        assert (z['touch_batteries'] == ids).all()
        overlap = z['touch'] / z['touch_labels']

        score.append(z['score'])
        hit.append(rate)
        touch.append(np.stack([overlap[battery == b].mean(0) for b in ids]))
    return np.stack(score), np.stack(hit), np.stack(touch), ids


def evaluate(run, kind, epoch, photos, batteries):
    """주어진 배터리에서 가중치 하나의 결과"""
    score, hit, touch, ids = load_scores(run, kind, [epoch], photos)
    battery = photos['battery_id'].to_numpy()
    inside = np.isin(battery, list(batteries))
    clean = inside & (photos['source'] == 'aihub_vs_normal').to_numpy()
    original = inside & (photos['source'] != 'diag_extra').to_numpy()
    defect = (photos['defect_ratio_pct'] > 0).to_numpy()

    result = {'epoch': epoch,
              'excess': excess(hit, touch, np.isin(ids, list(batteries)))[0],
              'clean_fp': (score[0, clean] >= T0).mean()}
    judged, _, _ = judge(score[:, original], battery[original], defect[original])
    for name, x in judged.items():
        result[name] = int(x[0].sum())
    return result


def choose_epoch(run, method, ema_bn, photos, select):
    """(가중치 종류, epoch, 과검 제한에 막혔는지)"""
    if method == 'raw_small':
        kind, folder, key = 'raw', 'label_roi', 'raw'
    elif ema_bn:
        kind, folder, key = 'emabn', 'label_roi_emabn', 'ema'
    else:
        kind, folder, key = 'ema', 'label_roi', 'ema'
    if method == 'ema_last':
        return kind, 30, False

    score, hit, touch, ids = load_scores(run, kind, ALL, photos)
    clean = ((photos['source'] == 'aihub_vs_normal') & photos['battery_id'].isin(select)).to_numpy()
    fp_rate = (score[:, clean] >= T0).mean(1)
    gain = excess(hit, touch, np.isin(ids, list(select)))
    by_dice = dice_epoch(run, folder, key) - 1
    index, blocked = choose(gain, fp_rate, by_dice)
    return kind, index + 1, blocked


def analyse(runs, method, ema_bn):
    select, held = load_split()
    rows = []
    for run in runs:
        photos = pd.read_csv(ROOT / 'reports' / run / 'photos.csv')
        base = evaluate(run, 'raw', dice_epoch(run, 'label_roi', 'raw'), photos, held)
        kind, epoch, blocked = choose_epoch(run, method, ema_bn, photos, select)
        new = evaluate(run, kind, epoch, photos, held)

        row = {'run': run, 'kind': kind, 'blocked': blocked}
        for name in base:
            row[f'base_{name}'] = base[name]
            row[f'new_{name}'] = new[name]
        rows.append(row)
    return pd.DataFrame(rows)


def summarize(table):
    rows = []
    for name in ['excess', 'clean_fp', 'A_miss', 'A_over', 'D_miss', 'D_over', 'D_review']:
        diff = table[f'new_{name}'] - table[f'base_{name}']
        mean, low, high = ci(diff)
        rows.append({'metric': name, 'base': table[f'base_{name}'].mean(), 'new': table[f'new_{name}'].mean(),
                     'diff': mean, 'low': low, 'high': high, 'runs_up': int((diff > 0).sum())})
    return pd.DataFrame(rows).set_index('metric')


def write_verdict(plan, table):
    n = len(table)
    lines = [f"방법: {plan['candidate']}", f"학습: 계획 {plan['runs']}회, 완료 {n}회"]
    if n < 2:
        lines.append('판정하지 않음: 완료한 학습이 2회보다 적다')
        return lines

    s = summarize(table)
    s.to_csv(OUT / 'summary.csv')
    gain, fp, miss = s.loc['excess'], s.loc['clean_fp'], s.loc['D_miss']
    checks = {f"초과 검출률 {gain['diff']:+.1%} (95% 구간 {gain['low']:+.1%} ~ {gain['high']:+.1%}), 5%p 이상이고 하한이 0 초과":
                  gain['diff'] >= MIN_GAIN and gain['low'] > 0,
              f"새 정상 과검률 {fp['diff']:+.1%}, 증가 1%p 이하": fp['diff'] <= FP_ADD,
              f"D 방식 미검 배터리 평균 {miss['diff']:+.1f}개, 늘지 않음": miss['diff'] <= 0}
    for text, ok in checks.items():
        lines.append(('O ' if ok else 'X ') + text)
    lines.append(f"참고: 초과 검출률이 오른 학습 {int(gain['runs_up'])}/{n}, 과검 제한에 막힌 학습 {int(table['blocked'].sum())}/{n}")

    if n < MIN_RUNS:
        lines.append(f'판정하지 않음: 완료 {n}회로 최소 {MIN_RUNS}회보다 적다')
    elif all(checks.values()):
        lines.append('B단계 통과')
    else:
        lines.append('B단계 통과하지 못함')
    if MIN_RUNS <= n < plan['runs']:
        lines.append('계획보다 횟수가 적어 검정력이 낮다')
    return lines


def main():
    plan = json.loads((OUT / 'plan.json').read_text(encoding='utf-8'))
    done = json.loads((OUT / 'done.json').read_text(encoding='utf-8'))
    table = analyse(done, plan['method'], plan['ema_bn'])
    table.to_csv(OUT / 'by_run.csv', index=False)
    text = '\n'.join(write_verdict(plan, table)) + '\n'
    (OUT / 'verdict.txt').write_text(text, encoding='utf-8')
    print(text)


if __name__ == '__main__':
    main()

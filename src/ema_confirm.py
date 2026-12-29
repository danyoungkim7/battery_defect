"""EMA 마지막 epoch의 이득을 새 seed로 다시 확인
기준: docs/ema_confirm_prereg.md

    python src/ema_confirm.py check
    python src/ema_confirm.py run --deadline "2026-12-30 13:00"
    python src/ema_confirm.py infer --run ema_confirm_s201
"""

import argparse
import json
import shutil
import sys
import time
import zipfile
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

import diag_infer
import stage_b_run as steps
from diag_analysis import EPOCHS, SPLITS, T0, T975, by_battery, ci, excess, judge, splits
from diag_train import dice

ROOT = diag_infer.ROOT
OUT = ROOT / 'reports/ema_confirm'
RUNS = [f'ema_confirm_s{seed}' for seed in range(201, 217)]
MIN_RUNS = 10
LAST = 30
FP_MARGIN = 0.01        # 새 정상 과검률 증가의 허용 한계
MISS_MARGIN = 0.015     # D 방식 미검률 증가의 허용 한계 (불량 배터리 약 0.5개)


def make_halves(photos):
    """A단계와 같은 방법, 같은 난수로 나눈 선택용 배터리 200개 조합"""
    clean = set(photos.loc[photos['source'] == 'aihub_vs_normal', 'battery_id'])
    small = set(photos.loc[photos['small'], 'battery_id'])
    other = set(photos['battery_id']) - small - clean
    return splits({'small': sorted(small), 'clean': sorted(clean), 'other': sorted(other)}, SPLITS)


def dice_choices(run, photos, halves):
    """(분할마다 Dice로 고른 epoch, Validation 전체 Dice로 고른 epoch)"""
    counts = [np.load(ROOT / 'reports' / run / 'label_roi' / f'e{e:02d}.npz')['raw'] for e in EPOCHS]
    battery = photos.loc[photos['source'] != 'diag_extra', 'battery_id'].to_numpy()
    assert len(battery) == len(counts[0])

    chosen = []
    for select in halves:
        use = np.isin(battery, list(select))
        chosen.append(int(np.argmax([dice(c[use]) for c in counts])) + 1)
    return chosen, int(np.argmax([dice(c) for c in counts])) + 1


def infer(run):
    """비교에 필요한 epoch만 추론"""
    photos = diag_infer.photo_table(ROOT / 'data/diag_extra')
    chosen, best = dice_choices(run, photos, make_halves(photos))
    diag_infer.KINDS = {'raw': sorted(set(chosen) | {best}), 'ema': [LAST]}
    sys.argv = ['diag_infer.py', '--runs', run]
    diag_infer.main()


def load_weight(run, kind, epoch, photos):
    """가중치 하나의 사진 점수와 배터리별 검출, 배터리 판정"""
    z = np.load(ROOT / 'reports' / run / 'photo' / f'{kind}_e{epoch:02d}.npz')
    small = photos['small'].to_numpy()
    battery = photos['battery_id'].to_numpy()
    original = (photos['source'] != 'diag_extra').to_numpy()
    defect = (photos['defect_ratio_pct'] > 0).to_numpy()

    hit, ids = by_battery(z['map_hit'][None, small], battery[small])
    assert (z['touch_batteries'] == ids).all()
    overlap = z['touch'] / z['touch_labels']
    touch = np.stack([overlap[battery[small] == b].mean(0) for b in ids])[None]
    judged, judged_ids, bad = judge(z['score'][None, original], battery[original], defect[original])
    return {'score': z['score'], 'hit': hit, 'touch': touch, 'ids': ids,
            'missed': int((z['located'][small] < T0).sum()),
            'judged': judged, 'judged_ids': judged_ids, 'bad': bad}


def evaluate(weight, photos, select):
    """선택에 쓰지 않은 배터리에서의 결과"""
    clean = (photos['source'] == 'aihub_vs_normal').to_numpy() & ~photos['battery_id'].isin(select).to_numpy()
    held = ~np.isin(weight['judged_ids'], list(select))
    bad = weight['bad']
    return {'excess': excess(weight['hit'], weight['touch'], ~np.isin(weight['ids'], list(select)))[0],
            'clean_fp': (weight['score'][clean] >= T0).mean(),
            'D_miss': weight['judged']['D_miss'][0, held & bad].mean(),
            'D_over': weight['judged']['D_over'][0, held & ~bad].mean()}


def analyse_run(run):
    photos = pd.read_csv(ROOT / 'reports' / run / 'photos.csv')
    halves = make_halves(photos)
    chosen, best = dice_choices(run, photos, halves)
    raw = {e: load_weight(run, 'raw', e, photos) for e in set(chosen) | {best}}
    ema = load_weight(run, 'ema', LAST, photos)

    base = pd.DataFrame([evaluate(raw[e], photos, s) for e, s in zip(chosen, halves)]).mean()
    new = pd.DataFrame([evaluate(ema, photos, s) for s in halves]).mean()
    row = {'run': run, 'best_epoch': best, 'base_missed': raw[best]['missed'], 'new_missed': ema['missed']}
    for name in base.index:
        row[f'base_{name}'] = base[name]
        row[f'new_{name}'] = new[name]
    return row


def spread_ratio(base, new):
    """표준편차의 비(new / base)와 95% 구간. 같은 학습끼리 짝지은 Pitman-Morgan 방법"""
    n = len(base)
    ratio = np.var(new, ddof=1) / np.var(base, ddof=1)
    r = np.corrcoef(base, new)[0, 1]
    k = 1 + 2 * (1 - r ** 2) * T975[n - 2] ** 2 / (n - 2)
    width = np.sqrt(k ** 2 - 1)
    return np.sqrt(ratio), np.sqrt(ratio * (k - width)), np.sqrt(ratio * (k + width))


def judge_result(table):
    n = len(table)
    lines = [f'완료한 학습 {n}/{len(RUNS)}회']
    if n < 4:
        return lines + ['판정하지 않음: 학습 수 부족'], None

    rows = []
    for name in ['excess', 'clean_fp', 'D_miss', 'D_over', 'missed']:
        diff = table[f'new_{name}'] - table[f'base_{name}']
        mean, low, high = ci(diff)
        rows.append({'metric': name, 'base': table[f'base_{name}'].mean(), 'new': table[f'new_{name}'].mean(),
                     'diff': mean, 'low': low, 'high': high, 'runs_up': int((diff > 0).sum())})
    s = pd.DataFrame(rows).set_index('metric')
    ratio, low, high = spread_ratio(table['base_missed'], table['new_missed'])

    gain, fp, miss = s.loc['excess'], s.loc['clean_fp'], s.loc['D_miss']
    checks = [(gain['low'] > 0, f"검출률 {gain['diff']:+.1%} ({gain['low']:+.1%} ~ {gain['high']:+.1%}), 하한이 0 초과"),
              (fp['high'] <= FP_MARGIN, f"새 정상 과검률 {fp['diff']:+.1%} ({fp['low']:+.1%} ~ {fp['high']:+.1%}), 상한이 +1%p 이하"),
              (miss['high'] <= MISS_MARGIN, f"D 방식 미검률 {miss['diff']:+.1%} ({miss['low']:+.1%} ~ {miss['high']:+.1%}), 상한이 +1.5%p 이하")]
    lines += [('O ' if ok else 'X ') + text for ok, text in checks]
    lines.append(f"{'O' if high < 1 else 'X'} seed에 따른 표준편차의 비 {ratio:.2f} ({low:.2f} ~ {high:.2f}), 상한이 1 미만 (따로 판정)")
    if n < MIN_RUNS:
        lines.append(f'판정하지 않음: {MIN_RUNS}회 미만')
    else:
        lines.append('이득 재현: ' + ('확인됨' if all(ok for ok, _ in checks) else '확인되지 않음'))
        lines.append('seed 편차 감소: ' + ('확인됨' if high < 1 else '확인되지 않음'))
    return lines, s


def analyse(runs):
    table = pd.DataFrame([analyse_run(run) for run in runs])
    table.to_csv(OUT / 'by_run.csv', index=False)
    lines, summary = judge_result(table)
    if summary is not None:
        summary.to_csv(OUT / 'summary.csv')
    (OUT / 'verdict.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return table, lines


def collect_weights(table):
    folder = ROOT / 'ema_confirm_weights'
    for row in table.itertuples():
        (folder / row.run).mkdir(parents=True, exist_ok=True)
        for name in [f'raw_e{row.best_epoch:02d}.pth', f'ema_e{LAST}.pth']:
            shutil.copyfile(ROOT / 'checkpoints' / row.run / name, folder / row.run / name)
        shutil.copyfile(ROOT / 'checkpoints' / row.run / 'config.yaml', folder / row.run / 'config.yaml')


def make_zip(runs):
    path = ROOT / 'ema_confirm.zip'
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as z:
        for folder in ['ema_confirm', *runs]:
            for f in sorted((ROOT / 'reports' / folder).rglob('*')):
                if f.is_file():
                    z.write(f, f.relative_to(ROOT / 'reports'))
    return path


def run_all(deadline):
    OUT.mkdir(parents=True, exist_ok=True)
    steps.OUT = OUT     # 로그 위치
    steps.keep_awake()
    done, minutes = [], 45
    for run in RUNS:
        finish = datetime.now() + timedelta(minutes=minutes)
        if finish > deadline:
            steps.log(f'예상 종료 {finish:%H:%M}이 마감을 넘어 새 학습을 시작하지 않음')
            break
        if not steps.trained(run) and shutil.disk_usage(ROOT).free / 1e9 < steps.RUN_GB:
            steps.log('디스크가 부족해 새 학습을 시작하지 않음')
            break
        began = time.time()
        try:
            steps.train(run)
            steps.run('src/ema_confirm.py', 'infer', '--run', run)
        except RuntimeError as e:
            steps.log(f'{e}. 완료한 학습까지만 분석')
            break
        done.append(run)
        minutes = max(minutes, (time.time() - began) / 60)
        steps.log(f'{len(done)}/{len(RUNS)}회 완료')

    (OUT / 'done.json').write_text(json.dumps(done), encoding='utf-8')
    if done:
        table, lines = analyse(done)
        steps.log('\n' + '\n'.join(lines))
        collect_weights(table)
        steps.log(f'결과 파일: {make_zip(done)}')
    steps.log('모두 끝남')


def check():
    photos = diag_infer.photo_table(ROOT / 'data/diag_extra')
    free = shutil.disk_usage(ROOT).free / 1e9
    print(f"사진 {len(photos)}장, 미세 결함 {photos['small'].sum()}장, 분할 {len(make_halves(photos))}개")
    print(f'이미 끝난 학습 {sum(steps.trained(r) for r in RUNS)}/{len(RUNS)}회')
    print(f"디스크 {free:.0f}GB 남음, 약 105GB 필요 → {'OK' if free > 105 else '부족'}")
    print(f'PC 시각 {datetime.now():%Y-%m-%d %H:%M}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('command', choices=['check', 'run', 'infer'])
    ap.add_argument('--run')
    ap.add_argument('--deadline', default='2026-12-30 13:00')
    a = ap.parse_args()
    if a.command == 'check':
        check()
    elif a.command == 'infer':
        infer(a.run)
    else:
        run_all(datetime.strptime(a.deadline, '%Y-%m-%d %H:%M'))


if __name__ == '__main__':
    main()

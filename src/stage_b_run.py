"""A단계가 끝나면 고정한 기준으로 B단계까지 이어서 실행
기준: docs/checkpoint_diag_prereg.md (수정 2)

    python src/stage_b_run.py --check
    python src/stage_b_run.py --deadline "2026-12-30 13:00"
"""

import argparse
import ctypes
import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from diag_analysis import runs_needed

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'reports/stage_b'
STATUS = ROOT / 'reports/checkpoint_diag/status.json'
CONFIG = 'configs/exp08_smp_r34_v2_aug_608.yaml'
A_RUNS = [f'diag_a_s{s}' for s in range(101, 111)]
METHODS = {'후보 1': 'raw_small', '후보 2': 'ema_last', '후보 3': 'ema_small'}
MAX_RUNS = 16
IDLE_MINUTES = 30
RUN_GB = 8


def log(text):
    line = f'[{datetime.now():%m-%d %H:%M}] {text}'
    print(line, flush=True)
    with open(OUT / 'log.txt', 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def run(*args, tries=3):
    """실패하면 다시 실행. 학습과 추론은 끊긴 곳부터 이어짐"""
    env = {**os.environ, 'PYTHONIOENCODING': 'utf-8'}
    for i in range(tries):
        log(' '.join(args))
        with open(OUT / 'output.txt', 'a', encoding='utf-8') as f:
            code = subprocess.run([sys.executable, '-u', *args], cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
        if code == 0:
            return
        log(f'실패 (exit {code}), {i + 1}/{tries}')
        time.sleep(60)
    raise RuntimeError(f'{args[0]} 반복 실패. reports/stage_b/output.txt 확인')


def keep_awake():
    # 실행 중에만 Windows 절전을 막음
    if os.name == 'nt':
        ctypes.windll.kernel32.SetThreadExecutionState(0x80000001)


def a_status():
    try:
        return json.loads(STATUS.read_text(encoding='utf-8'))['status']
    except (FileNotFoundError, ValueError):
        return None


def last_change():
    files = list((ROOT / 'reports/checkpoint_diag').glob('*'))
    for name in A_RUNS:
        files += (ROOT / 'checkpoints' / name).glob('*')
        files += (ROOT / 'reports' / name).rglob('*')
    times = []
    for f in files:
        try:
            times.append(f.stat().st_mtime)
        except FileNotFoundError:
            pass
    return max(times, default=0)


def trained(name):
    history = ROOT / 'reports' / name / 'history.csv'
    last = ROOT / 'checkpoints' / name / 'ema_e30.pth'
    return last.exists() and history.exists() and len(pd.read_csv(history)) == 30


def train(name):
    if not trained(name):
        run('src/diag_train.py', '--config', CONFIG, '--seed', name.split('_s')[1], '--name', name)


def finish_a():
    """노트북 19가 멈췄을 때 남은 A단계를 이어서 실행"""
    for name in A_RUNS:
        train(name)
    run('src/diag_infer.py', '--runs', *A_RUNS)
    run('src/diag_analysis.py')
    if a_status() == 'needs_bn_reeval':
        run('src/diag_infer.py', '--runs', *A_RUNS, '--ema-bn-all')
        run('src/diag_analysis.py')


def wait_for_a(minute=60):
    log('A단계가 끝나기를 기다림')
    idle, before = 0, last_change()
    while a_status() != 'final':
        time.sleep(minute)
        now = last_change()
        idle = idle + 1 if now == before else 0
        before = now
        if idle >= IDLE_MINUTES:
            log(f'{IDLE_MINUTES}분 동안 새 파일이 없어 A단계를 이어서 실행')
            finish_a()
            break
    if a_status() != 'final':
        raise SystemExit('중단: A단계가 확정되지 않음')
    log('A단계 완료')


def make_plan():
    """A단계 결과로 방법과 학습 횟수를 정함. 후보가 없으면 method가 None"""
    path = OUT / 'plan.json'
    if path.exists():
        return json.loads(path.read_text(encoding='utf-8'))

    status = json.loads(STATUS.read_text(encoding='utf-8'))
    plan = {'candidate': status['candidate'], 'method': None, 'ema_bn': status['ema_bn'] == 'recomputed', 'runs': 0}
    if status['candidate']:
        plan['method'] = METHODS[status['candidate'].split(':')[0]]
        table = pd.read_csv(ROOT / 'reports/checkpoint_diag/contrasts_by_run.csv')
        needed = runs_needed(table[plan['method']] - table['raw_dice'])
        plan['needed'] = needed
        plan['runs'] = needed or MAX_RUNS     # 16회로 부족해도 16회까지 실행
    path.write_text(json.dumps(plan, ensure_ascii=False, indent=1), encoding='utf-8')
    return plan


def first_estimate(plan):
    """첫 학습 1회의 예상 시간(분). A단계 학습 시간 + 가중치당 35초"""
    seconds = [pd.read_csv(ROOT / 'reports' / name / 'history.csv')['time_sec'].sum() for name in A_RUNS]
    weights = 2 if plan['method'] == 'ema_last' else 31
    return sum(seconds) / len(seconds) / 60 + weights * 35 / 60 + 5


def run_b(plan, deadline):
    done, minutes = [], first_estimate(plan)
    for seed in range(201, 201 + plan['runs']):
        name = f'diag_b_s{seed}'
        finish = datetime.now() + timedelta(minutes=minutes)
        if finish > deadline:
            log(f'예상 종료 {finish:%H:%M}이 마감 {deadline:%H:%M}을 넘어 새 학습을 시작하지 않음')
            break
        if not trained(name) and shutil.disk_usage(ROOT).free / 1e9 < RUN_GB:
            log('디스크가 부족해 새 학습을 시작하지 않음')
            break

        began = time.time()
        extra = ['--ema-bn'] if plan['ema_bn'] else []
        try:
            train(name)
            run('src/stage_b_infer.py', '--run', name, '--method', plan['method'], *extra)
        except RuntimeError as e:
            log(f'{e}. 완료한 학습까지만 분석')
            break
        done.append(name)
        minutes = max(minutes, (time.time() - began) / 60)
        log(f"B단계 {len(done)}/{plan['runs']}회 완료")
    (OUT / 'done.json').write_text(json.dumps(done), encoding='utf-8')
    return done


def make_zip():
    path = ROOT / 'stage_ab.zip'
    folders = ['checkpoint_diag', 'stage_b', 'diag_trial_s999']
    folders += sorted(p.name for p in (ROOT / 'reports').glob('diag_[ab]_s*'))
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as z:
        for folder in folders:
            for f in sorted((ROOT / 'reports' / folder).rglob('*')):
                if f.is_file():
                    z.write(f, f.relative_to(ROOT / 'reports'))
    log(f'결과 파일: {path} ({path.stat().st_size / 1e6:.0f}MB)')


def check():
    """대기를 시작하기 전 확인"""
    import stage_b_analysis  # noqa: F401
    import stage_b_export  # noqa: F401
    from diag_infer import photo_table
    from stage_b_infer import load_split

    photos = photo_table(ROOT / 'data/diag_extra')
    select, held = load_split()
    assert set(photos['battery_id']) == select | held, '분할과 사진의 배터리가 다름'
    finished = sum(trained(name) for name in A_RUNS)
    free = shutil.disk_usage(ROOT).free / 1e9
    need = (len(A_RUNS) - finished + MAX_RUNS) * 6 + 10
    print(f'배터리: 선택용 {len(select)}개, 평가용 {len(held)}개')
    print(f'A단계 학습 {finished}/10회 완료, 새 파일 {(time.time() - last_change()) / 60:.0f}분 전')
    print(f"디스크: {free:.0f}GB 남음, 최대 {need}GB 필요 → {'OK' if free > need else '부족'}")
    print(f'PC 시각: {datetime.now():%Y-%m-%d %H:%M}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--deadline', default='2026-12-30 13:00')
    ap.add_argument('--check', action='store_true')
    a = ap.parse_args()
    if a.check:
        check()
        return

    OUT.mkdir(parents=True, exist_ok=True)
    keep_awake()
    wait_for_a()
    plan = make_plan()
    if plan['method'] is None:
        log('기준을 넘은 방법이 없어 B단계를 하지 않음')
    else:
        log(f"B단계: {plan['candidate']}, {plan['runs']}회")
        if run_b(plan, datetime.strptime(a.deadline, '%Y-%m-%d %H:%M')):
            run('src/stage_b_analysis.py')
            run('src/stage_b_export.py')
            log((OUT / 'verdict.txt').read_text(encoding='utf-8'))
    make_zip()
    log('모두 끝남')


if __name__ == '__main__':
    main()

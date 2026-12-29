"""새 seed 학습을 기존 B단계 방식(고정 분할, 5%p 기준)으로 추가 평가
기준: docs/stage_b_extra_prereg.md

ema_confirm.py가 끝날 때까지 기다린 뒤, 빠진 epoch만 추론해 stage_b_analysis.py의 판정을 그대로 적용

    python src/stage_b_extra.py
"""

import json
import shutil
import time
import zipfile

import stage_b_analysis as stage_b
import stage_b_run as steps

ROOT = stage_b.ROOT
OUT = ROOT / 'reports/stage_b_extra'
PLAN = {'candidate': 'EMA 마지막 epoch - 기존 방식', 'method': 'ema_last', 'ema_bn': False, 'runs': 16}


def finished():
    # 결과 파일까지 만든 뒤에 시작해야 GPU와 파일이 겹치지 않음
    log = ROOT / 'reports/ema_confirm/log.txt'
    return log.exists() and '모두 끝남' in log.read_text(encoding='utf-8')


def make_zip(runs):
    path = ROOT / 'stage_b_extra.zip'
    with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as z:
        for folder in ['stage_b_extra', 'ema_confirm', *runs]:
            for f in sorted((ROOT / 'reports' / folder).rglob('*')):
                if f.is_file():
                    z.write(f, f.relative_to(ROOT / 'reports'))
    return path


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    steps.OUT = stage_b.OUT = OUT
    steps.keep_awake()
    steps.log('재현 실험이 끝나기를 기다림')
    while not finished():
        time.sleep(60)

    runs = json.loads((ROOT / 'reports/ema_confirm/done.json').read_text(encoding='utf-8'))
    if not runs:
        steps.log('완료한 학습이 없음')
        return
    for run in runs:
        steps.run('src/stage_b_infer.py', '--run', run, '--method', PLAN['method'])

    table = stage_b.analyse(runs, PLAN['method'], PLAN['ema_bn'])
    table.to_csv(OUT / 'by_run.csv', index=False)
    lines = stage_b.write_verdict(PLAN, table)
    (OUT / 'verdict.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    steps.log('\n' + '\n'.join(lines))

    for row in table.itertuples():
        name = f'raw_e{row.base_epoch:02d}.pth'
        target = ROOT / 'ema_confirm_weights' / row.run / name
        if not target.exists():
            shutil.copyfile(ROOT / 'checkpoints' / row.run / name, target)

    steps.log(f'결과 파일: {make_zip(runs)}')
    steps.log('추가 평가 끝남')


if __name__ == '__main__':
    main()

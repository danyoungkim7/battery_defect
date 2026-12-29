"""B단계 추론: 비교에 필요한 epoch만 골라 diag_infer.py로 평가

    python src/stage_b_infer.py --run diag_b_s201 --method ema_small
"""

import argparse
import json
import sys

import numpy as np
import pandas as pd

import diag_infer
from diag_train import dice

ROOT = diag_infer.ROOT
ALL = range(1, 31)


def load_split():
    split = json.loads((ROOT / 'configs/stage_b_split.json').read_text(encoding='utf-8'))
    select, evaluate = set(split['select']), set(split['eval'])
    assert not select & evaluate
    return select, evaluate


def dice_epoch(run, folder, key):
    """선택용 배터리의 Dice가 가장 높은 epoch"""
    select, _ = load_split()
    v = pd.read_csv(ROOT / 'data/processed/splits/validation_v2.csv', keep_default_na=False)
    use = v['battery_id'].astype(int).isin(select).to_numpy()

    scores = []
    for epoch in ALL:
        counts = np.load(ROOT / 'reports' / run / folder / f'e{epoch:02d}.npz')[key]
        assert len(counts) == len(v)
        scores.append(dice(counts[use]))
    return int(np.argmax(scores)) + 1


def needed_epochs(run, method, ema_bn):
    """평가할 {종류: epoch 목록}"""
    base = dice_epoch(run, 'label_roi', 'raw')
    ema = 'emabn' if ema_bn else 'ema'
    if method == 'raw_small':
        return {'raw': ALL}
    if method == 'ema_last':
        return {'raw': [base], ema: [30]}
    if method == 'ema_small':
        return {'raw': [base], ema: ALL}
    raise ValueError(method)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', required=True)
    ap.add_argument('--method', required=True)
    ap.add_argument('--ema-bn', action='store_true')
    a = ap.parse_args()

    diag_infer.KINDS = needed_epochs(a.run, a.method, a.ema_bn)
    sys.argv = ['diag_infer.py', '--runs', a.run]
    diag_infer.main()


if __name__ == '__main__':
    main()

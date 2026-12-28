"""재학습 비교 코드 테스트: 미검 수준을 맞출 수 없는 모델을 비교에서 빼는지, 저장된 표와 같은 값이 나오는지"""

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/robust_training'


def test_unmatched_models_are_excluded():
    m = pd.read_csv(OUT / 'per_model.csv')
    m = m[m['rule'] == 'A_matched'].set_index(['training', 'seed'])
    missing = m['threshold'].isna()
    assert set(missing[missing].index) == {('base', 43), ('aug', 44)}
    assert m.loc[missing, ['miss', 'over', 'flip_normal', 'mean_miss_count', 'mean_over_count']].isna().all().all()
    d = pd.read_csv(OUT / 'aug_vs_base.csv')
    d = d[d['rule'] == 'A_matched']
    assert set(d['scope']) == {'all_seeds'} and (d['seeds'] == 1).all()


def test_seed_diffs_average_to_reported_diff():
    d = pd.read_csv(OUT / 'aug_vs_base.csv')
    d = d[d['rule'].isin(list('ABCD')) & d['metric'].isin(['miss', 'over', 'flip_normal', 'expected_loss'])]
    assert len(d) == 32
    for _, r in d.iterrows():
        assert np.isclose(np.mean(json.loads(r['seed_diffs'])), r['diff'], atol=0.02 if r['metric'] == 'expected_loss' else 1e-4)
        assert r['lo'] <= r['diff'] <= r['hi']

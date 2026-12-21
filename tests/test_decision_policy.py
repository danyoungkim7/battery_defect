"""3단 판정 정책 테스트.

1) 경계값: REVIEW는 [39.5, 158), NG는 158 이상 (src/recheck_policy.py의 three_way와 같은 경계)
2) 재현: 서버가 쓰는 decide()를 ROI 흔들기 점수(reports/recheck_policy/roi_jitter)에 그대로 적용하면
   docs/recheck_policy_results.md 5절 수치(미검 0.27, 과검 1.0, 재검률 1.8%)가 나와야 한다.
"""

import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from decision_policy import DecisionPolicy, load_policy  # noqa: E402

THREE = DecisionPolicy('three_way', 79.0, 2.0)
BINARY = DecisionPolicy('binary', 79.0)


def test_default_policy_is_three_way_from_config():
    p = load_policy()
    assert (p.name, p.threshold, p.k) == ('three_way', 79.0, 2.0)
    assert p.review_band == (39.5, 158.0)
    assert load_policy('binary').name == 'binary'
    with pytest.raises(ValueError):
        load_policy('nope')


@pytest.mark.parametrize('scores, expected', [
    ([0, 0, 0, 0, 0, 0], 'OK'),
    ([173, 0, 0, 0, 0, 0], 'OK'),          # 992번 유형: 한 장만 튀는 점수 → 기존 규칙은 과검
    ([500, 39.4], 'OK'),
    ([500, 39.5], 'REVIEW'),               # 하한 포함
    ([300, 68, 58], 'REVIEW'),
    ([500, 157.9], 'REVIEW'),
    ([500, 158], 'NG'),                    # 상한부터 NG
    ([19890, 19000, 300], 'NG'),
])
def test_three_way_boundaries(scores, expected):
    assert THREE.decide(scores)[0] == expected


def test_binary_matches_old_rule():
    assert BINARY.decide([78, 0])[0] == 'OK'
    assert BINARY.decide([79, 0])[0] == 'NG'
    assert BINARY.decide([0, 0], n_no_battery=1)[0] == 'NG'


def test_few_images_and_no_battery_never_auto_ok_when_suspicious():
    assert THREE.decide([300])[0] == 'REVIEW'      # 1장뿐이면 두 번째 점수가 없다 → 사람 확인
    assert THREE.decide([10])[0] == 'OK'
    assert THREE.decide([])[0] == 'REVIEW'
    assert THREE.decide([0, 0], n_no_battery=1)[0] == 'REVIEW'
    assert THREE.decide([400, 300], n_no_battery=1)[0] == 'NG'


def test_reproduces_roi_jitter_result():
    jit = pd.read_csv(ROOT / 'reports/recheck_policy/roi_jitter/roi_jitter_scores.csv')
    meta = pd.read_csv(ROOT / 'reports/exp08_smp_r34_v2_aug_608/final_validation_autoroi/image_results.csv')
    df = jit.merge(meta[['image_name', 'battery_group', 'is_normal']], on='image_name')
    assert df['battery_group'].nunique() == 114

    rounds = []
    for j, d in df.groupby('jitter'):
        miss = over = review = 0
        for _, g in d.groupby('battery_group'):
            decision = THREE.decide(g['largest_cc_050'].tolist())[0]
            defect = not g['is_normal'].all()
            miss += defect and decision == 'OK'
            over += (not defect) and decision == 'NG'
            review += decision == 'REVIEW'
        rounds.append((miss, over, review))
    r = pd.DataFrame(rounds, columns=['miss', 'over', 'review'])
    assert len(r) == 11
    # docs/recheck_policy_results.md 5절 / reports/recheck_policy/roi_jitter/summary.json "picked"
    assert r['miss'].mean() == pytest.approx(0.2727, abs=1e-3)
    assert r['over'].mean() == pytest.approx(1.0)
    assert r['review'].mean() / 114 == pytest.approx(0.01834, abs=1e-4)

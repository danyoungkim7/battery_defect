"""7단계 진단 코드 테스트: 저장된 ±3% 점수로 이미 아는 값이 나오는지, 좌표 맞추기가 정확한지"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

import flip_diagnosis_analysis as A  # noqa: E402


@pytest.fixture(scope='module')
def saved():
    jit = pd.read_csv(ROOT / 'reports/recheck_policy/roi_jitter/roi_jitter_scores.csv')
    meta = pd.read_csv(ROOT / 'reports/exp08_smp_r34_v2_aug_608/final_validation_autoroi/image_results.csv')
    df = jit.merge(meta[['image_name', 'battery_group', 'is_normal']], on='image_name')
    normal = df.groupby('battery_group')['is_normal'].all()
    return df, normal.index, normal.to_numpy()


def test_known_values_for_rule_a(saved):
    df, bats, normal = saved
    m = A.battery_matrix(df, 'largest_cc_050', 'max', bats)
    d = A.decide(m)
    same = (d == d[0]).all(axis=0)
    assert m.shape == (11, 114)
    assert (same[normal].sum(), same[~normal].sum()) == (32, 65)
    assert A.pair_rates(d)['OK-NG'][normal].mean() == pytest.approx(0.090, abs=5e-4)
    assert A.mean_miss(m, ~normal, 79) == pytest.approx(3 / 11)


def test_rule_d_matches_policy_result(saved):
    df, bats, normal = saved
    d = A.decide(A.battery_matrix(df, 'largest_cc_050', 'second', bats), k=2.0)
    assert (d[:, normal] == A.NG).sum(axis=1).mean() == pytest.approx(1.0)
    assert (d[:, ~normal] == A.OK).sum(axis=1).mean() == pytest.approx(3 / 11)


def test_matched_threshold_is_largest_allowed():
    scores = np.array([[100., 50., 10.], [80., 60., 0.]])
    defect = np.array([True, True, False])
    assert A.matched_threshold(scores, defect, 0) == 50
    assert A.matched_threshold(scores, defect, 0.5) == 60


def test_pair_rates_split_transitions():
    r = A.pair_rates(np.array([[A.OK], [A.NG], [A.REVIEW], [A.REVIEW]]))
    assert {k: v[0] * 6 for k, v in r.items()} == pytest.approx({'OK-NG': 1, 'OK-REVIEW': 2, 'NG-REVIEW': 2, 'both_REVIEW': 1})


def test_inputs_and_alignment():
    pytest.importorskip('torch')
    import flip_diagnosis_infer as I
    from PIL import Image

    # 기존 ±3% 실험과 같은 상자가 나온다
    jit = pd.read_csv(ROOT / 'reports/recheck_policy/roi_jitter/roi_jitter_scores.csv')
    for name, g in list(jit.groupby('image_name'))[:20]:
        b = g.sort_values('jitter')[['x1', 'y1', 'x2', 'y2']].to_numpy()
        got = [I.jitter_box(tuple(b[0]), p, 1920, 1080) for p in I.jitter_params(name)]
        assert np.array_equal(b[1:], got)

    # 창을 옮겨도 겹치는 픽셀값은 같고, 좌표를 맞추면 정확히 겹친다
    img = Image.fromarray(np.random.default_rng(0).integers(0, 256, (400, 500, 3), dtype=np.uint8))
    box, size = (100, 60, 220, 300), (152, 80)
    plain = I.render(img, box, size)
    wide = I.render(img, box, size, right=32)
    assert np.array_equal(plain, wide[:, :80])
    for off in (5, -5):
        wide = I.render(img, box, size, left=5, right=5)[..., 0]
        a, b = I.aligned_views(wide[:, 5:85], wide[:, 5 + off:85 + off], off, -1)
        assert a.shape == (152, 75) and np.array_equal(a, b)
    assert I.render(img, (0, 0, 120, 240), size, left=1) is None


def test_tta_boxes_independent_and_within_range():
    pytest.importorskip('torch')
    import flip_diagnosis_infer as I
    import flip_diagnosis_median as M
    name, box = 'RGB_cell_cylindrical_0992_236.png', (700, 100, 1100, 900)
    b = np.array(M.tta_boxes(name, 0, box, 1920, 1080))
    assert b.shape == (4, 4)
    assert np.array_equal(b, M.tta_boxes(name, 0, box, 1920, 1080))         # 다시 돌려도 같다
    assert not np.array_equal(b, M.tta_boxes(name, 1, box, 1920, 1080))     # 회차마다 다르다
    ev = np.array([I.jitter_box(box, p, 1920, 1080) for p in I.jitter_params(name)])
    assert not any((ev == q).all(axis=1).any() for q in b)                  # 평가용 상자와 겹치지 않는다
    assert np.abs((b[:, 0] + b[:, 2]) / 2 - 900).max() <= 0.03 * 400 + 1


def test_roi_augment_matches_eval_jitter_and_stays_in_cache():
    pytest.importorskip('torch')
    import flip_diagnosis_infer as I
    import roi_augment as R
    for box in ((700, 100, 1100, 900), (0, 0, 380, 1080), (1500, 5, 1920, 1075)):
        w = R.wide_box(box, 0.05, 1920, 1080)
        for s in range(300):
            b = R.jitter_box(box, 0.05, np.random.default_rng(s), 1920, 1080)
            assert b == I.jitter_box(box, np.random.default_rng(s).uniform(-0.05, 0.05, 4), 1920, 1080)
            assert w[0] <= b[0] and w[1] <= b[1] and b[2] <= w[2] and b[3] <= w[3]

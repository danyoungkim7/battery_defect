import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
import final_holdout as F
from diag_analysis import excess

rng = np.random.default_rng(0)


def test_excess_matches_original_and_leave_one_out():
    n = 30
    hit, touch = rng.random(n), rng.random((n, n))
    np.fill_diagonal(touch, 0)
    value = lambda keep: excess(hit[None], touch[None], keep)[0]
    table = F.excess_by_battery(hit, touch)
    assert table.mean() == pytest.approx(value(np.ones(n, bool)))
    # 배터리를 하나씩 뺀 결과와 같은 크기의 변동
    without = np.array([value(np.arange(n) != i) for i in range(n)])
    jackknife = np.sqrt((n - 1) / n * ((without - without.mean()) ** 2).sum())
    assert table.std(ddof=1) / np.sqrt(n) == pytest.approx(jackknife, rel=0.05)


def test_two_way_ci_covers_truth():
    inside = 0
    for _ in range(400):
        d = 0.02 + rng.normal(0, .02, (16, 1)) + rng.normal(0, .05, (1, 42)) + rng.normal(0, .2, (16, 42))
        _, low, high = F.two_way_ci(d)
        inside += low <= 0.02 <= high
    assert inside / 400 > 0.92


def test_six_views_are_evenly_spaced():
    photos = pd.DataFrame({'image_name': [f'RGB_cell_cylindrical_0731_{a:03d}.png' for a in range(290, -1, -10)], 'battery_id': 731})
    sets = F.six_view_sets(photos)[731]
    assert len(sets) == 5
    angles = photos['image_name'].str[-7:-4].astype(int).to_numpy()[sets[0]]
    assert (np.diff(angles) == 50).all()


def test_battery_rules():
    score = np.array([100, 0, 0, 0, 0, 0, 50, 50, 0, 0, 0, 0])
    a, d, review = F.battery_rates(score, {1: [np.arange(6)], 2: [np.arange(6, 12)]})
    assert a.tolist() == [0, 1]
    assert d.tolist() == [1, 0]
    assert review.tolist() == [0, 1]


def test_swap_test():
    base = rng.normal(0, 10, 16)
    assert F.swap_test(base, base[::-1]) > 0.5
    assert F.swap_test(base, base / 10) < 0.01


def test_analyse_stops_until_all_models_done(tmp_path):
    with pytest.raises(SystemExit):
        F.analyse(tmp_path)

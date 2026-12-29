import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / 'src'))
from diag_common import EMA, guard, recompute_bn  # noqa: E402


def net():
    torch.manual_seed(0)
    return nn.Sequential(nn.Conv2d(3, 4, 3), nn.BatchNorm2d(4), nn.ReLU(), nn.Conv2d(4, 1, 1))


def test_ema_is_running_mean_then_fixed_decay():
    m, seen = net(), []
    ema = EMA(m, decay=0.9)
    for _ in range(25):
        with torch.no_grad():
            m[0].weight.add_(torch.randn_like(m[0].weight))
        ema.update(m)
        seen.append(m[0].weight.double().clone())
    ref = torch.stack(seen[:10]).mean(0)    # 처음 10 step은 단순 평균
    for w in seen[10:]:
        ref = 0.9 * ref + 0.1 * w
    assert torch.allclose(ema.shadow['0.weight'].double(), ref, atol=1e-6)


def test_ema_keeps_fp32_and_copies_integer_buffer():
    m = net()
    ema = EMA(m)
    m.train()(torch.rand(2, 3, 8, 8))
    ema.update(m)
    assert ema.shadow['0.weight'].dtype == torch.float32
    assert ema.shadow['1.num_batches_tracked'].item() == 1
    assert torch.allclose(ema.shadow['1.running_mean'], m[1].running_mean)


def test_skipped_step_lowers_scale():
    m = net()
    opt, scaler = torch.optim.Adam(m.parameters()), torch.amp.GradScaler('cpu', enabled=True)
    before_w = m[0].weight.detach().clone()
    scaler.scale(m(torch.rand(2, 3, 8, 8)).mean()).backward()
    m[0].weight.grad[0] = float('inf')
    before = scaler.get_scale()
    scaler.unscale_(opt)
    scaler.step(opt)
    scaler.update()
    assert scaler.get_scale() < before and torch.equal(before_w, m[0].weight)


def test_recompute_bn_changes_only_statistics_and_keeps_rng():
    m = net()
    w = m[0].weight.detach().clone()
    images, masks = torch.randint(0, 255, (32, 3, 16, 16), dtype=torch.uint8), torch.zeros(32, 1, 16, 16, dtype=torch.uint8)
    rng = torch.get_rng_state()
    recompute_bn(m, images, masks, lambda x, y, c: (x, y), None, torch.device('cpu'), False)
    assert torch.equal(rng, torch.get_rng_state()) and torch.equal(w, m[0].weight) and not m.training
    full = m[0](images.float() / 255)
    assert torch.allclose(m[1].running_mean, full.mean((0, 2, 3)), atol=1e-5)
    assert m[1].momentum == 0.1


def test_guard_blocks_holdout_and_unlisted():
    name = 'RGB_cell_cylindrical_{:04d}_001.png'
    guard([name.format(82)], [82])
    with pytest.raises(SystemExit):
        guard([name.format(731)], [731])
    with pytest.raises(SystemExit):
        guard([name.format(75)], [82])


def test_stage_b_split_is_disjoint_and_covers_validation():
    import json
    import pandas as pd
    root = Path(__file__).resolve().parent.parent
    s = json.loads((root / 'configs/stage_b_split.json').read_text(encoding='utf-8'))
    ids = {k: set(pd.read_csv(root / f'data/processed/splits/{k}_v2.csv')['battery_id']) for k in ('train', 'validation', 'test')}
    hold = set(json.loads((root / 'configs/holdout_batteries.json').read_text(encoding='utf-8'))['battery_ids'])
    assert not set(s['select']) & set(s['eval']) and set(s['select']) | set(s['eval']) == ids['validation']
    assert not ids['validation'] & (ids['train'] | ids['test']) and not hold & set.union(*ids.values())
    assert len(hold) == 74


# diag_analysis
from decision_policy import DecisionPolicy  # noqa: E402
from diag_analysis import FP_LIMIT, choose, excess, judge  # noqa: E402


def test_excess_uses_only_batteries_in_mask():
    rng = np.random.default_rng(0)
    hit, touch, mask = rng.random((5, 8)), rng.random((5, 8, 8)), np.arange(8) < 4
    want = [np.mean([hit[e, i] - np.mean([touch[e, i, j] for j in range(4) if j != i]) for i in range(4)]) for e in range(5)]
    assert np.allclose(excess(hit, touch, mask), want)
    hit2, touch2 = hit.copy(), touch.copy()    # mask 밖만 변경
    hit2[:, 4:], touch2[:, 4:], touch2[:, :, 4:] = 9, 9, 9
    assert np.array_equal(excess(hit, touch, mask), excess(hit2, touch2, mask))


def test_choose_never_relaxes_fp_limit():
    score = np.array([.1, .9, .5])
    assert choose(score, np.array([0, .5, FP_LIMIT]), by_dice=0) == (2, False)
    assert choose(score, np.array([.02, .03, .04]), by_dice=1) == (1, True)


def test_judge_matches_service_policy():
    rng = np.random.default_rng(1)
    bat = np.repeat(np.arange(60), rng.integers(1, 6, 60))
    score = rng.choice([0, 39, 40, 78, 79, 157, 158, 400], (3, len(bat)))
    defect = np.isin(bat, np.arange(30))
    out, ids, bad = judge(score, bat, defect)
    for e in range(3):
        for j, b in enumerate(ids):
            for name, policy in (('A', DecisionPolicy('binary', 79)), ('D', DecisionPolicy('three_way', 79, 2.0))):
                v = policy.decide(score[e, bat == b])[0]
                assert out[f'{name}_miss'][e, j] == (bad[j] and v == 'OK') and out[f'{name}_over'][e, j] == (not bad[j] and v == 'NG')
                if name == 'D':
                    assert out['D_review'][e, j] == (v == 'REVIEW')


# stage_b
def test_stage_b_split_has_no_overlap():
    from stage_b_infer import load_split
    select, held = load_split()
    assert len(select) == 56 and len(held) == 58
    assert not select & held


def test_stage_b_stops_before_deadline(tmp_path, monkeypatch):
    from datetime import datetime, timedelta
    import stage_b_run as B
    monkeypatch.setattr(B, 'OUT', tmp_path)
    monkeypatch.setattr(B, 'first_estimate', lambda plan: 42)
    plan = {'runs': 10, 'method': 'ema_last', 'ema_bn': False}
    assert B.run_b(plan, datetime.now() + timedelta(minutes=30)) == []


def test_stage_b_needs_ten_runs(tmp_path, monkeypatch):
    import pandas as pd
    import stage_b_analysis as S
    monkeypatch.setattr(S, 'OUT', tmp_path)
    names = ['excess', 'clean_fp', 'A_miss', 'A_over', 'D_miss', 'D_over', 'D_review']
    table = pd.DataFrame({f'base_{n}': [0.0] * 12 for n in names} | {f'new_{n}': [0.0] * 12 for n in names})
    table['new_excess'] = 0.1
    table['blocked'] = False
    plan = {'candidate': 'x', 'runs': 12}
    assert 'B단계 통과' in S.write_verdict(plan, table)
    assert 'B단계 통과' not in S.write_verdict(plan, table[:9])
    table['new_D_miss'] = 1.0
    assert 'B단계 통과하지 못함' in S.write_verdict(plan, table)


# ema_confirm
def ema_table(n, gain):
    import pandas as pd
    rng = np.random.default_rng(0)
    table = pd.DataFrame({'base_missed': rng.normal(70, 20, n), 'new_missed': rng.normal(65, 5, n)})
    for name in ['excess', 'clean_fp', 'D_miss', 'D_over']:
        table[f'base_{name}'] = 0.5
        table[f'new_{name}'] = 0.5 + rng.normal(0, 0.001, n)
    table['new_excess'] += gain
    return table


def test_ema_confirm_verdict():
    from ema_confirm import judge_result
    assert '이득 재현: 확인됨' in judge_result(ema_table(16, 0.02))[0]
    assert '이득 재현: 확인되지 않음' in judge_result(ema_table(16, -0.02))[0]
    assert not any(line.startswith('이득 재현') for line in judge_result(ema_table(9, 0.02))[0])
    worse = ema_table(16, 0.02)
    worse['new_D_miss'] += 0.02
    assert '이득 재현: 확인되지 않음' in judge_result(worse)[0]

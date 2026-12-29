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
    ref = torch.stack(seen[:10]).mean(0)            # 1/(1-0.9) = 10 step까지는 단순 평균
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

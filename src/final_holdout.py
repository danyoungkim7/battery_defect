"""미사용 불량 배터리 74개 최종 평가. 기준: docs/final_holdout_prereg.md

    python src/final_holdout.py prepare --data <폴더>
    python src/final_holdout.py check   --data <폴더> --weights <폴더>
    python src/final_holdout.py infer   --data <폴더> --weights <폴더>
    python src/final_holdout.py analyse

<data>: images/, labels/ (prepare가 manifest.csv를 만든다)
<weights>: ema_confirm_sNNN/raw_eXX.pth, ema_e30.pth 와 exp08_seed42.pth
33개가 모두 끝나야 analyse가 실행된다
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from diag_analysis import D_HIGH, D_LOW, T0, T975, by_battery
from diag_common import HOLDOUT, battery_id
from ema_confirm import spread_ratio

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / 'reports/final_holdout'
SEEDS = range(201, 217)
BASE_EPOCH = dict(zip(SEEDS, [26, 18, 21, 16, 20, 13, 25, 28, 29, 16, 27, 30, 22, 28, 24, 25]))    # Validation 전체 Dice 최고
FINAL = 'exp08_seed42'
FINAL_SHA = 'e02d411b1f9ccf9c'
MISS_MARGIN = 0.015
N_VIEWS = 6
SIZES = [('0.05% 미만', 0, 0.05), ('0.05~0.1%', 0.05, 0.1), ('0.1~0.5%', 0.1, 0.5), ('0.5~1%', 0.5, 1), ('1% 이상', 1, 101)]


def models():
    """(이름, 가중치 파일). 비교용 32개와 참고용 1개"""
    out = []
    for seed in SEEDS:
        folder = f'ema_confirm_s{seed}'
        out.append((f's{seed}_base', f'{folder}/raw_e{BASE_EPOCH[seed]:02d}.pth'))
        out.append((f's{seed}_ema', f'{folder}/ema_e30.pth'))
    return out + [(FINAL, f'{FINAL}.pth')]


# ---------------------------------------------------------------- 자료와 가중치 확인

def expected_sha():
    table = pd.read_csv(ROOT / 'reports/ema_confirm/weights_sha.csv')
    return dict(zip(table['file'], table['sha'])) | {f'{FINAL}.pth': FINAL_SHA}


def check_weights(folder):
    expected = expected_sha()
    for name, file in models():
        sha = hashlib.sha256((folder / file).read_bytes()).hexdigest()[:16]
        if sha != expected[file]:
            raise SystemExit(f'중단: {file}이 학습 때의 가중치와 다르다 ({sha})')
    print(f'가중치 {len(models())}개 해시 일치')


def prepare(folder):
    """라벨에서 결함 면적을 재고, 읽을 수 없는 사진을 표시"""
    import cv2

    from auto_roi import find_battery_bbox
    from dataset import create_mask

    rows = []
    for path in sorted((folder / 'images').glob('*.png')):
        row = {'image_name': path.name, 'battery_id': battery_id(path.name), 'defect_ratio_pct': np.nan, 'use': 0}
        label = folder / 'labels' / f'{path.stem}.json'
        image = cv2.imread(str(path))
        if label.exists():
            mask = create_mask(label)
            row['defect_ratio_pct'] = 100 * mask.sum() / mask.size
            if image is not None and image.shape[:2] == mask.shape and find_battery_bbox(image) is not None:
                row['use'] = 1
        rows.append(row)
    pd.DataFrame(rows).to_csv(folder / 'manifest.csv', index=False)


def check_data(folder):
    table = pd.read_csv(folder / 'manifest.csv')
    holdout = json.loads(HOLDOUT.read_text(encoding='utf-8'))
    ids = table['image_name'].map(battery_id)
    assert table['image_name'].is_unique
    assert (ids == table['battery_id']).all()
    assert set(ids) == set(holdout['battery_ids']), '74개와 다르다'
    assert len(table) == holdout['photos'], '사진 수가 다르다'
    for split in ['train', 'validation', 'test']:
        used = pd.read_csv(ROOT / f'data/processed/splits/{split}_v2.csv')['battery_id'].astype(int)
        assert not set(ids) & set(used), f'{split}와 겹친다'
    small = table[is_small(table)]
    print(f"배터리 {ids.nunique()}개, 사진 {len(table)}장, 미세 결함 {len(small)}장 (배터리 {small['battery_id'].nunique()}개), "
          f"결함 없는 사진 {(table['defect_ratio_pct'] == 0).sum()}장, 제외 {(table['use'] == 0).sum()}장")
    return table


def is_small(table):
    return (table['defect_ratio_pct'] > 0) & (table['defect_ratio_pct'] < 0.1)


# ---------------------------------------------------------------- 추론

def infer(data, weights, out):
    import torch
    import yaml

    from diag_infer import Evaluator
    from models import build_model

    config = yaml.safe_load((ROOT / 'configs/exp08_smp_r34_v2_aug_608.yaml').read_text(encoding='utf-8'))
    table = pd.read_csv(data / 'manifest.csv')
    table = table[table['use'] == 1].reset_index(drop=True)
    table['small'] = is_small(table)
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(out / 'photos.csv', index=False)

    todo = [(name, file) for name, file in models() if (weights / file).exists() and not (out / f'{name}.npz').exists()]
    if not todo:
        return
    evaluator = Evaluator(table.assign(folder='all'), {'all': (data / 'images', data / 'labels')},
                          config['data']['size'], config['data']['padding'], torch.device('cpu'))
    model = build_model(config['model'], pretrained=False)
    for name, file in todo:
        model.load_state_dict(torch.load(weights / file, map_location='cpu', weights_only=True))
        model.eval().to(memory_format=torch.channels_last)
        result = evaluator(model)
        tmp = out / f'{name}.tmp.npz'
        np.savez_compressed(tmp, **result)
        tmp.replace(out / f'{name}.npz')
        print(f'{name} 저장', flush=True)       # 점수는 출력하지 않는다


# ---------------------------------------------------------------- 지표

def small_tables(photos, z):
    """배터리별 (위치 일치, 위치 검출, 다른 배터리 라벨과 겹칠 확률)"""
    small = photos['small'].to_numpy()
    battery = photos['battery_id'].to_numpy()[small]
    hit, ids = by_battery(z['map_hit'][small].astype(float), battery)
    located, _ = by_battery((z['located'][small] >= T0).astype(float), battery)
    assert (z['touch_batteries'] == ids).all()
    overlap = z['touch'] / z['touch_labels']
    touch = np.stack([overlap[battery == b].mean(0) for b in ids])
    np.fill_diagonal(touch, 0)
    return hit, located, touch


def excess_by_battery(hit, touch):
    """평균은 초과 검출률, 배터리 간 차이는 배터리 하나가 결과에 미치는 영향.

    배터리 b의 라벨은 다른 배터리의 우연 겹침에도 들어간다. 그래서 b의 영향에는
    b의 예측(행)과 b의 라벨(열)을 모두 넣는다
    """
    n = len(hit)
    value = hit.mean() - touch.sum() / (n * (n - 1))
    effect = hit - (touch.sum(1) + touch.sum(0)) / (n - 1)
    return value + effect - effect.mean()


def six_view_sets(photos):
    """배터리마다 같은 간격 6장 묶음 (view_sampling_audit.py와 같은 방법)"""
    angle = photos['image_name'].str.extract(r'_(\d+)\.\w+$')[0].astype(int)
    sets = {}
    for b, rows in photos.assign(angle=angle).sort_values('angle').groupby('battery_id'):
        index, step = rows.index.to_numpy(), len(rows) // N_VIEWS
        if step:
            sets[b] = [index[start:start + step * N_VIEWS:step] for start in range(step)]
    return sets


def battery_rates(score, sets):
    """배터리별 (A 미검, D 미검, D 재검) 비율"""
    rows = []
    for index_sets in sets.values():
        top2 = np.array([np.sort(score[i])[::-1][:2] for i in index_sets])
        rows.append([(top2[:, 0] < T0).mean(), (top2[:, 1] < D_LOW).mean(), ((top2[:, 1] >= D_LOW) & (top2[:, 1] < D_HIGH)).mean()])
    return np.array(rows).T


# ---------------------------------------------------------------- 통계

def two_way_ci(d):
    """seed x 배터리 표의 평균과 95% 구간. 두 변동을 모두 반영"""
    s, b = d.shape
    mean, seed, battery = d.mean(), d.mean(1), d.mean(0)
    rest = d - seed[:, None] - battery + mean
    ms_seed = b * seed.var(ddof=1)
    ms_battery = s * battery.var(ddof=1)
    ms_rest = (rest ** 2).sum() / ((s - 1) * (b - 1))
    half = T975[s - 1] * np.sqrt(max(ms_seed + ms_battery - ms_rest, ms_seed, ms_battery) / (s * b))
    return mean, mean - half, mean + half


def swap_test(base, new, reps=10000):
    """정규분포를 가정하지 않는 편차 비교. 중앙값에서 떨어진 거리를 seed마다 서로 바꿔 본다"""
    a, b = np.abs(base - np.median(base)), np.abs(new - np.median(new))
    swap = np.random.default_rng(0).integers(0, 2, (reps, len(a))).astype(bool)
    x, y = np.where(swap, b, a).sum(1), np.where(swap, a, b).sum(1)
    return (1 + (np.abs(x - y) >= abs(a.sum() - b.sum()) - 1e-9).sum()) / (reps + 1)


def say_gain(mean, low, high):
    if low > 0:
        return '새 배터리에서도 이득이 확인됐다'
    if high < 0:
        return '새 배터리에서는 더 낮았다'
    return '확인되지 않았다' + (' (5%p 이상의 이득은 없다)' if high < 0.05 else '')


def compare(photos, z):
    """기존과 EMA 16쌍"""
    small = {}
    for name in z:
        small[name] = small_tables(photos, z[name])
    sets = six_view_sets(photos)
    rate = {name: battery_rates(z[name]['score'], sets) for name in z}
    missed = {name: int((z[name]['located'][photos['small'].to_numpy()] < T0).sum()) for name in z}

    diff = {'excess': [], 'located': [], 'A_miss': [], 'D_miss': []}
    runs = []
    for seed in SEEDS:
        base, new = f's{seed}_base', f's{seed}_ema'
        (h0, l0, t0), (h1, l1, t1) = small[base], small[new]
        diff['excess'].append(excess_by_battery(h1 - h0, t1 - t0))
        diff['located'].append(l1 - l0)
        diff['A_miss'].append(rate[new][0] - rate[base][0])
        diff['D_miss'].append(rate[new][1] - rate[base][1])
        runs.append({'seed': seed,
                     'base_excess': excess_by_battery(h0, t0).mean(), 'ema_excess': excess_by_battery(h1, t1).mean(),
                     'base_located': l0.mean(), 'ema_located': l1.mean(),
                     'base_missed': missed[base], 'ema_missed': missed[new],
                     'base_A_miss': rate[base][0].mean(), 'ema_A_miss': rate[new][0].mean(),
                     'base_D_miss': rate[base][1].mean(), 'ema_D_miss': rate[new][1].mean()})
    runs = pd.DataFrame(runs)

    rows = []
    for name, d in diff.items():
        mean, low, high = two_way_ci(np.array(d))
        rows.append({'metric': name, 'base': runs[f'base_{name}'].mean(), 'ema': runs[f'ema_{name}'].mean(),
                     'diff': mean, 'low': low, 'high': high, 'seeds_up': int((runs[f'ema_{name}'] > runs[f'base_{name}']).sum())})
    summary = pd.DataFrame(rows).set_index('metric')
    return runs, summary, len(h0), len(sets)


def verdict(runs, summary):
    gain, located, miss = summary.loc['excess'], summary.loc['located'], summary.loc['D_miss']
    base, ema = runs['base_missed'].to_numpy(float), runs['ema_missed'].to_numpy(float)
    ratio, low, high = spread_ratio(base, ema)
    p = swap_test(base, ema)
    without = [spread_ratio(np.delete(base, i), np.delete(ema, i))[2] for i in range(len(base))]
    show = lambda r: f"{r['base']:.1%} → {r['ema']:.1%}, 차이 {r['diff']:+.1%} ({r['low']:+.1%} ~ {r['high']:+.1%}), 오른 seed {int(r['seeds_up'])}/16"

    if high < 1 and p <= 0.05:
        spread = '편차 감소가 새 배터리에서도 확인됐다'
    elif high < 1:
        spread = '정규분포를 가정할 때만 줄었다. 확인됐다고 쓰지 않는다'
    else:
        spread = '확인되지 않았다' + (' (늘었다)' if low > 1 else '')
    no_more_miss = miss['high'] <= MISS_MARGIN
    miss_text = '1.5%p 넘게 늘지 않았다' if no_more_miss else '판단할 수 없다' if miss['low'] <= 0 else ''
    if miss['low'] > 0:
        miss_text = (miss_text + ', 늘었다').strip(', ')

    if gain['low'] > 0 and no_more_miss:
        total = '일반화 확인'
    elif gain['high'] < 0:
        total = '일반화 실패'
    elif gain['low'] <= 0 and spread.startswith('편차 감소가'):
        total = '안정성만 확인'
    else:
        total = '일반화 확인되지 않음'
    return [f'주 지표 초과 검출률: {show(gain)}', f"  → {say_gain(gain['diff'], gain['low'], gain['high'])}",
            f'위치 검출률: {show(located)}', f"  → {say_gain(located['diff'], located['low'], located['high'])}",
            f'seed 간 편차 (놓친 사진 수): 표준편차 {base.std(ddof=1):.1f} → {ema.std(ddof=1):.1f}장, 비 {ratio:.2f} ({low:.2f} ~ {high:.2f}), 순열 검정 p={p:.3f}',
            f'  → {spread}. seed를 하나씩 뺄 때 비의 상한 {min(without):.2f} ~ {max(without):.2f}',
            f'배터리 미검률 (D 방식, 6장): {show(miss)}', f'  → {miss_text}',
            f"참고, A 방식 미검률: {show(summary.loc['A_miss'])}",
            f'종합: {total}']


def reference(photos, z, reps=10000):
    """최종 모델 (EXP 08 seed 42). 배터리를 다시 뽑은 95% 구간, 판정 없음"""
    rng = np.random.default_rng(0)
    rows = []

    def add(name, values, photos_n):
        n = len(values)
        boot = values[rng.integers(0, n, (reps, n))].mean(1)
        low, high = np.quantile(boot, [0.025, 0.975])
        if values.max() == 0:       # 한 번도 없으면 정확 이항 상한
            high = 1 - 0.025 ** (1 / n)
        rows.append({'metric': name, 'batteries': n, 'photos': photos_n, 'value': values.mean(), 'low': low, 'high': high})

    battery, ratio = photos['battery_id'].to_numpy(), photos['defect_ratio_pct'].to_numpy()
    small, defect = photos['small'].to_numpy(), ratio > 0
    hit, located, touch = small_tables(photos, z)
    n = len(hit)
    w = rng.multinomial(n, np.ones(n) / n, reps).astype(float)
    pair = n ** 2 - (w ** 2).sum(1)
    boot = w @ hit / n - np.einsum('ri,ij,rj->r', w, touch, w, optimize=True) / pair
    rows.append({'metric': '미세 결함 초과 검출률', 'batteries': n, 'photos': int(small.sum()), 'value': excess_by_battery(hit, touch).mean(),
                 'low': np.quantile(boot, 0.025), 'high': np.quantile(boot, 0.975)})
    add('미세 결함 위치 검출률', located, int(small.sum()))
    flagged = (z['score'] >= T0).astype(float)
    add('미세 결함 사진 미검률 (79px, 위치 무시)', 1 - by_battery(flagged[small], battery[small])[0], int(small.sum()))
    add('결함 사진 전체 미검률 (79px, 위치 무시)', 1 - by_battery(flagged[defect], battery[defect])[0], int(defect.sum()))
    for name, lo, hi in SIZES:
        use = defect & (ratio >= lo) & (ratio < hi)
        if use.any():
            add(f'위치 검출률, 결함 면적 {name}', by_battery((z['located'][use] >= T0).astype(float), battery[use])[0], int(use.sum()))
    a, d, review = battery_rates(z['score'], six_view_sets(photos))
    add('배터리 미검률, A 방식 (6장)', a, len(photos))
    add('배터리 미검률, D 방식 (6장)', d, len(photos))
    add('배터리 재검률, D 방식 (6장)', review, len(photos))
    tp, fp, fn = (int(z[k].sum()) for k in ('tp', 'fp', 'fn'))
    pixel = {'dice': 2 * tp / (2 * tp + fp + fn), 'recall': tp / (tp + fn), 'precision': tp / (tp + fp),
             'missed_small_photos': int((z['score'][small] < T0).sum()), 'not_located_small_photos': int((z['located'][small] < T0).sum())}
    return pd.DataFrame(rows), pixel


def analyse(out):
    names = [name for name, _ in models()]
    missing = [name for name in names if not (out / f'{name}.npz').exists()]
    if missing:
        raise SystemExit(f'중단: 추론이 끝나지 않은 모델 {len(missing)}개. 결과를 계산하지 않는다')
    photos = pd.read_csv(out / 'photos.csv')
    z = {name: dict(np.load(out / f'{name}.npz')) for name in names}
    final = z.pop(FINAL)

    runs, summary, n_small, n_battery = compare(photos, z)
    runs.to_csv(out / 'by_seed.csv', index=False)
    summary.to_csv(out / 'summary.csv')
    lines = [f'미세 결함 배터리 {n_small}개, 배터리 판정 {n_battery}개', *verdict(runs, summary)]
    table, pixel = reference(photos, final)
    table.to_csv(out / 'reference_seed42.csv', index=False)
    (out / 'reference_seed42.json').write_text(json.dumps(pixel, indent=1), encoding='utf-8')
    (out / 'verdict.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))
    print('\n참고: 최종 모델 EXP 08 seed 42')
    print(table.round(4).to_string(index=False))
    print(pixel)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('command', choices=['prepare', 'check', 'infer', 'analyse'])
    ap.add_argument('--data', type=Path)
    ap.add_argument('--weights', type=Path)
    a = ap.parse_args()
    if a.command == 'analyse':
        analyse(OUT)
        return
    if a.command == 'prepare':
        prepare(a.data)
        return
    check_weights(a.weights)
    check_data(a.data)
    if a.command == 'infer':
        infer(a.data, a.weights, OUT)


if __name__ == '__main__':
    main()

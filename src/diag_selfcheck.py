"""A단계 학습 전 점검 (학원 GPU). 기준: docs/checkpoint_diag_prereg.md의 "EMA와 저장 방식 검증"

먼저 시험 학습을 2 epoch 실행해 둔다 (연구에 쓰지 않는 seed 999, 1 epoch 뒤 멈췄다가 이어서):
    python src/diag_train.py --config configs/exp08_smp_r34_v2_aug_608.yaml --seed 999 --name diag_trial_s999 --epochs 2 --stop-after 1 --check-ema
    python src/diag_train.py --config configs/exp08_smp_r34_v2_aug_608.yaml --seed 999 --name diag_trial_s999 --epochs 2 --check-ema
    python src/diag_selfcheck.py
"""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

import diag_infer as D
import train as T
from diag_common import recompute_bn
from models import build_model

ROOT, TRIAL, BASE = T.PROJECT_ROOT, 'diag_trial_s999', 'exp08_smp_r34_v2_aug_608'
T0 = D.T0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--limit', type=int, help='동작 확인용')
    a = ap.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    failed, lines = [], []

    def check(name, ok, note):
        lines.append(f"{'OK  ' if ok else '실패'} {name}: {note}")
        print(lines[-1], flush=True)
        if not ok:
            failed.append(name)

    ck = ROOT / 'checkpoints'
    h = pd.read_csv(ROOT / 'reports' / TRIAL / 'history.csv')
    check('이어하기', h['epoch'].tolist() == [1, 2] and h['steps'].iloc[1] == 2 * h['steps'].iloc[0], f"epoch {h['epoch'].tolist()}, step {h['steps'].tolist()}")
    check('EMA 갱신 횟수', (h['ema_updates'] == h['steps'] - h['skipped']).all(), f"step {h['steps'].iloc[-1]} = 갱신 {h['ema_updates'].iloc[-1]} + 건너뜀 {h['skipped'].iloc[-1]}")
    same, kinds = True, set()
    for r in h.itertuples():
        for k in ('raw', 'ema'):
            f = ck / TRIAL / f'{k}_e{r.epoch:02d}.pth'
            same &= hashlib.sha256(f.read_bytes()).hexdigest()[:16] == getattr(r, f'sha_{k}')
            kinds |= {str(v.dtype) for v in torch.load(f, map_location='cpu', weights_only=True).values() if v.is_floating_point()}
    check('저장 파일', same and kinds == {'torch.float32'}, f'해시 일치 {same}, 자료형 {sorted(kinds)}')

    cfg = yaml.safe_load((ck / TRIAL / 'config.yaml').read_text(encoding='utf-8'))
    d, extra = cfg['data'], ROOT / 'data/diag_extra'
    table = D.photo_table(extra)
    if a.limit:
        table = table.groupby(['folder', 'small'], group_keys=False).head(a.limit).reset_index(drop=True)
    ev = D.Evaluator(table, {'main': (T.IMAGE_DIR, T.LABEL_DIR), 'extra': (extra / 'images', extra / 'labels')}, d['size'], d['padding'], device)
    model = build_model(cfg['model'], pretrained=False).to(device).eval()
    decide = lambda o: np.stack([o['score'] >= T0, o['located'] >= T0])

    base = ck / BASE / 'best_model.pth'
    model.load_state_dict(torch.load(base, map_location=device, weights_only=True))
    ref = ev(model)
    old = ROOT / f'reports/checkpoint_compare/{BASE}__best.csv'
    if old.exists():
        old = pd.read_csv(old).set_index('image_name')['cc_050']
    else:
        old = pd.read_csv(ROOT / f'reports/robust_training/scores/{BASE}.csv').query('jitter == 0').set_index('image_name')['cc_050']
    main_ = (table['folder'] == 'main').to_numpy()
    new, old = ref['score'][main_], old.loc[table['image_name'][main_]].to_numpy()
    flips = int(((new >= T0) != (old >= T0)).sum())
    check('기존 모델 점수 재현', flips == 0, f'{len(new)}장, 최대 차이 {np.abs(new - old).max()}px, 판정이 다른 사진 {flips}장')

    def half(state):
        return {k: v.half().float() if v.is_floating_point() else v for k, v in state.items()}

    state = torch.load(base, map_location=device, weights_only=True)
    model.load_state_dict(half(state))
    f16 = ev(model)
    print(f"참고 FP16으로 저장했다면: 점수 최대 차이 {np.abs(f16['score'] - ref['score']).max()}px, 판정이 바뀌는 사진 {int((decide(f16) != decide(ref)).any(0).sum())}장 (실제 저장은 FP32)")

    tr = T.load_split('train', d['version'], d['size'], d['padding'], a.limit)
    pick = torch.randperm(len(tr[0]), generator=torch.Generator().manual_seed(0))[:D.BN_IMAGES]
    model.load_state_dict(state)
    recompute_bn(model, tr[0][pick], tr[1][pick], T.augment, cfg.get('augment'), device, device.type == 'cuda')
    bn = ev(model)
    small = table['small'].to_numpy()
    print(f"참고 BN 통계를 다시 계산하면: 미세 결함 위치 일치 검출 {(ref['located'][small] >= T0).mean():.1%} → {(bn['located'][small] >= T0).mean():.1%}")
    finite = all(torch.isfinite(v).all() for v in model.state_dict().values())
    check('BN 재계산', finite, '무한대나 NaN 없음' if finite else '무한대나 NaN 발생')
    out = ROOT / 'reports/checkpoint_diag'
    out.mkdir(parents=True, exist_ok=True)
    (out / 'selfcheck.txt').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    if failed:
        raise SystemExit(f'\n중단: {", ".join(failed)}을(를) 먼저 해결한다. 학습을 시작하지 않는다')
    print('\n점검 통과. 본 학습을 시작해도 된다')


if __name__ == '__main__':
    main()

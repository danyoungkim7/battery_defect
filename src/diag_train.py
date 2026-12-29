"""체크포인트 진단용 학습. 학습 방법은 train.py(EXP 08)와 같고, epoch마다 원래 가중치와 EMA 가중치를 저장한다.

기준: docs/checkpoint_diag_prereg.md
train.py와 다른 점은 저장과 기록뿐이다. EMA는 옆에서 계산만 하므로 원래 학습에 영향을 주지 않는다.
끊겨도 같은 명령을 다시 실행하면 난수 상태까지 되돌려 이어서 학습한다.

출력
    checkpoints/<이름>/raw_e01.pth, ema_e01.pth, ...   epoch별 가중치 (FP32)
    checkpoints/<이름>/resume.pth                      이어서 학습용 (마지막 epoch만)
    reports/<이름>/history.csv                         학습 기록
    reports/<이름>/label_roi/e01.npz ...               Validation 사진별 tp/fp/fn (라벨 ROI, 608x224, Dice 선택용)

사용 예:
    python src/diag_train.py --config configs/exp08_smp_r34_v2_aug_608.yaml --seed 101 --name diag_a_s101
"""

import argparse
import copy
import hashlib
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader, TensorDataset

import train as T
from diag_common import EMA, atomic_save, guard
from models import build_model

DECAY = 0.999


@torch.no_grad()
def photo_counts(model, loader, device, amp):
    """사진별 (tp, fp, fn). 합치면 train.py의 Validation Dice와 같다."""
    model.eval()
    out = []
    for images, masks, _ in loader:
        with torch.autocast(device.type, enabled=amp):
            logits = model(images.to(device).float() / 255)
        p = (torch.sigmoid(logits.float()) >= 0.5).flatten(1)
        t = masks.to(device).bool().flatten(1)
        out.append(torch.stack([(p & t).sum(1), (p & ~t).sum(1), (~p & t).sum(1)], 1).cpu())
    return torch.cat(out).numpy().astype(np.int32)


def dice(c):
    tp, fp, fn = c.sum(0)
    return 2 * tp / (2 * tp + fp + fn + 1e-8)


def rng_state(g):
    return {'python': random.getstate(), 'numpy': np.random.get_state(), 'torch': torch.get_rng_state(), 'loader': g.get_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def set_rng_state(s, g):
    random.setstate(s['python'])
    np.random.set_state(s['numpy'])
    torch.set_rng_state(s['torch'])
    g.set_state(s['loader'])
    if s['cuda'] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(s['cuda'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--seed', type=int, required=True)
    ap.add_argument('--name', required=True)
    ap.add_argument('--epochs', type=int)
    ap.add_argument('--stop-after', type=int, help='이 epoch까지만 하고 멈춘다 (이어하기 점검용)')
    ap.add_argument('--limit', type=int, help='split마다 이 장수만 사용 (동작 확인용)')
    ap.add_argument('--check-ema', action='store_true', help='FP64 EMA를 따로 계산해 FP32 누적 오차를 잰다 (점검용)')
    a = ap.parse_args()

    cfg = yaml.safe_load(Path(a.config).read_text(encoding='utf-8'))
    cfg['name'], cfg['train']['seed'] = a.name, a.seed
    d, t = cfg['data'], cfg['train']
    assert t.get('scheduler') is None and not (cfg.get('augment') or {}).get('roi_jitter'), 'A단계는 EXP 08 설정만 쓴다'
    epochs = a.epochs or t['epochs']
    for split in ('train', 'validation'):
        s = pd.read_csv(T.SPLIT_DIR / f"{split}{d['version']}.csv", keep_default_na=False)
        guard(s['image_name'], s['battery_id'].astype(int))

    T.set_seed(a.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    amp = device.type == 'cuda' and t.get('amp', True)
    print(f'실험: {a.name} | seed {a.seed} | device: {device} | AMP: {amp}', flush=True)
    tr = T.load_split('train', d['version'], d['size'], d['padding'], a.limit)
    va = T.load_split('validation', d['version'], d['size'], d['padding'], a.limit)

    g = torch.Generator().manual_seed(a.seed)
    train_loader = DataLoader(TensorDataset(tr[0], tr[1]), batch_size=t['batch_size'], shuffle=True, generator=g,
                              pin_memory=device.type == 'cuda')
    val_loader = DataLoader(TensorDataset(*va), batch_size=t['batch_size'] * 2, shuffle=False)
    model = build_model(cfg['model']).to(device)
    criterion = T.build_loss(t.get('loss', 'bce_dice'))
    optimizer = torch.optim.Adam(model.parameters(), lr=t['lr'], weight_decay=t.get('weight_decay', 0.0))
    scaler = torch.amp.GradScaler(device.type, enabled=amp)
    assert all(p.dtype == torch.float32 for p in model.parameters())
    ema = EMA(model, DECAY)
    ema64 = EMA(model, DECAY, torch.float64) if a.check_ema else None
    twin = copy.deepcopy(model)             # EMA 가중치를 평가할 때만 쓴다. 난수를 쓰지 않게 복사로 만든다

    ckpt, report = T.PROJECT_ROOT / 'checkpoints' / a.name, T.PROJECT_ROOT / 'reports' / a.name
    ckpt.mkdir(parents=True, exist_ok=True)
    (report / 'label_roi').mkdir(parents=True, exist_ok=True)
    for folder in (ckpt, report):
        (folder / 'config.yaml').write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding='utf-8')

    history, start, steps, skipped = [], 1, 0, 0
    if (ckpt / 'resume.pth').exists():
        s = torch.load(ckpt / 'resume.pth', map_location='cpu', weights_only=False)
        assert s['seed'] == a.seed
        model.load_state_dict(s['model'])
        optimizer.load_state_dict(s['optimizer'])
        scaler.load_state_dict(s['scaler'])
        ema.load_state_dict(s['ema'])
        if ema64 and s.get('ema64'):
            ema64.load_state_dict(s['ema64'])
        history, start, steps, skipped = s['history'], s['epoch'] + 1, s['steps'], s['skipped']
        set_rng_state(s['rng'], g)
        print(f'이어서 학습: epoch {start}부터', flush=True)

    for epoch in range(start, min(epochs, a.stop_after or epochs) + 1):
        began = time.time()
        model.train()
        total, n, norms = 0.0, 0, []
        for images, masks in train_loader:
            images = images.to(device, non_blocking=True).float() / 255
            masks = masks.to(device, non_blocking=True).float()
            images, masks = T.augment(images, masks, cfg.get('augment'))
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=amp):
                logits = model(images)
            loss = criterion(logits.float(), masks)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)          # 기울기 크기를 기록하려고 미리 푼다. 갱신 값은 같다
            norms.append(torch.stack([p.grad.norm() for p in model.parameters() if p.grad is not None]).norm())
            before = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            steps += 1
            if scaler.get_scale() < before:     # 기울기가 넘쳐 갱신을 건너뛴 step은 EMA에도 넣지 않는다
                skipped += 1
            else:
                ema.update(model)
                if ema64:
                    ema64.update(model)
            total += loss.item() * images.size(0)
            n += images.size(0)
        norms = torch.stack(norms).cpu()
        norms = norms[torch.isfinite(norms)]

        twin.load_state_dict(ema.shadow)
        counts = {'raw': photo_counts(model, val_loader, device, amp)}
        with torch.random.fork_rng(devices=[]):         # DataLoader가 쓰는 난수를 되돌려, 원래 학습이 EMA 평가의 영향을 받지 않게 한다
            counts['ema'] = photo_counts(twin, val_loader, device, amp)
        states = {'raw': {k: v.cpu() for k, v in model.state_dict().items()}, 'ema': {k: v.cpu() for k, v in ema.shadow.items()}}
        for kind, state in states.items():
            assert all(torch.isfinite(v).all() for v in state.values() if v.is_floating_point()), f'{kind} 가중치에 무한대나 NaN'
            atomic_save(state, ckpt / f'{kind}_e{epoch:02d}.pth')
        np.savez_compressed(report / 'label_roi' / f'e{epoch:02d}.npz', **counts)
        history.append({'epoch': epoch, 'train_loss': total / n, 'grad_norm_mean': norms.mean().item(), 'grad_norm_max': norms.max().item(),
                        'lr': optimizer.param_groups[0]['lr'], 'dice_raw': dice(counts['raw']), 'dice_ema': dice(counts['ema']),
                        'steps': steps, 'skipped': skipped, 'ema_updates': ema.n, 'time_sec': time.time() - began,
                        'sha_raw': hashlib.sha256((ckpt / f'raw_e{epoch:02d}.pth').read_bytes()).hexdigest()[:16],
                        'sha_ema': hashlib.sha256((ckpt / f'ema_e{epoch:02d}.pth').read_bytes()).hexdigest()[:16]})
        atomic_save({'epoch': epoch, 'seed': a.seed, 'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'scaler': scaler.state_dict(),
                     'ema': ema.state_dict(), 'ema64': ema64.state_dict() if ema64 else None, 'history': history, 'steps': steps,
                     'skipped': skipped, 'rng': rng_state(g)}, ckpt / 'resume.pth')
        pd.DataFrame(history).to_csv(report / 'history.csv', index=False)
        h = history[-1]
        print(f"Epoch {epoch:02d}/{epochs} | train {h['train_loss']:.4f} | Dice 원래 {h['dice_raw']:.4f}, EMA {h['dice_ema']:.4f} | "
              f"건너뛴 step {skipped} | {h['time_sec']:.0f}s", flush=True)
        if ema64:
            err = max(((ema.shadow[k].double() - v).abs().max() / v.abs().max().clamp_min(1e-12)).item()
                      for k, v in ema64.shadow.items() if v.is_floating_point())
            print(f'EMA FP32 누적의 최대 상대 오차 (FP64 기준): {err:.2e}', flush=True)
            assert err < 1e-4, 'FP32 누적 오차가 크다'


if __name__ == '__main__':
    main()

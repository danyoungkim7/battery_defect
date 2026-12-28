"""config 파일 하나로 학습을 재현하는 스크립트.

사용 예:
    python src/train.py --config configs/exp05_smp_r34_v1.yaml
    python src/train.py --config configs/exp05_smp_r34_v1.yaml --limit 16 --epochs 1   # 동작 확인용

특징
- ROI 자르기 + 리사이즈 결과를 data/cache/ 에 한 번만 저장해 두고 재사용한다.
  (원본 1920x1080 PNG를 매 epoch 다시 읽지 않아서 학습이 훨씬 빠르다)
- 중간에 끊겨도 같은 명령을 다시 실행하면 마지막 epoch부터 이어서 학습한다.
- 결과: checkpoints/<name>/{best_model.pth, last_model.pth, config.yaml}
        reports/<name>/{history.csv, config.yaml}
"""

import argparse
import math
import random
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader, TensorDataset

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))

from models import build_model  # noqa: E402
from dataset import to_hw  # noqa: E402
from roi_augment import RoiJitterSource  # noqa: E402
from roi_dataset import BatteryROIDataset  # noqa: E402
from training import calculate_metrics  # noqa: E402

IMAGE_DIR = PROJECT_ROOT / 'data/raw/selected/images'
LABEL_DIR = PROJECT_ROOT / 'data/processed/labels'
SPLIT_DIR = PROJECT_ROOT / 'data/processed/splits'
CACHE_DIR = PROJECT_ROOT / 'data/cache'


# ---------------------------------------------------------------- 데이터

def load_split(split, version, size, padding, limit=None):
    """ROI 자르기 + 리사이즈한 텐서를 돌려준다. (이미지 uint8, 마스크 uint8, 정상 여부)"""

    df = pd.read_csv(SPLIT_DIR / f'{split}{version}.csv', keep_default_na=False)
    if limit:
        df = df.groupby('is_normal', group_keys=False).head(limit // 2).reset_index(drop=True)

    height, width = to_hw(size)
    size_tag = str(height) if height == width else f'{height}x{width}'
    cache_path = CACHE_DIR / f'{split}{version}_{size_tag}_pad{padding}.pt'
    if not limit and cache_path.exists():
        cache = torch.load(cache_path, weights_only=True)
        if cache['names'] == df['image_name'].tolist():
            print(f'[cache] {cache_path.name} ({len(df)}장)')
            return cache['images'], cache['masks'], cache['is_normal']
        print(f'[cache] {cache_path.name} 내용이 split과 달라서 다시 만듭니다.')

    dataset = BatteryROIDataset(df, IMAGE_DIR, LABEL_DIR, size=size, padding=padding)
    images = torch.empty((len(df), 3, height, width), dtype=torch.uint8)
    masks = torch.empty((len(df), 1, height, width), dtype=torch.uint8)
    start = time.time()
    for i in range(len(df)):
        image, mask = dataset[i]
        images[i] = (image * 255).round().to(torch.uint8)
        masks[i] = mask.to(torch.uint8)
        if (i + 1) % 200 == 0:
            print(f'  {split}: {i + 1}/{len(df)} ({time.time() - start:.0f}s)', flush=True)
    is_normal = torch.tensor((df['is_normal'].astype(str) == 'True').to_numpy())

    if not limit:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        torch.save({'names': df['image_name'].tolist(), 'images': images,
                    'masks': masks, 'is_normal': is_normal}, cache_path)
        print(f'[cache] 저장: {cache_path.name}')
    return images, masks, is_normal


# ---------------------------------------------------------------- 증강 (GPU에서 배치 단위)

def rgb_to_gray(x):
    return (0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3])


def rotate_hue(x, angle):
    """YIQ 색공간에서 색상만 회전한다. angle: (B,) 라디안"""
    to_yiq = x.new_tensor([[0.299, 0.587, 0.114],
                           [0.596, -0.274, -0.322],
                           [0.211, -0.523, 0.312]])
    to_rgb = torch.linalg.inv(to_yiq)
    yiq = torch.einsum('ij,bjhw->bihw', to_yiq, x)
    c, s = torch.cos(angle).view(-1, 1, 1), torch.sin(angle).view(-1, 1, 1)
    i, q = yiq[:, 1].clone(), yiq[:, 2].clone()
    yiq[:, 1] = c * i - s * q
    yiq[:, 2] = s * i + c * q
    return torch.einsum('ij,bjhw->bihw', to_rgb, yiq)


def augment(images, masks, cfg):
    """images: float (B,3,H,W) [0,1], masks: float (B,1,H,W)"""
    if not cfg:
        return images, masks
    b = images.size(0)
    dev = images.device

    def uniform(lo, hi):
        return torch.empty(b, 1, 1, 1, device=dev).uniform_(lo, hi)

    if cfg.get('hflip'):
        flip = torch.rand(b, device=dev) < 0.5
        images[flip] = images[flip].flip(-1)
        masks[flip] = masks[flip].flip(-1)
    if cfg.get('vflip'):
        flip = torch.rand(b, device=dev) < 0.5
        images[flip] = images[flip].flip(-2)
        masks[flip] = masks[flip].flip(-2)
    if cfg.get('brightness'):
        r = cfg['brightness']
        images = images * uniform(1 - r, 1 + r)
    if cfg.get('contrast'):
        r = cfg['contrast']
        mean = rgb_to_gray(images).mean(dim=(2, 3), keepdim=True)
        images = (images - mean) * uniform(1 - r, 1 + r) + mean
    if cfg.get('saturation'):
        r = cfg['saturation']
        gray = rgb_to_gray(images)
        images = (images - gray) * uniform(1 - r, 1 + r) + gray
    if cfg.get('hue'):
        angle = torch.empty(b, device=dev).uniform_(-cfg['hue'], cfg['hue']) * 2 * math.pi
        images = rotate_hue(images, angle)
    return images.clamp(0, 1), masks


# ---------------------------------------------------------------- 손실

class BCEDiceLoss(nn.Module):
    """EXP 03과 같은 손실: 0.5 * BCE + 0.5 * (1 - Dice)"""

    def __init__(self, bce_weight=0.5):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()
        self.w = bce_weight

    def forward(self, logits, masks):
        probs = torch.sigmoid(logits)
        inter = (probs * masks).sum()
        dice = (2 * inter + 1e-6) / (probs.sum() + masks.sum() + 1e-6)
        return self.w * self.bce(logits, masks) + (1 - self.w) * (1 - dice)


def build_loss(name):
    if name == 'bce_dice':
        return BCEDiceLoss()
    if name == 'bce':
        return nn.BCEWithLogitsLoss()
    raise ValueError(f'알 수 없는 손실: {name}')


# ---------------------------------------------------------------- 학습/검증

def run_validation(model, loader, criterion, device, amp):
    """픽셀 Dice 등 + 정상 이미지 중 불량 픽셀이 하나라도 찍힌 비율(ROI 해상도 기준)"""
    model.eval()
    total_loss, n = 0.0, 0
    tp = fp = fn = tn = 0
    normal_fp, normal_n = 0, 0
    with torch.no_grad():
        for images, masks, is_normal in loader:
            images = images.to(device).float() / 255
            masks = masks.to(device).float()
            with torch.autocast(device.type, enabled=amp):
                logits = model(images)
                loss = criterion(logits.float(), masks)
            total_loss += loss.item() * images.size(0)
            n += images.size(0)
            preds = torch.sigmoid(logits.float()) >= 0.5
            t = masks.bool()
            tp += (preds & t).sum().item()
            fp += (preds & ~t).sum().item()
            fn += (~preds & t).sum().item()
            tn += (~preds & ~t).sum().item()
            nm = is_normal.to(device)
            normal_fp += preds[nm].flatten(1).any(1).sum().item()
            normal_n += nm.sum().item()
    metrics = calculate_metrics(tp, fp, fn, tn)
    metrics['loss'] = total_loss / max(n, 1)
    metrics['normal_fp_rate'] = normal_fp / normal_n if normal_n else float('nan')
    return metrics


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--epochs', type=int, help='config 값을 덮어쓴다 (동작 확인용)')
    parser.add_argument('--limit', type=int, help='split마다 이 장수만 사용 (동작 확인용, 캐시 안 씀)')
    parser.add_argument('--name-suffix', default='', help='실험 이름 뒤에 붙일 문자열')
    parser.add_argument('--seed', type=int, help='config의 seed를 바꾸고 실험 이름에 _s<seed>를 붙인다')
    args = parser.parse_args()

    cfg_path = Path(args.config)
    cfg = yaml.safe_load(cfg_path.read_text(encoding='utf-8'))
    if args.seed is not None:
        cfg['train']['seed'] = args.seed
        cfg['name'] += f'_s{args.seed}'
    name = cfg['name'] + args.name_suffix
    d, t = cfg['data'], cfg['train']
    epochs = args.epochs or t['epochs']

    set_seed(t.get('seed', 42))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    amp = device.type == 'cuda' and t.get('amp', True)
    print(f'실험: {name} | device: {device} | AMP: {amp}')

    tr = load_split('train', d['version'], d['size'], d['padding'], args.limit)
    va = load_split('validation', d['version'], d['size'], d['padding'], args.limit)
    print(f"Train {len(tr[0])}장 (정상 {int(tr[2].sum())}) | Validation {len(va[0])}장 (정상 {int(va[2].sum())})")

    g = torch.Generator().manual_seed(t.get('seed', 42))
    train_loader = DataLoader(TensorDataset(tr[0], tr[1]), batch_size=t['batch_size'],
                              shuffle=True, generator=g, pin_memory=device.type == 'cuda')
    # ROI 위치·크기 증강: 같은 generator로 사진 순서를 정하므로, seed가 같으면 기존 학습과 순서도 같다
    aug_cfg = dict(cfg.get('augment') or {})
    roi_amp = aug_cfg.pop('roi_jitter', 0)
    roi_source = None
    if roi_amp:
        df = pd.read_csv(SPLIT_DIR / f"train{d['version']}.csv", keep_default_na=False)
        if args.limit:
            df = df.groupby('is_normal', group_keys=False).head(args.limit // 2).reset_index(drop=True)
        tag = f"train{d['version']}_wide_pad{d['padding']}_amp{roi_amp}" + (f'_limit{args.limit}' if args.limit else '')
        roi_source = RoiJitterSource(df, IMAGE_DIR, LABEL_DIR, CACHE_DIR / tag.replace('.', 'p'), d['size'],
                                     d['padding'], roi_amp, t.get('seed', 42))
        train_loader = DataLoader(TensorDataset(torch.arange(len(df))), batch_size=t['batch_size'],
                                  shuffle=True, generator=g)
        print(f'ROI 위치·크기 증강: ±{roi_amp:.0%}')
    val_loader = DataLoader(TensorDataset(*va), batch_size=t['batch_size'] * 2, shuffle=False)

    model = build_model(cfg['model']).to(device)
    criterion = build_loss(t.get('loss', 'bce_dice'))
    optimizer = torch.optim.Adam(model.parameters(), lr=t['lr'],
                                 weight_decay=t.get('weight_decay', 0.0))
    scheduler = (torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
                 if t.get('scheduler') == 'cosine' else None)
    scaler = torch.amp.GradScaler(device.type, enabled=amp)

    ckpt_dir = PROJECT_ROOT / 'checkpoints' / name
    report_dir = PROJECT_ROOT / 'reports' / name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)
    for folder in (ckpt_dir, report_dir):
        if args.seed is None:
            shutil.copy(cfg_path, folder / 'config.yaml')
        else:
            (folder / 'config.yaml').write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding='utf-8')

    best_dice, history, start_epoch = -1.0, [], 1
    last_path = ckpt_dir / 'last_model.pth'
    if last_path.exists() and not args.limit:
        state = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        if scheduler and state.get('scheduler'):
            scheduler.load_state_dict(state['scheduler'])
        best_dice, history, start_epoch = state['best_dice'], state['history'], state['epoch'] + 1
        print(f'이어서 학습: epoch {start_epoch}부터')

    for epoch in range(start_epoch, epochs + 1):
        start = time.time()
        model.train()
        total, n = 0.0, 0
        if roi_source:
            roi_source.epoch = epoch
        for images, masks in (roi_source.batches(train_loader) if roi_source else train_loader):
            images = images.to(device, non_blocking=True).float() / 255
            masks = masks.to(device, non_blocking=True).float()
            images, masks = augment(images, masks, aug_cfg)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device.type, enabled=amp):
                logits = model(images)
            loss = criterion(logits.float(), masks)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            total += loss.item() * images.size(0)
            n += images.size(0)
        if scheduler:
            scheduler.step()

        m = run_validation(model, val_loader, criterion, device, amp)
        record = {'epoch': epoch, 'train_loss': total / n, 'val_loss': m['loss'],
                  'dice': m['dice'], 'iou': m['iou'], 'precision': m['precision'],
                  'recall': m['recall'], 'normal_fp_rate': m['normal_fp_rate'],
                  'lr': optimizer.param_groups[0]['lr'], 'time_sec': time.time() - start}
        history.append(record)

        if m['dice'] > best_dice:
            best_dice = m['dice']
            torch.save(model.state_dict(), ckpt_dir / 'best_model.pth')
        torch.save({'epoch': epoch, 'model': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict() if scheduler else None,
                    'best_dice': best_dice, 'history': history}, last_path)
        pd.DataFrame(history).to_csv(report_dir / 'history.csv', index=False)

        print(f"Epoch {epoch:02d}/{epochs} | train {record['train_loss']:.4f} | val {m['loss']:.4f} | "
              f"Dice {m['dice']:.4f} | Recall {m['recall']:.4f} | "
              f"정상 오탐 {m['normal_fp_rate']:.3f} | {record['time_sec']:.0f}s", flush=True)

    print(f'완료. 최고 Validation Dice: {best_dice:.4f} → {ckpt_dir / "best_model.pth"}')


if __name__ == '__main__':
    main()

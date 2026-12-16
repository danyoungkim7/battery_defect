"""이미지별 불량 점수 추출.

모델 예측 확률맵(원본 해상도로 복원)에서 OK/NG 판정에 쓸 점수를 뽑아 CSV로 저장한다.

사용 예:
    python src/score_images.py --exp roi_unet_224_bce_dice --split validation

Test split은 최종 평가(3단계)에서만 쓴다. 실수 방지를 위해 --allow-test 없이는 실행되지 않는다.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))

from dataset import create_mask  # noqa: E402
from inference import NamedEvaluationDataset, restore_probability  # noqa: E402
from roi_dataset import BatteryROIDataset, get_battery_bbox  # noqa: E402
from models import load_trained_model  # noqa: E402

IMAGE_DIR = PROJECT_ROOT / 'data/raw/selected/images'
LABEL_DIR = PROJECT_ROOT / 'data/processed/labels'
SPLIT_DIR = PROJECT_ROOT / 'data/processed/splits'

AREA_THRESHOLDS = (0.3, 0.5, 0.7)


def image_scores(probability):
    """확률맵 한 장에서 판정용 점수를 계산한다."""

    flat = probability.ravel()
    top100 = np.partition(flat, -100)[-100:]

    scores = {
        'max_prob': float(flat.max()),
        'top100_mean': float(top100.mean()),
    }

    for t in AREA_THRESHOLDS:

        pred = np.ascontiguousarray(probability >= t, dtype=np.uint8)
        n, _, stats, _ = cv2.connectedComponentsWithStats(pred, connectivity=8)
        areas = stats[1:, cv2.CC_STAT_AREA]

        key = f'{int(t * 100):03d}'
        scores[f'area_{key}'] = int(areas.sum())
        scores[f'largest_cc_{key}'] = int(areas.max()) if n > 1 else 0
        scores[f'n_cc_{key}'] = int(n - 1)

    return scores


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument('--exp', default='roi_unet_224_bce_dice')
    parser.add_argument('--split', default='validation',
                        choices=['train', 'validation', 'test'])
    parser.add_argument('--size', type=int, nargs='+',
                        help='입력 크기. 생략하면 checkpoints/<exp>/config.yaml 값 (없으면 224)')
    parser.add_argument('--padding', type=float,
                        help='ROI 여백. 생략하면 config 값 (없으면 0.05)')
    parser.add_argument('--batch-size', type=int, default=8)
    parser.add_argument('--version', default='', help="splits 버전 접미사. 예: '_v2'")
    parser.add_argument('--allow-test', action='store_true',
                        help='3단계 최종 평가에서만 사용')
    args = parser.parse_args()

    if args.split == 'test' and not args.allow_test:
        sys.exit('Test split은 최종 평가에서만 씁니다. 정말이면 --allow-test를 붙이세요.')

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 입력 크기와 ROI 여백은 학습 때와 같아야 한다 → 학습 config에서 읽는다
    cfg_path = PROJECT_ROOT / 'checkpoints' / args.exp / 'config.yaml'
    data_cfg = yaml.safe_load(cfg_path.read_text(encoding='utf-8'))['data'] if cfg_path.exists() else {}
    if args.size is None:
        args.size = data_cfg.get('size', 224)
    elif len(args.size) == 1:
        args.size = args.size[0]
    if args.padding is None:
        args.padding = data_cfg.get('padding', 0.05)
    print(f'입력 크기: {args.size}, ROI 여백: {args.padding}')

    df = pd.read_csv(SPLIT_DIR / f'{args.split}{args.version}.csv', keep_default_na=False)
    dataset = BatteryROIDataset(df, IMAGE_DIR, LABEL_DIR,
                                size=args.size, padding=args.padding)
    loader = DataLoader(NamedEvaluationDataset(dataset),
                        batch_size=args.batch_size, shuffle=False, num_workers=0)

    model = load_trained_model(PROJECT_ROOT / 'checkpoints' / args.exp, device)

    lookup = df.set_index('image_name', verify_integrity=True)
    records = []
    start = time.time()

    with torch.inference_mode():

        for images, _, names in loader:

            logits = model(images.to(device))

            for j, name in enumerate(names):

                label_path = LABEL_DIR / (Path(name).stem + '.json')
                with label_path.open(encoding='utf-8') as f:
                    label = json.load(f)

                target = create_mask(label_path).astype(bool)
                bbox = get_battery_bbox(label, padding=args.padding)
                probability = restore_probability(
                    logits[j:j + 1], target.shape, bbox=bbox)

                row = lookup.loc[name]
                records.append({
                    'image_name': name,
                    'battery_group': row['battery_group'],
                    'category': row['category'],
                    'is_normal': row['is_normal'] in (True, 'True'),
                    'defect_ratio_pct': float(row['defect_ratio_pct']),
                    'source': row['source'] if 'source' in row else 'selected_3000',
                    **image_scores(probability),
                })

            print(f'{len(records)}/{len(df)}  ({time.time() - start:.0f}s)', flush=True)

    out_dir = PROJECT_ROOT / 'reports' / args.exp
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f'image_scores_{args.split}{args.version}.csv'
    pd.DataFrame(records).to_csv(out_path, index=False)
    print('Saved:', out_path)


if __name__ == '__main__':
    main()

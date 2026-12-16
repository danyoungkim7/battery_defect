"""최종 평가: configs/final_decision.yaml의 모델·판정 규칙을 그대로 적용한다 (기준값을 다시 찾지 않는다).

사용 예:
    python src/final_evaluate.py --split test --allow-test          # 3단계: Test 한 번만
    python src/final_evaluate.py --split validation                 # Validation에서 같은 규칙 확인
    python src/final_evaluate.py --split validation --exp roi_unet_224_bce_dice --limit 20   # 동작 확인용

결과: reports/<모델>/final_<split>/
    summary.md               사람이 읽는 요약 (포트폴리오에 그대로 옮길 수 있게)
    summary.json             숫자 요약
    image_results.csv        사진별 점수·판정·픽셀 tp/fp/fn
    battery_results.csv      배터리별 판정
    category_metrics.csv     결함 유형별 IoU·Dice·Precision·Recall·사진 미검률
    size_metrics.csv         결함 크기별 같은 지표
    cost_sensitivity.csv     고정 기준에서 비용 비율·불량률별 기대 손실
    gallery/                 실패 사례(미검·과검)와 정상 판정 예시 이미지
                             초록 선 = 정답 결함, 빨강 = 모델 예측(p≥0.5)

Test는 한 번만: 결과 폴더가 이미 있으면 --force-rerun 없이는 다시 실행하지 않는다.
"""

import argparse
import json
import sys
import time
from datetime import datetime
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
from models import load_trained_model  # noqa: E402
from roi_dataset import BatteryROIDataset, get_battery_bbox  # noqa: E402
from score_images import image_scores  # noqa: E402
from auto_roi import find_battery_bbox  # noqa: E402

IMAGE_DIR = PROJECT_ROOT / 'data/raw/selected/images'
LABEL_DIR = PROJECT_ROOT / 'data/processed/labels'
SPLIT_DIR = PROJECT_ROOT / 'data/processed/splits'

SIZE_BINS = [0, 0.1, 0.5, 1.0, np.inf]
SIZE_LABELS = ['<0.1%', '0.1-0.5%', '0.5-1%', '>1%']
RATIOS = [10, 30, 100, 300, 1000]
DEFECT_RATES = [0.001, 0.005, 0.01, 0.02, 0.05, 0.10]
GALLERY_OK_SAMPLES = 6


def pixel_metrics(tp, fp, fn):
    eps = 1e-8
    return {'dice': 2 * tp / (2 * tp + fp + fn + eps), 'iou': tp / (tp + fp + fn + eps),
            'precision': tp / (tp + fp + eps), 'recall': tp / (tp + fn + eps)}


def group_metrics(df, key):
    rows = []
    for name, g in df.groupby(key, observed=False):
        if len(g) == 0:
            continue
        tp, fp, fn = g[['tp', 'fp', 'fn']].sum()
        rows.append({key: name, 'images': len(g), 'batteries': g['battery_group'].nunique(),
                     **pixel_metrics(tp, fp, fn),
                     'image_miss_rate': float((~g['ng']).mean())})
    return pd.DataFrame(rows)


def save_overlay(image_path, target, probability, bbox, out_path, title):
    """ROI 영역만 잘라서 정답(초록 윤곽)과 예측(빨강 반투명)을 겹친다."""
    image = cv2.imread(str(image_path))
    x1, y1, x2, y2 = bbox
    crop = image[y1:y2, x1:x2].copy()
    pred = (probability[y1:y2, x1:x2] >= 0.5)
    overlay = crop.copy()
    overlay[pred] = (0, 0, 255)
    crop = cv2.addWeighted(overlay, 0.45, crop, 0.55, 0)
    contours, _ = cv2.findContours(target[y1:y2, x1:x2].astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(crop, contours, -1, (0, 200, 0), 2)
    scale = 600 / crop.shape[0]
    crop = cv2.resize(crop, (max(1, int(crop.shape[1] * scale)), 600))
    canvas = np.full((660, max(crop.shape[1], 420), 3), 255, np.uint8)
    canvas[60:, :crop.shape[1]] = crop
    for k, line in enumerate(title.split('\n')):
        cv2.putText(canvas, line, (5, 22 + 26 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(out_path), canvas)


def md_table(df):
    """tabulate 없이 마크다운 표 만들기"""
    if len(df) == 0:
        return '-'
    cols = list(df.columns)
    fmt = lambda v: f'{v:.3f}' if isinstance(v, float) else str(v)
    lines = ['| ' + ' | '.join(cols) + ' |', '|' + '---|' * len(cols)]
    lines += ['| ' + ' | '.join(fmt(v) for v in row) + ' |' for row in df.itertuples(index=False)]
    return '\n'.join(lines)


def expected_cost(miss_rate, overkill_rate, p, c_miss, c_over):
    return p * miss_rate * c_miss + (1 - p) * overkill_rate * c_over


def bootstrap_battery(bat, p, c_miss, c_over, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    d = bat.loc[bat['has_defect'], 'ng'].to_numpy()
    n = bat.loc[bat['all_normal'], 'ng'].to_numpy()
    miss, over, cost = [], [], []
    for _ in range(n_boot):
        m = 1 - rng.choice(d, len(d)).mean() if len(d) else np.nan
        o = rng.choice(n, len(n)).mean() if len(n) else np.nan
        miss.append(m)
        over.append(o)
        cost.append(expected_cost(m, o, p, c_miss, c_over))
    q = lambda a: [float(x) for x in np.nanpercentile(a, [2.5, 97.5])]
    return q(miss), q(over), q(cost)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--decision', default='configs/final_decision.yaml')
    parser.add_argument('--split', default='validation', choices=['validation', 'test'])
    parser.add_argument('--version', default='_v2')
    parser.add_argument('--exp', help='동작 확인용: 판정 파일의 모델 대신 다른 모델 사용')
    parser.add_argument('--limit', type=int, help='동작 확인용: 앞에서부터 이 장수만')
    parser.add_argument('--auto-roi', action='store_true', help='라벨 대신 자동 ROI로 배터리 영역을 자른다 (배포 조건 확인)')
    parser.add_argument('--allow-test', action='store_true')
    parser.add_argument('--force-rerun', action='store_true')
    args = parser.parse_args()

    if args.split == 'test' and not args.allow_test:
        sys.exit('Test는 최종 평가에서 한 번만 씁니다. 정말이면 --allow-test를 붙이세요.')
    if args.split == 'test' and (args.exp or args.limit):
        sys.exit('Test에서는 판정 파일의 모델로, 전체 이미지만 평가합니다.')

    decision = yaml.safe_load((PROJECT_ROOT / args.decision).read_text(encoding='utf-8'))
    exp = args.exp or decision['model']
    score_key = decision['decision']['score']
    threshold = float(decision['decision']['threshold'])
    ca = decision['cost_assumption']
    p, c_miss, c_over = ca['defect_rate'], ca['cost_miss'], ca['cost_overkill']

    out_dir = PROJECT_ROOT / 'reports' / exp / f'final_{args.split}{"_autoroi" if args.auto_roi else ""}{"_limit" if args.limit else ""}'
    if args.split == 'test' and (out_dir / 'summary.json').exists() and not args.force_rerun:
        sys.exit(f'이미 Test 평가 결과가 있습니다: {out_dir}\n다시 평가하면 "Test 한 번만" 원칙이 깨집니다.')
    (out_dir / 'gallery').mkdir(parents=True, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt_dir = PROJECT_ROOT / 'checkpoints' / exp
    cfg_path = ckpt_dir / 'config.yaml'
    data_cfg = yaml.safe_load(cfg_path.read_text(encoding='utf-8'))['data'] if cfg_path.exists() else {}
    size, padding = data_cfg.get('size', 224), data_cfg.get('padding', 0.05)
    model = load_trained_model(ckpt_dir, device)

    df = pd.read_csv(SPLIT_DIR / f'{args.split}{args.version}.csv', keep_default_na=False)
    if args.limit:
        df = df.groupby('is_normal', group_keys=False).head(args.limit // 2).reset_index(drop=True)
    if 'source' not in df:
        df['source'] = 'selected_3000'
    auto_bbox = (lambda rgb: find_battery_bbox(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), padding=padding)) if args.auto_roi else None
    dataset = BatteryROIDataset(df, IMAGE_DIR, LABEL_DIR, size=size, padding=padding, bbox_fn=auto_bbox)
    loader = DataLoader(NamedEvaluationDataset(dataset), batch_size=8, shuffle=False, num_workers=0)
    lookup = df.set_index('image_name', verify_integrity=True)

    print(f'모델 {exp} | 입력 {size} | 판정: {score_key} >= {threshold} | split {args.split}{args.version} '
          f'| 이미지 {len(df)} | device {device}')

    records, ok_saved, start = [], {'defect': 0, 'normal': 0}, time.time()
    with torch.inference_mode():
        for images, _, names in loader:
            logits = model(images.to(device))
            for j, name in enumerate(names):
                row = lookup.loc[name]
                label_path = LABEL_DIR / (Path(name).stem + '.json')
                label = json.loads(label_path.read_text(encoding='utf-8'))
                target = create_mask(label_path).astype(bool)
                if args.auto_roi:
                    bbox = find_battery_bbox(cv2.imread(str(IMAGE_DIR / name)), padding=padding)
                else:
                    bbox = get_battery_bbox(label, padding=padding)
                prob = restore_probability(logits[j:j + 1].float(), target.shape, bbox=bbox)
                pred = prob >= 0.5
                sc = image_scores(prob)
                is_normal = str(row['is_normal']) == 'True'
                ng = sc[score_key] >= threshold
                records.append({
                    'image_name': name, 'battery_group': row['battery_group'],
                    'category': row['category'], 'is_normal': is_normal,
                    'defect_ratio_pct': float(row['defect_ratio_pct']), 'source': row['source'],
                    **sc, 'ng': bool(ng),
                    'tp': int((pred & target).sum()), 'fp': int((pred & ~target).sum()),
                    'fn': int((~pred & target).sum()),
                })

                kind = None
                if not is_normal and not ng:
                    kind = 'MISS'
                elif is_normal and ng:
                    kind = 'OVERKILL'
                elif ok_saved['defect' if not is_normal else 'normal'] < GALLERY_OK_SAMPLES:
                    ok_saved['defect' if not is_normal else 'normal'] += 1
                    kind = 'CORRECT'
                if kind:
                    title = (f"{kind} | {row['category']} | defect {row['defect_ratio_pct']:.3f}%\n"
                             f"{score_key}={sc[score_key]:.0f} (NG if >= {threshold:g})")
                    save_overlay(IMAGE_DIR / name, target, prob, bbox,
                                 out_dir / 'gallery' / f'{kind}_{Path(name).stem}.jpg', title)
            print(f'{len(records)}/{len(df)} ({time.time() - start:.0f}s)', flush=True)

    res = pd.DataFrame(records)
    res.to_csv(out_dir / 'image_results.csv', index=False)

    # 배터리 단위
    g = res.groupby('battery_group')
    bat = pd.DataFrame({'ng': g['ng'].any(), 'has_defect': g['is_normal'].apply(lambda s: (~s).any()),
                        'all_normal': g['is_normal'].all(), 'images': g.size(),
                        'max_score': g[score_key].max()})
    bat.to_csv(out_dir / 'battery_results.csv')
    n_def, n_nor = int(bat['has_defect'].sum()), int(bat['all_normal'].sum())
    missed = int((~bat.loc[bat['has_defect'], 'ng']).sum())
    overkilled = int(bat.loc[bat['all_normal'], 'ng'].sum())
    b_miss = missed / n_def if n_def else float('nan')
    b_over = overkilled / n_nor if n_nor else float('nan')
    cost = expected_cost(b_miss, b_over, p, c_miss, c_over)
    miss_ci, over_ci, cost_ci = bootstrap_battery(bat, p, c_miss, c_over)

    # 사진 단위
    normal, defect = res[res['is_normal']], res[~res['is_normal']]
    img = {'image_miss_rate': float((~defect['ng']).mean()) if len(defect) else None,
           'image_overkill_rate': float(normal['ng'].mean()) if len(normal) else None,
           'overkill_by_source': normal.groupby('source')['ng'].mean().round(4).to_dict()}

    # 유형별·크기별 (불량 사진만)
    cat = group_metrics(defect, 'category')
    cat.to_csv(out_dir / 'category_metrics.csv', index=False)
    defect = defect.assign(size=pd.cut(defect['defect_ratio_pct'], SIZE_BINS, labels=SIZE_LABELS, right=False))
    size_df = group_metrics(defect, 'size')
    size_df.to_csv(out_dir / 'size_metrics.csv', index=False)
    overall = pixel_metrics(*res[['tp', 'fp', 'fn']].sum())

    # 고정 기준에서 가정값 민감도
    sens = pd.DataFrame([{'ratio': r, 'defect_rate': dr,
                          'expected_cost_per_battery': expected_cost(b_miss, b_over, dr, c_over * r, c_over)}
                         for r in RATIOS for dr in DEFECT_RATES])
    sens.to_csv(out_dir / 'cost_sensitivity.csv', index=False)

    summary = {
        'evaluated_at': datetime.now().isoformat(timespec='seconds'),
        'model': exp, 'split': f'{args.split}{args.version}', 'limit': args.limit,
        'decision': {'score': score_key, 'threshold': threshold, 'unit': 'battery'},
        'images': len(res), 'normal_images': len(normal), 'defect_images': int((~res['is_normal']).sum()),
        'battery': {'defect_batteries': n_def, 'normal_batteries': n_nor,
                    'missed': missed, 'overkilled': overkilled,
                    'miss_rate': b_miss, 'miss_rate_ci95': miss_ci,
                    'overkill_rate': b_over, 'overkill_rate_ci95': over_ci,
                    'overkilled_batteries': list(bat.index[bat['all_normal'] & bat['ng']]),
                    'missed_batteries': list(bat.index[bat['has_defect'] & ~bat['ng']])},
        'cost': {'assumption': ca, 'expected_cost_per_battery': cost, 'ci95': cost_ci,
                 'per_10000_batteries': cost * 10000,
                 'no_inspection_all_ok': p * c_miss, 'no_inspection_all_ng': (1 - p) * c_over},
        'image': img, 'pixel_overall': overall,
    }
    (out_dir / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=float),
                                          encoding='utf-8')

    fmt = lambda v: f'{v:.1%}' if isinstance(v, float) and not np.isnan(v) else str(v)
    md = [f"# 최종 평가 — {exp} / {args.split}{args.version}" + (' (동작 확인용 일부)' if args.limit else ''),
          '',
          f"- 평가 시각: {summary['evaluated_at']}",
          f"- ROI: {'자동 ROI (라벨 미사용)' if args.auto_roi else '라벨 외곽선'}",
          f"- 판정 규칙: 배터리의 사진 중 하나라도 `{score_key}` ≥ {threshold:g} 이면 NG (configs/final_decision.yaml, 평가 전 고정)",
          f"- 이미지 {len(res)}장 (정상 {len(normal)}, 불량 {summary['defect_images']})",
          '',
          '## 배터리 단위',
          '',
          '| 지표 | 값 | 95% 구간 (배터리 bootstrap) |', '|---|---|---|',
          f"| 놓친 불량 배터리 | {missed} / {n_def} ({fmt(b_miss)}) | {fmt(miss_ci[0])} ~ {fmt(miss_ci[1])} |",
          f"| 과검 정상 배터리 | {overkilled} / {n_nor} ({fmt(b_over)}) | {fmt(over_ci[0])} ~ {fmt(over_ci[1])} |",
          f"| 배터리 1개당 기대 손실 | {cost:,.0f}원 | {cost_ci[0]:,.0f} ~ {cost_ci[1]:,.0f}원 |",
          f"| 참고: 검사 없이 전부 OK / 전부 NG | {p * c_miss:,.0f}원 / {(1 - p) * c_over:,.0f}원 | |",
          '',
          f"- 가정: 과검 {c_over:,}원, 미검 {c_miss:,}원, 불량률 {p:.1%} (실제 비용 자료 없음)",
          f"- 과검된 배터리: {summary['battery']['overkilled_batteries']}",
          f"- 놓친 배터리: {summary['battery']['missed_batteries']}",
          '',
          '## 사진 단위',
          '',
          f"- 불량 사진 미검률: {fmt(img['image_miss_rate'])}",
          f"- 정상 사진 과검률: {fmt(img['image_overkill_rate'])} (출처별: {img['overkill_by_source']})",
          f"- 픽셀 전체: Dice {overall['dice']:.3f}, IoU {overall['iou']:.3f}, Precision {overall['precision']:.3f}, Recall {overall['recall']:.3f}",
          '',
          '## 결함 유형별 (불량 사진)', '', md_table(cat),
          '', '## 결함 크기별 (불량 사진, 결함 면적 비율)', '',
          md_table(size_df),
          '', f"## 실패 사례 이미지: `gallery/` (MISS {int((~defect['ng']).sum())}장, OVERKILL {int(normal['ng'].sum())}장)"]
    (out_dir / 'summary.md').write_text('\n'.join(md) + '\n', encoding='utf-8')
    print('\n'.join(md))
    print('\n저장:', out_dir)


if __name__ == '__main__':
    main()

import numpy as np
import torch
import torch.nn.functional as F


def restore_probability(
    logits,
    original_shape,
    bbox=None,
    valid_box=None
):

    # 이미지 한 장만 입력받도록 검증
    assert logits.ndim == 4
    assert logits.shape[:2] == (1, 1), 'Single image only'

    probs = torch.sigmoid(logits)

    # Letterbox padding 제거
    if valid_box is not None:

        top, left, h, w = valid_box

        assert top >= 0 and left >= 0
        assert h > 0 and w > 0
        assert top + h <= probs.shape[-2]
        assert left + w <= probs.shape[-1]

        probs = probs[..., top:top + h, left:left + w]

    # 전체 이미지 모델
    if bbox is None:

        restored = F.interpolate(
            probs,
            size=original_shape,
            mode='bilinear',
            align_corners=False
        )

        return restored[0, 0].detach().cpu().numpy()

    # ROI 모델
    x1, y1, x2, y2 = bbox

    assert 0 <= x1 < x2 <= original_shape[1]
    assert 0 <= y1 < y2 <= original_shape[0]

    restored = F.interpolate(
        probs,
        size=(y2 - y1, x2 - x1),
        mode='bilinear',
        align_corners=False
    )

    probability = np.zeros(
        original_shape,
        dtype=np.float32
    )

    probability[y1:y2, x1:x2] = (
        restored[0, 0].detach().cpu().numpy()
    )

    return probability


def threshold_counts(probability, target, threshold=0.5):

    return threshold_counts_multi(
        probability, target, [threshold]
    )[0]


def threshold_counts_multi(probability, target, thresholds):

    assert probability.shape == target.shape

    target = target.astype(bool)

    pos = probability[target]
    neg = probability[~target]

    records = []

    for t in thresholds:

        if not 0 < t <= 1:
            raise ValueError('Threshold must be in (0, 1]')

        tp = int((pos >= t).sum())
        fp = int((neg >= t).sum())

        records.append({
            'threshold': t,
            'tp': tp,
            'fp': fp,
            'fn': pos.size - tp,
            'tn': neg.size - fp
        })

    return records

class NamedEvaluationDataset(torch.utils.data.Dataset):

    def __init__(self, dataset):

        self.dataset = dataset
        self.image_names = dataset.df['image_name'].tolist()

        assert len(self.dataset) == len(self.image_names)
        assert len(set(self.image_names)) == len(self.image_names)

    def __len__(self):

        return len(self.dataset)

    def __getitem__(self, idx):

        image, mask = self.dataset[idx]

        return image, mask, self.image_names[idx]


def evaluate_thresholds(
    model,
    dataset,
    metadata,
    label_dir,
    device,
    thresholds,
    batch_size=8,
    padding=0.05
):

    from pathlib import Path
    import json
    import pandas as pd
    from torch.utils.data import DataLoader
    from dataset import create_mask
    from roi_dataset import get_battery_bbox

    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0
    )

    lookup = metadata.set_index(
        'image_name',
        verify_integrity=True
    )

    records = []

    model.eval()

    with torch.no_grad():

        for batch_idx, (images, _, image_names) in enumerate(loader):

            logits = model(images.to(device))

            for j, image_name in enumerate(image_names):

                row = lookup.loc[image_name]

                label_path = Path(label_dir) / (
                    Path(image_name).stem + '.json'
                )

                with label_path.open(encoding='utf-8') as f:
                    label = json.load(f)

                target = create_mask(label_path).astype(bool)

                bbox = get_battery_bbox(label, padding=padding)

                probability = restore_probability(
                    logits[j:j+1],
                    target.shape,
                    bbox=bbox
                )

                counts_list = threshold_counts_multi(
                    probability,
                    target,
                    thresholds
                )

                for counts in counts_list:

                    records.append({
                        'image_name': image_name,
                        'battery_group': row['battery_group'],
                        'category': row['category'],
                        'defect_ratio_pct': row['defect_ratio_pct'],
                        **counts
                    })

            if (batch_idx + 1) % 10 == 0:

                print(
                    f'Batch {batch_idx + 1}/{len(loader)}'
                )

    return pd.DataFrame(records)


def component_confidence_counts(
    probability,
    target,
    threshold,
    rules
):

    import cv2

    assert probability.shape == target.shape
    assert 0 < threshold <= 1

    target = target.astype(bool)

    pred = np.ascontiguousarray(
        probability >= threshold,
        dtype=np.uint8
    )

    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        pred,
        connectivity=8
    )

    # 연결 영역별 면적
    areas = stats[:, cv2.CC_STAT_AREA]

    # 연결 영역별 최대 결함 확률
    peaks = np.zeros(n, dtype=np.float32)

    foreground = pred.astype(bool)

    np.maximum.at(
        peaks,
        labels[foreground],
        probability[foreground]
    )

    # 연결 영역과 정답의 겹치는 픽셀 수
    overlaps = np.bincount(
        labels[target],
        minlength=n
    )

    positive_pixels = int(target.sum())
    negative_pixels = target.size - positive_pixels

    records = []

    for min_area, small_area, high_conf in rules:

        assert 1 <= small_area <= min_area
        assert threshold <= high_conf <= 1

        keep = (
            (areas >= min_area) |
            (
                (areas >= small_area) &
                (peaks >= high_conf)
            )
        )

        keep[0] = False

        tp = int(overlaps[keep].sum())
        fp = int(areas[keep].sum()) - tp

        records.append({
            'threshold': threshold,
            'min_area': min_area,
            'small_area': small_area,
            'high_conf': high_conf,
            'tp': tp,
            'fp': fp,
            'fn': positive_pixels - tp,
            'tn': negative_pixels - fp
        })

    return records

import pandas as pd

SIZE_RANGES = [
    ('Under 0.1%', 0, 0.1),
    ('0.1 - 0.5%', 0.1, 0.5),
    ('0.5 - 1.0%', 0.5, 1.0),
    ('Over 1.0%', 1.0, float('inf'))
]

def overall_metrics(df):

    counts = df[['tp', 'fp', 'fn', 'tn']].sum()

    tp = counts['tp']
    fp = counts['fp']
    fn = counts['fn']

    eps = 1e-8

    return {
        'dice': 2 * tp / (2 * tp + fp + fn + eps),
        'iou': tp / (tp + fp + fn + eps),
        'precision': tp / (tp + fp + eps),
        'recall': tp / (tp + fn + eps)
    }

def size_metrics(df):

    records = []

    for name, lower, upper in SIZE_RANGES:

        subset = df[
            (df['category'] != 'Normal') &
            (df['defect_ratio_pct'] >= lower) &
            (df['defect_ratio_pct'] < upper)
        ]

        records.append({
            'defect_size': name,
            'images': len(subset),
            **overall_metrics(subset)
        })

    return pd.DataFrame(records)

def normal_metrics(df, min_area=1):

    normal = df[df['category'] == 'Normal']

    return {
        'normal_images': len(normal),
        'false_positive_images': (
            normal['fp'] >= min_area
        ).sum(),
        'image_fpr': (
            normal['fp'] >= min_area
        ).mean(),
        'pixel_fpr': normal['fp'].sum() /
                     (normal['fp'] + normal['tn']).sum()
    }

def evaluate_model(df, min_area=1):

    return {
        'overall': overall_metrics(df),
        'by_size': size_metrics(df),
        'normal': normal_metrics(df, min_area)
    }


# Battery-level bootstrap
import numpy as np


def battery_bootstrap(df, n_boot=5000, seed=42):

    grouped = df.groupby('battery_group', sort=True)[
        ['tp', 'fp', 'fn', 'tn']
    ].sum()

    counts = grouped.to_numpy(dtype=np.int64)

    n_batteries = len(counts)

    rng = np.random.default_rng(seed)

    sampled_indices = rng.integers(
        0, n_batteries,
        size=(n_boot, n_batteries)
    )

    sampled_counts = counts[sampled_indices].sum(axis=1)

    tp, fp, fn, tn = sampled_counts.T

    def safe_divide(a, b):
        return np.divide(
            a, b,
            out=np.full(a.shape, np.nan, dtype=float),
            where=b > 0
        )

    return pd.DataFrame({
        'dice': safe_divide(2 * tp, 2 * tp + fp + fn),
        'iou': safe_divide(tp, tp + fp + fn),
        'precision': safe_divide(tp, tp + fp),
        'recall': safe_divide(tp, tp + fn)
    })


def normal_bootstrap(df, n_boot=5000, seed=42, min_area=1):

    normal = df[df['category'] == 'Normal'].copy()

    normal['is_fp'] = normal['fp'] >= min_area
    normal['pixels'] = normal['fp'] + normal['tn']

    grouped = normal.groupby('battery_group').agg(
        images=('image_name', 'size'),
        false_positive_images=('is_fp', 'sum'),
        fp_pixels=('fp', 'sum'),
        total_pixels=('pixels', 'sum')
    )

    counts = grouped.to_numpy(dtype=np.int64)

    rng = np.random.default_rng(seed)

    indices = rng.integers(
        0, len(counts),
        size=(n_boot, len(counts))
    )

    sampled = counts[indices].sum(axis=1)

    return pd.DataFrame({
        'image_fpr': sampled[:, 1] / sampled[:, 0],
        'pixel_fpr': sampled[:, 2] / sampled[:, 3]
    })



def paired_bootstrap(df_a, df_b, n_boot=5000, seed=42):

    cols = ['tp', 'fp', 'fn', 'tn']

    # 동일한 이미지와 배터리를 평가했는지 검증
    keys = ['image_name', 'battery_group']

    pd.testing.assert_frame_equal(
        df_a[keys].sort_values('image_name').reset_index(drop=True),
        df_b[keys].sort_values('image_name').reset_index(drop=True)
    )

    ga = df_a.groupby('battery_group', sort=True)[cols].sum()
    gb = df_b.groupby('battery_group', sort=True)[cols].sum()

    assert ga.index.equals(gb.index)
    assert len(ga) > 0

    rng = np.random.default_rng(seed)

    # 두 모델이 공유하는 배터리 추출 인덱스
    indices = rng.integers(
        0, len(ga),
        size=(n_boot, len(ga))
    )

    counts_a = ga.to_numpy(dtype=np.int64)[indices].sum(axis=1)
    counts_b = gb.to_numpy(dtype=np.int64)[indices].sum(axis=1)

    def calculate(counts):

        tp, fp, fn, tn = counts.T

        def divide(a, b):
            return np.divide(
                a, b,
                out=np.full(a.shape, np.nan, dtype=float),
                where=b > 0
            )

        return pd.DataFrame({
            'dice': divide(2 * tp, 2 * tp + fp + fn),
            'iou': divide(tp, tp + fp + fn),
            'precision': divide(tp, tp + fp),
            'recall': divide(tp, tp + fn)
        })

    return calculate(counts_b) - calculate(counts_a)


def image_level_metrics(df):

    defective = df[df['category'] != 'Normal'].copy()

    denominator = (
        2 * defective['tp'] +
        defective['fp'] +
        defective['fn']
    )

    image_dice = (
        2 * defective['tp'] /
        denominator.replace(0, np.nan)
    )

    return {
        'images': len(defective),
        'batteries': defective['battery_group'].nunique(),
        'micro_dice': overall_metrics(defective)['dice'],
        'macro_dice': image_dice.mean(),
        'hit_rate': (defective['tp'] > 0).mean()
    }
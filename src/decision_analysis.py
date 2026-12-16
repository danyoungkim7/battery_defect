"""이미지 점수로 OK/NG 판정 기준을 정하고 미검·과검을 분석한다.

입력: reports/<exp>/image_scores_<split>.csv (src/score_images.py 결과)
출력: reports/<exp>/decision/ 아래 CSV와 그림

판정 규칙: 점수 >= 기준값 이면 NG.
- 미검률(image_miss): 불량 이미지 중 OK로 판정된 비율
- 과검률(image_overkill): 정상 이미지 중 NG로 판정된 비율
- 배터리 미검률(battery_miss): 불량 이미지가 하나라도 있는 배터리 중,
  어떤 이미지도 NG로 판정되지 않은 배터리 비율

사용 예:
    python src/decision_analysis.py --exp roi_unet_224_bce_dice --split validation
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SCORES = {
    'max_prob': '최대 확률',
    'top100_mean': '상위 100픽셀 평균 확률',
    'largest_cc_050': '최대 덩어리 면적 (p≥0.5)',
    'largest_cc_030': '최대 덩어리 면적 (p≥0.3)',
    'area_050': '전체 불량 면적 (p≥0.5)',
}

MISS_TARGETS = (0.02, 0.05, 0.10, 0.20)

SIZE_BINS = [0, 0.1, 0.5, 1.0, np.inf]
SIZE_LABELS = ['<0.1%', '0.1-0.5%', '0.5-1%', '>1%']


def candidate_thresholds(values):
    """점수 값 자체를 기준 후보로 쓴다 (모든 동작점을 빠짐없이 탐색)."""
    v = np.unique(values)
    return v[v > 0]


def metrics_at(df, score, t):

    ng = df[score].to_numpy() >= t
    defect = ~df['is_normal'].to_numpy()

    out = {
        'threshold': t,
        'image_miss': float((~ng & defect).sum() / max(defect.sum(), 1)),
        'image_overkill': float((ng & ~defect).sum() / max((~defect).sum(), 1)),
    }

    flagged = pd.Series(ng, index=df.index).groupby(df['battery_group']).any()
    has_defect = pd.Series(defect, index=df.index).groupby(df['battery_group']).any()
    out['battery_miss'] = float((~flagged[has_defect]).mean())
    out['missed_batteries'] = int((~flagged[has_defect]).sum())

    # 정상 사진 출처별 과검률 (촬영 회차·배터리 상태 차이를 외웠는지 확인용)
    # selected_3000: 9월 촬영, 다른 각도에 결함이 있는 배터리의 정상 각도 사진이 대부분
    # aihub_vs_normal: 10월 촬영, 모든 사진이 정상인 배터리
    if 'source' in df:
        for src, key in (('selected_3000', 'overkill_v1_normals'),
                         ('aihub_vs_normal', 'overkill_new_normals')):
            m = (~defect) & (df['source'].to_numpy() == src)
            out[key] = float(ng[m].mean()) if m.any() else float('nan')

    # 배터리 과검률: 모든 사진이 정상인 배터리 중 사진 하나라도 NG로 판정된 비율
    # (splits v1에서는 이런 배터리가 거의 없어서 의미가 없다)
    all_normal = ~has_defect
    out['normal_batteries'] = int(all_normal.sum())
    out['battery_overkill'] = (float(flagged[all_normal].mean())
                               if all_normal.any() else float('nan'))

    return out


def sweep(df, score):

    rows = [metrics_at(df, score, t) for t in candidate_thresholds(df[score])]
    curve = pd.DataFrame(rows)
    curve.insert(0, 'score', score)
    return curve


def operating_points(curve, df):

    rows = []
    for target in MISS_TARGETS:
        ok = curve[curve['image_miss'] <= target]
        if ok.empty:
            continue
        best = ok.sort_values(['image_overkill', 'threshold'],
                              ascending=[True, False]).iloc[0]
        rows.append({'miss_target': target, **best.to_dict()})

    # 배터리 미검 0을 지키는 가장 과검이 적은 기준
    ok = curve[curve['missed_batteries'] == 0]
    if not ok.empty:
        best = ok.sort_values(['image_overkill', 'threshold'],
                              ascending=[True, False]).iloc[0]
        rows.append({'miss_target': 'battery_miss=0', **best.to_dict()})

    return pd.DataFrame(rows)


def cluster_bootstrap(df, score, t, n_boot=2000, seed=42):
    """배터리 단위로 다시 뽑는 bootstrap (같은 배터리 이미지끼리 상관이 있으므로)."""

    rng = np.random.default_rng(seed)
    groups = df.groupby('battery_group').indices
    normal_groups = [g for g, idx in groups.items() if df['is_normal'].iloc[idx].any()]
    defect_groups = [g for g, idx in groups.items() if (~df['is_normal'].iloc[idx]).any()]

    ng = df[score].to_numpy() >= t
    defect = ~df['is_normal'].to_numpy()

    def rate(sample, mask_fn):
        idx = np.concatenate([groups[g] for g in sample])
        m = mask_fn(idx)
        return (ng[idx][m]).mean() if m.any() else np.nan

    miss, over = [], []
    for _ in range(n_boot):
        s_def = rng.choice(defect_groups, size=len(defect_groups), replace=True)
        s_nor = rng.choice(normal_groups, size=len(normal_groups), replace=True)
        miss.append(1 - rate(s_def, lambda i: defect[i]))
        over.append(rate(s_nor, lambda i: ~defect[i]))

    q = lambda a: np.nanpercentile(a, [2.5, 97.5])
    return q(miss), q(over), len(normal_groups), len(defect_groups)


def size_breakdown(df, score, t):

    d = df[~df['is_normal']].copy()
    d['size'] = pd.cut(d['defect_ratio_pct'], SIZE_BINS, labels=SIZE_LABELS, right=False)
    d['caught'] = d[score] >= t
    return (d.groupby('size', observed=False)['caught']
              .agg(images='size', detected='sum')
              .assign(miss_rate=lambda x: 1 - x['detected'] / x['images'])
              .reset_index())


def plot_curves(curves, out_path):

    plt.rcParams['font.family'] = ['Malgun Gothic', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    fig, ax = plt.subplots(figsize=(7, 5))
    for score, c in curves.groupby('score', sort=False):
        c = c.sort_values('image_overkill')
        ax.step(c['image_overkill'] * 100, c['image_miss'] * 100,
                where='post', label=SCORES[score])
    for target in MISS_TARGETS:
        ax.axhline(target * 100, color='gray', lw=0.6, ls=':')
    ax.set_xlabel('과검률: 정상 이미지를 NG로 판정한 비율 (%)')
    ax.set_ylabel('미검률: 불량 이미지를 OK로 판정한 비율 (%)')
    ax.set_title('Validation 이미지 단위 미검-과검 곡선 (EXP 03)')
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 60)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():

    parser = argparse.ArgumentParser()
    parser.add_argument('--exp', default='roi_unet_224_bce_dice')
    parser.add_argument('--split', default='validation')
    parser.add_argument('--version', default='', help="splits 버전 접미사. 예: '_v2'")
    args = parser.parse_args()

    exp_dir = PROJECT_ROOT / 'reports' / args.exp
    tag = f'{args.split}{args.version}'
    df = pd.read_csv(exp_dir / f'image_scores_{tag}.csv')
    out_dir = exp_dir / 'decision'
    out_dir.mkdir(exist_ok=True)

    print(f"이미지 {len(df)}장 (정상 {df['is_normal'].sum()}, 불량 {(~df['is_normal']).sum()}), "
          f"배터리 {df['battery_group'].nunique()}개")

    curves = pd.concat([sweep(df, s) for s in SCORES], ignore_index=True)
    curves.to_csv(out_dir / f'curves_{tag}.csv', index=False)

    ops = []
    for s in SCORES:
        op = operating_points(curves[curves['score'] == s], df)
        ops.append(op)
    ops = pd.concat(ops, ignore_index=True)

    ci_rows = []
    for _, r in ops.iterrows():
        (m_lo, m_hi), (o_lo, o_hi), n_nor, n_def = cluster_bootstrap(df, r['score'], r['threshold'])
        ci_rows.append({'miss_ci': f'{m_lo:.3f}-{m_hi:.3f}',
                        'overkill_ci': f'{o_lo:.3f}-{o_hi:.3f}'})
    ops = pd.concat([ops, pd.DataFrame(ci_rows)], axis=1)
    ops.to_csv(out_dir / f'operating_points_{tag}.csv', index=False)

    pd.set_option('display.width', 200)
    print(ops[['score', 'miss_target', 'threshold', 'image_miss', 'image_overkill',
               'miss_ci', 'overkill_ci', 'battery_miss', 'missed_batteries',
               'battery_overkill', 'normal_batteries']
             + [c for c in ('overkill_v1_normals', 'overkill_new_normals') if c in ops]].round(3).to_string())
    print(f'(bootstrap: 정상 이미지가 있는 배터리 {n_nor}개, 불량 이미지가 있는 배터리 {n_def}개)')

    sizes = []
    for _, r in ops.iterrows():
        sb = size_breakdown(df, r['score'], r['threshold'])
        sb.insert(0, 'miss_target', r['miss_target'])
        sb.insert(0, 'score', r['score'])
        sizes.append(sb)
    pd.concat(sizes).to_csv(out_dir / f'size_miss_{tag}.csv', index=False)

    plot_curves(curves, out_dir / f'miss_overkill_curve_{tag}.png')
    print('Saved to', out_dir)


if __name__ == '__main__':
    main()

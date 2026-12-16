"""미검·과검 비용을 고려한 판정 기준(임계값) 찾기.

판정 단위: 배터리. 배터리의 사진 중 하나라도 점수 >= 기준이면 그 배터리는 NG.
  배터리 점수 = 그 배터리 사진 점수의 최댓값 → 기준값을 배터리 점수로 훑는다.

배터리 1개당 기대 손실
  = 불량률 × 미검률 × 미검 비용 + (1 − 불량률) × 과검률 × 과검 비용
  - 미검률: 불량 배터리(불량 사진이 하나라도 있는 배터리) 중 OK로 판정된 비율
  - 과검률: 정상 배터리(모든 사진이 정상인 배터리) 중 NG로 판정된 비율

주의 (가정임을 반드시 밝힌다)
- 비용은 실제 자료가 없어 가정한 값이다. 기본: 과검 5,000원, 미검 500,000원 (100배).
- 불량률도 가정한 값이다. Validation의 불량 배터리 비율(약 58%)은 실제 공장과 전혀 다르므로 쓰지 않는다.
- 그래서 비용 비율 × 불량률 두 축으로 민감도를 함께 보고한다.
- Validation의 불량 배터리는 66개, 정상 배터리는 48개뿐이라 미검률은 1/66(1.5%), 과검률은 1/48(2.1%) 단위로만
  측정된다. 기준값 선택은 이 해상도의 한계를 가진다.

사용 예:
    python src/cost_analysis.py --exp exp07_smp_r34_v2_aug exp06_unet_v2 --score largest_cc_050
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = PROJECT_ROOT / 'reports' / 'cost_analysis'

BASE_COST_FP = 5_000        # 정상 배터리를 불량으로 판정 (가정)
BASE_COST_FN = 500_000      # 불량 배터리를 정상으로 판정 (가정)
BASE_DEFECT_RATE = 0.01     # 불량률 1% (가정)

RATIOS = [10, 30, 100, 300, 1000]                      # 미검 비용 / 과검 비용
DEFECT_RATES = [0.001, 0.005, 0.01, 0.02, 0.05, 0.10]  # 불량률

EXP_LABELS = {
    'roi_unet_224_bce_dice': 'EXP 03',
    'exp05_smp_r34_v1': 'EXP 05',
    'exp06_unet_v2': 'EXP 06',
    'exp07_smp_r34_v2_aug': 'EXP 07',
    'exp08_smp_r34_v2_aug_608': 'EXP 08',
}



def battery_table(scores, score):
    """배터리별 점수(사진 점수 최댓값)와 정답 종류"""
    g = scores.groupby('battery_group')
    b = pd.DataFrame({
        'score': g[score].max(),
        'has_defect': g['is_normal'].apply(lambda s: (~s).any()),
        'all_normal': g['is_normal'].all(),
    })
    return b


def battery_rates(b):
    """가능한 모든 기준값에서 배터리 미검률·과검률"""
    thresholds = np.unique(np.concatenate([[0.0], b['score'].to_numpy(), [np.inf]]))
    defect = b.loc[b['has_defect'], 'score'].to_numpy()
    normal = b.loc[b['all_normal'], 'score'].to_numpy()
    rows = []
    for t in thresholds:
        rows.append({
            'threshold': t,
            'miss_rate': float((defect < t).mean()),
            'overkill_rate': float((normal >= t).mean()),
            'missed': int((defect < t).sum()),
            'overkilled': int((normal >= t).sum()),
        })
    return pd.DataFrame(rows), len(defect), len(normal)


def expected_cost(rates, p, c_fn, c_fp):
    return p * rates['miss_rate'] * c_fn + (1 - p) * rates['overkill_rate'] * c_fp


def best_threshold(rates, p, c_fn, c_fp):
    cost = expected_cost(rates, p, c_fn, c_fp)
    # 손실이 같으면 미검이 적은 쪽(더 낮은 기준)을 고른다
    i = cost.round(6).idxmin()
    best = rates.loc[i].to_dict()
    best['expected_cost'] = float(cost[i])
    return best


def bootstrap_cost(b, t, p, c_fn, c_fp, n_boot=2000, seed=42):
    """배터리를 다시 뽑아 기대 손실의 95% 구간"""
    rng = np.random.default_rng(seed)
    defect = b.loc[b['has_defect'], 'score'].to_numpy()
    normal = b.loc[b['all_normal'], 'score'].to_numpy()
    costs = []
    for _ in range(n_boot):
        d = rng.choice(defect, len(defect))
        n = rng.choice(normal, len(normal))
        costs.append(p * (d < t).mean() * c_fn + (1 - p) * (n >= t).mean() * c_fp)
    return np.percentile(costs, [2.5, 97.5])


def robust_threshold(b, p, c_fn, c_fp, n_boot=1000, seed=42):
    """배터리를 다시 뽑아(bootstrap) 평균 기대 손실이 가장 낮은 기준값.
    Validation 한 번의 우연(배터리 1~2개)에 덜 흔들리게 하려는 것. 최종 모델 선택 규칙에 쓴다."""
    rng = np.random.default_rng(seed)
    defect = b.loc[b['has_defect'], 'score'].to_numpy()
    normal = b.loc[b['all_normal'], 'score'].to_numpy()
    ts = np.unique(np.concatenate([defect, normal]))
    costs = np.empty((n_boot, len(ts)))
    for i in range(n_boot):
        d = rng.choice(defect, len(defect))
        n = rng.choice(normal, len(normal))
        costs[i] = p * (d[:, None] < ts).mean(0) * c_fn + (1 - p) * (n[:, None] >= ts).mean(0) * c_fp
    mean = costs.mean(0)
    j = int(mean.argmin())
    lo, hi = np.percentile(costs[:, j], [2.5, 97.5])
    t = float(ts[j])
    return {'robust_threshold': t, 'robust_cost': float(mean[j]), 'robust_ci': f'{lo:,.0f}-{hi:,.0f}',
            'robust_missed': int((defect < t).sum()), 'robust_overkilled': int((normal >= t).sum())}


def setup_font():
    plt.rcParams['font.family'] = ['Malgun Gothic', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False


def plot_cost_curve(rates, label, p, c_fn, c_fp, best, out_path, score):
    setup_font()
    r = rates[np.isfinite(rates['threshold'])].copy()
    fn_part = p * r['miss_rate'] * c_fn
    fp_part = (1 - p) * r['overkill_rate'] * c_fp
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    x = np.log10(r['threshold'].clip(lower=1)) if score.startswith(('largest', 'area')) else r['threshold']
    ax.step(x, fn_part + fp_part, where='post', color='black', lw=2, label='기대 손실 (합계)')
    ax.step(x, fn_part, where='post', color='tab:red', ls='--', label='미검 손실')
    ax.step(x, fp_part, where='post', color='tab:blue', ls='--', label='과검 손실')
    bx = np.log10(max(best['threshold'], 1)) if score.startswith(('largest', 'area')) else best['threshold']
    ax.axvline(bx, color='gray', ls=':', lw=1)
    ax.annotate(f"최적 기준 {best['threshold']:.0f}\n배터리 1개당 {best['expected_cost']:,.0f}원",
                xy=(bx, best['expected_cost']), xytext=(10, 25), textcoords='offset points', fontsize=9)
    ax.set_xlabel('판정 기준: 최대 결함 덩어리 면적 (log10 px)' if score.startswith(('largest', 'area')) else f'판정 기준 ({score})')
    ax.set_ylabel('배터리 1개당 기대 손실 (원)')
    ax.set_title(f'{label}: 미검 {c_fn:,}원 / 과검 {c_fp:,}원 / 불량률 {p:.1%} (모두 가정)')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_sensitivity(grid, label, out_path):
    """비용 비율 × 불량률별 최적 기준에서의 미검률·과검률·손실"""
    setup_font()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    specs = [('threshold', '최적 기준 (덩어리 면적 px)', '{:.0f}'),
             ('miss_rate', '그때 배터리 미검률', '{:.1%}'),
             ('overkill_rate', '그때 배터리 과검률', '{:.1%}')]
    for ax, (col, title, fmt) in zip(axes, specs):
        piv = grid.pivot(index='defect_rate', columns='ratio', values=col)
        im = ax.imshow(piv.to_numpy(dtype=float), cmap='viridis', aspect='auto')
        ax.set_xticks(range(len(piv.columns)), [f'{c}배' for c in piv.columns])
        ax.set_yticks(range(len(piv.index)), [f'{v:.1%}' for v in piv.index])
        ax.set_xlabel('미검 비용 / 과검 비용')
        ax.set_ylabel('불량률')
        ax.set_title(title)
        for i in range(piv.shape[0]):
            for j in range(piv.shape[1]):
                v = piv.iloc[i, j]
                ax.text(j, i, fmt.format(v), ha='center', va='center', fontsize=8,
                        color='white' if im.norm(v) < 0.5 else 'black')
    fig.suptitle(f'{label}: 비용 비율·불량률에 따른 최적 판정 기준 (가정값 민감도)')
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp', nargs='+', default=['exp07_smp_r34_v2_aug'])
    parser.add_argument('--score', default='largest_cc_050')
    parser.add_argument('--split', default='validation')
    parser.add_argument('--version', default='_v2')
    parser.add_argument('--cost-fp', type=float, default=BASE_COST_FP)
    parser.add_argument('--cost-fn', type=float, default=BASE_COST_FN)
    parser.add_argument('--defect-rate', type=float, default=BASE_DEFECT_RATE)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    p, c_fn, c_fp = args.defect_rate, args.cost_fn, args.cost_fp
    summary = []

    for exp in args.exp:
        label = EXP_LABELS.get(exp, exp)
        scores = pd.read_csv(PROJECT_ROOT / 'reports' / exp / f'image_scores_{args.split}{args.version}.csv')
        b = battery_table(scores, args.score)
        rates, n_def, n_nor = battery_rates(b)
        rates.to_csv(OUT_DIR / f'battery_rates_{exp}_{args.score}.csv', index=False)

        best = best_threshold(rates, p, c_fn, c_fp)
        lo, hi = bootstrap_cost(b, best['threshold'], p, c_fn, c_fp)
        summary.append({
            'exp': label, 'score': args.score,
            'defect_batteries': n_def, 'normal_batteries': n_nor,
            'best_threshold': best['threshold'],
            'missed': f"{best['missed']}/{n_def}", 'overkilled': f"{best['overkilled']}/{n_nor}",
            'miss_rate': best['miss_rate'], 'overkill_rate': best['overkill_rate'],
            'cost_per_battery': best['expected_cost'], 'cost_ci': f'{lo:,.0f}-{hi:,.0f}',
            'cost_per_10k': best['expected_cost'] * 10_000,
            **robust_threshold(b, p, c_fn, c_fp),
        })
        plot_cost_curve(rates, label, p, c_fn, c_fp, best,
                        OUT_DIR / f'cost_curve_{exp}_{args.score}.png', args.score)

        grid = []
        for ratio in RATIOS:
            for dr in DEFECT_RATES:
                bt = best_threshold(rates, dr, c_fp * ratio, c_fp)
                grid.append({'ratio': ratio, 'defect_rate': dr, **bt})
        grid = pd.DataFrame(grid)
        grid.to_csv(OUT_DIR / f'sensitivity_{exp}_{args.score}.csv', index=False)
        plot_sensitivity(grid, label, OUT_DIR / f'sensitivity_{exp}_{args.score}.png')

    # 참고: 검사를 안 하고 전부 OK / 전부 NG로 보낼 때의 손실
    summary.append({'exp': '검사 없음: 전부 OK', 'cost_per_battery': p * c_fn, 'cost_per_10k': p * c_fn * 10_000})
    summary.append({'exp': '검사 없음: 전부 NG', 'cost_per_battery': (1 - p) * c_fp, 'cost_per_10k': (1 - p) * c_fp * 10_000})

    s = pd.DataFrame(summary)
    s.to_csv(OUT_DIR / f'summary_{args.score}.csv', index=False)
    pd.set_option('display.width', 250)
    print(f'가정: 과검 {c_fp:,.0f}원, 미검 {c_fn:,.0f}원, 불량률 {p:.1%} | 점수: {args.score}')
    print(s.round(4).to_string(index=False))
    print('Saved to', OUT_DIR)


if __name__ == '__main__':
    main()

"""7단계 진단 그림 (reports/diagnosis/confirmatory/ 의 표에서 그린다).

사용 예:
    python src/flip_diagnosis_figures.py
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

try:
    import koreanize_matplotlib  # noqa: F401  (한글 글꼴)
except ImportError:
    plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams.update({'axes.unicode_minus': False, 'figure.dpi': 200, 'font.size': 10, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.edgecolor': '#bbbbbb', 'text.color': '#191919',
                     'axes.labelcolor': '#666666', 'xtick.color': '#666666', 'ytick.color': '#191919'})
BLUE, ORANGE, GRAY = '#257de0', '#f47230', '#b5b5b5'

NAMES = {'2a_scale': '②-a 배율', '2a_grid': '②-a 표본 격자', '3_downsampling': '③ 다운샘플링',
         '3_context_padding': '③ 가장자리·패딩', '2b_restore': '②-b 확률맵 복원', '4_binarize': '④ 이진화',
         '5_component': '⑤ 연결 요소'}


def impact(src, out):
    d = pd.read_csv(src / 'stage_impact.csv').set_index('cause').loc[list(NAMES)][::-1] * 1.0
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    for i, (k, r) in enumerate(d.iterrows()):
        c = BLUE if r['lo'] > 0 else GRAY
        ax.plot([r['lo'] * 100, r['hi'] * 100], [i, i], color=c, lw=2, solid_capstyle='round')
        ax.plot(r['value'] * 100, i, 'o', color=c, ms=8, mec='white', mew=1.5)
        ax.annotate(f"{r['value'] * 100:.0f}%", (r['value'] * 100, i), xytext=(0, 9), textcoords='offset points',
                    ha='center', fontsize=9)
    ax.axvline(0, color='#666666', lw=1)
    ax.set_yticks(range(len(d)), [NAMES[k] for k in d.index])
    ax.set_ylim(-0.6, len(d) - 0.3)
    ax.tick_params(axis='y', length=0)
    ax.grid(axis='x', color='#eeeeee', lw=0.8)
    ax.set_axisbelow(True)
    ax.set_xlabel('그 요소를 없앴을 때 판정 변경률이 줄어든 비율 (%, 선은 95% 구간)')
    ax.set_title('단계별 영향 (정상 배터리 48개, A 방식)', loc='left', fontsize=11, fontweight='bold')
    fig.text(0.01, 0.01, '파랑: 구간 하한이 0보다 큼. 단, ③ 가장자리·패딩은 음수가 나올 수 없는 계산이라 하한이 0을 넘기 쉽다.', fontsize=8, color='#666666')
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(out / 'stage_impact.png')


def shift(src, out):
    d = pd.read_csv(src / 's3_shift_profile.csv')
    d = d[~d['defect'].astype(bool)]
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 5.2), sharex=True)
    for ax, col, title, k in ((axes[0], 'diff_inner', '겹치는 안쪽 영역의 평균 확률 차이 (×1000)', 1000),
                              (axes[1], 'flip_value', '원래 위치와 판정이 다른 정상 배터리 (%)', 100)):
        for axis, name, c in (('h', '가로 이동', BLUE), ('v', '세로 이동', ORANGE)):
            q = d[d['axis'] == axis].sort_values('shift')
            ax.plot(q['shift'], q[col] * k, color=c, lw=2, label=name)
        for s in (8, 16, 24, 32):
            ax.axvline(s, color='#dddddd', lw=0.8, zorder=0)
        ax.set_ylim(bottom=0)
        ax.grid(axis='y', color='#eeeeee', lw=0.8)
        ax.set_title(title, loc='left', fontsize=10)
        ax.tick_params(axis='y', labelcolor='#666666')
    axes[0].legend(frameon=False, loc='lower right', ncol=2)
    axes[1].set_xticks(np.arange(0, 33, 4))
    axes[1].set_xlabel('모델 입력에서 창을 옮긴 거리 (px)')
    fig.tight_layout()
    fig.savefig(out / 'shift_profile.png')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', default=str(Path(__file__).resolve().parent.parent / 'reports/diagnosis/confirmatory'))
    src = Path(ap.parse_args().src)
    impact(src, src)
    shift(src, src)

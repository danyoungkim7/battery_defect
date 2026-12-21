"""배터리 단위 판정 정책 (torch 없이 동작: 서버·분석·테스트가 같은 함수를 쓴다).

두 가지 정책:
- binary    : 기존 규칙. 사진 중 하나라도 score >= 79 이면 NG (configs/final_decision.yaml)
- three_way : 3단 판정. 두 번째로 높은 사진 점수 s2로
              s2 < 79/k → OK,  s2 >= 79*k → NG,  그 사이 → REVIEW (작업자 재검)
              (configs/recheck_policy.yaml, docs/recheck_policy_results.md 5절)

three_way 경계는 src/recheck_policy.py의 three_way()와 같다: REVIEW는 [lo, hi), NG는 hi 이상.
"""

from dataclasses import dataclass
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent
POLICIES = ('three_way', 'binary')


@dataclass(frozen=True)
class DecisionPolicy:
    name: str                 # 'three_way' | 'binary'
    threshold: float          # 79
    k: float = 1.0            # three_way에서만 사용
    min_images: int = 2

    @property
    def review_band(self):
        return (self.threshold / self.k, self.threshold * self.k)

    def describe(self):
        if self.name == 'binary':
            return f'사진 중 하나라도 점수 >= {self.threshold:g}px 이면 NG'
        lo, hi = self.review_band
        return (f'두 번째로 높은 사진 점수 s2: s2 < {lo:g}px → OK, {lo:g} <= s2 < {hi:g}px → REVIEW(재검), '
                f's2 >= {hi:g}px → NG')

    def decide(self, scores, n_no_battery=0):
        """사진 점수 목록(배터리 영역을 찾은 사진만) → (판정, 이유, 배터리 점수 dict)"""
        scores = sorted((float(s) for s in scores), reverse=True)
        first = scores[0] if scores else None
        second = scores[1] if len(scores) > 1 else None
        info = {'max_score': first, 'second_score': second, 'n_scored_images': len(scores),
                'n_no_battery': n_no_battery}

        if self.name == 'binary':
            if n_no_battery:
                return 'NG', '배터리 영역을 찾지 못한 사진이 있음 (기존 규칙: NG 처리)', info
            if first is not None and first >= self.threshold:
                return 'NG', f'최고 점수 {first:g}px >= {self.threshold:g}px', info
            return 'OK', f'모든 사진 점수 < {self.threshold:g}px', info

        lo, hi = self.review_band
        if len(scores) >= self.min_images:
            if second >= hi:
                return 'NG', f'두 번째 점수 {second:g}px >= {hi:g}px', info
            if n_no_battery:
                return 'REVIEW', '배터리 영역을 찾지 못한 사진이 있음 → 작업자 확인', info
            if second >= lo:
                return 'REVIEW', f'두 번째 점수 {second:g}px가 재검 구간 [{lo:g}, {hi:g})', info
            return 'OK', f'두 번째 점수 {second:g}px < {lo:g}px', info

        # 점수를 낸 사진이 2장 미만: 두 번째 점수를 정할 수 없어 자동 OK/NG를 내지 않는다
        if n_no_battery or (first is not None and first >= lo):
            return 'REVIEW', f'점수를 낸 사진이 {len(scores)}장뿐 (2장 기준 정책 적용 불가) → 작업자 확인', info
        if first is None:
            return 'REVIEW', '점수를 낸 사진이 없음 → 작업자 확인', info
        return 'OK', f'사진 1장, 점수 {first:g}px < {lo:g}px', info


def load_policy(name=None, decision_path='configs/final_decision.yaml',
                policy_path='configs/recheck_policy.yaml'):
    """name이 None이면 recheck_policy.yaml의 policy 값(기본 three_way)."""
    decision = yaml.safe_load((PROJECT_ROOT / decision_path).read_text(encoding='utf-8'))
    policy_cfg = yaml.safe_load((PROJECT_ROOT / policy_path).read_text(encoding='utf-8'))
    name = name or policy_cfg['policy']
    if name not in POLICIES:
        raise ValueError(f'알 수 없는 판정 정책: {name} (가능: {POLICIES})')
    if name == 'binary':
        return DecisionPolicy('binary', float(decision['decision']['threshold']))
    assert float(policy_cfg['threshold']) == float(decision['decision']['threshold']), \
        'recheck_policy.yaml의 threshold는 final_decision.yaml과 같아야 한다'
    assert policy_cfg['aggregation'] == 'second_highest'
    return DecisionPolicy('three_way', float(policy_cfg['threshold']), float(policy_cfg['k']),
                          int(policy_cfg.get('min_images', 2)))

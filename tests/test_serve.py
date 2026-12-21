"""API 테스트: 모델(torch·가중치) 없이 가짜 Inspector로 serve.py의 응답·기록·통계를 확인한다.
사진별 점수는 파일 이름으로 정한다 (예: 'a_300.png' → 300px)."""

import sys
import types
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))

from decision_policy import load_policy  # noqa: E402


@pytest.fixture()
def client(tmp_path, monkeypatch):
    fake = types.ModuleType('inspector')
    fake.PROJECT_ROOT = tmp_path

    class FakeInspector:
        def __init__(self, model_name=None, policy=None):
            import inspector_aggregate
            self._aggregate = inspector_aggregate.aggregate
            self.model_name, self.device, self.size = 'fake', 'cpu', (224, 224)
            self.score_key, self.threshold, self.cost = 'largest_cc_050', 79.0, {}
            self.policy, self.binary_policy = load_policy(policy), load_policy('binary')
            self.next_scores = []

        def inspect_battery(self, images):
            results = []
            for s in self.next_scores:
                if s is None:
                    results.append({'decision': 'NO_BATTERY'})
                else:
                    results.append({'decision': 'NG' if s >= 79 else 'OK', 'score': s, 'threshold': 79.0,
                                    'timing_ms': {'total': 1.0}})
            return {**self._aggregate(results, self.policy, self.binary_policy), 'images': results}, \
                [None] * len(results)

    fake.BatteryInspector = FakeInspector
    fake.draw_overlay = lambda image, p, r: image
    monkeypatch.setitem(sys.modules, 'inspector', fake)
    monkeypatch.setitem(sys.modules, 'inspector_aggregate', _aggregate_module())
    sys.modules.pop('serve', None)
    import serve
    yield TestClient(serve.app), serve
    sys.modules.pop('serve', None)


def _aggregate_module():
    """inspector.py의 aggregate()만 torch 없이 불러온다 (서버와 같은 함수를 테스트하려고)."""
    src = (ROOT / 'src' / 'inspector.py').read_text(encoding='utf-8')
    start, end = src.index('def aggregate('), src.index('def draw_overlay')
    mod = types.ModuleType('inspector_aggregate')
    exec(src[start:end], mod.__dict__)
    return mod


def _post(client, serve, scores):
    serve.inspector.next_scores = scores
    png = cv2.imencode('.png', np.zeros((8, 8, 3), np.uint8))[1].tobytes()
    files = [('files', (f'{i}.png', png, 'image/png')) for i in range(len(scores))]
    return client.post('/inspect?overlay=false', files=files)


def test_health_reports_three_way(client):
    c, _ = client
    h = c.get('/health').json()
    assert h['policy'] == 'three_way' and h['review_band_px'] == [39.5, 158.0]


@pytest.mark.parametrize('scores, decision, binary', [
    ([173, 0, 0, 0, 0, 0], 'OK', 'NG'),      # 한 장만 튀는 과검 → 3단 판정은 OK
    ([300, 60, 0], 'REVIEW', 'NG'),
    ([300, 200, 0], 'NG', 'NG'),
    ([10, 0], 'OK', 'OK'),
    ([0, None], 'REVIEW', 'NG'),             # 배터리 영역을 못 찾은 사진
])
def test_inspect_three_way(client, scores, decision, binary):
    c, serve = client
    r = _post(c, serve, scores)
    assert r.status_code == 200
    j = r.json()
    assert j['battery_decision'] == decision and j['binary_decision'] == binary
    assert j['policy'] == 'three_way' and j['decision_reason']


def test_stats_counts_review(client):
    c, serve = client
    for s in ([300, 60, 0], [10, 0], [300, 200, 0], [173, 0]):
        _post(c, serve, s)
    st = c.get('/stats').json()
    assert (st['ok'], st['review'], st['ng']) == (2, 1, 1)
    assert st['review_rate'] == 0.25
    assert st['differs_from_binary_rate'] == 0.5      # REVIEW(기존 NG), 173 한 장(기존 NG)


def test_old_log_header_is_rotated(client, tmp_path):
    c, serve = client
    serve.LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    serve.LOG_PATH.write_text('time,request_id,battery_decision\nx,y,NG\n', encoding='utf-8')
    _post(c, serve, [10, 0])
    assert c.get('/stats').json()['batteries'] == 1
    assert list(serve.LOG_PATH.parent.glob('inspections_before_*.csv'))


def test_binary_policy_env(tmp_path, monkeypatch, client):
    _, serve = client
    serve.inspector.policy = load_policy('binary')
    r = _post(TestClient(serve.app), serve, [173, 0])
    assert r.json()['battery_decision'] == 'NG' and r.json()['policy'] == 'binary'

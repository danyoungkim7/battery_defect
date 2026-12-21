"""배터리 외관 검사 파이프라인 (서버·데모·ONNX 비교에서 공통으로 쓴다).

사진 1장 → 자동 ROI → 모델 → 확률맵 → 결함 덩어리 점수 → OK/NG
배터리 1개(사진 여러 장) → 배터리 판정 정책(src/decision_policy.py)
  - three_way (기본): 두 번째로 높은 사진 점수로 OK / REVIEW(작업자 재검) / NG
  - binary          : 기존 규칙, 사진 중 하나라도 NG면 NG

모델·점수·79px 기준은 configs/final_decision.yaml, 3단 판정 구간은 configs/recheck_policy.yaml을 읽는다
(평가·분석과 서버가 같은 규칙을 쓰도록).
"""

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml
from PIL import Image

SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
sys.path.insert(0, str(SRC_DIR))

from auto_roi import find_battery_bbox  # noqa: E402
from dataset import to_hw  # noqa: E402
from decision_policy import load_policy  # noqa: E402
from models import load_trained_model  # noqa: E402
from score_images import image_scores  # noqa: E402


class BatteryInspector:

    def __init__(self, decision_path='configs/final_decision.yaml', model_name=None, device=None, policy=None):
        decision = yaml.safe_load((PROJECT_ROOT / decision_path).read_text(encoding='utf-8'))
        self.policy = load_policy(policy, decision_path)
        self.binary_policy = load_policy('binary', decision_path)
        self.model_name = model_name or decision['model']
        self.score_key = decision['decision']['score']
        self.threshold = float(decision['decision']['threshold'])
        self.cost = decision['cost_assumption']

        self.device = torch.device(device or ('cuda' if torch.cuda.is_available() else 'cpu'))
        ckpt_dir = PROJECT_ROOT / 'checkpoints' / self.model_name
        cfg_path = ckpt_dir / 'config.yaml'
        data_cfg = yaml.safe_load(cfg_path.read_text(encoding='utf-8'))['data'] if cfg_path.exists() else {}
        self.size = to_hw(data_cfg.get('size', 224))
        self.padding = data_cfg.get('padding', 0.05)
        self.model = load_trained_model(ckpt_dir, self.device)
        self.model.eval()
        self.warmup()

    @torch.inference_mode()
    def warmup(self, n=3):
        """첫 요청이 느린 문제(GPU 커널 준비·메모리 할당)를 서버 시작 때 미리 치른다.
        학원 GPU 측정: 예열 전 요청의 첫 사진 200~450ms, 이후 사진 17~77ms."""
        h, w = self.size
        x = torch.zeros(1, 3, h, w, device=self.device)
        for _ in range(n):
            self.model(x)
        if self.device.type == 'cuda':
            torch.cuda.synchronize()

    def preprocess(self, roi_rgb):
        """학습 때와 같은 전처리: PIL bilinear resize → 0~1 float → CHW"""
        h, w = self.size
        image = Image.fromarray(roi_rgb).resize((w, h), Image.Resampling.BILINEAR)
        x = torch.from_numpy(np.asarray(image, dtype=np.float32) / 255.0).permute(2, 0, 1)
        return x.unsqueeze(0)

    @torch.inference_mode()
    def inspect_image(self, image_bgr):
        """BGR 사진 1장 → 판정 결과 dict (+ 원본 크기 확률맵)"""
        t0 = time.perf_counter()
        bbox = find_battery_bbox(image_bgr, padding=self.padding)
        if bbox is None:
            return {'decision': 'NO_BATTERY', 'message': '배터리 영역을 찾지 못했습니다'}, None
        t1 = time.perf_counter()

        x1, y1, x2, y2 = bbox
        roi_rgb = cv2.cvtColor(image_bgr[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
        logits = self.model(self.preprocess(roi_rgb).to(self.device))
        if self.device.type == 'cuda':
            torch.cuda.synchronize()
        t2 = time.perf_counter()

        prob_roi = F.interpolate(torch.sigmoid(logits.float()), size=(y2 - y1, x2 - x1),
                                 mode='bilinear', align_corners=False)[0, 0].cpu().numpy()
        probability = np.zeros(image_bgr.shape[:2], np.float32)
        probability[y1:y2, x1:x2] = prob_roi
        scores = image_scores(prob_roi)  # ROI 밖은 0이라 ROI만 계산해도 결과가 같고 더 빠르다
        t3 = time.perf_counter()

        score = scores[self.score_key]
        result = {
            'decision': 'NG' if score >= self.threshold else 'OK',
            'score': score, 'score_name': self.score_key, 'threshold': self.threshold,
            'max_prob': round(scores['max_prob'], 4),
            'defect_area_px': scores['area_050'], 'defect_regions': scores['n_cc_050'],
            'roi': [int(v) for v in bbox],
            'timing_ms': {'roi': round((t1 - t0) * 1000, 1), 'model': round((t2 - t1) * 1000, 1),
                          'postprocess': round((t3 - t2) * 1000, 1), 'total': round((t3 - t0) * 1000, 1)},
        }
        return result, probability

    def inspect_battery(self, images_bgr):
        """같은 배터리의 사진 여러 장 → 배터리 판정 (self.policy) + 기존 규칙 판정(비교용)"""
        results, probs = [], []
        for image in images_bgr:
            r, p = self.inspect_image(image)
            results.append(r)
            probs.append(p)
        return {**aggregate(results, self.policy, self.binary_policy), 'images': results}, probs


def aggregate(image_results, policy, binary_policy):
    """사진별 결과 → 배터리 판정. 사진별 decision(79px 기준 OK/NG)은 그대로 두고 배터리 단위만 정책으로 정한다."""
    scores = [r['score'] for r in image_results if 'score' in r]
    n_no_battery = sum(r['decision'] == 'NO_BATTERY' for r in image_results)
    decision, reason, info = policy.decide(scores, n_no_battery)
    out = {'battery_decision': decision, 'decision_reason': reason, 'policy': policy.name,
           'rule': policy.describe(), **info}
    if policy.name == 'three_way':
        out['review_band_px'] = list(policy.review_band)
    if policy.name != 'binary':
        # 기존 규칙으로는 어떻게 나왔을지 같이 남긴다 (운영 중 두 규칙 비교용)
        out['binary_decision'] = binary_policy.decide(scores, n_no_battery)[0]
    return out


def draw_overlay(image_bgr, probability, result):
    """ROI 상자 + 예측 결함(빨강 반투명) + 판정 문구. ROI 부분만 잘라서 돌려준다."""
    if probability is None:
        return image_bgr
    x1, y1, x2, y2 = result['roi']
    crop = image_bgr[y1:y2, x1:x2].copy()
    pred = probability[y1:y2, x1:x2] >= 0.5
    layer = crop.copy()
    layer[pred] = (0, 0, 255)
    crop = cv2.addWeighted(layer, 0.5, crop, 0.5, 0)
    contours, _ = cv2.findContours(pred.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(crop, contours, -1, (0, 0, 255), 2)

    scale = 640 / crop.shape[0]
    crop = cv2.resize(crop, (max(1, int(crop.shape[1] * scale)), 640))
    canvas = np.full((700, max(crop.shape[1], 300), 3), 255, np.uint8)
    canvas[60:, :crop.shape[1]] = crop
    color = (0, 0, 220) if result['decision'] == 'NG' else (0, 150, 0)
    cv2.putText(canvas, result['decision'], (8, 42), cv2.FONT_HERSHEY_SIMPLEX, 1.3, color, 3, cv2.LINE_AA)
    cv2.putText(canvas, f"{result['score']} / {result['threshold']:g}px", (110, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 60, 60), 1, cv2.LINE_AA)
    return canvas

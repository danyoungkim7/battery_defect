"""진단 A단계 공통: 배터리 확인, EMA, BN 재계산"""

import json
import os
import re
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
HOLDOUT = PROJECT_ROOT / 'configs/holdout_batteries.json'


def battery_id(image_name):
    return int(re.search(r'_(\d+)_\d+\.\w+$', image_name)[1])


def guard(image_names, allowed_ids):
    """최종 평가용 74개나 허용 목록 밖의 배터리가 있으면 중단"""
    ids = {battery_id(n) for n in image_names}
    holdout = set(json.loads(HOLDOUT.read_text(encoding='utf-8'))['battery_ids'])
    if ids & holdout:
        raise SystemExit(f'중단: 최종 평가용 미사용 배터리가 섞여 있다 {sorted(ids & holdout)[:5]}')
    if ids - set(allowed_ids):
        raise SystemExit(f'중단: 이 단계에서 쓰지 않는 배터리가 섞여 있다 {sorted(ids - set(allowed_ids))[:5]}')


def atomic_save(obj, path):
    """임시 파일에 쓴 뒤 교체 (중단 시 파일 손상 방지)"""
    tmp = Path(str(path) + '.tmp')
    torch.save(obj, tmp)
    os.replace(tmp, path)


class EMA:
    """가중치 EMA. BN running mean/var도 같은 감쇠율로 평균, 정수 버퍼는 복사

    처음 1/(1-decay) step은 단순 평균 → 초기 가중치 영향 제거
    """

    def __init__(self, model, decay=0.999, dtype=torch.float32):
        self.decay, self.dtype, self.n = decay, dtype, 0
        self.shadow = {k: v.detach().clone().to(dtype) if v.is_floating_point() else v.detach().clone()
                       for k, v in model.state_dict().items()}

    def weight(self):
        """새 가중치의 비중"""
        return max(1 - self.decay, 1 / self.n)

    @torch.no_grad()
    def update(self, model):
        self.n += 1
        w = self.weight()
        for k, v in model.state_dict().items():
            s = self.shadow[k]
            if v.is_floating_point():
                s.lerp_(v.detach().to(self.dtype), w)
            else:
                s.copy_(v)

    def state_dict(self):
        return {'n': self.n, 'decay': self.decay, 'shadow': self.shadow}

    def load_state_dict(self, state):
        assert state['decay'] == self.decay
        self.n = state['n']
        for k, v in state['shadow'].items():
            self.shadow[k].copy_(v)


@torch.no_grad()
def recompute_bn(model, images, masks, augment, aug_cfg, device, amp, batch_size=8, seed=0):
    """BN running mean/var만 Train 사진으로 재계산 (배치 크기, 색 증강은 학습과 동일)"""
    bns = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None           # 누적 평균
    cpu, gpu = torch.get_rng_state(), torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    torch.manual_seed(seed)
    model.train()
    for i in range(0, len(images) - batch_size + 1, batch_size):
        x = images[i:i + batch_size].to(device).float() / 255
        x, _ = augment(x, masks[i:i + batch_size].to(device).float(), aug_cfg)
        with torch.autocast(device.type, enabled=amp):
            model(x)
    model.eval()
    torch.set_rng_state(cpu)
    if gpu is not None:
        torch.cuda.set_rng_state_all(gpu)
    for m in bns:
        m.momentum = 0.1
    return model

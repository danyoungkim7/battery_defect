"""체크포인트 진단(A단계)의 공통 부품: 배터리 보호, EMA, BN 통계 재계산. 기준: docs/checkpoint_diag_prereg.md"""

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
    """미사용 불량 배터리 74개가 있거나 허용하지 않은 배터리(Test 등)가 있으면 멈춘다."""
    ids = {battery_id(n) for n in image_names}
    holdout = set(json.loads(HOLDOUT.read_text(encoding='utf-8'))['battery_ids'])
    if ids & holdout:
        raise SystemExit(f'중단: 최종 평가용 미사용 배터리가 섞여 있다 {sorted(ids & holdout)[:5]}')
    if ids - set(allowed_ids):
        raise SystemExit(f'중단: 이 단계에서 쓰지 않는 배터리가 섞여 있다 {sorted(ids - set(allowed_ids))[:5]}')


def atomic_save(obj, path):
    """쓰다가 끊겨도 반쪽 파일이 남지 않게 한다."""
    tmp = Path(str(path) + '.tmp')
    torch.save(obj, tmp)
    os.replace(tmp, path)


class EMA:
    """옵티마이저가 실제로 갱신된 step마다 한 번 누적하는 가중치 이동평균.

    - 학습 가능한 가중치와 BN의 running mean/var를 같은 감쇠율로 평균한다. 정수 버퍼(num_batches_tracked)는 복사한다
    - 누적은 FP32. autocast는 연산만 FP16으로 하고 원래 가중치는 FP32로 유지된다
    - 처음 1/(1-decay) step은 단순 평균(1/n)이고, 그 뒤 고정 감쇠율이다. 초기 가중치의 흔적이 남지 않는다
    """

    def __init__(self, model, decay=0.999, dtype=torch.float32):
        self.decay, self.dtype, self.n = decay, dtype, 0
        self.shadow = {k: v.detach().clone().to(dtype) if v.is_floating_point() else v.detach().clone()
                       for k, v in model.state_dict().items()}

    def weight(self):
        """이번 갱신에서 새 가중치가 받는 비중"""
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
    """가중치는 그대로 두고 BN의 평균·분산만 Train 사진으로 다시 구한다 (학습과 같은 배치 크기와 색 증강)."""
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

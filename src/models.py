"""모델 생성 함수. config의 model 항목으로 모델을 만든다.

model:
  name: unet_scratch        # 기존 EXP 01~04의 U-Net (사전학습 없음)
  name: smp_unet            # segmentation_models_pytorch U-Net (사전학습 인코더)
  encoder: resnet34
  encoder_weights: imagenet

모든 모델은 입력을 [0, 1] 범위 RGB로 받는다. 사전학습 인코더가 필요로 하는
ImageNet 정규화는 모델 안(NormalizedModel)에서 처리하므로, 추론 코드는 바꿀 필요가 없다.
"""

from pathlib import Path

import torch
import torch.nn as nn
import yaml

from unet import UNet

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class NormalizedModel(nn.Module):

    def __init__(self, model, mean=IMAGENET_MEAN, std=IMAGENET_STD):
        super().__init__()
        self.model = model
        self.register_buffer('mean', torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(std).view(1, 3, 1, 1))

    def forward(self, x):
        return self.model((x - self.mean) / self.std)


def build_model(model_cfg, pretrained=True):
    """pretrained=False면 사전학습 가중치를 내려받지 않는다 (저장된 가중치를 불러올 때)."""

    name = model_cfg.get('name', 'unet_scratch')

    if name == 'unet_scratch':
        return UNet(in_channels=3, out_channels=1)

    if name == 'smp_unet':
        import segmentation_models_pytorch as smp
        net = smp.Unet(
            encoder_name=model_cfg.get('encoder', 'resnet34'),
            encoder_weights=model_cfg.get('encoder_weights', 'imagenet') if pretrained else None,
            in_channels=3,
            classes=1,
        )
        return NormalizedModel(net)

    raise ValueError(f'알 수 없는 모델: {name}')


def load_trained_model(checkpoint_dir, device):
    """checkpoints/<실험명>/ 에서 config.yaml과 best_model.pth로 모델을 복원한다.
    config.yaml이 없으면 기존 실험(EXP 01~04)으로 보고 unet_scratch를 쓴다."""

    checkpoint_dir = Path(checkpoint_dir)
    cfg_path = checkpoint_dir / 'config.yaml'
    model_cfg = {'name': 'unet_scratch'}
    if cfg_path.exists():
        model_cfg = yaml.safe_load(cfg_path.read_text(encoding='utf-8'))['model']

    model = build_model(model_cfg, pretrained=False).to(device)
    model.load_state_dict(torch.load(checkpoint_dir / 'best_model.pth',
                                     map_location=device, weights_only=True))
    model.eval()
    return model

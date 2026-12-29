"""config의 model 항목으로 모델을 만든다.

  name: unet_scratch        # EXP 01~04, 06
  name: smp_unet            # 사전학습 인코더 U-Net
  encoder: resnet34
  encoder_weights: imagenet

입력은 [0, 1] RGB. ImageNet 정규화는 NormalizedModel 안에서 한다.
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
    """저장된 가중치를 불러올 때는 pretrained=False."""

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
    """config.yaml이 없는 폴더는 EXP 01~04로 보고 unet_scratch를 쓴다."""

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

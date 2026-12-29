"""B단계에서 고른 가중치를 stage_b_weights/에 모으기 (C단계용)"""

import hashlib
import json
import shutil

import pandas as pd
import torch
import yaml

import train as T
from diag_common import atomic_save, recompute_bn
from diag_infer import BN_IMAGES
from models import build_model

ROOT = T.PROJECT_ROOT
OUT = ROOT / 'stage_b_weights'


def main():
    OUT.mkdir(exist_ok=True)
    table = pd.read_csv(ROOT / 'reports/stage_b/by_run.csv')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    bn_data = None
    records = []

    for row in table.itertuples():
        folder = ROOT / 'checkpoints' / row.run
        base = OUT / f'{row.run}_base.pth'
        new = OUT / f'{row.run}_new.pth'
        shutil.copyfile(folder / f'raw_e{row.base_epoch:02d}.pth', base)
        source = folder / f'{row.kind[:3]}_e{row.new_epoch:02d}.pth'

        if row.kind == 'emabn':
            cfg = yaml.safe_load((folder / 'config.yaml').read_text(encoding='utf-8'))
            if bn_data is None:
                d = cfg['data']
                images, masks, _ = T.load_split('train', d['version'], d['size'], d['padding'])
                pick = torch.randperm(len(images), generator=torch.Generator().manual_seed(0))[:BN_IMAGES]
                bn_data = images[pick], masks[pick]
            model = build_model(cfg['model'], pretrained=False).to(device)
            model.load_state_dict(torch.load(source, map_location=device, weights_only=True))
            recompute_bn(model, *bn_data, T.augment, cfg.get('augment'), device, device.type == 'cuda')
            atomic_save({k: v.cpu() for k, v in model.state_dict().items()}, new)
        else:
            shutil.copyfile(source, new)

        for path, kind, epoch in [(base, 'raw', row.base_epoch), (new, row.kind, row.new_epoch)]:
            sha = hashlib.sha256(path.read_bytes()).hexdigest()
            records.append({'file': path.name, 'kind': kind, 'epoch': int(epoch), 'sha256': sha})

    shutil.copyfile(ROOT / 'checkpoints' / table['run'][0] / 'config.yaml', OUT / 'config.yaml')
    (OUT / 'manifest.json').write_text(json.dumps(records, indent=1), encoding='utf-8')
    size = sum(f.stat().st_size for f in OUT.glob('*.pth')) / 1e9
    print(f'가중치 {len(records)}개 ({size:.1f}GB): {OUT}')


if __name__ == '__main__':
    main()

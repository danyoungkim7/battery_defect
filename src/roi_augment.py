"""학습 때 ROI 상자의 위치와 크기를 매번 바꿔 원본에서 다시 자르는 증강.

이미 224x608로 줄인 이미지를 옮기는 대신 원본에서 다시 자른다. 추론 때와 같은 PIL 축소를 한 번만 거치게 하려는 것이다.
(줄인 이미지를 다시 보간하면 흐려져서, 위치·크기 말고 선명도까지 기존 학습과 달라진다)

매 epoch 원본 PNG를 읽지 않도록, 상자가 움직일 수 있는 범위까지 넓게 자른 픽셀을 data/cache/ 에 한 번 저장해 둔다.
변형은 (seed, epoch, 사진 번호)로 정해지므로 중간에 끊겨도 같은 값이 나온다.
"""

import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
from PIL import Image

from dataset import create_mask, preprocess
from roi_dataset import get_battery_bbox


def jitter_box(box, amp, rng, width, height):
    """중심을 상자 크기의 ±amp, 가로·세로 길이를 각각 ±amp 바꾼다. 평가의 ±3% 흔들기와 같은 식."""
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    dx, dy, sw, sh = rng.uniform(-amp, amp, 4)
    cx, cy = (x1 + x2) / 2 + dx * bw, (y1 + y2) / 2 + dy * bh
    nw, nh = bw * (1 + sw), bh * (1 + sh)
    return (max(0, int(round(cx - nw / 2))), max(0, int(round(cy - nh / 2))),
            min(width, int(round(cx + nw / 2))), min(height, int(round(cy + nh / 2))))


def wide_box(box, amp, width, height):
    """흔든 상자가 절대 벗어나지 않는 범위"""
    x1, y1, x2, y2 = box
    mx, my = (int(np.ceil((x2 - x1) * amp * 1.5)) + 2, int(np.ceil((y2 - y1) * amp * 1.5)) + 2)
    return max(0, x1 - mx), max(0, y1 - my), min(width, x2 + mx), min(height, y2 + my)


class RoiJitterSource:
    """넓게 자른 원본 픽셀을 메모리맵으로 두고, 요청한 사진을 새 상자로 잘라 돌려준다."""

    def __init__(self, df, image_dir, label_dir, cache_prefix, size, padding, amp, seed):
        self.names = df['image_name'].tolist()
        self.size, self.amp, self.seed, self.epoch = size, amp, seed, 0
        self.boxes, self.wides, self.whs = [], [], []
        for name in self.names:
            label = json.loads((label_dir / f'{name[:-4]}.json').read_text(encoding='utf-8'))
            wh = (label['image_info']['width'], label['image_info']['height'])
            box = get_battery_bbox(label, padding)
            self.boxes.append(box)
            self.whs.append(wh)
            self.wides.append(wide_box(box, amp, *wh))
        area = [(w[2] - w[0]) * (w[3] - w[1]) for w in self.wides]
        self.offset = np.concatenate([[0], np.cumsum(area)]).astype(np.int64)

        data, meta = cache_prefix.with_suffix('.bin'), cache_prefix.with_suffix('.json')
        want = {'names': self.names, 'wides': [list(map(int, w)) for w in self.wides]}
        if not (data.exists() and meta.exists() and json.loads(meta.read_text(encoding='utf-8')) == want):
            print(f'[cache] {data.name} 만드는 중 ({self.offset[-1] * 4 / 1e9:.1f}GB)', flush=True)
            data.parent.mkdir(parents=True, exist_ok=True)
            meta.unlink(missing_ok=True)
            out = np.memmap(data, np.uint8, 'w+', shape=(int(self.offset[-1]), 4))

            def store(i):
                x1, y1, x2, y2 = self.wides[i]
                rgb = np.array(Image.open(image_dir / self.names[i]).convert('RGB'))[y1:y2, x1:x2]
                mask = create_mask(label_dir / f'{self.names[i][:-4]}.json')[y1:y2, x1:x2]
                out[self.offset[i]:self.offset[i + 1]] = np.dstack([rgb, mask]).reshape(-1, 4)

            with ThreadPoolExecutor(4) as ex:
                for i, _ in enumerate(ex.map(store, range(len(self.names)))):
                    if (i + 1) % 500 == 0:
                        print(f'  {i + 1}/{len(self.names)}', flush=True)
            out.flush()
            del out
            meta.write_text(json.dumps(want), encoding='utf-8')     # 다 쓴 뒤에만 남긴다
        self.data = np.memmap(data, np.uint8, 'r', shape=(int(self.offset[-1]), 4))

    def get(self, i):
        """사진 i의 (이미지 uint8 CHW, 마스크 uint8 1HW)"""
        box = self.boxes[i]
        if self.amp:
            box = jitter_box(box, self.amp, np.random.default_rng([self.seed, self.epoch, i]), *self.whs[i])
        wx1, wy1, wx2, wy2 = self.wides[i]
        wide = self.data[self.offset[i]:self.offset[i + 1]].reshape(wy2 - wy1, wx2 - wx1, 4)
        crop = np.array(wide[box[1] - wy1:box[3] - wy1, box[0] - wx1:box[2] - wx1])
        image, mask = preprocess(crop[..., :3], crop[..., 3], self.size)
        return (image * 255).round().to(torch.uint8), mask.to(torch.uint8)

    def batches(self, index_loader, workers=4, ahead=8):
        """index_loader가 정한 순서대로 배치를 만든다. 학습이 기다리지 않게 몇 배치 앞서 준비한다."""
        def make(idx):
            pairs = [self.get(int(i)) for i in idx]
            return torch.stack([p[0] for p in pairs]), torch.stack([p[1] for p in pairs])

        with ThreadPoolExecutor(workers) as ex:
            queue, it = [], iter(index_loader)
            for (idx,) in it:
                queue.append(ex.submit(make, idx))
                if len(queue) > ahead:
                    yield queue.pop(0).result()
            for f in queue:
                yield f.result()

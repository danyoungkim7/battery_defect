import json
import numpy as np
import torch
from PIL import Image, ImageDraw
from torch.utils.data import Dataset

def create_mask(label_path):

    with open(label_path, 'r', encoding='utf-8') as f:
        label = json.load(f)

    width = label['image_info']['width']
    height = label['image_info']['height']

    mask = Image.new('L', (width, height), 0)
    draw = ImageDraw.Draw(mask)

    for defect in (label['defects'] or []):

        points = defect['points']

        polygon = list(zip(points[::2], points[1::2]))

        draw.polygon(polygon, fill=1)

    return np.array(mask)


def to_hw(size):
    """size: 정수(정사각형) 또는 [높이, 너비] → (높이, 너비)"""

    if isinstance(size, int):
        return size, size

    height, width = size
    return int(height), int(width)


def preprocess(image, mask, size=224):

    height, width = to_hw(size)

    image = Image.fromarray(image)
    mask = Image.fromarray(mask)

    # PIL의 resize는 (너비, 높이) 순서
    image = image.resize(
        (width, height),
        Image.Resampling.BILINEAR
    )

    mask = mask.resize(
        (width, height),
        Image.Resampling.NEAREST
    )

    image = np.array(image, dtype=np.float32) / 255.0
    mask = np.array(mask, dtype=np.float32)

    image = torch.from_numpy(image).permute(2, 0, 1)
    mask = torch.from_numpy(mask).unsqueeze(0)

    return image, mask


class BatteryDataset(Dataset):

    def __init__(self, df, image_dir, label_dir, size=224):

        self.df = df.reset_index(drop=True)
        self.image_dir = image_dir
        self.label_dir = label_dir
        self.size = size

    def __len__(self):

        return len(self.df)

    def __getitem__(self, idx):

        row = self.df.iloc[idx]

        image_path = self.image_dir / row['image_name']
        label_path = self.label_dir / (image_path.stem + '.json')

        image = np.array(
            Image.open(image_path).convert('RGB')
        )

        mask = create_mask(label_path)

        image, mask = preprocess(image, mask, self.size)

        return image, mask
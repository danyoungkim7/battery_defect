import json
import numpy as np
from PIL import Image
from dataset import BatteryDataset, create_mask, preprocess

def get_battery_bbox(label, padding=0.05):

    width = label['image_info']['width']
    height = label['image_info']['height']

    points = np.asarray(
        label['swelling']['battery_outline']
    ).reshape(-1, 2)

    x_min, y_min = points.min(axis=0)
    x_max, y_max = points.max(axis=0)

    box_width = x_max - x_min
    box_height = y_max - y_min

    pad_x = box_width * padding
    pad_y = box_height * padding

    x1 = max(0, int(np.floor(x_min - pad_x)))
    y1 = max(0, int(np.floor(y_min - pad_y)))

    x2 = min(width, int(np.ceil(x_max + pad_x)))
    y2 = min(height, int(np.ceil(y_max + pad_y)))

    return x1, y1, x2, y2


class BatteryROIDataset(BatteryDataset):

    def __init__(self, df, image_dir, label_dir,
                 size=224, padding=0.05, bbox_fn=None):

        super().__init__(df, image_dir, label_dir, size)

        self.padding = padding
        # bbox_fn(image_rgb) -> (x1, y1, x2, y2). None이면 라벨 외곽선 사용 (자동 ROI 평가용)
        self.bbox_fn = bbox_fn

    def __getitem__(self, idx):

        row = self.df.iloc[idx]

        image_path = self.image_dir / row['image_name']
        label_path = self.label_dir / (image_path.stem + '.json')

        image = np.array(
            Image.open(image_path).convert('RGB')
        )

        mask = create_mask(label_path)

        with open(label_path, 'r', encoding='utf-8') as f:
            label = json.load(f)

        if self.bbox_fn is None:
            x1, y1, x2, y2 = get_battery_bbox(
                label, self.padding
            )
        else:
            x1, y1, x2, y2 = self.bbox_fn(image)

        image = image[y1:y2, x1:x2]
        mask = mask[y1:y2, x1:x2]

        image, mask = preprocess(image, mask, self.size)

        return image, mask
"""FMB paired RGB/IR images and 13-class training targets (bicycle excluded)."""
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

FMB_IDS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 14)
FMB_CLASSES = ('road', 'sidewalk', 'building', 'traffic light', 'traffic sign', 'vegetation', 'sky', 'person', 'car',
               'truck', 'bus', 'motorcycle', 'pole')
FMB_CITY_IDS = (0, 1, 2, 6, 7, 8, 10, 11, 13, 14, 15, 17, 5)
CITY_CLASSES = ('road', 'sidewalk', 'building', 'wall', 'fence', 'pole', 'traffic light', 'traffic sign', 'vegetation',
                'terrain', 'sky', 'person', 'rider', 'car', 'truck', 'bus', 'train', 'motorcycle', 'bicycle')
FMB_COLORS = ((179, 228, 228), (181, 57, 133), (67, 162, 177), (200, 178, 50), (132, 45, 199), (66, 172, 84),
              (179, 73, 79), (76, 99, 166), (66, 121, 253), (137, 165, 91), (155, 97, 152), (105, 153, 140),
              (135, 113, 90))


def remap_fmb_labels(raw):
    if raw.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
        raise ValueError('FMB 标签必须是整数编号')
    if ((raw != 255) & ((raw < 0) | (raw > 14))).any():
        raise ValueError('FMB 原始标签只允许 0..14、255')
    lut = torch.full((256,), 255, dtype=torch.long, device=raw.device)
    lut[list(FMB_IDS)] = torch.arange(13, device=raw.device)
    return lut[raw.long()]


class FMBSegmentationDataset(Dataset):
    label_space = 'fmb13'
    num_classes = 13
    ignore_index = 255
    frozen_background = False

    def __init__(self, root, split='train', freeze_segformer=True):
        if split not in ('train', 'test') or type(freeze_segformer) is not bool:
            raise ValueError('split 为 train/test，freeze_segformer 为 bool')
        root = Path(root)
        candidates = (root, root / split / split, root / split)
        matches = [p for p in candidates if all((p / folder).is_dir() for folder in ('vi', 'ir', 'Label'))]
        if len(matches) != 1:
            raise ValueError(
                f'需要目录直接包含 vi/ir/Label，或 root/{split}/{split}/{{vi,ir,Label}}、root/{split}/{{vi,ir,Label}}；找到 {matches}')
        self.base = matches[0]
        self.freeze_segformer = freeze_segformer
        self.files = []
        for folder in ('vi', 'ir', 'Label'):
            index = {p.stem: p for p in sorted((self.base / folder).iterdir()) if
                     p.is_file() and p.suffix.lower() == '.png'}
            self.files.append(index)
        ids = set(self.files[0])
        if not ids or any(set(index) != ids for index in self.files[1:]):
            raise ValueError('vi、ir、Label 的 PNG 文件名必须非空且一一对应')
        self.sample_ids = sorted(ids)

    def __len__(self):
        return len(self.sample_ids)

    @staticmethod
    def read_image(path):
        with Image.open(path) as image:
            if image.mode not in ('L', 'RGB', 'RGBA', 'P'):
                raise ValueError(f'需要 8-bit 图像: {path}')
            array = np.array(image.convert('RGB'), dtype=np.uint8)
        return torch.from_numpy(array).permute(2, 0, 1).contiguous().float() / 255

    def __getitem__(self, index):
        name = self.sample_ids[index]
        a, b = (self.read_image(files[name]) for files in self.files[:2])
        with Image.open(self.files[2][name]) as image:
            if image.mode not in ('L', 'P'):
                raise ValueError('请使用 Label 中的原始编号图，不是 color 图')
            raw = torch.from_numpy(np.array(image, dtype=np.int64))
        if a.shape != b.shape or tuple(raw.shape) != tuple(a.shape[-2:]):
            raise ValueError(f'{name}: vi/ir/Label 尺寸不一致')
        return {'image_a': a, 'image_b': b, 'labels': remap_fmb_labels(raw), 'sample_id': name}


def fmb_collate_fn(batch):
    if not batch or len({tuple(x['image_a'].shape) for x in batch}) != 1:
        raise ValueError('batch 非空且样本尺寸一致；不同尺寸请用 batch_size=1')
    return {'image_a': torch.stack([x['image_a'] for x in batch]),
            'image_b': torch.stack([x['image_b'] for x in batch]), 'labels': torch.stack([x['labels'] for x in batch]),
            'sample_ids': [x['sample_id'] for x in batch]}

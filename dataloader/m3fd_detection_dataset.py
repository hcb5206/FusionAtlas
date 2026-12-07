"""仅用于 M3FD 目标检测的数据加载，独立于分割、AWS 和损失模块。

固定目录（Annotation 为单数）：
    root/train/Vis/00000.png       root/test/Vis/00000.png
    root/train/Ir/00000.png        root/test/Ir/00000.png
    root/train/Annotation/00000.xml
    root/test/Annotation/00000.xml

按相同文件名配对；忽略 XML 的 filename/path 字段；编号保留前导零。
图像按原始尺寸加载为 float32 RGB [3,H,W]、范围 [0,1]。
灰度红外图像转换为三个相同通道；不缩放、不增强、不加载语义向量。

freeze_yolo=True（默认）：
    People->COCO 0, Car->2, Bus->5, Motorcycle->3, Truck->7。
    Lamp 不作为正样本标签；其框仅保留为 ignore_boxes 供损失排除负样本监督。
freeze_yolo=False：
    People->0, Car->1, Bus->2, Motorcycle->3, Lamp->4, Truck->5。
    这是本文件的 M3FD 编号顺序，下游 YOLO 必须使用相同的六类顺序。

xml_one_based=True：按标准 VOC 1-based inclusive 解释 XML，xmin/ymin 减 1，
    转为 0-based 连续像素 xyxy；若你的 XML 本来就是 0-based 连续 xyxy，设 False。
    此参数只用于明确坐标约定，不会自动猜测或裁剪错误的框。

__getitem__ 返回 image_a（可见光）、image_b（红外）、target、sample_id。
collate 后返回 image_a、image_b、targets、sample_ids。
标签已经映射，损失侧使用 class_map=None。

注意：冻结模式的损失需实际处理 class_mask 和 ignore_boxes；旧版仅读取
boxes/labels 的 YOLO11DetectionLoss 不会自动忽略这些监督。这里不修改损失。
class_mask=True 表示允许监督的输出类别；ignore_boxes 与 boxes 使用相同坐标。
冻结时模型保持 COCO 80 类输出；联合训练时须由模型代码将输出头适配为六类。

示例：
    from torch.utils.data import DataLoader
    dataset = M3FDDetectionDataset('/data/M3FD', split='train', freeze_yolo=True)
    loader = DataLoader(dataset, batch_size=2, shuffle=True,
                        num_workers=0, collate_fn=detection_collate_fn)
    for batch in loader:
        print(batch['sample_ids'])  # ['00000', '00001']，不是整数
        # 使用 image_a/image_b 与训练循环生成的 semantic 作为 AWS 输入。
"""

from pathlib import Path
import math
import xml.etree.ElementTree as ET

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, DataLoader

M3FD_CLASSES = ("People", "Car", "Bus", "Motorcycle", "Lamp", "Truck")
# COCO 连续训练索引，不是 COCO JSON 原始 category_id。Lamp 语义未确认，默认忽略。
FROZEN_CLASS_MAP = {"people": 0, "car": 2, "bus": 5, "motorcycle": 3, "truck": 7}


class M3FDDetectionDataset(Dataset):
    def __init__(self, root, split="train", freeze_yolo=True, *, xml_one_based=False):
        if split not in ("train", "test"):
            raise ValueError("split 必须是 'train' 或 'test'。")
        if type(freeze_yolo) is not bool or type(xml_one_based) is not bool:
            raise TypeError("freeze_yolo 和 xml_one_based 必须是 bool。")
        self.freeze_yolo = freeze_yolo
        self.xml_one_based = xml_one_based
        self.vis_dir = Path(root) / split / "vi"
        self.ir_dir = Path(root) / split / "ir"
        self.annotation_dir = Path(root) / split / "Annotation"

        for directory in (self.vis_dir, self.ir_dir, self.annotation_dir):
            if not directory.is_dir():
                raise FileNotFoundError(f"目录不存在：{directory}")
        vis_ids = {p.stem for p in self.vis_dir.glob("*.png") if p.is_file()}
        ir_ids = {p.stem for p in self.ir_dir.glob("*.png") if p.is_file()}
        xml_ids = {p.stem for p in self.annotation_dir.glob("*.xml") if p.is_file()}
        if not vis_ids:
            raise ValueError(f"没有 PNG 图像：{self.vis_dir}")
        if vis_ids != ir_ids or vis_ids != xml_ids:
            raise ValueError("Vis、Ir、Annotation 的样本编号不一致，请检查缺失或多余的文件。")
        self.sample_ids = sorted(vis_ids)
        self.num_classes = 80 if freeze_yolo else 6
        self.class_map = (dict(FROZEN_CLASS_MAP) if freeze_yolo else
                          {name.lower(): i for i, name in enumerate(M3FD_CLASSES)})
        self.class_mask = torch.zeros(self.num_classes, dtype=torch.bool)
        self.class_mask[list(self.class_map.values())] = True

    def __len__(self):
        return len(self.sample_ids)

    @staticmethod
    def _read_image(path):
        with Image.open(path) as image:
            if image.mode not in ("L", "RGB", "RGBA", "P"):
                raise ValueError(f"需要 8-bit 图像：{path}，实际模式为 {image.mode}。")
            array = np.array(image.convert("RGB"), dtype=np.uint8, copy=True)
        return torch.from_numpy(array).permute(2, 0, 1).contiguous().float().div_(255)

    def __getitem__(self, index):
        sample_id = self.sample_ids[index]
        image_a = self._read_image(self.vis_dir / f"{sample_id}.png")
        image_b = self._read_image(self.ir_dir / f"{sample_id}.png")
        if image_a.shape != image_b.shape:
            raise ValueError(f"{sample_id}: 可见光和红外图像尺寸不一致。")
        height, width = image_a.shape[-2:]
        xml_path = self.annotation_dir / f"{sample_id}.xml"
        annotation = ET.parse(xml_path).getroot()
        if (int(annotation.findtext("size/width")),
            int(annotation.findtext("size/height"))) != (width, height):
            raise ValueError(f"{sample_id}: XML 的 size 与图像尺寸不一致。")

        boxes, labels, ignore_boxes = [], [], []
        known_names = {name.lower() for name in M3FD_CLASSES}
        for obj in annotation.findall("object"):
            name = (obj.findtext("name") or "").strip().lower()
            if name not in known_names:
                raise ValueError(f"{sample_id}: 未知 M3FD 类别 {name!r}。")
            box = [float(obj.findtext(f"bndbox/{key}"))
                   for key in ("xmin", "ymin", "xmax", "ymax")]
            if not all(math.isfinite(v) for v in box):
                raise ValueError(f"{sample_id}: 检测框含 NaN/Inf。")
            if self.xml_one_based:
                box[0] -= 1
                box[1] -= 1
            x1, y1, x2, y2 = box
            if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                raise ValueError(f"{sample_id}: 非法框 {box}，请检查标注及 xml_one_based 设置。")
            if name in self.class_map:
                boxes.append(box)
                labels.append(self.class_map[name])
            else:
                ignore_boxes.append(box)

        return {
            "image_a": image_a,
            "image_b": image_b,
            "target": {
                "boxes": torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
                "labels": torch.tensor(labels, dtype=torch.long),
                "ignore_boxes": torch.tensor(ignore_boxes, dtype=torch.float32).reshape(-1, 4),
                "class_mask": self.class_mask.clone(),
            },
            "sample_id": sample_id,
        }


def detection_collate_fn(samples):
    """不同样本的框数量可以不同；图像原始尺寸不同的情况请用 batch_size=1。"""
    if len({tuple(s["image_a"].shape) for s in samples}) != 1:
        raise ValueError("当前 batch 图像尺寸不一致，请使用 batch_size=1。")
    return {
        "image_a": torch.stack([s["image_a"] for s in samples]),
        "image_b": torch.stack([s["image_b"] for s in samples]),
        "targets": [s["target"] for s in samples],
        "sample_ids": [s["sample_id"] for s in samples],
    }

# if __name__ == "__main__":
#     train_detection_dataset = M3FDDetectionDataset(root="/mnt/disk1/hcb/datasets/image_fusion/VIF/M3FD_Detection", split="train",
#                                                    freeze_yolo=True, xml_one_based=False)
#
#     train_detection_loader = DataLoader(train_detection_dataset, batch_size=1, shuffle=True,
#                                         num_workers=4, collate_fn=detection_collate_fn)
#
#     print(len(train_detection_loader))

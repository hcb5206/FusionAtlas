# SPDX-License-Identifier: AGPL-3.0-or-later
"""用于 AWS 训练的 YOLO11 检测损失，默认冻结 YOLO11（复用官方源码）。
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping, Sequence
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path
from tempfile import NamedTemporaryFile
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import Tensor, nn

import ultralytics
from ultralytics.nn.modules.head import Detect
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import DEFAULT_CFG_DICT
from ultralytics.utils.loss import v8DetectionLoss

__all__ = ["YOLO11DetectionLoss"]
VERIFIED_ULTRALYTICS_VERSION = "8.4.184"


class YOLO11DetectionLoss(nn.Module):
    """包装官方检测损失，供 AWS -> GCFN -> fused 的反向传播使用。

    Args:
        weights: YOLO11 检测模型 .pt 路径/名称，或一个 DetectionModel 实例。
        device: 检测器所在设备，必须与 fused 一致。
        freeze_yolo: 默认 True，冻结 YOLO11 参数并保持 eval 模式。
            False 开启可学习参数的梯度，并跟随本模块 train()/eval()。
            DFL 固定积分投影层始终冻结；解冻后需将可训练参数加入优化器。
            此选项在构造时指定。
        imgsz: letterbox 的目标尺寸（int 或 (height,width)），需为最大步长整数倍。
            None 表示不缩放，仅在右侧/下方补齐到步长整数倍。
        box_gain/cls_gain/dfl_gain: 官方三个损失权重；默认分别为 7.5/0.5/1.5。
        class_map: 数据集类别索引 -> 检测器类别索引；None 表示索引已对齐。
        reduction: 'official' 或 'normalized'，见文件顶部说明。
        validate_inputs: 检查图像范围、框、类别；会引起少量设备同步。
        require_input_grad: 梯度开启时要求 fused.requires_grad=True，避免无声断图。
        joint_num_classes: 联合训练的类别数；None 保留原类别数。
            仅在 freeze_yolo=False 时生效；改变类别数会重建模型并迁移兼容权重。
        joint_class_names: 联合训练类别名称，顺序对应标签 0..C-1。
            可据此推断 joint_num_classes；两者同时指定时长度必须一致。
            重载同类别数权重时检查名称顺序，防止无声改写已学习的类别含义。
        save_path: save_detector() 的默认 .pt 路径；None 表示调用保存方法时再指定。
            不会在 forward 中自动保存；由训练循环在参数更新后显式调用。
    """

    def __init__(
            self,
            weights: str | Path | DetectionModel = "yolo11x.pt",
            *,
            device: str | torch.device = "cpu",
            freeze_yolo: bool = True,
            imgsz: int | tuple[int, int] | None = 640,
            box_gain: float = 7.5,
            cls_gain: float = 0.5,
            dfl_gain: float = 1.5,
            class_map: Mapping[int, int] | None = None,
            reduction: str = "official",
            validate_inputs: bool = True,
            require_input_grad: bool = True,
            joint_num_classes: int | None = None,
            joint_class_names: Sequence[str] | None = None,
            save_path: str | Path | None = None,
    ) -> None:
        super().__init__()
        if type(freeze_yolo) is not bool:
            raise TypeError("freeze_yolo 必须为 bool（True 或 False）。")
        self.freeze_yolo = freeze_yolo
        if ultralytics.__version__ != VERIFIED_ULTRALYTICS_VERSION:
            raise RuntimeError(
                f"本适配器固定 ultralytics=={VERIFIED_ULTRALYTICS_VERSION}，"
                f"当前为 {ultralytics.__version__}。请安装对应版本，勿混用内部接口。"
            )
        if reduction not in {"official", "normalized"}:
            raise ValueError("reduction 必须为 'official' 或 'normalized'。")
        gains = (float(box_gain), float(cls_gain), float(dfl_gain))
        if not all(math.isfinite(v) and v >= 0 for v in gains) or not any(gains):
            raise ValueError("三个损失权重必须有限、非负，且至少一个大于 0。")
        self.joint_num_classes, self.joint_class_names = self._check_joint_classes(
            joint_num_classes, joint_class_names,
        )
        self.save_path = self._check_save_path(save_path) if save_path is not None else None
        self.head_rebuilt = False

        if isinstance(weights, (str, Path)):
            if Path(weights).suffix.lower() != ".pt":
                raise ValueError("训练 AWS 请提供预训练 .pt 权重，不要提供随机初始化的 YAML。")
            from ultralytics import YOLO

            detector = YOLO(str(weights), task="detect").model
        else:
            detector = weights
        if type(detector) is not DetectionModel:
            raise TypeError("仅支持标准 DetectionModel；不支持分割、OBB、分类或导出模型。")
        head = detector.model[-1]
        if type(head) is not Detect or getattr(head, "one2one_cv2", None) is not None:
            raise ValueError("需要 YOLO11 的标准 one-to-many Detect 检测头。")
        if head.cv2 is None or head.reg_max <= 1:
            raise ValueError("检测头必须保留 box 分支并启用 DFL（reg_max > 1）。")
        if not self.freeze_yolo and self.joint_num_classes is not None:
            detector = self._adapt_joint_detector(detector)
            head = detector.model[-1]
        head.export = False  # eval 前向必须同时返回原始预测，不能只返回导出结果。

        self.detector = detector.to(device=device, dtype=torch.float32)
        self.detector.requires_grad_(not self.freeze_yolo)
        # 官方 DFL 积分层使用固定的 [0, ..., reg_max-1] 投影，不参与参数训练。
        # 保留它的冻结设置；检测头预测分布的分支仍可正常接受 DFL 损失监督。
        head.dfl.requires_grad_(False)
        self.detector.train(self.training and not self.freeze_yolo)
        # 清除用户传入已训练模型时可能残留的参数梯度。
        for p in self.detector.parameters():
            p.grad = None
        self.nc = int(head.nc)
        self.stride = int(head.stride.max().item())
        if self.stride <= 0:
            raise ValueError("检测模型尚未初始化有效 stride。")
        self.imgsz = self._check_imgsz(imgsz)
        self.reduction = reduction
        self.validate_inputs = validate_inputs
        self.require_input_grad = require_input_grad
        self.class_map = self._check_class_map(class_map)

        # 从官方默认配置补齐参数，并保留 checkpoint 里的其他设置。
        cfg = dict(DEFAULT_CFG_DICT)
        old_args = getattr(self.detector, "args", {})
        cfg.update(dict(old_args) if isinstance(old_args, Mapping) else vars(old_args))
        cfg.update(box=gains[0], cls=gains[1], dfl=gains[2])
        self.detector.args = SimpleNamespace(**cfg)
        self.criterion = v8DetectionLoss(self.detector)

    @staticmethod
    def _check_joint_classes(num_classes, class_names):
        if num_classes is not None and (type(num_classes) is not int or num_classes <= 0):
            raise ValueError("joint_num_classes 必须为正整数或 None。")
        names = None
        if class_names is not None:
            if isinstance(class_names, (str, bytes)) or not isinstance(class_names, Sequence):
                raise TypeError("joint_class_names 必须为按类别编号排列的字符串序列。")
            if not class_names or any(not isinstance(name, str) or not name.strip() for name in class_names):
                raise ValueError("joint_class_names 不能为空，且每个名称必须为非空字符串。")
            names = tuple(name.strip() for name in class_names)
            if len({name.casefold() for name in names}) != len(names):
                raise ValueError("joint_class_names 不允许重复类别名称（忽略大小写）。")
            if num_classes is None:
                num_classes = len(names)
            elif num_classes != len(names):
                raise ValueError("joint_num_classes 与 joint_class_names 的长度不一致。")
        return num_classes, names

    def _adapt_joint_detector(self, detector):
        """按原 YAML 真正适配类别数；已适配的微调权重直接复用。"""
        target_nc = self.joint_num_classes
        names = self.joint_class_names
        if int(detector.model[-1].nc) != target_nc:
            if detector.is_fused():
                raise ValueError("重建检测头需要未融合 Conv/BN 的训练权重，请不要传入 fuse() 后的模型。")
            old_args = deepcopy(getattr(detector, "args", {}))
            rebuilt = DetectionModel(cfg=deepcopy(detector.yaml), ch=3, nc=target_nc, verbose=False)
            # 先保留数字占位名称再 load：不按 COCO 名称迁移分类输出行。
            # 官方负责兼容参数及分类隐藏层迁移；类别数不同的输出层保持新初始化。
            rebuilt.load(detector, verbose=False)
            rebuilt.args = old_args
            rebuilt.task = "detect"
            detector = rebuilt
            self.head_rebuilt = True
        elif names is not None:
            old_names = getattr(detector, "names", None)
            if isinstance(old_names, Mapping):
                old_names = tuple(old_names.get(i, "") for i in range(target_nc))
            elif isinstance(old_names, Sequence) and not isinstance(old_names, (str, bytes)):
                old_names = tuple(old_names)
            else:
                old_names = None
            placeholders = tuple(str(i) for i in range(target_nc))
            if old_names is not None and old_names != placeholders:
                normalized = tuple(str(name).strip().casefold() for name in old_names)
                if normalized != tuple(name.casefold() for name in names):
                    raise ValueError(
                        "权重的类别名称/顺序与 joint_class_names 不一致，不能只修改 names；"
                        "请使用类别顺序一致的权重，或从原始 COCO 权重重新适配。"
                    )
        if names is not None:
            detector.names = dict(enumerate(names))
        return detector

    @staticmethod
    def _check_save_path(path):
        path = Path(path)
        if path.suffix.lower() != ".pt":
            raise ValueError("检测器保存路径必须以 .pt 结尾。")
        return path

    def save_detector(self, path: str | Path | None = None, *, overwrite: bool = False) -> Path:
        """在 optimizer.step() 后显式保存当前检测器，供 YOLO(path) 推理或再次微调。

        path 默认取构造时的 save_path；已有文件需显式 overwrite=True。
        只保存检测器，不包含 AWS、优化器或调度器。保存不会改变训练中模型的设备、
        精度、模式或梯度。多进程训练应仅在主进程调用。
        """
        if type(overwrite) is not bool:
            raise TypeError("overwrite 必须为 bool。")
        destination = path if path is not None else self.save_path
        if destination is None:
            raise ValueError("请设置 save_path，或向 save_detector(path) 传入 .pt 路径。")
        destination = self._check_save_path(destination)
        if destination.exists() and not overwrite:
            raise FileExistsError(f"文件已存在：{destination}；如需覆盖，请设置 overwrite=True。")
        destination.parent.mkdir(parents=True, exist_ok=True)

        # 仅保存当前模型副本，不沿用原 checkpoint 中可能存在的旧 EMA。
        snapshot = deepcopy(self.detector).cpu().float().eval()
        for parameter in snapshot.parameters():
            parameter.grad = None
        snapshot.criterion = None
        snapshot.stride = snapshot.model[-1].stride
        args = getattr(snapshot, "args", {})
        train_args = dict(args) if isinstance(args, Mapping) else vars(args).copy()
        train_args.update(task="detect", model=str(destination))
        snapshot.args = train_args
        snapshot.task = "detect"
        checkpoint = {
            "model": snapshot,
            "ema": None,
            "train_args": train_args,
            "version": ultralytics.__version__,
            "date": datetime.now(timezone.utc).isoformat(),
            "license": "AGPL-3.0-or-later",
            "detection_loss_config": {
                "freeze_yolo": self.freeze_yolo,
                "joint_num_classes": self.joint_num_classes,
                "joint_class_names": self.joint_class_names,
                "num_classes": self.nc,
            },
        }
        # 先写同目录临时文件，成功后替换目标，避免写出半个 checkpoint。
        temporary = None
        try:
            with NamedTemporaryFile(dir=destination.parent, suffix=".tmp", delete=False) as stream:
                temporary = Path(stream.name)
            torch.save(checkpoint, temporary)
            os.replace(temporary, destination)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return destination

    def _check_imgsz(self, imgsz):
        if imgsz is None:
            return None
        if isinstance(imgsz, int):
            imgsz = (imgsz, imgsz)
        if not isinstance(imgsz, (tuple, list)) or len(imgsz) != 2:
            raise ValueError("imgsz 应为 int、(height,width) 或 None。")
        if any(type(v) is not int or v <= 0 or v % self.stride for v in imgsz):
            raise ValueError(f"imgsz 的高和宽必须是 {self.stride} 的正整数倍。")
        return tuple(imgsz)

    def _check_class_map(self, class_map):
        if class_map is None:
            return None
        result = dict(class_map)
        if not result or any(
                type(k) is not int or k < 0 or type(v) is not int or not 0 <= v < self.nc
                for k, v in result.items()
        ):
            raise ValueError(f"class_map 应为非空整数映射，目标索引范围为 [0,{self.nc - 1}]。")
        return result

    def train(self, mode: bool = True):
        """冻结时始终 eval；解冻时跟随本模块，包括外部 parent.train()/eval()。"""
        super().train(mode)
        self.detector.train(mode and not self.freeze_yolo)
        return self

    def _apply(self, fn, recurse=True):
        # 官方 criterion 不是 nn.Module；.to() 后需重建其 device/stride/proj。
        super()._apply(fn, recurse=recurse)
        if getattr(self, "criterion", None) is not None:
            self.criterion = v8DetectionLoss(self.detector)
        return self

    def _map_labels(self, labels: Tensor) -> Tensor:
        labels = labels.to(dtype=torch.long)
        if self.class_map is None:
            mapped = labels
        else:
            mapped = torch.full_like(labels, -1)
            for source, destination in self.class_map.items():
                mapped[labels == source] = destination
        if mapped.numel() and ((mapped < 0) | (mapped >= self.nc)).any():
            raise ValueError("类别索引超出检测器范围或 class_map 缺少映射；不会自动丢弃目标。")
        return mapped

    @staticmethod
    def _tensor(value, device) -> Tensor:
        # 标签不参与梯度；clone 防止官方预处理或调用者原地修改影响原始数据。
        return torch.as_tensor(value, device=device).detach().clone().to(torch.float32)

    def _prepare_targets(self, targets, batch_size, height, width, device):
        """统一为原始图像上的像素 xyxy，返回 batch_idx、mapped_cls、boxes。"""
        if isinstance(targets, Mapping):
            if not {"batch_idx", "cls", "bboxes"} <= targets.keys():
                raise ValueError("dict targets 必须含 batch_idx、cls、bboxes。")
            idx = self._tensor(targets["batch_idx"], device).reshape(-1)
            labels = self._tensor(targets["cls"], device).reshape(-1)
            xywh = self._tensor(targets["bboxes"], device)
            if xywh.ndim != 2 or xywh.shape[1] != 4:
                raise ValueError("bboxes 必须为 [N,4] 的归一化 xywh。")
            if len(idx) != len(xywh) or len(labels) != len(xywh):
                raise ValueError("batch_idx、cls、bboxes 的目标数量不一致。")
            if not torch.isfinite(idx).all() or (idx != idx.round()).any():
                raise ValueError("batch_idx 必须是有限整数。")
            if ((idx < 0) | (idx >= batch_size)).any():
                raise ValueError("batch_idx 超出 batch 范围。")
            xy = xywh[:, :2] * xywh.new_tensor([width, height])
            wh = xywh[:, 2:] * xywh.new_tensor([width, height])
            boxes = torch.cat((xy - wh / 2, xy + wh / 2), dim=1)
        elif isinstance(targets, Sequence):
            if len(targets) != batch_size:
                raise ValueError("targets 的长度必须等于 batch size，包括无目标图像。")
            all_idx, all_labels, all_boxes = [], [], []
            for i, target in enumerate(targets):
                if not isinstance(target, Mapping) or not {"boxes", "labels"} <= target.keys():
                    raise ValueError("targets 每一项必须含 boxes 和 labels。")
                box = self._tensor(target["boxes"], device)
                label = self._tensor(target["labels"], device).reshape(-1)
                if box.ndim != 2 or box.shape[1] != 4 or len(box) != len(label):
                    raise ValueError("boxes 应为 [N,4]，labels 应包含 N 个类别索引。")
                all_boxes.append(box)
                all_labels.append(label)
                all_idx.append(torch.full((len(box),), i, device=device, dtype=torch.float32))
            idx, labels, boxes = torch.cat(all_idx), torch.cat(all_labels), torch.cat(all_boxes)
        else:
            raise TypeError("targets 应为 list[dict] 或 Ultralytics 格式的 dict。")

        if not torch.isfinite(labels).all() or (labels != labels.round()).any():
            raise ValueError("labels/cls 必须是有限整数索引。")
        if self.validate_inputs and boxes.numel():
            if not torch.isfinite(boxes).all():
                raise ValueError("检测框含 NaN 或 Inf。")
            if (boxes[:, 2:] <= boxes[:, :2]).any():
                raise ValueError("检测框宽高必须为正，请先清理无效标注。")
            limits = boxes.new_tensor([width, height, width, height])
            if (boxes < -1e-3).any() or (boxes > limits + 1e-3).any():
                raise ValueError("检测框越界。检查 xyxy/xywh 格式及数据增强后的坐标。")
        labels = self._map_labels(labels)
        # 官方 preprocess 要求同一张图像的目标连续排列，兼容乱序 batch_idx。
        order = torch.argsort(idx, stable=True)
        return idx[order].long(), labels[order].float().view(-1, 1), boxes[order]

    def _prepare_supervision(self, targets, batch_size, height, width, device, idx, labels):
        """读取可选监督掩码；不改变正样本标签或官方目标分配。"""
        if isinstance(targets, Mapping):
            if not {"class_mask", "ignore_boxes"} & targets.keys():
                return None, []
            mask = targets.get("class_mask", torch.ones(self.nc, dtype=torch.bool))
            mask = torch.as_tensor(mask, device=device).detach().clone()
            if mask.ndim == 1:
                mask = mask.unsqueeze(0).expand(batch_size, -1)
            ignored = targets.get("ignore_boxes", [torch.empty(0, 4)] * batch_size)
            if not isinstance(ignored, Sequence) or len(ignored) != batch_size:
                raise ValueError("dict targets 的 ignore_boxes 必须为长度 B 的框列表。")
        else:
            if not any({"class_mask", "ignore_boxes"} & target.keys() for target in targets):
                return None, []
            masks, ignored = [], []
            for target in targets:
                item = target.get("class_mask", torch.ones(self.nc, dtype=torch.bool))
                item = torch.as_tensor(item, device=device).detach().clone()
                if item.dtype != torch.bool or item.shape != (self.nc,):
                    raise ValueError(f"每张图的 class_mask 必须为 BoolTensor[{self.nc}]。")
                masks.append(item)
                ignored.append(target.get("ignore_boxes", torch.empty(0, 4)))
            mask = torch.stack(masks)
        if mask.dtype != torch.bool or mask.shape != (batch_size, self.nc):
            raise ValueError(f"class_mask 必须为 bool，最终形状应为 [B,{self.nc}]。")
        if labels.numel() and not mask[idx, labels.reshape(-1).long()].all():
            raise ValueError("有效 GT 的类别被 class_mask 屏蔽；请检查类别映射和加载的标签。")

        ignore_boxes = []
        for value in ignored:
            boxes = self._tensor(value, device)
            if boxes.ndim != 2 or boxes.shape[1] != 4:
                raise ValueError("每张图的 ignore_boxes 必须为 [M,4] 的像素 xyxy。")
            if self.validate_inputs and boxes.numel():
                limits = boxes.new_tensor([width, height, width, height])
                if (not torch.isfinite(boxes).all()
                        or (boxes[:, 2:] <= boxes[:, :2]).any()
                        or (boxes < -1e-3).any() or (boxes > limits + 1e-3).any()):
                    raise ValueError("ignore_boxes 含无效或越界框，请检查像素 xyxy 坐标。")
            ignore_boxes.append(boxes)
        if mask.all() and not any(len(boxes) for boxes in ignore_boxes):
            return None, []  # 全类监督且无忽略框：直接走原始官方路径。
        return mask, ignore_boxes

    def _supervised_loss(self, predictions, batch, class_mask, ignore_boxes):
        """只掩蔽官方未归约 BCE；CIoU、DFL、分配和归一化完全复用官方实现。"""
        if class_mask is None:
            return self.criterion(predictions, batch)
        spatial_keep = None

        def capture_assignment(module, args, output):
            nonlocal spatial_keep
            anchors, foreground = args[2], output[3]  # 像素锚点 [A,2]、正样本 [B,A]
            spatial_keep = torch.ones_like(foreground, dtype=torch.bool)
            for i, boxes in enumerate(ignore_boxes):
                if len(boxes):
                    # 连续 xyxy 的半开区间；忽略负样本，正样本监督优先。
                    inside = ((anchors[:, None, :] >= boxes[None, :, :2]).all(-1)
                              & (anchors[:, None, :] < boxes[None, :, 2:]).all(-1)).any(-1)
                    spatial_keep[i] = ~inside | foreground[i].bool()

        def mask_bce(module, args, output):
            keep = class_mask[:, None, :]
            if spatial_keep is not None:
                keep = keep & spatial_keep[:, :, None]
            return output.masked_fill(~keep, 0)

        handles = []
        try:
            if any(len(boxes) for boxes in ignore_boxes):
                handles.append(self.criterion.assigner.register_forward_hook(capture_assignment))
            handles.append(self.criterion.bce.register_forward_hook(mask_bce))
            return self.criterion(predictions, batch)
        finally:
            # 不留下掩码或 hook，避免影响后续 batch、验证和外部测试的 hook。
            for handle in handles:
                handle.remove()

    def _letterbox(self, images: Tensor, boxes: Tensor):
        """可微 RGB resize/pad；用实际整数 resize 尺寸同步变换框，不经 NumPy。"""
        height, width = images.shape[-2:]
        if self.imgsz is None:
            out_h = math.ceil(height / self.stride) * self.stride
            out_w = math.ceil(width / self.stride) * self.stride
            new_h, new_w, top, left = height, width, 0, 0
        else:
            out_h, out_w = self.imgsz
            ratio = min(out_h / height, out_w / width)
            new_h, new_w = max(1, round(height * ratio)), max(1, round(width * ratio))
            top, left = (out_h - new_h) // 2, (out_w - new_w) // 2
        if (new_h, new_w) != (height, width):
            images = F.interpolate(images, size=(new_h, new_w), mode="bilinear", align_corners=False)
        images = F.pad(
            images, (left, out_w - new_w - left, top, out_h - new_h - top),
            mode="constant", value=114.0 / 255.0,
        )
        scale = boxes.new_tensor([new_w / width, new_h / height] * 2)
        shift = boxes.new_tensor([left, top] * 2)
        boxes = boxes * scale + shift
        center = (boxes[:, :2] + boxes[:, 2:]) / 2
        size = boxes[:, 2:] - boxes[:, :2]
        normalized_xywh = torch.cat((center, size), dim=1) / boxes.new_tensor([out_w, out_h] * 2)
        return images, normalized_xywh

    def forward(self, fused: Tensor, targets) -> tuple[Tensor, dict[str, Tensor]]:
        if fused.ndim != 4 or fused.shape[1] not in (1, 3) or min(fused.shape) <= 0:
            raise ValueError("fused 必须是非空 [B,3,H,W] 或 [B,1,H,W] Tensor。")
        if not fused.is_floating_point():
            raise TypeError("fused 必须是范围 [0,1] 的浮点 Tensor，不能是 uint8。")
        parameter = next(self.detector.parameters())
        if parameter.device != fused.device:
            raise ValueError(f"设备不一致：detector={parameter.device}, fused={fused.device}。")
        if parameter.dtype != torch.float32:
            raise TypeError("检测器须保持 FP32；请勿对该损失模块调用 half()/bfloat16()。")
        if torch.is_grad_enabled() and self.require_input_grad and not fused.requires_grad:
            raise RuntimeError("fused 已断开梯度：检查 GCFN 是否被 no_grad 包裹或输出被 detach。")
        if self.validate_inputs:
            if not torch.isfinite(fused).all():
                raise ValueError("fused 含 NaN 或 Inf。")
            if (fused < -1e-5).any() or (fused > 1 + 1e-5).any():
                raise ValueError("fused 必须在 [0,1]；请在上游明确转换，不要重复除以 255。")
        # 冻结时禁止 BatchNorm 更新；解冻时遵循本模块的 train()/eval() 状态。
        self.detector.train(self.training and not self.freeze_yolo)
        batch_size, _, height, width = fused.shape
        idx, labels, boxes = self._prepare_targets(targets, batch_size, height, width, fused.device)
        class_mask, ignore_boxes = self._prepare_supervision(
            targets, batch_size, height, width, fused.device, idx, labels,
        )

        # 冻结权重不等于 no_grad。这里必须记录对 fused 的计算图。
        # 禁用本分支 AMP，避免 DFL/IoU/目标分配数值不稳定。
        with torch.autocast(device_type=fused.device.type, enabled=False):
            images = fused.float()
            if images.shape[1] == 1:
                images = images.repeat(1, 3, 1, 1)
            # 忽略框与正样本框一起变换，保证 resize/pad 后仍与预测点对齐。
            ignore_counts = [len(item) for item in ignore_boxes]
            all_boxes = torch.cat([boxes, *ignore_boxes]) if sum(ignore_counts) else boxes
            images, normalized_xywh = self._letterbox(images, all_boxes)
            if sum(ignore_counts):
                ignored_xywh = normalized_xywh[len(boxes):] * boxes.new_tensor(
                    [images.shape[-1], images.shape[-2]] * 2,
                )
                ignored_xyxy = torch.cat((ignored_xywh[:, :2] - ignored_xywh[:, 2:] / 2,
                                          ignored_xywh[:, :2] + ignored_xywh[:, 2:] / 2), dim=1)
                ignore_boxes = ignored_xyxy.split(ignore_counts)
            normalized_xywh = normalized_xywh[:len(boxes)]
            batch = {"batch_idx": idx, "cls": labels, "bboxes": normalized_xywh}
            predictions = self.detector(images)
            # train 返回原始预测；eval 返回 (decoded_predictions, raw_predictions)。
            # 官方 criterion 兼容两种返回格式；不经过高层 YOLO.predict() 或 NMS。
            components, _ = self._supervised_loss(predictions, batch, class_mask, ignore_boxes)
            if components.shape != (3,):
                raise RuntimeError("官方损失输出接口变化，预期为 [box,cls,dfl] 三项。")
            if self.reduction == "normalized":
                components = components / batch_size
            total = components.sum()
        logs = {name: value.detach() for name, value in zip(("box", "cls", "dfl"), components)}
        logs["total"] = total.detach()
        return total, logs

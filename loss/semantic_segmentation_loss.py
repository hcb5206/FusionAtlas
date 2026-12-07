"""SegFormer 语义分割损失，用于 PyTorch 下训练 AWS；默认冻结 SegFormer。

使用你已验证的 MMCV 2.2.0 / MMEngine 0.10.7 / MMSegmentation 1.2.2 环境。
本文件不修改或伪造任何包版本，也不重写 SegFormer 或交叉熵源码。
官方复用路径：EncoderDecoder(mode='tensor') -> SegformerHead.loss_by_feat()
             -> mmseg.models.losses.CrossEntropyLoss(use_sigmoid=False)。
冻结标准 Cityscapes 模型时：先对齐原始 19 类 logits，再合并 person(11) 与 rider(12)。
frozen_background=False 时保留其他类别，形成 18 个监督通道；背景像素由标签 255 忽略。
frozen_background=True 时进一步合并为背景/car/person/bicycle 四组，背景为剩余 15 类。
随后仍调用上述官方 loss_by_feat 和交叉熵，不改变分割模型的分类头或权重。
源码：
https://github.com/open-mmlab/mmsegmentation/blob/v1.2.2/mmseg/models/decode_heads/decode_head.py
https://github.com/open-mmlab/mmsegmentation/blob/v1.2.2/mmseg/models/losses/cross_entropy_loss.py

输入：
    fused: float Tensor[B,3,H,W]，RGB，[0,1]；单通道会复制为三个通道。
    labels: 整数 Tensor[B,H,W] 或 [B,1,H,W]；标签与 fused 的像素位置对齐。
        Cityscapes 预训练权重且 frozen_background=False：标签仍使用 0~18 的 trainId，
        忽略标签默认 255；冻结时内部合并 person/rider，并重编码监督索引。
        冻结且 frozen_background=True：直接传 MSRS 原始 0~8；内部把 0、4~8 合并
        为背景 0，保留 1=car、2=person、3=bicycle，255 仍忽略。
        联合训练适配 MSRS 九类后：标签使用 MSRS 原始 0~8，忽略标签仍为 255。
        不接受彩色可视化掩码或 one-hot；原始 Cityscapes labelId 需先映射。
输出：
    loss_seg: 保留计算图的标量，直接用于 backward()。
    logs: detach 后的 ce/total/acc_seg/valid_pixels；acc_seg 单位为百分比。

用法（aws/gcfn/image_a/image_b/semantic_vector 使用你现有的实现）：
    freeze_segformer = True  # False：联合训练 AWS 和 MSRS 九类 SegFormer。
    msrs_classes = ('unlabelled', 'car', 'person', 'bike', 'curve',
                    'car_stop', 'guardrail', 'color_cone', 'bump')
    loss_fn = SegFormerSegmentationLoss(
        config='segformer_mit-b5_8xb1-160k_cityscapes-1024x1024.py',
        checkpoint='segformer_mit-b5_8x1_1024x1024_160k_cityscapes_20211206_072934-87a052ec.pth',
        device='cuda:0',
        freeze_segformer=freeze_segformer,
        frozen_background=True,
        joint_num_classes=9, joint_class_names=msrs_classes,
        save_path='checkpoints/segformer_msrs.pth')
    # joint_* 参数仅在联合训练时生效；冻结时保留预训练模型的类别空间。
    # 此示例两种模式均输入 MSRS 原始 0~8，class_map=None。
    # 冻结时不要提前转为 Cityscapes trainId，也不要把背景/其他类别转成 255。
    # frozen_background 仅在冻结时生效；默认 False 保留旧的标签输入格式。
    # 两种冻结模式均合并标准 Cityscapes 模型的 person+rider 预测概率。
    gcfn.requires_grad_(False).eval()
    aws.train()
    loss_fn.train()
    param_groups = [{'params': aws.parameters(), 'lr': 1e-4}]
    if not loss_fn.freeze_segformer:
        param_groups.append({
            'params': [p for p in loss_fn.segmentor.parameters() if p.requires_grad],
            'lr': 6e-5,  # 示例值；请按你的训练设置调整。
        })
    optimizer = torch.optim.AdamW(param_groups, weight_decay=0.01)
    optimizer.zero_grad(set_to_none=True)
    fusion_weights = aws(image_a, image_b, semantic_vector)
    fused = gcfn(image_a, image_b, fusion_weights)
    loss_seg, logs = loss_fn(fused, labels)
    if logs['valid_pixels'].item() > 0:
        loss_seg.backward()
        optimizer.step()
    # 训练结束或所需的 epoch 结束时，在参数更新后显式保存。
    if not loss_fn.freeze_segformer:
        loss_fn.save_segmentor(overwrite=True)

重新加载本模块保存的模型（推理或继续微调）：
    from mmengine import Config
    saved_path = 'checkpoints/segformer_msrs.pth'
    saved = torch.load(saved_path, map_location='cpu', weights_only=True)
    saved_config = Config.fromstring(saved['meta']['config'], '.py')
    loss_fn = SegFormerSegmentationLoss(
        config=saved_config, checkpoint=saved_path, device='cuda:0',
        freeze_segformer=False, joint_num_classes=9,
        joint_class_names=msrs_classes)
    # 类别数与名称顺序匹配时保留微调分类层，不会再次初始化。
    # 也可用 mmseg.apis.init_model(saved_config, saved_path, device='cuda:0') 推理。
    # 必须使用与权重配套的配置，不能用原始 19 类配置加载已保存的 9 类权重。
save_path 只配置保存位置，不会自动保存；完整恢复联合训练还需另存 AWS 和优化器状态。
两种冻结分组模式保存的模型仍为 19 类；恢复该损失时需传入相同的 frozen_background。
该开关记录在 checkpoint['segmentation_loss_config']，init_model 不会自动恢复分组逻辑。

要点：
1. 即使 GCFN/SegFormer 冻结参数，训练 AWS 时前向也不可放入
   no_grad/inference_mode，不可 detach fused。
2. 内部用 FP32，可置于外部 AMP 上下文中；不要对该损失模块调用 half()。
3. 内部按配置中的 mean/std 对 fused*255 归一化。输入已经是 RGB 时不会再次交换通道。
4. resize_to 可选，用双线性插值缩放输入；logits 对齐到原始标签尺寸。
   冻结 Cityscapes 分组模式先对齐 19 类 logits 再合并，其他模式由官方 loss_by_feat 对齐。
   标签本身不缩放，保留原始类别和 ignore 像素。默认不改变输入分辨率。
5. avg_non_ignore=None 默认保留配置行为（标准配置通常为 False，分母包含 ignore
   像素数，但 ignore 像素损失为零）；True 则仅按有效像素数归一化。
6. 全部像素被忽略时返回可反传的零损失；应跳过 optimizer.step，避免 AdamW 等的
   权重衰减仍然更新 AWS 或 SegFormer。该行为不把无标签像素当作背景。
7. class_map 只映射标签，不裁剪或重建预训练分割头。
   例如：仅当你的标签 0=未标注、1=person、2=car 时，设置
       class_map={0:255, 1:11, 2:13}
   未出现在映射中的值默认报错；unmapped='ignore' 可显式忽略它们。
   frozen_background=False 时仍先按 class_map 映射到原模型编号，再内部合并 person/rider；
   使用现有 MSRS 加载器时，传入 13/11/18/255，class_map=None，无需自行重编码。
   frozen_background=True 的冻结模式内置 MSRS 映射，不允许同时设置 class_map，
   person 组包括 Cityscapes person 和 rider；其余 15 个输出类别合并为背景。
   新类别仍需在联合训练时通过 joint_* 适配分割头，不能靠改编号解决。
   未提供 joint_* 时保留旧行为：仅解冻，不改变类别数。
8. 本模块只计算主解码头的单一多类交叉熵，不引入辅助头、Dice 或 OHEM。
9. freeze_segformer=True（默认）：SegFormer 参数 requires_grad=False，始终 eval；
   freeze_segformer=False：SegFormer 参数 requires_grad=True，并跟随本模块的
   train()/eval() 状态。训练时必须把 SegFormer 参数加入优化器，才能更新其权重。
   eval() 只改变运行模式，不关闭自动求导；验证时可配合 torch.no_grad()。
   此超参数在构造时指定；恢复训练时也需传入相同设置（它不存储在 state_dict 中）。
10. 为兼容原有 import，保留类名 SegFormerSegmentationLoss。
    联合训练时应同时保存 AWS、loss_fn.segmentor 和优化器的 state_dict。
    默认冻结对应论文中的 frozen models；解冻则属于联合训练设置。
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping, Sequence
from copy import deepcopy
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from mmengine.structures import PixelData
from mmseg.models.losses import CrossEntropyLoss
from mmseg.structures import SegDataSample

__all__ = ['SegFormerSegmentationLoss']


class SegFormerSegmentationLoss(nn.Module):
    """可选择冻结的 SegFormer 主解码头交叉熵，返回 loss, logs。

    Args:
        config/checkpoint: 配套的 MMSegmentation 配置及完整分割模型预训练权重。
            可为 Cityscapes 分割权重或配套的微调权重，不能只传 MiT 的 ImageNet 骨干权重。
        model: 可选，传入已经加载权重的 MMSegmentation 分割模型；与前两项互斥。
        device: 模型所在设备，必须与 fused 一致。
        freeze_segformer: 默认 True，冻结所有 SegFormer 参数并保持 eval 模式。
            False 开启所有 SegFormer 参数的梯度，并跟随本模块 train()/eval()。
            解冻后需将 SegFormer 参数加入优化器。此选项在构造时指定。
        resize_to: None 或 (height,width)，用于可微缩放；每个维度至少 32。
        input_order: 'rgb'（默认）或 'bgr'。标准 Cityscapes SegFormer 内部使用 RGB。
        ignore_index: 忽略标签值，默认 255，不得与模型有效类别索引重合。
        class_map: 源标签值 -> 预训练模型类别索引，映射到 ignore_index 表示忽略。
        unmapped: class_map 中未列出的标签如何处理，'error' 或 'ignore'。
        avg_non_ignore: None 保留配置；True 仅平均有效像素；False 使用全部像素数。
        loss_weight: None 保留官方配置权重，否则覆盖主解码头交叉熵权重。
        require_input_grad: 梯度开启时检查 fused 是否连接计算图，默认 True。
        validate_inputs: 检查图像范围及有限值，默认 True，会引起少量设备同步。
        joint_num_classes: 联合训练类别数；None 保留原类别数。MSRS 应设为 9。
            仅在 freeze_segformer=False 时生效；类别数改变时只重建最后的分类卷积。
        joint_class_names: 联合训练类别名称，顺序对应标签 0..C-1。
            可据此推断 joint_num_classes；两者同时提供时长度必须一致。
            重载同类别数权重时检查名称顺序，避免误改已学习的类别含义。
        save_path: save_segmentor() 的默认 .pth 路径；也可在调用保存方法时指定。
            不自动保存，由训练循环在参数更新后显式调用。
        frozen_background: 默认 False 保留原标签输入格式；冻结标准 Cityscapes 模型时，
            无论此开关如何设置，都合并 person(11) 与 rider(12) 的预测概率。
            False 时仍输入 Cityscapes 0~18（或经 class_map 映射后的编号），内部转为
            18 个监督通道；MSRS 其他类别仍由加载器或 class_map 映射为 ignore_index。
            True 且冻结时，要求标准 Cityscapes
            19 类模型及原始 MSRS 0~8 标签；将 0、4~8 监督为背景，1/2/3 为 car/person/bicycle。
            person 的预测概率为 Cityscapes person(11) 与 rider(12) 的概率之和。
            模型仍有 19 通道，True 时损失使用 4 组，False 时使用 18 组。
            num_classes 保持模型类别数，supervision_num_classes 表示损失的类别数。
            True 时不得同时传入 class_map，unmapped 必须为 'error'；ignore_index 保持忽略。
            联合训练时不生效；False 且模型元数据不匹配标准 Cityscapes 时保留原类别处理。
    """

    def __init__(
            self,
            config=None,
            checkpoint: str | Path | None = None,
            *,
            model: nn.Module | None = None,
            device: str | torch.device = 'cpu',
            freeze_segformer: bool = True,
            resize_to: tuple[int, int] | None = None,
            input_order: str = 'rgb',
            ignore_index: int = 255,
            class_map: Mapping[int, int] | None = None,
            unmapped: str = 'error',
            avg_non_ignore: bool | None = None,
            loss_weight: float | None = None,
            require_input_grad: bool = True,
            validate_inputs: bool = True,
            joint_num_classes: int | None = None,
            joint_class_names: Sequence[str] | None = None,
            save_path: str | Path | None = None,
            frozen_background: bool = False,
    ) -> None:
        super().__init__()
        if type(freeze_segformer) is not bool:
            raise TypeError('freeze_segformer 必须为 bool（True 或 False）。')
        self.freeze_segformer = freeze_segformer
        if type(frozen_background) is not bool:
            raise TypeError('frozen_background 必须为 bool（True 或 False）。')
        self.frozen_background = frozen_background
        self._use_frozen_background = freeze_segformer and frozen_background
        self.joint_num_classes, self.joint_class_names = self._check_joint_classes(
            joint_num_classes, joint_class_names)
        self.save_path = self._check_save_path(save_path) if save_path is not None else None
        self.head_rebuilt = False
        if model is None:
            if config is None or checkpoint is None:
                raise ValueError('请同时提供配置和完整分割 checkpoint，或提供已加载权重的 model。')
            from mmseg.apis import init_model

            model = init_model(
                str(config) if isinstance(config, Path) else config,
                checkpoint=str(checkpoint), device=str(device))
        elif config is not None or checkpoint is not None:
            raise ValueError('model 与 config/checkpoint 不能同时提供。')
        if not isinstance(model, nn.Module) or not hasattr(model, 'decode_head'):
            raise TypeError('model 必须是带 decode_head 的 MMSegmentation 分割模型。')
        head = model.decode_head
        criterion = getattr(head, 'loss_decode', None)
        if not isinstance(criterion, CrossEntropyLoss):
            raise TypeError('主解码头需要配置单一 MMSegmentation CrossEntropyLoss。')
        if criterion.use_sigmoid or criterion.use_mask or criterion.reduction != 'mean':
            raise ValueError('需要 use_sigmoid=False、use_mask=False、reduction="mean" 的多类 CE。')
        if criterion.class_weight is not None or getattr(head, 'sampler', None) is not None:
            raise ValueError('本实现对应论文中的普通逐像素 CE，请使用无 class_weight、无 sampler 的配置。')
        if not self.freeze_segformer and self.joint_num_classes is not None:
            self._adapt_joint_segmentor(model)
        self.num_classes = int(head.num_classes)
        if self.num_classes < 2 or getattr(head, 'out_channels', self.num_classes) != self.num_classes:
            raise ValueError('需要每个类别一个 logit 通道的多类分割头。')
        cityscapes_classes = (
            'road', 'sidewalk', 'building', 'wall', 'fence', 'pole',
            'traffic light', 'traffic sign', 'vegetation', 'terrain',
            'sky', 'person', 'rider', 'car', 'truck', 'bus', 'train',
            'motorcycle', 'bicycle')
        classes = (getattr(model, 'dataset_meta', None) or {}).get('classes')
        self._use_frozen_person = (
            self.freeze_segformer and self.num_classes == 19 and classes is not None
            and tuple(str(name).strip().casefold() for name in classes) == cityscapes_classes)
        self.supervision_num_classes = (
            4 if self._use_frozen_background else
            18 if self._use_frozen_person else self.num_classes)
        if self._use_frozen_background:
            if not self._use_frozen_person:
                raise ValueError('冻结背景模式需要标准 Cityscapes 19 类权重及正确的 dataset_meta.classes 顺序。')
            if class_map is not None or unmapped != 'error':
                raise ValueError('冻结背景模式内置 MSRS 原始标签映射，请设置 class_map=None、unmapped="error"。')
        if type(ignore_index) is not int or 0 <= ignore_index < self.num_classes:
            raise ValueError('ignore_index 必须为有效类别范围之外的整数。')
        if input_order.lower() not in ('rgb', 'bgr'):
            raise ValueError('input_order 应为 rgb 或 bgr。')
        if unmapped not in ('error', 'ignore'):
            raise ValueError('unmapped 应为 error 或 ignore。')
        if unmapped == 'ignore' and class_map is None:
            raise ValueError('unmapped="ignore" 需要显式提供 class_map。')
        if resize_to is not None:
            if (not isinstance(resize_to, (tuple, list)) or len(resize_to) != 2
                    or any(type(v) is not int or v < 32 for v in resize_to)):
                raise ValueError('resize_to 应为 (height,width)，两个维度均至少 32。')
            resize_to = tuple(resize_to)
        if avg_non_ignore is not None and type(avg_non_ignore) is not bool:
            raise TypeError('avg_non_ignore 应为 bool 或 None。')
        if loss_weight is not None:
            if not math.isfinite(float(loss_weight)) or float(loss_weight) <= 0:
                raise ValueError('loss_weight 必须为有限正数。')
            criterion.loss_weight = float(loss_weight)
        if avg_non_ignore is not None:
            criterion.avg_non_ignore = avg_non_ignore

        self.segmentor = model.to(device=device, dtype=torch.float32)
        self.segmentor.requires_grad_(not self.freeze_segformer)
        self.segmentor.train(self.training and not self.freeze_segformer)
        for parameter in self.segmentor.parameters():
            parameter.grad = None
        head.ignore_index = ignore_index
        self.ignore_index = ignore_index
        self.input_order = input_order.lower()
        self.resize_to = resize_to
        self.unmapped = unmapped
        self.require_input_grad = require_input_grad
        self.validate_inputs = validate_inputs
        self.class_map = None if class_map is None else dict(class_map)
        if self.class_map is not None:
            if not self.class_map or any(
                    type(k) is not int or type(v) is not int
                    or not (v == ignore_index or 0 <= v < self.num_classes)
                    for k, v in self.class_map.items()
            ):
                raise ValueError('class_map 必须是整数映射，目标值应为有效类别索引或 ignore_index。')
            if ignore_index in self.class_map and self.class_map[ignore_index] != ignore_index:
                raise ValueError('ignore_index 不能被映射为有效类别。')

        preprocessor = getattr(self.segmentor, 'data_preprocessor', None)
        if not getattr(preprocessor, '_enable_normalize', False):
            raise ValueError('配置必须包含预训练模型对应的 data_preprocessor.mean/std。')
        mean = preprocessor.mean.detach().clone().float()
        std = preprocessor.std.detach().clone().float()
        if mean.numel() != 3 or std.numel() != 3 or not torch.isfinite(mean).all():
            raise ValueError('需要三个通道的有效 mean/std。')
        if not torch.isfinite(std).all() or (std <= 0).any():
            raise ValueError('std 必须为有限正数。')
        self.register_buffer('mean', mean.reshape(1, 3, 1, 1))
        self.register_buffer('std', std.reshape(1, 3, 1, 1))

    @staticmethod
    def _check_joint_classes(num_classes, class_names):
        if num_classes is not None and (type(num_classes) is not int or num_classes < 2):
            raise ValueError('joint_num_classes 必须为至少 2 的整数或 None。')
        names = None
        if class_names is not None:
            if isinstance(class_names, (str, bytes)) or not isinstance(class_names, Sequence):
                raise TypeError('joint_class_names 必须为按类别编号排列的字符串序列。')
            if len(class_names) < 2 or any(
                    not isinstance(name, str) or not name.strip() for name in class_names):
                raise ValueError('joint_class_names 至少包含两个非空字符串。')
            names = tuple(name.strip() for name in class_names)
            if len({name.casefold() for name in names}) != len(names):
                raise ValueError('joint_class_names 不允许重复类别名称（忽略大小写）。')
            if num_classes is None:
                num_classes = len(names)
            elif num_classes != len(names):
                raise ValueError('joint_num_classes 与 joint_class_names 的长度不一致。')
        return num_classes, names

    def _adapt_joint_segmentor(self, model):
        """只适配最后的分类卷积；已匹配的微调分类层保留原权重。"""
        from mmengine import Config
        from mmseg.models.decode_heads import SegformerHead

        head = model.decode_head
        if not isinstance(head, SegformerHead) or getattr(model, 'auxiliary_head', None) is not None:
            raise ValueError('类别适配需要标准的单主头 SegformerHead，不能带辅助头。')
        old = head.conv_seg
        if (not isinstance(old, nn.Conv2d) or old.kernel_size != (1, 1)
                or old.stride != (1, 1) or old.padding != (0, 0)
                or old.dilation != (1, 1) or old.groups != 1
                or old.out_channels != head.num_classes
                or head.out_channels != head.num_classes):
            raise ValueError('类别适配需要每类一个 logit 的标准 1x1 分类卷积。')
        target_nc = self.joint_num_classes
        names = self.joint_class_names
        metadata = deepcopy(getattr(model, 'dataset_meta', None) or {})
        if int(head.num_classes) != target_nc:
            head.conv_seg = nn.Conv2d(
                old.in_channels, target_nc, 1, bias=old.bias is not None,
                device=old.weight.device, dtype=old.weight.dtype)
            # 与官方 BaseDecodeHead 默认分类层初始化一致；不重新初始化整个解码头。
            nn.init.normal_(head.conv_seg.weight, mean=0., std=.01)
            if head.conv_seg.bias is not None:
                nn.init.zeros_(head.conv_seg.bias)
            self.head_rebuilt = True
            # 原类别名称和 palette 不再适用，不能保留 Cityscapes 的类别含义。
            metadata = {'classes': names or tuple(str(i) for i in range(target_nc))}
        elif names is not None:
            old_names = metadata.get('classes')
            if old_names is not None:
                normalized = tuple(str(name).strip().casefold() for name in old_names)
                placeholders = tuple(str(i) for i in range(target_nc))
                if normalized != placeholders and normalized != tuple(name.casefold() for name in names):
                    raise ValueError(
                        '权重的类别名称/顺序与 joint_class_names 不一致，不能只修改名称；'
                        '请使用类别顺序一致的权重，或从原始 Cityscapes 权重重新适配。')
            metadata['classes'] = names
        # 补齐可视化元数据；保留已有同类数的 palette，不改变训练随机状态。
        metadata.setdefault('classes', names or tuple(str(i) for i in range(target_nc)))
        palette = metadata.get('palette')
        if palette is None or len(palette) != target_nc:
            palette = []
            for index in range(target_nc):
                color, value = [0, 0, 0], index
                for bit in range(8):
                    for channel in range(3):
                        color[channel] |= ((value >> channel) & 1) << (7 - bit)
                    value >>= 3
                palette.append(color)
            metadata['palette'] = palette
        head.num_classes = head.out_channels = target_nc
        model.num_classes = model.out_channels = target_nc
        if metadata:
            model.dataset_meta = metadata
        cfg = getattr(model, 'cfg', None)
        if cfg is not None:
            cfg = deepcopy(cfg) if isinstance(cfg, Config) else Config(deepcopy(dict(cfg)))
            cfg.model.decode_head.num_classes = target_nc
            cfg.model.decode_head.out_channels = target_nc
            model.cfg = cfg

    @staticmethod
    def _check_save_path(path):
        path = Path(path)
        if path.suffix.lower() != '.pth':
            raise ValueError('SegFormer 保存路径必须以 .pth 结尾。')
        return path

    def save_segmentor(self, path: str | Path | None = None, *, overwrite: bool = False) -> Path:
        """在 optimizer.step() 后显式保存当前 SegFormer，返回保存路径。

        保存 CPU/FP32 state_dict（含 BN 缓冲区）、类别元数据和配套配置文本。
        path 默认取 save_path；已有文件需显式 overwrite=True。若外部传入的 model
        没有 cfg 属性，则仅保存权重及元数据，重新加载时须另行提供配套配置。
        不包含 AWS、优化器或调度器；不会改变当前模型的参数、设备、模式或梯度。
        多进程训练应仅在主进程调用。重新加载示例见文件顶部。
        """
        from mmengine import Config
        from mmengine.runner.checkpoint import get_state_dict, weights_to_cpu

        if type(overwrite) is not bool:
            raise TypeError('overwrite 必须为 bool。')
        destination = path if path is not None else self.save_path
        if destination is None:
            raise ValueError('请设置 save_path，或向 save_segmentor(path) 传入 .pth 路径。')
        destination = self._check_save_path(destination)
        if destination.exists() and not overwrite:
            raise FileExistsError(f'文件已存在：{destination}；如需覆盖，请设置 overwrite=True。')
        destination.parent.mkdir(parents=True, exist_ok=True)

        state_dict = weights_to_cpu(get_state_dict(self.segmentor))
        for name, value in state_dict.items():
            if isinstance(value, Tensor) and value.is_floating_point():
                state_dict[name] = value.float()
        metadata = deepcopy(getattr(self.segmentor, 'dataset_meta', None) or {})
        metadata.setdefault('classes', tuple(str(i) for i in range(self.num_classes)))
        meta = {'dataset_meta': metadata, 'num_classes': self.num_classes}
        cfg = getattr(self.segmentor, 'cfg', None)
        if cfg is not None:
            cfg = deepcopy(cfg) if isinstance(cfg, Config) else Config(deepcopy(dict(cfg)))
            cfg.model.decode_head.num_classes = self.num_classes
            cfg.model.decode_head.out_channels = self.num_classes
            cfg.model.decode_head.ignore_index = self.ignore_index
            criterion = self.segmentor.decode_head.loss_decode
            # 配置可省略 loss_decode 并使用官方默认 CE；保存时补齐实际设置。
            if 'loss_decode' not in cfg.model.decode_head:
                cfg.model.decode_head.loss_decode = dict(
                    type='CrossEntropyLoss', use_sigmoid=criterion.use_sigmoid,
                    use_mask=criterion.use_mask, reduction=criterion.reduction,
                    class_weight=deepcopy(criterion.class_weight), loss_name=criterion.loss_name)
            cfg.model.decode_head.loss_decode.loss_weight = float(criterion.loss_weight)
            cfg.model.decode_head.loss_decode.avg_non_ignore = bool(criterion.avg_non_ignore)
            meta['config'] = cfg.pretty_text
        checkpoint = {
            'state_dict': state_dict,
            'meta': meta,
            'segmentation_loss_config': {
                'freeze_segformer': self.freeze_segformer,
                'joint_num_classes': self.joint_num_classes,
                'joint_class_names': self.joint_class_names,
                'num_classes': self.num_classes,
                'frozen_background': self.frozen_background,
                'supervision_num_classes': self.supervision_num_classes,
            },
        }
        # 同目录临时文件写完后再替换，避免留下不完整的目标 checkpoint。
        temporary = None
        try:
            with NamedTemporaryFile(dir=destination.parent, suffix='.tmp', delete=False) as stream:
                temporary = Path(stream.name)
            torch.save(checkpoint, temporary)
            os.replace(temporary, destination)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return destination

    def train(self, mode: bool = True):
        """冻结时始终 eval；解冻时跟随本模块，包括外部 parent.train()/eval()。"""
        super().train(mode)
        self.segmentor.train(mode and not self.freeze_segformer)
        return self

    def _prepare_labels(self, labels: Tensor, fused: Tensor) -> Tensor:
        if not isinstance(labels, Tensor):
            raise TypeError('labels 必须是整数 PyTorch Tensor。')
        if labels.ndim == 4 and labels.shape[1] == 1:
            labels = labels[:, 0]
        expected_shape = (fused.shape[0], *fused.shape[-2:])
        if tuple(labels.shape) != expected_shape:
            raise ValueError(f'labels 应为 {expected_shape}，且与 fused 的像素位置对齐。')
        if labels.dtype == torch.bool or labels.is_floating_point() or labels.is_complex():
            raise TypeError('labels 必须是整数类别图；不要使用浮点、one-hot 或彩色可视化掩码。')
        labels = labels.detach().to(device=fused.device, dtype=torch.long)
        if self._use_frozen_background:
            invalid = (labels != self.ignore_index) & ((labels < 0) | (labels > 8))
            if invalid.any():
                raise ValueError(
                    '冻结背景模式需输入 MSRS 原始 0~8 标签或 ignore_index；'
                    '不要提前映射为 Cityscapes trainId。')
            # clone 防止修改调用者的标签；原始 ignore 像素保持不变。
            labels = labels.clone()
            labels[(labels >= 4) & (labels <= 8)] = 0
            return labels
        if self.class_map is not None:
            mapped = torch.full_like(labels, self.ignore_index)
            covered = labels == self.ignore_index
            for source, destination in self.class_map.items():
                mask = labels == source
                mapped[mask] = destination
                covered = covered | mask
            if self.unmapped == 'error' and (~covered).any():
                unknown = torch.unique(labels[~covered]).cpu().tolist()
                raise ValueError(f'class_map 缺少这些标签值的映射：{unknown}。')
            labels = mapped
        invalid = (labels != self.ignore_index) & ((labels < 0) | (labels >= self.num_classes))
        if invalid.any():
            raise ValueError(f'标签应为 0~{self.num_classes - 1} 或 ignore_index={self.ignore_index}。')
        if self._use_frozen_person:
            # 保留 Cityscapes 输入协议；移除 rider 独立通道后，仅在内部重编码。
            valid = labels != self.ignore_index
            labels = labels.clone()
            labels[valid & (labels == 12)] = 11
            labels[valid & (labels >= 13)] -= 1
        return labels

    def _group_frozen_logits(self, logits: Tensor, label_size: tuple[int, int]) -> Tensor:
        """按标签分辨率合并 person+rider，可选背景分组；保持原 19 类模型不变。"""
        # 插值和 logsumexp 不可交换，必须先对齐每个原始类别的 logits。
        if logits.shape[-2:] != label_size:
            logits = F.interpolate(
                logits, size=label_size, mode='bilinear',
                align_corners=self.segmentor.decode_head.align_corners)
        person_logit = torch.logsumexp(logits[:, [11, 12]], dim=1, keepdim=True)
        if not self._use_frozen_background:
            # 保留其余类别及原 softmax 分母；不对 car/person/bicycle 单独重归一化。
            return torch.cat((logits[:, :11], person_logit, logits[:, 13:]), dim=1)
        foreground = [13, 11, 12, 18]  # car, person, rider, bicycle
        background = [index for index in range(self.num_classes) if index not in foreground]
        background_logit = torch.logsumexp(logits[:, background], dim=1, keepdim=True)
        return torch.cat((background_logit, logits[:, [13]], person_logit, logits[:, [18]]), dim=1)

    def _preprocess(self, fused: Tensor) -> Tensor:
        image = fused.float()
        if image.shape[1] == 1:
            image = image.repeat(1, 3, 1, 1)
        elif self.input_order == 'bgr':
            image = image[:, [2, 1, 0]]
        if self.resize_to is not None and image.shape[-2:] != self.resize_to:
            image = F.interpolate(image, size=self.resize_to, mode='bilinear', align_corners=False)
        if min(image.shape[-2:]) < 32:
            raise ValueError('SegFormer 输入高宽应至少 32；可通过 resize_to 调整。')
        # 配置中的 mean/std 使用 0~255 尺度；输入是 RGB 0~1。
        # 不再调用 data_preprocessor，避免二次归一化、二次换通道或额外随机增强。
        return (image * 255.0 - self.mean) / self.std

    def forward(self, fused: Tensor, labels: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        if not isinstance(fused, Tensor) or fused.ndim != 4:
            raise ValueError('fused 必须是 [B,3,H,W] 或 [B,1,H,W] Tensor。')
        if fused.shape[1] not in (1, 3) or min(fused.shape) <= 0 or not fused.is_floating_point():
            raise ValueError('fused 必须是非空的单通道或三通道浮点图像。')
        parameter = next(self.segmentor.parameters())
        if parameter.device != fused.device:
            raise ValueError(f'设备不一致：SegFormer={parameter.device}, fused={fused.device}。')
        if parameter.dtype != torch.float32 or self.mean.dtype != torch.float32:
            raise TypeError('请保持该损失模块为 FP32，不要调用 half()/bfloat16()。')
        if torch.is_grad_enabled() and self.require_input_grad and not fused.requires_grad:
            raise RuntimeError('fused 未连接计算图；检查 GCFN 的 no_grad/inference_mode/detach。')
        if self.validate_inputs:
            if not torch.isfinite(fused).all():
                raise ValueError('fused 含 NaN 或 Inf。')
            if (fused < -1e-5).any() or (fused > 1 + 1e-5).any():
                raise ValueError('fused 应为 [0,1]；请按你的输出定义转换，不要重复归一化。')
        labels = self._prepare_labels(labels, fused)
        valid_pixels = (labels != self.ignore_index).sum()
        # 冻结时禁止 Dropout/DropPath 与 BN 更新；解冻时遵循 train()/eval()。
        self.segmentor.train(self.training and not self.freeze_segformer)
        if valid_pixels.item() == 0:
            # 避免全 ignore 时交叉熵平均出现 0/0；保留到 AWS 的零梯度计算图。
            zero = fused.float().mean() * 0.0
            return zero, {
                'ce': zero.detach(), 'total': zero.detach(), 'acc_seg': zero.detach(),
                'valid_pixels': valid_pixels.detach(),
            }

        with torch.autocast(device_type=fused.device.type, enabled=False):
            images = self._preprocess(fused)
            # 直接取得原始 logits；不使用 inference_model、predict、argmax 或 softmax。
            logits = self.segmentor(images, mode='tensor')
            if not isinstance(logits, Tensor) or logits.ndim != 4 or logits.shape[1] != self.num_classes:
                raise RuntimeError('分割模型应返回 [B,num_classes,h,w] 的原始 logits。')
            if self._use_frozen_person:
                logits = self._group_frozen_logits(logits, labels.shape[-2:])
            samples = [SegDataSample(gt_sem_seg=PixelData(data=label.unsqueeze(0))) for label in labels]
            # 官方方法负责将 logits 双线性插值到 GT 大小，并调用配置中的多类交叉熵。
            # 冻结 Cityscapes 分组模式已对齐；CE 和 acc_seg 按对应的 4/18 组输出计算。
            loss_dict = self.segmentor.decode_head.loss_by_feat(logits, samples)
            loss_name = self.segmentor.decode_head.loss_decode.loss_name
            loss_seg = loss_dict[loss_name]
            if loss_seg.ndim != 0:
                raise RuntimeError('预期逐像素交叉熵归约后得到标量。')
        logs = {
            'ce': loss_seg.detach(), 'total': loss_seg.detach(),
            'acc_seg': loss_dict['acc_seg'].detach(), 'valid_pixels': valid_pixels.detach(),
        }
        return loss_seg, logs

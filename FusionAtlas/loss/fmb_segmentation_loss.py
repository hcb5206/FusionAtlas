"""Differentiable FMB supervision: frozen Cityscapes 19-head or joint FMB 13-head."""
import math
import os
from pathlib import Path
import uuid
import warnings
import torch
from torch import nn
import torch.nn.functional as F
from dataloader.fmb_segmentation_dataset import FMB_CLASSES, FMB_IDS, FMB_CITY_IDS, FMB_COLORS, CITY_CLASSES

# 用户统计的 FMB 训练集原始像素数；顺序与 FMB_CLASSES 一致，排除 raw 0/13/255。
FMB_TRAIN_PIXEL_COUNTS = (78769340, 9213270, 88089441, 570160, 1461905, 140673781, 210014694, 1920709, 30152360,
                          2137525, 2000923, 277451, 8974610)


def count_fmb_training_pixels(label_dir):
    """只统计实际训练目录的原始 Label；不读取验证加载器或调整标签尺寸。"""
    import numpy as np
    from PIL import Image
    label_dir = Path(label_dir)
    files = sorted(p for p in label_dir.iterdir() if p.is_file() and p.suffix.lower() == '.png')
    if not files:
        raise ValueError(f'训练标签目录没有 PNG: {label_dir}')
    counts = np.zeros(256, dtype=np.int64)
    for path in files:
        with Image.open(path) as image:
            if image.mode not in ('L', 'P'):
                raise ValueError(f'需要原始类别编号标签，不是彩色图: {path}')
            raw = np.array(image)
        if raw.ndim != 2 or not np.isin(raw, [*range(15), 255]).all():
            raise ValueError(f'训练标签必须是 0..14/255 的二维编号图: {path}')
        counts += np.bincount(raw.reshape(-1), minlength=256)
    return [int(counts[i]) for i in FMB_IDS]


def make_fmb_class_importance(person_weight=1.0, car_weight=1.0):
    values = (float(person_weight), float(car_weight))
    if any(not math.isfinite(v) or v <= 0 for v in values):
        raise ValueError('person_weight 和 car_weight 必须是有限正数')
    weights = torch.ones(len(FMB_CLASSES), dtype=torch.float64)
    weights[FMB_CLASSES.index('person')], weights[FMB_CLASSES.index('car')] = values
    return weights


def make_fmb_class_weights(mode='none', pixel_counts=None, *, power=0.25, min_weight=0.75, max_weight=2.0,
                           person_weight=1.0, car_weight=1.0):
    if mode not in ('none', 'mild', 'sqrt_inverse'):
        raise ValueError('class_balance 必须为 none、mild 或 sqrt_inverse')
    power, min_weight, max_weight = float(power), float(min_weight), float(max_weight)
    if not math.isfinite(power) or not 0 <= power <= 1:
        raise ValueError('class_balance_power 必须在 [0,1] 内')
    if not all(math.isfinite(v) for v in (min_weight, max_weight)) or not 0 < min_weight <= 1 <= max_weight:
        raise ValueError('权重范围必须满足 0 < min_weight <= 1 <= max_weight')
    importance = make_fmb_class_importance(person_weight, car_weight)
    if mode == 'none':
        return None
    counts = torch.as_tensor(FMB_TRAIN_PIXEL_COUNTS if pixel_counts is None else pixel_counts, dtype=torch.float64)
    if counts.shape != (len(FMB_CLASSES),) or not torch.isfinite(counts).all() or (counts <= 0).any() or (
            counts != counts.round()).any():
        raise ValueError('class_pixel_counts 必须按 FMB_CLASSES 顺序提供 13 个正整数训练集像素数')
    frequencies = counts / counts.sum()
    weights = frequencies.rsqrt() if mode == 'sqrt_inverse' else frequencies.pow(-power)
    weights = weights / (frequencies * weights).sum()  # 训练集有效像素上的平均权重为 1。
    if mode == 'mild':
        weights = weights.clamp(min_weight, max_weight)
    weights = weights * importance
    weights = weights / (frequencies * weights).sum()
    if not torch.isfinite(weights).all() or (weights <= 0).any():
        raise ValueError('像素数导致无效类别权重，请核对统计值')
    return weights.float()


class FMBSegmentationLoss(nn.Module):
    label_space = 'fmb13'
    ignore_index = 255
    supervision_num_classes = 13
    class_map = None
    frozen_background = _use_frozen_person = _use_frozen_background = False

    def __init__(self, config, checkpoint, *, device='cpu', freeze_segformer=True, merge_rider=True,
                 avg_non_ignore=None, loss_weight=None, require_input_grad=True, save_path=None, class_balance='none',
                 class_pixel_counts=None, loss_type='ce', ce_weight=1.0, lovasz_weight=1.0, lovasz_classes='present',
                 class_balance_power=0.25, class_weight_min=0.75, class_weight_max=2.0, person_weight=1.0,
                 car_weight=1.0):
        super().__init__()
        if loss_type not in ('ce', 'lovasz', 'ce_lovasz'):
            raise ValueError('loss_type 必须为 ce、lovasz 或 ce_lovasz')
        if lovasz_classes not in ('present', 'all'):
            raise ValueError('lovasz_classes 必须为 present 或 all')
        self.loss_type, self.lovasz_classes = loss_type, lovasz_classes
        self.ce_weight, self.lovasz_weight = float(ce_weight), float(lovasz_weight)
        if any(not math.isfinite(w) or w < 0 for w in (self.ce_weight, self.lovasz_weight)):
            raise ValueError('ce_weight、lovasz_weight 必须为有限非负数')
        self.use_ce = loss_type in ('ce', 'ce_lovasz') and self.ce_weight > 0
        self.use_lovasz = loss_type in ('lovasz', 'ce_lovasz') and self.lovasz_weight > 0
        if not self.use_ce and not self.use_lovasz:
            raise ValueError('当前 loss_type 至少需要一项启用损失的权重大于 0')
        self.class_balance = class_balance
        self.class_balance_power, self.class_weight_min, self.class_weight_max = float(class_balance_power), float(
            class_weight_min), float(class_weight_max)
        self.person_weight, self.car_weight = float(person_weight), float(car_weight)
        self.register_buffer('class_weights',
                             make_fmb_class_weights(class_balance, class_pixel_counts, power=self.class_balance_power,
                                                    min_weight=self.class_weight_min, max_weight=self.class_weight_max,
                                                    person_weight=self.person_weight, car_weight=self.car_weight))
        # Lovasz 已按类别平均，只施加任务重要性；不重复乘逆频率补偿。
        self.register_buffer('lovasz_class_weights',
                             None if class_balance == 'none' else make_fmb_class_importance(self.person_weight,
                                                                                            self.car_weight).float())
        self.class_pixel_counts = None if self.class_weights is None else tuple(
            int(x) for x in (FMB_TRAIN_PIXEL_COUNTS if class_pixel_counts is None else class_pixel_counts))
        from mmengine import Config
        from mmengine.runner import CheckpointLoader
        from mmseg.apis import init_model
        if type(freeze_segformer) is not bool or type(merge_rider) is not bool:
            raise ValueError('freeze_segformer / merge_rider 必须为 bool')
        if not Path(config).is_file() or not Path(checkpoint).is_file():
            raise FileNotFoundError('请提供配套的本地 MMSeg 1.x 配置和完整分割权重')
        cfg = Config.fromfile(str(config))
        if cfg.model.type != 'EncoderDecoder' or cfg.model.decode_head.type != 'SegformerHead':
            raise ValueError('本分支要求 EncoderDecoder + SegformerHead')
        saved = CheckpointLoader.load_checkpoint(str(checkpoint), map_location='cpu')
        state = saved.get('state_dict', saved)
        state = {k.removeprefix('module.'): v for k, v in state.items()}
        source_nc = state['decode_head.conv_seg.weight'].shape[0]
        meta = saved.get('meta', {})
        classes = meta.get('dataset_meta', {}).get('classes', meta.get('CLASSES'))
        if source_nc not in (13, 19) or (freeze_segformer and source_nc != 19):
            raise ValueError('冻结模式要求 Cityscapes 19 类权重；联合模式接受 19 类初始化或本模块保存的 13 类权重')
        expected_names = CITY_CLASSES if source_nc == 19 else FMB_CLASSES
        if classes is not None and tuple(str(x).lower() for x in classes) != expected_names:
            raise ValueError('checkpoint 类别名称/顺序不匹配')
        if source_nc == 13 and classes is None:
            raise ValueError('恢复 13 类权重必须含正确的 FMB 类别元数据')
        if classes is None:
            warnings.warn('权重无类别元数据，按标准 Cityscapes 19 类顺序解释')
        cfg.model.decode_head.num_classes = source_nc
        cfg.test_pipeline = [dict(type='LoadImageFromNDArray'), dict(type='PackSegInputs')]
        self.segmentor = init_model(cfg, checkpoint=None, device='cpu')
        self.segmentor.load_state_dict(state, strict=True)
        self.freeze_segformer, self.merge_rider = freeze_segformer, merge_rider
        self.head_rebuilt = not freeze_segformer and source_nc == 19
        if self.head_rebuilt:
            old = self.segmentor.decode_head.conv_seg
            new = nn.Conv2d(old.in_channels, 13, old.kernel_size, old.stride, old.padding, bias=old.bias is not None)
            with torch.no_grad():
                new.weight.copy_(old.weight[list(FMB_CITY_IDS)])
                if old.bias is not None:
                    new.bias.copy_(old.bias[list(FMB_CITY_IDS)])
            self.segmentor.decode_head.conv_seg = new
            self.segmentor.decode_head.num_classes = self.segmentor.decode_head.out_channels = 13
            self.segmentor.num_classes = self.segmentor.out_channels = 13
            cfg.model.decode_head.num_classes = 13
        self.num_classes = self.segmentor.decode_head.num_classes
        self.segmentor.dataset_meta = {'classes': CITY_CLASSES if self.num_classes == 19 else FMB_CLASSES}
        if self.num_classes == 13:
            self.segmentor.dataset_meta['palette'] = FMB_COLORS
        losses = self.segmentor.decode_head.loss_decode
        if not hasattr(losses, 'avg_non_ignore') or getattr(losses, 'use_sigmoid', False) or getattr(losses,
                                                                                                     'class_weight',
                                                                                                     None) is not None:
            raise ValueError('此实现要求标准、无类别权重的多类交叉熵配置')
        self.avg_non_ignore = bool(losses.avg_non_ignore) if avg_non_ignore is None else avg_non_ignore
        if type(self.avg_non_ignore) is not bool:
            raise ValueError('avg_non_ignore 应为 bool 或 None')
        self.loss_weight = float(losses.loss_weight if loss_weight is None else loss_weight)
        if not math.isfinite(self.loss_weight) or self.loss_weight <= 0:
            raise ValueError('loss_weight 必须是有限正数')
        preprocessor = self.segmentor.data_preprocessor
        if not preprocessor._enable_normalize or not preprocessor.channel_conversion:
            raise ValueError('需要标准 BGR 转 RGB、mean/std 归一化配置')
        self.register_buffer('mean', preprocessor.mean.detach().clone().unsqueeze(0))
        self.register_buffer('std', preprocessor.std.detach().clone().unsqueeze(0))
        self.config = cfg
        self.require_input_grad = require_input_grad
        self.save_path = Path(save_path) if save_path else None
        self.to(device)
        self.segmentor.requires_grad_(not freeze_segformer)
        self.train()

    def train(self, mode=True):
        super().train(mode)
        self.segmentor.train(mode and not self.freeze_segformer)
        return self

    def _prepare_labels(self, labels, fused):
        if not isinstance(labels, torch.Tensor) or labels.ndim != 3 or labels.shape[0] != fused.shape[0] or min(
                labels.shape) < 1:
            raise ValueError('labels 应为非空 [B,H,W]，batch 与 fused 一致')
        if labels.dtype not in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
            raise ValueError('labels 必须为整数')
        labels = labels.to(fused.device, torch.long)
        if ((labels != 255) & ((labels < 0) | (labels >= 13))).any():
            raise ValueError('输入必须是 FMB 加载器转换后的 0..12/255，不能直接输入原始 FMB 编号')
        return labels

    def _preprocess(self, fused):
        if not isinstance(fused, torch.Tensor) or fused.ndim != 4 or fused.shape[1] not in (1, 3) or fused.shape[
            0] < 1 or min(fused.shape[-2:]) < 32 or not fused.is_floating_point():
            raise ValueError('fused 必须为浮点 [B,3,H,W]/[B,1,H,W]，边长至少 32')
        if not torch.isfinite(fused).all() or (fused < -1e-5).any() or (fused > 1 + 1e-5).any():
            raise ValueError('fused 应为有限 RGB [0,1]')
        parameter = next(self.segmentor.parameters())
        if fused.device != parameter.device or parameter.dtype != torch.float32 or self.mean.dtype != torch.float32:
            raise ValueError('fused 和 FP32 分割模型必须在同一设备')
        image = fused.float().repeat(1, 3, 1, 1) if fused.shape[1] == 1 else fused.float()
        # 传入的已是 RGB，不再交换通道；这里不能 detach/no_grad/转 NumPy。
        return (image * 255 - self.mean) / self.std

    def predict_logits(self, fused, output_size=None, *, for_eval=False):
        with torch.autocast(device_type=fused.device.type, enabled=False):
            inputs = self._preprocess(fused)
            if for_eval:
                hw = tuple(inputs.shape[-2:])
                metas = [dict(img_shape=hw, ori_shape=hw, pad_shape=hw, padding_size=(0, 0, 0, 0)) for _ in
                         range(inputs.shape[0])]
                logits = self.segmentor.inference(inputs, metas)
            else:
                logits = self.segmentor(inputs, mode='tensor')
            if output_size is not None and tuple(logits.shape[-2:]) != tuple(output_size):
                logits = F.interpolate(logits, size=output_size, mode='bilinear',
                                       align_corners=self.segmentor.decode_head.align_corners)
            if logits.shape[1] != self.num_classes or not torch.isfinite(logits).all():
                raise ValueError('分割 logits 类别数不符或含非有限值')
            return logits

    def supervision_log_probs(self, logits):
        logp = logits.log_softmax(dim=1)
        if self.num_classes == 13:
            return logp
        groups = []
        for city_id in FMB_CITY_IDS:
            value = torch.logsumexp(logp[:, [11, 12]], dim=1) if self.merge_rider and city_id == 11 else logp[
                :, city_id]
            groups.append(value)
        # 不能对这 13 通道重新 softmax：其他 Cityscapes 类别仍需占据概率并受到错误惩罚。
        return torch.stack(groups, dim=1)

    def metric_predictions(self, logits):
        predictions = logits.argmax(1)
        if self.num_classes == 13:
            return predictions
        lut = torch.full((19,), 13, dtype=torch.long, device=logits.device)
        lut[list(FMB_CITY_IDS)] = torch.arange(13, device=logits.device)
        if self.merge_rider:
            lut[12] = 7
        return lut[predictions]

    def _lovasz_loss(self, probabilities, labels):
        # 概率已经在完整输出上计算并完成 person/rider 合并，不能再执行 softmax。
        # 手动过滤忽略像素，保持 [P,13]；也处理仅一个有效像素的情况。
        from mmseg.models.losses.lovasz_loss import lovasz_softmax_flat
        valid = labels != self.ignore_index
        if not valid.any():
            return probabilities.sum() * 0
        valid_probabilities = probabilities.permute(0, 2, 3, 1)[valid]
        valid_labels = labels[valid]
        if self.lovasz_class_weights is None:
            return lovasz_softmax_flat(valid_probabilities, valid_labels, classes=self.lovasz_classes)
        selected = valid_labels.unique() if self.lovasz_classes == 'present' else torch.arange(
            self.supervision_num_classes, device=labels.device)
        # 官方函数按类别数平均；归一化后得到 sum(importance * loss) / sum(importance)。
        weights = self.lovasz_class_weights * (selected.numel() / self.lovasz_class_weights[selected].sum())
        return lovasz_softmax_flat(valid_probabilities, valid_labels, classes=self.lovasz_classes, class_weight=weights)

    def forward(self, fused, labels):
        if torch.is_grad_enabled() and self.require_input_grad and not fused.requires_grad:
            raise RuntimeError('fused 未连接 AWS：检查 GCFN 的 no_grad/detach')
        labels = self._prepare_labels(labels, fused)
        valid = labels != 255
        count = valid.sum()
        if count.item() == 0:
            self._preprocess(fused)
            zero = fused.float().mean() * 0
            return zero, {'ce': zero.detach(), 'lovasz': zero.detach(), 'total': zero.detach(),
                          'acc_seg': zero.detach(), 'valid_pixels': count.detach()}
        with torch.autocast(device_type=fused.device.type, enabled=False):
            logits = self.predict_logits(fused, labels.shape[-2:])
            log_probs = self.supervision_log_probs(logits)
            ce, lovasz = logits.new_zeros(()), logits.new_zeros(())
            if self.use_ce:
                pixels = F.nll_loss(log_probs, labels, weight=self.class_weights, ignore_index=255, reduction='none')
                # 保留原 CE 分母；avg_non_ignore 不影响 Lovasz 的类别平均。
                ce = (
                         pixels.sum() / count if self.avg_non_ignore else pixels.mean()) * self.loss_weight * self.ce_weight
            if self.use_lovasz:
                lovasz = self._lovasz_loss(log_probs.exp(), labels) * self.loss_weight * self.lovasz_weight
            loss = ce + lovasz
            acc = ((self.metric_predictions(logits.detach()) == labels) & valid).sum().float() / count * 100
        # ce/lovasz 记录各自加权后的贡献，二者之和为 total（未乘训练入口的任务权重）。
        return loss, {'ce': ce.detach(), 'lovasz': lovasz.detach(), 'total': loss.detach(), 'acc_seg': acc.detach(),
                      'valid_pixels': count.detach()}

    def save_segmentor(self, path=None, *, overwrite=False):
        path = Path(path) if path is not None else self.save_path
        if path is None:
            raise ValueError('请提供保存路径')
        if path.exists() and not overwrite:
            raise FileExistsError(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        cfg = self.config.copy()
        cfg.model.decode_head.loss_decode.avg_non_ignore = self.avg_non_ignore
        cfg.model.decode_head.loss_decode.loss_weight = self.loss_weight
        payload = {'state_dict': {k: v.detach().cpu() for k, v in self.segmentor.state_dict().items()},
                   'meta': {'config': cfg.pretty_text, 'dataset_meta': self.segmentor.dataset_meta,
                            'fmb_protocol': {'classes': FMB_CLASSES, 'excluded_raw_ids': [0, 13, 255],
                                             'merge_rider': self.merge_rider}}}
        payload['meta']['fmb_protocol'].update(class_balance=self.class_balance,
                                               class_pixel_counts=self.class_pixel_counts,
                                               class_weights=None if self.class_weights is None else self.class_weights.detach().cpu().tolist())
        payload['meta']['fmb_protocol'].update(loss_type=self.loss_type, ce_weight=self.ce_weight,
                                               lovasz_weight=self.lovasz_weight, lovasz_classes=self.lovasz_classes)
        payload['meta']['fmb_protocol'].update(class_balance_power=self.class_balance_power,
                                               class_weight_min=self.class_weight_min,
                                               class_weight_max=self.class_weight_max, person_weight=self.person_weight,
                                               car_weight=self.car_weight,
                                               lovasz_class_weights=None if self.lovasz_class_weights is None else self.lovasz_class_weights.detach().cpu().tolist())
        temporary = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
        try:
            torch.save(payload, temporary)
            os.replace(temporary, path)
        finally:
            if temporary.exists():
                temporary.unlink()
        return path

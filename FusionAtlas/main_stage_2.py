import os
import json
import warnings

warnings.filterwarnings("ignore")

os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch
import math
import torch.nn as nn
import torch.nn.init as init
import torch.nn.functional as F
from torch.utils.data import DataLoader, ConcatDataset
import torch.optim as optim
import random
import argparse
import numpy as np
from contextlib import contextmanager
from types import SimpleNamespace
from pathlib import Path
from PIL import Image
import time
from tqdm import tqdm
from ultralytics.engine.validator import BaseValidator
from ultralytics.utils.metrics import ap_per_class, box_iou
from ultralytics.utils.nms import non_max_suppression
from ultralytics.utils.ops import xywh2xyxy
from mmseg.evaluation.metrics import IoUMetric
from dataloader.dataloader_all_6tasks import train_dataloader, test_dataloader
from dataloader.m3fd_detection_dataset import M3FD_CLASSES, M3FDDetectionDataset, detection_collate_fn
from dataloader.msrs_segmentation_dataset import MSRS_CLASSES, MSRSSegmentationDataset, segmentation_collate_fn
from model.DRDB_C_W import DRDB_C_W
from model.DRDB_C_Expert import GCFN
from loss.metrics_loss import VIFLoss, SSIMLoss, MILoss, SFLoss, AGLoss, QABFLoss, DLambdaLoss, DsLoss
from loss.object_detection_loss import YOLO11DetectionLoss
from loss.semantic_segmentation_loss import SegFormerSegmentationLoss
from utils.ycrcb import rgb_to_ycrcb, ycrcb_to_rgb, rgb_y_cr_cb, y_cr_cb_rgb
from utils.metrics import ssim, ms_ssim, VIF, EN, SF, q_abf, AG, MI
from utils.MSPF_metrics import D_lambda, D_s, QNR
# from utils.metrics_label import ssim as ssim_label
# from utils.metrics_label import rmse
# from utils.Semantic_Sampler_6tasks import SemanticController
from utils.vector_sampling import TaskSemanticSampler
from utils.encode_fixed_task_prompts import FixedTaskSemanticSampler

INDEX_TO_TASK = {0: "Multi-focus Fusion", 1: "Multi-exposure Fusion", 2: "Visible-Infrared Fusion",
                 3: "Multimodal Medical Fusion", 4: "Visible-Near-Infrared Fusion", 5: "Pansharpening Fusion"}
COMMON_NAMES = ("vif", "mi", "en", "ms_ssim", "ssim", "sf", "q_abf", "ag")
MSPF_NAMES = ("D_lambda", "D_s", "QNR")
FUSION_TASK_IDS = {"MFF": 0, "MEF": 1, "VIF": 2, "MMF": 3, "VNIF": 4, "MSPF": 5}

FUSION_TASK_LOSSES = {
    0: ("vif", "mi", "ssim", "qabf"),  # MFF
    1: ("vif", "mi", "ssim", "qabf"),  # MEF
    2: ("vif", "mi", "ssim", "sf", "qabf", "ag"),  # VIF
    3: ("vif", "mi", "ssim", "sf", "qabf", "ag"),  # MMF
    4: ("vif", "mi", "ssim", "sf", "qabf", "ag"),  # VNIF
    5: ("d_lambda", "d_s", "ag"),  # MSPF
}

TRAIN_TASK_NAMES = (*FUSION_TASK_IDS, "DET", "SEG")


def resolve_training_tasks(names):
    """选择监督任务，不改变 AWS 六维输出或 GCFN 六个专家。"""
    names = [name.strip().upper() for name in names]
    if not names:
        raise ValueError("train_tasks 至少选择一个任务")
    if "ALL" in names:
        if len(names) != 1:
            raise ValueError("ALL 必须单独使用，不能与其他任务混写")
        return TRAIN_TASK_NAMES
    unknown = set(names) - set(TRAIN_TASK_NAMES)
    if unknown:
        raise ValueError(f"未知训练任务：{sorted(unknown)}")
    if len(set(names)) != len(names):
        raise ValueError("train_tasks 中存在重复任务")
    return tuple(name for name in TRAIN_TASK_NAMES if name in names)


def select_fusion_batch(batch, selected_ids):
    """仅保留所选任务的样本；整批无有效任务时返回 None。"""
    # 接收第 5 个变量 sample_name
    image_a, image_b, label_img, task_label, sample_name = batch
    ids = fusion_task_ids(task_label, image_a.shape[0])
    keep = [i for i, task_id in enumerate(ids) if task_id in selected_ids]
    if not keep:
        return None
    if len(keep) == len(ids):
        return batch
    indices = torch.as_tensor(keep, dtype=torch.long)
    images = tuple(image.index_select(0, indices.to(image.device)) for image in (image_a, image_b, label_img))
    labels = torch.as_tensor([ids[i] for i in keep], dtype=torch.long)
    # 同步筛选 sample_name
    names = tuple(sample_name[i] for i in keep)
    return (*images, labels, names)


def validate_train_scale(value, name):
    """训练只允许保持原尺寸或缩小；防止无效比例进入数据/模型构建。"""
    if isinstance(value, bool):
        raise ValueError(f"{name} 应为缩放比例，不能为布尔值")
    value = float(value)
    if not math.isfinite(value) or not 0 < value <= 1:
        raise ValueError(f"{name} 必须是 (0, 1] 内的有限数值，1 表示不缩放")
    return value


def resize_downstream_train_batch(batch, task, scale):
    """在传入 GPU 前同步缩放模态对与空间标签，不修改原 batch 或类别映射。"""
    scale = validate_train_scale(scale, f"{task}_train_scale")
    if task not in ("detection", "segmentation"):
        raise ValueError("此缩放仅用于 detection/segmentation 训练批次")
    if scale == 1:
        return batch
    image_a, image_b = batch["image_a"], batch["image_b"]
    if image_a.ndim != 4 or image_a.shape != image_b.shape:
        raise ValueError("待缩放的两种模态必须具有相同的 [B,C,H,W] 形状")
    height, width = image_a.shape[-2:]
    new_h, new_w = round(height * scale), round(width * scale)
    if min(new_h, new_w) < 32:
        raise ValueError(f"{task} 缩放后的尺寸 {(new_h, new_w)} 过小，请增大训练缩放比例；两边至少为 32")
    if (new_h, new_w) == (height, width):
        return batch
    resized = dict(batch)
    for key in ("image_a", "image_b"):
        resized[key] = F.interpolate(batch[key].float(), size=(new_h, new_w), mode="bilinear", align_corners=False,
                                     antialias=True)
    if task == "detection":
        targets = []
        for target in batch["targets"]:
            updated = dict(target)
            for key in ("boxes", "ignore_boxes"):
                if key in target:
                    boxes = target[key].to(dtype=torch.float32)
                    updated[key] = boxes * boxes.new_tensor([new_w / width, new_h / height] * 2)
            targets.append(updated)
        resized["targets"] = targets
    else:
        labels = batch["labels"]
        if tuple(labels.shape) != (image_a.shape[0], height, width):
            raise ValueError("缩放前的分割标签必须为与模态图像对齐的 [B,H,W]")
        resized["labels"] = F.interpolate(labels.unsqueeze(1).float(), size=(new_h, new_w),
                                          mode="nearest-exact").squeeze(1).to(dtype=labels.dtype)
    return resized


def check_tensor_validity(tensor, name="tensor"):
    if torch.isnan(tensor).any():
        print(f"{name} 包含 NaN 值！")
    else:
        print(f"{name} 不包含 NaN 值。")

    if torch.isinf(tensor).any():
        print(f"{name} 包含无穷值（Inf）！")
    else:
        print(f"{name} 不包含无穷值。")

    print(f"{name} 的最小值: {tensor.min().item()}, 最大值: {tensor.max().item()}")
    print(f"{name} 的形状: {tensor.shape}")


def scalar_metric(value, name):
    if isinstance(value, torch.Tensor):
        if value.numel() != 1:
            raise ValueError(f"{name} 应返回一个标量")
        value = value.detach().item()
    else:
        value = np.asarray(value)
        if value.size != 1:
            raise ValueError(f"{name} 应返回一个标量")
        value = float(value.reshape(-1)[0])

    if not math.isfinite(value):
        raise ValueError(f"{name} 返回 NaN/Inf，请检查图像或指标实现")
    return value


def pansharpening_metrics(fused, ms, pan_rgb):
    pan = pan_rgb[:, :1]
    if pan_rgb.shape[1] != 3 or not torch.allclose(pan_rgb, pan.expand_as(pan_rgb), rtol=1e-5, atol=1e-6):
        raise ValueError("WV3 的 modal_B 应为同一灰度 PAN 复制得到的三通道图像")

    # 默认 ratio=4、block_size=32，其他参数也保持原函数默认值。
    return QNR(fused, ms, pan, return_details=True)


def forward_gcfn_on_its_device(GCFN, image_a, image_b, weights):
    """
    在 GCFN 所在的 GPU 上执行前向传播。

    AWS 可以位于 cuda:0，
    GCFN 可以位于 cuda:1。

    保留 weights 的计算图，支持跨 GPU 反向传播。
    """
    gcfn_device = next(GCFN.parameters()).device

    image_a = image_a.to(gcfn_device)
    image_b = image_b.to(gcfn_device)
    weights = weights.to(gcfn_device)

    fused = GCFN(image_a, image_b, weights)

    return fused


def fusion_model_test(AWS, GCFN, dataloader_test, sampler, device, *, expected_task_id=None, semantic_seed=42):
    aws_training, gcfn_training = AWS.training, GCFN.training
    numpy_state = np.random.get_state()
    totals = {name: 0.0 for name in COMMON_NAMES + MSPF_NAMES}
    num_images, num_mspf = 0, 0

    try:
        AWS.eval()
        GCFN.eval()
        np.random.seed(semantic_seed)

        with torch.no_grad():
            for modal_A, modal_B, _label, task_id, _ in dataloader_test:
                batch_size = modal_A.shape[0]
                ids = torch.as_tensor(task_id).reshape(-1).tolist()

                if len(ids) != batch_size or any(type(i) is not int or i not in INDEX_TO_TASK for i in ids):
                    raise ValueError("task_id 必须是每张图对应的整数编号 0~5")
                if expected_task_id is not None and any(i != expected_task_id for i in ids):
                    raise ValueError(f"数据集实际 task_id={ids}，与预期 {expected_task_id} 不一致")

                modal_A, modal_B = modal_A.to(device, dtype=torch.float32), modal_B.to(device, dtype=torch.float32)

                # 每张图采样一次，只使用 cond_vector，不使用 mean_vector。
                vectors = [sampler.sample(INDEX_TO_TASK[i])[0] for i in ids]
                cond = torch.as_tensor(np.stack(vectors), dtype=torch.float32, device=device)
                if cond.ndim != 2 or cond.shape[0] != batch_size or not torch.isfinite(cond).all().item():
                    raise ValueError("采样的 cond_vector 必须组成有限的 [B,cond_dim] 张量")

                weights = AWS(modal_A, modal_B, cond)

                # 打印当前测试样本的六维融合权重
                for i, task_id in enumerate(ids):
                    w = weights[i].detach().cpu().tolist()
                    print(
                        f"[Fusion Test] task={INDEX_TO_TASK[task_id]}, "
                        f"sample={num_images + i + 1}, "
                        f"weights={[round(v, 6) for v in w]}"
                    )

                output = forward_gcfn_on_its_device(
                    GCFN,
                    modal_A,
                    modal_B,
                    weights
                )
                # 将融合结果返回 GPU 0，保持现有评价指标计算方式。
                output = output.to(device)

                if output.ndim != 4 or output.shape != modal_A.shape or output.shape != modal_B.shape:
                    raise ValueError("融合图与两幅输入图像必须具有相同的 [B,C,H,W] 形状")

                for name, image in (("output", output), ("modal_A", modal_A), ("modal_B", modal_B)):
                    if image.shape[1] != 3 or not torch.isfinite(image).all().item():
                        raise ValueError(f"{name} 必须为有限的 RGB 图像")

                # 逐图计算，兼容现有 AG、SF 等指标的 batch=1 处理方式。
                for i, task in enumerate(ids):
                    fused, a, b = output[i:i + 1], modal_A[i:i + 1], modal_B[i:i + 1]

                    # MMF、VNIF、MSPF：使用融合图像亮度与模态 A 色度重建 RGB 图像
                    if task in (3, 4, 5):
                        y, _ = rgb_to_ycrcb(fused)
                        _, crcb = rgb_to_ycrcb(a)
                        fused = ycrcb_to_rgb(y, crcb)

                    values = {"vif": VIF(fused, a, b), "mi": MI(fused, a, b), "en": EN(fused),
                              "ms_ssim": ms_ssim(fused, a, b), "ssim": ssim(fused, a, b), "sf": SF(fused),
                              "q_abf": q_abf(fused, a, b), "ag": AG(fused)}

                    for name, value in values.items():
                        totals[name] += scalar_metric(value, name)
                    num_images += 1

                    if task == 5:
                        extra = pansharpening_metrics(fused, a, b)
                        for name in MSPF_NAMES:
                            totals[name] += scalar_metric(extra[name], name)
                        num_mspf += 1

        if num_images == 0:
            raise ValueError("测试加载器为空，无法计算平均指标")

        result = {name: totals[name] / num_images for name in COMMON_NAMES}
        if num_mspf:
            result.update({name: totals[name] / num_mspf for name in MSPF_NAMES})
        return result

    finally:
        np.random.set_state(numpy_state)
        AWS.train(aws_training)
        GCFN.train(gcfn_training)


def format_test_metric(value):
    value = float(value)
    return f"{value:.4f}" if math.isfinite(value) else "N/A"


def validate_fusion_epoch(epoch, AWS, GCFN, datasets, sampler, device, *, semantic_seed=42, selected_task_ids=None):
    epoch_results = {}
    if not datasets:
        return epoch_results
    print(f"Epoch {epoch + 1}: Fusion Validation")

    for index, (name, loader, task_id) in enumerate(datasets):
        if selected_task_ids is not None and task_id not in selected_task_ids:
            continue
        # 保留原始数据集索引，使同一数据集的验证种子不随任务组合改变。
        result = fusion_model_test(AWS, GCFN, loader, sampler, device, expected_task_id=task_id,
                                   semantic_seed=semantic_seed + index)
        epoch_results[name] = result
        fields = ", ".join(
            f'test {key.replace("ms_ssim", "ms-ssim")}:{format_test_metric(value)}' for key, value in result.items())
        print(f"{name}: {fields}")

    return epoch_results


@contextmanager
def downstream_eval_context(models, seed):
    """验证结束后恢复模型模式，以及主进程的 Python、NumPy、Torch 随机状态。"""
    modes = [model.training for model in models]
    numpy_state, python_state = np.random.get_state(), random.getstate()
    devices = list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []

    try:
        with torch.random.fork_rng(devices=devices):
            np.random.seed(seed)
            random.seed(seed)
            torch.manual_seed(seed)

            for model in models:
                model.eval()

            with torch.no_grad():
                yield
    finally:
        np.random.set_state(numpy_state)
        random.setstate(python_state)

        for model, mode in zip(models, modes):
            model.train(mode)


def downstream_fused(AWS, GCFN, batch, sampler, task_name, device):
    """按照下游任务名称采样语义向量，然后执行 AWS → GCFN。"""
    a, b = batch["image_a"].to(device, dtype=torch.float32), batch["image_b"].to(device, dtype=torch.float32)
    vectors = [sampler.sample(task_name)[0] for _ in range(a.shape[0])]
    cond = torch.as_tensor(np.stack(vectors), dtype=torch.float32, device=device)

    if cond.ndim != 2 or not torch.isfinite(cond).all().item():
        raise ValueError("任务语义向量必须为有限的 [B,cond_dim] 张量")

    weights = AWS(a, b, cond)

    # 打印目标检测或语义分割测试样本的六维权重
    for w in weights.detach().cpu().tolist():
        print(
            f"[Downstream Test] task={task_name}, "
            f"weights={[round(v, 6) for v in w]}"
        )

    fused = forward_gcfn_on_its_device(GCFN, a, b, weights).float()

    if fused.shape != a.shape or a.shape != b.shape or fused.ndim != 4 or fused.shape[1] != 3:
        raise ValueError("下游验证要求两幅输入和融合图具有相同的 [B,3,H,W] 形状")
    if not torch.isfinite(fused).all().item():
        raise ValueError("GCFN 融合输出包含 NaN 或 Inf")

    # 下游任务验证使用裁剪后的融合图像
    fused = fused.clamp(0.0, 1.0)
    if (fused < -1e-5).any().item() or (fused > 1 + 1e-5).any().item():
        raise ValueError("下游融合图必须在 [0,1] 范围内")

    return fused


def detection_model_test(AWS, GCFN, dataloader_test, sampler, loss_fn, device, *, semantic_seed=42, conf_thres=0.001,
                         nms_iou=0.7, max_det=300, det_test_scale=1.0):
    frozen = loss_fn.freeze_yolo
    names = {0: "People", 2: "Car", 5: "Bus", 3: "Motorcycle", 7: "Truck"} if frozen else dict(enumerate(M3FD_CLASSES))

    if loss_fn.nc != (80 if frozen else len(M3FD_CLASSES)) or loss_fn.class_map is not None:
        raise ValueError("检测验证要求冻结 COCO 80 类或联合 M3FD 6 类，且 class_map=None")
    if dataloader_test.dataset.freeze_yolo != frozen:
        raise ValueError("检测测试加载器与损失的 freeze_yolo 不一致")
    if not 0 <= conf_thres < 1 or not 0 <= nms_iou <= 1 or max_det < 1:
        raise ValueError("检测验证阈值或 max_det 非法")
    det_device = next(loss_fn.detector.parameters()).device

    # AP 匹配阈值固定为 0.5，与 NMS 的阈值是不同参数。
    matcher = SimpleNamespace(iouv=torch.tensor([0.5]))
    stats = {key: [] for key in ("tp", "conf", "pred_cls", "target_cls")}
    num_images = 0

    with downstream_eval_context((AWS, GCFN, loss_fn), semantic_seed), torch.autocast(
            device_type=torch.device(device).type, enabled=False):
        for batch in dataloader_test:
            if det_test_scale != 1.0:
                batch = resize_downstream_train_batch(batch, "detection", det_test_scale)
            fused = downstream_fused(AWS, GCFN, batch, sampler, "Object Detection", device)
            fused = fused.to(det_device)

            if len(batch["targets"]) != fused.shape[0]:
                raise ValueError("每张融合图必须具有一项检测 target")

            for image, target in zip(fused, batch["targets"]):
                h, w = image.shape[-2:]
                _, labels, boxes = loss_fn._prepare_targets([target], 1, h, w, image.device)
                labels = labels.flatten().long()

                if not set(labels.tolist()).issubset(names):
                    raise ValueError("检测标签不属于当前模式的评估类别")

                # GT 与原图边界一起变换，保证预测框和 GT 使用相同坐标系。
                bounds = boxes.new_tensor([[0, 0, w, h]])
                images, xywh = loss_fn._letterbox(image.unsqueeze(0), torch.cat((boxes, bounds)))
                transformed = xywh2xyxy(xywh) * xywh.new_tensor([images.shape[-1], images.shape[-2]] * 2)
                gt_boxes, bounds = transformed[:-1], transformed[-1]

                raw = loss_fn.detector(images)
                decoded = raw[0] if isinstance(raw, (tuple, list)) else raw

                if not torch.isfinite(decoded).all().item():
                    raise ValueError("检测原始预测包含 NaN/Inf")

                pred = non_max_suppression(raw, conf_thres=conf_thres, iou_thres=nms_iou, classes=list(names),
                                           multi_label=True, max_det=max_det, nc=loss_fn.nc)[0]

                if not torch.isfinite(pred).all().item():
                    raise ValueError("检测预测包含 NaN/Inf")

                # 去除 letterbox 填充区域对框坐标的影响。
                pred[:, [0, 2]] = pred[:, [0, 2]].clamp(min=bounds[0], max=bounds[2])
                pred[:, [1, 3]] = pred[:, [1, 3]].clamp(min=bounds[1], max=bounds[3])
                pred = pred[pred[:, 4].argsort(descending=True)].cpu()
                labels, gt_boxes = labels.cpu(), gt_boxes.cpu()

                # Lamp 忽略框用于训练损失；常规 AP 评估保留有效类别的全部预测。
                correct = BaseValidator.match_predictions(matcher, pred[:, 5], labels, box_iou(gt_boxes, pred[:, :4]))
                values = (correct.numpy(), pred[:, 4].numpy(), pred[:, 5].numpy(), labels.numpy())

                for key, value in zip(stats, values):
                    stats[key].append(value)

                num_images += 1

    if num_images == 0:
        raise ValueError("目标检测测试加载器为空")

    # 汇集完整测试集后计算 AP，不能平均逐图 AP。
    stats = {key: np.concatenate(values, axis=0) for key, values in stats.items()}
    scores = ap_per_class(stats["tp"], stats["conf"], stats["pred_cls"], stats["target_cls"], plot=False)
    ap, class_ids = scores[5][:, 0], scores[6]

    by_id = {int(class_id): float(value) for class_id, value in zip(class_ids, ap)}
    per_class = {name: by_id.get(class_id, float("nan")) for class_id, name in names.items()}

    return {
        "mode": "frozen" if frozen else "joint",
        "map50": float(ap.mean()) if ap.size else float("nan"),
        "per_class": per_class,
    }


def segmentation_model_test(AWS, GCFN, dataloader_test, sampler, loss_fn, device, *, semantic_seed=43):
    dataset = dataloader_test.dataset

    if dataset.freeze_segformer != loss_fn.freeze_segformer or loss_fn.class_map is not None:
        raise ValueError("分割加载器与损失的冻结设置必须一致，且 class_map=None")

    if loss_fn.freeze_segformer:
        if dataset.frozen_background != loss_fn.frozen_background or not loss_fn._use_frozen_person:
            raise ValueError("冻结分割要求背景设置一致，并使用已启用 person/rider 合并的 Cityscapes 模型")

        if loss_fn._use_frozen_background:
            report_ids, report_names, mode = [0, 1, 2, 3], ("background", "car", "person", "bike"), "frozen_background"
        else:
            report_ids, report_names, mode = [12, 11, 17], ("car", "person", "bike"), "frozen_ignore"
    else:
        if loss_fn.num_classes != len(MSRS_CLASSES):
            raise ValueError("联合训练需要 MSRS 9 类分割头")

        report_ids, report_names, mode = list(range(len(MSRS_CLASSES))), MSRS_CLASSES, "joint"

    num_classes = loss_fn.supervision_num_classes
    seg_device = next(loss_fn.segmentor.parameters()).device
    totals = [torch.zeros(num_classes, dtype=torch.float64) for _ in range(4)]
    num_images = 0

    with downstream_eval_context((AWS, GCFN, loss_fn), semantic_seed), torch.autocast(
            device_type=torch.device(device).type, enabled=False):
        for batch in dataloader_test:
            fused = downstream_fused(AWS, GCFN, batch, sampler, "Semantic Segmentation", device)
            fused = fused.to(seg_device)
            labels = loss_fn._prepare_labels(batch["labels"], fused)
            logits = loss_fn.segmentor(loss_fn._preprocess(fused), mode="tensor")

            if loss_fn._use_frozen_person:
                # 复用训练逻辑：先插值，再合并 person/rider，以及可选的背景分组。
                logits = loss_fn._group_frozen_logits(logits, labels.shape[-2:])
            elif logits.shape[-2:] != labels.shape[-2:]:
                logits = F.interpolate(logits, size=labels.shape[-2:], mode="bilinear",
                                       align_corners=loss_fn.segmentor.decode_head.align_corners)

            if logits.shape[1] != num_classes or not torch.isfinite(logits).all().item():
                raise ValueError("分割预测的通道数不匹配，或包含 NaN/Inf")

            # frozen_background=False 时仍在全部 18 个通道中选择预测类别。
            predictions = logits.argmax(dim=1)

            for prediction, label in zip(predictions, labels):
                areas = IoUMetric.intersect_and_union(prediction, label, num_classes, loss_fn.ignore_index)
                totals = [total + area.double() for total, area in zip(totals, areas)]
                num_images += 1

    if num_images == 0:
        raise ValueError("语义分割测试加载器为空")

    # 累计完整测试集的交并集后计算 IoU，不能平均逐图 mIoU。
    metrics = IoUMetric.total_area_to_metrics(*totals, metrics=["mIoU"], nan_to_num=None)
    ious = metrics["IoU"][report_ids]
    valid_ious = ious[np.isfinite(ious)]
    per_class = {name: float(value) for name, value in zip(report_names, ious)}

    return {
        "mode": mode,
        "miou": float(valid_ious.mean()) if valid_ious.size else float("nan"),
        "per_class": per_class,
    }


def validate_downstream_epoch(epoch, AWS, GCFN, detection_loader, segmentation_loader, sampler, detection_loss,
                              segmentation_loss, device, *, semantic_seed=42, conf_thres=0.001, nms_iou=0.7,
                              max_det=300, det_test_scale=1.0):
    results = {}
    if (detection_loader is None) != (detection_loss is None) or (segmentation_loader is None) != (
            segmentation_loss is None):
        raise ValueError("每个下游任务的测试加载器和损失必须同时提供或同时为 None")
    if detection_loss is not None:
        results["detection"] = detection_model_test(AWS, GCFN, detection_loader, sampler, detection_loss, device,
                                                    semantic_seed=semantic_seed, conf_thres=conf_thres, nms_iou=nms_iou,
                                                    max_det=max_det, det_test_scale=det_test_scale)
    if segmentation_loss is not None:
        results["segmentation"] = segmentation_model_test(AWS, GCFN, segmentation_loader, sampler, segmentation_loss,
                                                          device,
                                                          semantic_seed=semantic_seed + 1)

    if results:
        print(f"Epoch {epoch + 1}: Downstream Validation")

    for title, key, metric, class_metric in (("M3FD Detection", "detection", "map50", "AP@0.5"),
                                             ("MSRS Segmentation", "segmentation", "miou", "IoU")):
        if key not in results:
            continue
        result = results[key]
        label = "mAP@0.5" if metric == "map50" else "mIoU"
        print(f'{title} [{result["mode"]}]: test {label}:{format_test_metric(result[metric])}')
        print("  " + ", ".join(
            f"{name} {class_metric}:{format_test_metric(value)}" for name, value in result["per_class"].items()))

    return results


def write_epoch_metrics(log_file, epoch, fusion_results, downstream_results):
    columns = (("vif", "VIF"), ("mi", "MI"), ("en", "EN"), ("ms_ssim", "MS-SSIM"), ("ssim", "SSIM"), ("sf", "SF"),
               ("q_abf", "Q_ABF"), ("ag", "AG"))
    separator = "=" * 106
    lines = [separator, f"Epoch {epoch + 1}", separator]

    # 所有融合数据集的八项通用指标。
    header = f'{"Dataset":<18}' + "".join(f"{title:>11}" for _, title in columns)
    if fusion_results:
        lines.extend(["", "[Fusion]", header, "-" * len(header)])

    for dataset_name, result in fusion_results.items():
        row = f"{dataset_name:<18}" + "".join(f"{format_test_metric(result[key]):>11}" for key, _ in columns)
        lines.append(row)

    # 全色锐化任务的三项额外指标单独排列。
    pansharpening_results = {name: result for name, result in fusion_results.items() if "QNR" in result}

    if pansharpening_results:
        header = f'{"Dataset":<18}{"D_lambda":>11}{"D_s":>11}{"QNR":>11}'
        lines.extend(["", "[Pansharpening]", header, "-" * len(header)])

        for dataset_name, result in pansharpening_results.items():
            row = f"{dataset_name:<18}" + "".join(
                f"{format_test_metric(result[key]):>11}" for key in ("D_lambda", "D_s", "QNR"))
            lines.append(row)

    # 检测与分割：记录模式、汇总指标和全部有效类别指标。
    sections = (
        ("Detection", downstream_results.get("detection"), "map50", "mAP@0.5", "AP@0.5"),
        ("Segmentation", downstream_results.get("segmentation"), "miou", "mIoU", "IoU"),
    )

    for title, result, summary_key, summary_name, class_metric in sections:
        if result is None:
            continue
        lines.extend(
            ["", f'[{title}] mode={result["mode"]}', f"{summary_name}: {format_test_metric(result[summary_key])}", ""])
        header = f'{"Class":<18}{class_metric:>11}'
        lines.extend([header, "-" * len(header)])

        for class_name, value in result["per_class"].items():
            lines.append(f"{class_name:<18}{format_test_metric(value):>11}")

    # 每轮只追加一次；with 结束后自动关闭文件并提交缓冲内容。
    with open(log_file, "a", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n\n")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def count_parameters(model):
    total_params = sum(
        p.numel() for p in model.parameters()
    )
    trainable_params = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )
    return total_params, trainable_params


def mixed_task_batches(loaders, seed, step_counts, selected_fusion_ids=None):
    """按设置的步数调度任务；单个任务数据耗尽后重新洗牌并继续采样。"""
    if not loaders or set(loaders) != set(step_counts):
        raise ValueError("训练加载器和步数配置不一致，且至少需要启用一个任务")

    schedule = []
    if "fusion" in loaders:
        selected_ids = sorted(selected_fusion_ids or [])
        if not selected_ids or set(loaders["fusion"]) != set(selected_ids):
            raise ValueError("融合加载器必须与启用的融合任务编号一致")
        if step_counts["fusion"] % len(selected_ids):
            raise ValueError("融合任务总步数必须能被已启用的融合任务数整除")

        per_task_steps = step_counts["fusion"] // len(selected_ids)
        for task_id in selected_ids:
            if len(loaders["fusion"][task_id]) == 0:
                raise ValueError(f"{INDEX_TO_TASK[task_id]} 的训练加载器为空")
            schedule.extend([("fusion", task_id)] * per_task_steps)

    for task in ("detection", "segmentation"):
        if task in loaders:
            if len(loaders[task]) == 0:
                raise ValueError(f"{task} 的训练加载器为空")
            schedule.extend([(task, None)] * step_counts[task])

    random.Random(seed).shuffle(schedule)
    iterators = {}

    def next_batch(task, task_id):
        key = (task, task_id)
        loader = loaders["fusion"][task_id] if task == "fusion" else loaders[task]
        if key not in iterators:
            iterators[key] = iter(loader)

        try:
            batch = next(iterators[key])
        except StopIteration:
            iterators[key] = iter(loader)
            batch = next(iterators[key])

        if task == "fusion":
            ids = fusion_task_ids(batch[3], batch[0].shape[0])
            if any(i != task_id for i in ids):
                raise ValueError(f"融合子加载器任务编号错误：预期 {task_id}，实际 {ids}")

        return batch

    for task, task_id in schedule:
        batch = next_batch(task, task_id)
        yield task, batch, (lambda task=task, task_id=task_id: next_batch(task, task_id))


def fusion_task_ids(task_label, batch_size):
    task_ids = torch.as_tensor(task_label).reshape(-1).tolist()
    if len(task_ids) != batch_size or any(type(i) is not int or i not in INDEX_TO_TASK for i in task_ids):
        raise ValueError("task_label 必须是每张图对应的整数任务编号 0~5")
    return task_ids


def sample_semantics(sampler, task_names, device, cond_dim):
    vectors = [sampler.sample(name)[0] for name in task_names]  # 只使用 cond_vector。
    cond = torch.as_tensor(np.stack(vectors), dtype=torch.float32, device=device)
    if cond.shape != (len(task_names), cond_dim) or not torch.isfinite(cond).all().item():
        raise ValueError(f"语义向量必须为有限的 [B,{cond_dim}]")
    return cond


def fusion_metric_loss(fused, image_a, image_b, task_ids, metrics, metric_weights):
    losses, details = [], {}
    for i, task_id in enumerate(task_ids):
        f, a, b = fused[i:i + 1], image_a[i:i + 1], image_b[i:i + 1]

        # MMF、VNIF、MSPF：融合图像 Y 通道 + 模态 A 色度，重建 RGB
        if task_id in (3, 4, 5):
            y, _ = rgb_to_ycrcb(f)
            _, crcb = rgb_to_ycrcb(a)
            f = ycrcb_to_rgb(y, crcb)

        terms = []
        for name in FUSION_TASK_LOSSES[task_id]:
            if metric_weights[name] <= 0:
                continue
            term = metric_weights[name] * (
                metrics[name](f) if name == "ag"
                else metrics[name](f, a, b)
            )
            terms.append(term)
            details.setdefault(name, []).append(term.detach())

        losses.append(torch.stack(terms).sum())
        return torch.stack(losses).mean(), {
            name: torch.stack(values).mean()
            for name, values in details.items()
        }


def train():
    # seed = 123
    # seed_everything(seed=seed)

    # torch.autograd.set_detect_anomaly(True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    downstream_device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
    gcfn_device = downstream_device

    parser = argparse.ArgumentParser()
    parser.add_argument("--train_tasks", nargs="+", type=str.upper, choices=("ALL", *TRAIN_TASK_NAMES),
                        default=["ALL", ],
                        help="选择任务，例如 MFF VIF DET；ALL 表示全部八项")
    parser.add_argument("--batch_size", type=int, default=1, help="")
    parser.add_argument("--input_size", type=int, default=3, help="")
    parser.add_argument("--hidden_size", type=int, default=128, help="")
    parser.add_argument("--cond_dim", type=int, default=2048, help="")
    parser.add_argument("--fixed_semantics_path", type=str,
                        default="/mnt/disk1/hcb/IF_LLM_DRDB/utils/vector/fixed_task_semantics_doubao_2048.pkl",
                        help="固定任务语义向量文件")
    parser.add_argument("--AE_num_layers", type=int, default=3, help="")
    parser.add_argument("--AE_num_blocks", type=int, default=2, help="")
    parser.add_argument("--pool_size", type=int, default=128, help="")
    parser.add_argument("--optim", type=str, default='AdamW', help="Adam or AdamW or SGD")
    parser.add_argument("--b1", type=float, default=0.9, help="adam: decay of fmodal_Bst order momentum of gradient")
    parser.add_argument("--b2", type=float, default=0.999, help="adam: decay of fmodal_Bst order momentum of gradient")
    parser.add_argument("--lr", type=float, default=0.0001, help="")
    parser.add_argument("--weight_decay_if", type=str, default='No', help="Yes or No")
    parser.add_argument("--weight_decay", type=float, default=0.00005, help="")
    parser.add_argument("--save_path", type=str,
                        default='./ckpt/stage_2',
                        help="")

    # 目标检测数据加载参数
    parser.add_argument("--m3fd_detection_root", type=str,
                        default="/mnt/disk1/hcb/datasets/image_fusion/VIF/M3FD_Detection",
                        help="包含 train/test 的 M3FD 检测数据集根目录")
    parser.add_argument("--freeze_yolo", action=argparse.BooleanOptionalAction, default=True,
                        help="默认冻结 YOLO；--no-freeze_yolo 切换为联合训练标签")
    parser.add_argument("--xml_one_based", action=argparse.BooleanOptionalAction, default=False,
                        help="开启时按 1-based inclusive 解释 XML，xmin/ymin 减 1")

    # 语义分割数据加载参数
    parser.add_argument("--msrs_segmentation_root", type=str,
                        default="/mnt/disk1/hcb/datasets/image_fusion/VIF/FMB",
                        help="包含 train/test 的 FMB 分割数据集根目录")
    parser.add_argument("--freeze_segformer", action=argparse.BooleanOptionalAction, default=True,
                        help="默认冻结 SegFormer；--no-freeze_segformer 切换为联合训练标签")
    parser.add_argument("--frozen_background", action=argparse.BooleanOptionalAction, default=True,
                        help="冻结时监督背景；--no-frozen_background 关闭，联合训练时不生效")

    # 只缩放下游训练批次：CPU 上同步处理图像/标签，然后送入 AWS/GCFN。
    parser.add_argument("--det_train_scale", type=float, default=0.8,
                        help="检测训练进入 AWS/GCFN 前的图像和标签缩放比例，范围 (0,1]；不影响 det_imgsz")
    parser.add_argument("--seg_train_scale", type=float, default=1.0, help="分割训练批次的缩放比例，范围 (0,1]")
    parser.add_argument("--det_test_scale", type=float, default=1.0,
                        help="检测测试进入 AWS/GCFN 前的图像和标签缩放比例，范围 (0,1]；1 表示不缩放")

    # GCFN模型文件
    parser.add_argument("--GCFN_ckpt_path", type=str, default='model/GCFN/epoch_425.pth',
                        help="")

    # 目标检测损失参数
    parser.add_argument("--yolo_weights", type=str, default="model/yolo/yolo11s.pt", help="YOLO11 检测预训练权重路径")
    parser.add_argument("--det_imgsz", type=int, default=640,
                        help="YOLO 训练和验证的方形输入画布边长，独立设置，须为检测器步长的整数倍")
    parser.add_argument("--det_box_gain", type=float, default=7.5, help="检测框损失权重")
    parser.add_argument("--det_cls_gain", type=float, default=0.5, help="检测分类损失权重")
    parser.add_argument("--det_dfl_gain", type=float, default=1.5, help="检测 DFL 损失权重")
    parser.add_argument("--det_reduction", type=str, default="official", choices=["official", "normalized"],
                        help="检测损失归约方式；batch size 为 1 时两者相同")

    # 语义分割损失参数
    parser.add_argument("--segformer_config", type=str,
                        default="/mnt/disk1/hcb/IF_LLM_DRDB/segmodel/segformer/segformer_mit-b4_8xb1-160k_cityscapes-1024x1024.py",
                        help="与 SegFormer 权重配套的 MMSegmentation 配置路径")
    parser.add_argument("--segformer_checkpoint", type=str,
                        default="/mnt/disk1/hcb/IF_LLM_DRDB/segmodel/segformer/segformer_mit-b4_8x1_1024x1024_160k_cityscapes_20211207_080709-07f6c333.pth",
                        help="SegFormer 完整分割模型预训练权重路径")
    parser.add_argument("--seg_avg_non_ignore", type=str, default="config", choices=["config", "true", "false"],
                        help="config 保留配置；true 按有效像素平均；false 按全部像素平均")
    parser.add_argument("--seg_loss_weight", type=float, default=None, help="分割交叉熵内部权重；不设置则保留配置值")

    # 训练参数
    parser.add_argument("--task_seed", type=int, default=42, help="三个任务的 batch 混合顺序")
    parser.add_argument("--downstream_lr", type=float, default=0.00005, help="联合训练时下游模型的学习率")
    parser.add_argument("--fusion_task_weight", type=float, default=1.0, help="融合任务总损失的外部权重")
    parser.add_argument("--det_task_weight", type=float, default=1.0, help="检测任务损失的外部权重")
    parser.add_argument("--seg_task_weight", type=float, default=1.0, help="分割任务损失的外部权重")

    parser.add_argument("--vif_weight", type=float, default=1.0, help="融合 VIF 损失权重")
    parser.add_argument("--mi_weight", type=float, default=1.0, help="融合 MI 损失权重")
    parser.add_argument("--ssim_weight", type=float, default=1.0, help="融合 SSIM 损失权重")
    parser.add_argument("--ag_weight", type=float, default=3.0, help="融合 AG 损失权重")
    parser.add_argument("--qabf_weight", type=float, default=1.0, help="融合 QABF 损失权重")
    parser.add_argument("--d_lambda_weight", type=float, default=1.0, help="MSPF D_lambda 损失权重")
    parser.add_argument("--d_s_weight", type=float, default=1.0, help="MSPF D_s 损失权重")

    parser.add_argument("--n_epochs", type=int, default=100, help="")
    parser.add_argument("--fusion_steps", type=int, default=1200, help="每轮全部启用融合任务的总更新步数")
    parser.add_argument("--det_steps", type=int, default=600, help="每轮目标检测有效更新步数")
    parser.add_argument("--seg_steps", type=int, default=600, help="每轮语义分割有效更新步数")

    parser.add_argument("--grad_clip", type=float, default=1.0, help="梯度裁剪最大范数")
    parser.add_argument("--log_interval", type=int, default=50, help="训练日志打印间隔")

    # 下游任务检测参数
    parser.add_argument("--eval_semantic_seed", type=int, default=42, help="验证语义采样种子，每轮固定以便比较指标")
    parser.add_argument("--eval_det_conf", type=float, default=0.25, help="检测验证的最低置信度")
    parser.add_argument("--eval_det_nms_iou", type=float, default=0.5, help="NMS 的 IoU 阈值，AP 匹配阈值仍固定为 0.5")
    parser.add_argument("--eval_det_max_det", type=int, default=300, help="每张图最多保留的检测框数量")

    # 保存参数文件名
    parser.add_argument("--det_save_name", type=str, default=None,
                        help="检测模型保存名称；默认取 YOLO 权重文件名，例如 yolo11x")
    parser.add_argument("--seg_save_name", type=str, default="segformer",
                        help="分割模型保存名称，例如 segformer 或 segformer_mit_b5")

    opt = parser.parse_args()
    try:
        selected_tasks = resolve_training_tasks(opt.train_tasks)
        opt.det_train_scale = validate_train_scale(opt.det_train_scale, "det_train_scale")
        opt.seg_train_scale = validate_train_scale(opt.seg_train_scale, "seg_train_scale")
        opt.det_test_scale = validate_train_scale(opt.det_test_scale, "det_test_scale")
    except ValueError as exc:
        parser.error(str(exc))
    selected_fusion_ids = {FUSION_TASK_IDS[name] for name in selected_tasks if name in FUSION_TASK_IDS}
    use_fusion, use_detection, use_segmentation = bool(
        selected_fusion_ids), "DET" in selected_tasks, "SEG" in selected_tasks

    step_counts = {"fusion": opt.fusion_steps, "detection": opt.det_steps, "segmentation": opt.seg_steps}
    active = {"fusion": use_fusion, "detection": use_detection, "segmentation": use_segmentation}
    step_counts = {task: steps for task, steps in step_counts.items() if active[task]}
    if any(steps <= 0 for steps in step_counts.values()):
        parser.error("已启用任务的每轮更新步数必须是正整数")
    if use_fusion and opt.fusion_steps % len(selected_fusion_ids):
        parser.error("fusion_steps 必须能被已启用的融合任务数整除")

    if device.type == "cuda" and torch.cuda.device_count() < 2:
        raise RuntimeError(
            "两卡布局需要至少两张可见 GPU：AWS 使用 cuda:0，"
            "GCFN、YOLO11x 和 SegFormer 使用 cuda:1。"
        )
    print(opt)
    print(f"训练及验证任务：{', '.join(selected_tasks)}")
    print(
        f"AWS/GCFN/融合损失设备：{device}；已启用的下游模型设备：{downstream_device if use_detection or use_segmentation else '未启用'}")

    os.makedirs(opt.save_path, exist_ok=True)

    # 保存本次训练的超参数配置
    config_path = os.path.join(opt.save_path, "train_config.json")
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(
            vars(opt),
            f,
            indent=4,
            ensure_ascii=False
        )
    print(f"训练参数配置已保存至：{config_path}")

    # PKL_PATH = "utils/vector/fusion_task_distribution_doubao_2048_6tasks.pkl"
    # controller = SemanticController(pkl_path=PKL_PATH, scale=0.8, coverage=0.95, tau0=0.8, beta=1.5, random_seed=42,
    #                                 use_dirichlet=True) if use_fusion else None

    Fusion_Semantic_PATH = "utils/vector/Fusion_task_semantic_indications_doubao_2048.pkl"
    Downstream_Semantic_PATH = "utils/vector/Downstream_task_semantic_distribution_doubao_2048.pkl"
    Fusion_Semantic_sampler = TaskSemanticSampler(scale=0.8, pkl_path=Fusion_Semantic_PATH) if use_fusion else None
    Downstream_Semantic_sampler = TaskSemanticSampler(scale=0.8,
                                                      pkl_path=Downstream_Semantic_PATH) if use_detection or use_segmentation else None

    # Fusion_Semantic_PATH = "utils/vector/Fusion_task_semantic_indications_doubao_2048.pkl"
    # Fusion_Semantic_sampler = TaskSemanticSampler(scale=0.8, pkl_path=Fusion_Semantic_PATH) if use_fusion else None
    #
    # Downstream_Semantic_sampler = FixedTaskSemanticSampler(pkl_path=opt.fixed_semantics_path, mode="task",
    #                                                        expected_dim=opt.cond_dim) if use_detection or use_segmentation else None

    # fixed_semantic_sampler = FixedTaskSemanticSampler(pkl_path=opt.fixed_semantics_path, mode="task",
    #                                                   expected_dim=opt.cond_dim)
    #
    # Fusion_Semantic_sampler = fixed_semantic_sampler if use_fusion else None
    # Downstream_Semantic_sampler = fixed_semantic_sampler if use_detection or use_segmentation else None

    fusion_train_loaders = None
    if use_fusion:
        train_Fusion_loader = train_dataloader(batch_size=opt.batch_size, shuffle=True, num_workers=4)
        fusion_dataset = train_Fusion_loader.dataset

        if not isinstance(fusion_dataset, ConcatDataset) or len(fusion_dataset.datasets) != 6:
            raise ValueError("融合训练集须为包含六个任务子数据集的 ConcatDataset，请核对 dataloader_all_6tasks.py")

        fusion_train_loaders = {}
        for dataset in fusion_dataset.datasets:
            if len(dataset) == 0:
                raise ValueError("融合训练子数据集不能为空")

            first_id = fusion_task_ids(dataset[0][3], 1)[0]
            last_id = fusion_task_ids(dataset[len(dataset) - 1][3], 1)[0]
            if first_id != last_id or first_id in fusion_train_loaders:
                raise ValueError("融合子数据集必须只包含一种任务，且六个任务编号不能重复")

            if first_id in selected_fusion_ids:
                fusion_train_loaders[first_id] = DataLoader(
                    dataset, batch_size=opt.batch_size, shuffle=True, num_workers=1,
                    drop_last=train_Fusion_loader.drop_last, pin_memory=train_Fusion_loader.pin_memory,
                    collate_fn=train_Fusion_loader.collate_fn,
                    worker_init_fn=train_Fusion_loader.worker_init_fn)

        if set(fusion_train_loaders) != selected_fusion_ids:
            raise ValueError("融合子数据集任务编号与 --train_tasks 选定任务不一致")

        (MFI_Real_loader, Lytro_loader, MFFW_loader, SCIE_loader, SCIE_HR_loader, SCIE_all_loader, MEFB_loader,
         MSRS_loader, M3FD_loader, LLVIP_loader, LLVIP_2_loader, loader_0037, loader_TNO, MRIPET_loader,
         MRISPECT_loader, tumor_loader, VNIRF_loader, WV3_loader, GF2_loader) = test_dataloader(
            batch_size=1, shuffle=False, num_workers=8)

    train_detection_loader = test_detection_loader = None
    if use_detection:
        train_detection_dataset = M3FDDetectionDataset(root=opt.m3fd_detection_root, split="train",
                                                       freeze_yolo=opt.freeze_yolo, xml_one_based=opt.xml_one_based)
        test_detection_dataset = M3FDDetectionDataset(root=opt.m3fd_detection_root, split="test",
                                                      freeze_yolo=opt.freeze_yolo, xml_one_based=opt.xml_one_based)

        train_detection_loader = DataLoader(train_detection_dataset, batch_size=opt.batch_size, shuffle=True,
                                            num_workers=4, collate_fn=detection_collate_fn)
        test_detection_loader = DataLoader(test_detection_dataset, batch_size=1, shuffle=False,
                                           num_workers=4, collate_fn=detection_collate_fn)
        print(
            f"M3FD detection: train={len(train_detection_dataset)}, test={len(test_detection_dataset)}, freeze_yolo={opt.freeze_yolo}")

    train_segmentation_loader = test_segmentation_loader = None
    if use_segmentation:
        train_segmentation_dataset = MSRSSegmentationDataset(root=opt.msrs_segmentation_root, split="train",
                                                             freeze_segformer=opt.freeze_segformer,
                                                             frozen_background=opt.frozen_background)
        test_segmentation_dataset = MSRSSegmentationDataset(root=opt.msrs_segmentation_root, split="test",
                                                            freeze_segformer=opt.freeze_segformer,
                                                            frozen_background=opt.frozen_background)

        train_segmentation_loader = DataLoader(train_segmentation_dataset, batch_size=opt.batch_size, shuffle=True,
                                               num_workers=4, collate_fn=segmentation_collate_fn)
        test_segmentation_loader = DataLoader(test_segmentation_dataset, batch_size=1, shuffle=False,
                                              num_workers=4, collate_fn=segmentation_collate_fn)
        print(
            f"MSRS segmentation: train={len(train_segmentation_dataset)}, test={len(test_segmentation_dataset)}, freeze_segformer={opt.freeze_segformer}, frozen_background={opt.frozen_background}")

    GCFN_model = GCFN(input_size=3, hidden_size=256, AE_num_layers=4, pool_size=128)
    GCFN_model.load_state_dict(torch.load(opt.GCFN_ckpt_path, map_location="cpu", weights_only=True), strict=True)
    GCFN_model = GCFN_model.to(gcfn_device)
    GCFN_model.requires_grad_(False)
    GCFN_model.eval()

    AWS_model = DRDB_C_W(input_size=opt.input_size, hidden_size=opt.hidden_size, cond_dim=opt.cond_dim,
                         AE_num_layers=opt.AE_num_layers, AE_num_blocks=opt.AE_num_blocks, pool_size=opt.pool_size)
    AWS_model = AWS_model.to(device)
    AWS_model.train()

    print("AWS device:", next(AWS_model.parameters()).device)
    print("GCFN device:", next(GCFN_model.parameters()).device)

    gcfn_total, gcfn_trainable = count_parameters(GCFN_model)
    aws_total, aws_trainable = count_parameters(AWS_model)
    print(f"GCFN parameters: total={gcfn_total:,}, trainable={gcfn_trainable:,}")
    print(f"AWS parameters: total={aws_total:,}, trainable={aws_trainable:,}")

    # AWS 模型参数初始化
    with torch.no_grad():
        for name, param in AWS_model.named_parameters():
            if '.film.' in name:
                continue
            if name.endswith('.weight'):
                init.normal_(param, mean=0.0, std=0.01)
            elif name.endswith('.bias'):
                init.zeros_(param)

    print("AWS parameters initialized with Normal(0, 0.01).")

    detection_loss = None
    if use_detection:
        detection_loss = YOLO11DetectionLoss(weights=opt.yolo_weights, device=downstream_device,
                                             freeze_yolo=opt.freeze_yolo,
                                             imgsz=opt.det_imgsz, box_gain=opt.det_box_gain, cls_gain=opt.det_cls_gain,
                                             dfl_gain=opt.det_dfl_gain, class_map=None, reduction=opt.det_reduction,
                                             joint_num_classes=len(M3FD_CLASSES), joint_class_names=M3FD_CLASSES,
                                             save_path=os.path.join(opt.save_path, "yolo_m3fd.pt"))
        detection_loss.train()
        print(f"Detection loss: freeze_yolo={opt.freeze_yolo}, model_classes={detection_loss.nc}")
        print(f"检测训练输入缩放比例：{opt.det_train_scale}；YOLO 训练及验证画布：{detection_loss.imgsz}")
    segmentation_loss = None
    if use_segmentation:
        seg_avg_non_ignore = {"config": None, "true": True, "false": False}[opt.seg_avg_non_ignore]
        segmentation_loss = SegFormerSegmentationLoss(config=opt.segformer_config, checkpoint=opt.segformer_checkpoint,
                                                      device=downstream_device, freeze_segformer=opt.freeze_segformer,
                                                      frozen_background=opt.frozen_background, input_order="rgb",
                                                      ignore_index=255, class_map=None,
                                                      avg_non_ignore=seg_avg_non_ignore,
                                                      loss_weight=opt.seg_loss_weight,
                                                      joint_num_classes=len(MSRS_CLASSES),
                                                      joint_class_names=MSRS_CLASSES,
                                                      save_path=os.path.join(opt.save_path, "segformer_msrs.pth"))
        segmentation_loss.train()
        print(f"分割训练缩放比例：{opt.seg_train_scale}；验证保持原尺寸")

        if opt.freeze_segformer:
            expected_seg_classes = 4 if opt.frozen_background else 18
            if segmentation_loss.supervision_num_classes != expected_seg_classes:
                raise ValueError("冻结分割需要包含正确 Cityscapes 类别元数据的标准 19 类权重，请检查配置和 checkpoint。")

        print(
            f"Segmentation loss: freeze_segformer={opt.freeze_segformer}, model_classes={segmentation_loss.num_classes}, supervision_classes={segmentation_loss.supervision_num_classes}")

    metrics = {"vif": VIFLoss().to(device), "ssim": SSIMLoss().to(device), "mi": MILoss().to(device),
               "ag": AGLoss().to(device), "qabf": QABFLoss(channels=3).to(device),
               "d_lambda": DLambdaLoss().to(device), "d_s": DsLoss().to(device)} if use_fusion else {}
    metric_weights = {"vif": opt.vif_weight, "ssim": opt.ssim_weight, "mi": opt.mi_weight,
                      "ag": opt.ag_weight, "qabf": opt.qabf_weight,
                      "d_lambda": opt.d_lambda_weight, "d_s": opt.d_s_weight}
    task_weights = {"fusion": opt.fusion_task_weight, "detection": opt.det_task_weight,
                    "segmentation": opt.seg_task_weight}
    active_branches = {"fusion": use_fusion, "detection": use_detection, "segmentation": use_segmentation}
    task_weights = {name: weight for name, weight in task_weights.items() if active_branches[name]}

    if use_fusion:
        if any(not math.isfinite(w) or w < 0 for w in metric_weights.values()):
            raise ValueError("所有融合指标损失权重必须为有限非负数")

        for task_id in selected_fusion_ids:
            names = FUSION_TASK_LOSSES[task_id]

            if not any(metric_weights[name] > 0 for name in names):
                raise ValueError(
                    f"{INDEX_TO_TASK[task_id]} 至少需要启用一项有效损失"
                )

    if any(not math.isfinite(w) or w <= 0 for w in task_weights.values()):
        raise ValueError("已启用任务的损失权重须为有限正数")
    if not math.isfinite(opt.grad_clip) or opt.grad_clip <= 0 or opt.log_interval < 1:
        raise ValueError("grad_clip 须为有限正数，log_interval 至少为 1")

    param_groups = [{"params": [p for p in AWS_model.parameters() if p.requires_grad], "lr": opt.lr}]

    if detection_loss is not None and not detection_loss.freeze_yolo:
        param_groups.append({"params": [p for p in detection_loss.detector.parameters() if p.requires_grad],
                             "lr": opt.downstream_lr})
    if segmentation_loss is not None and not segmentation_loss.freeze_segformer:
        param_groups.append({"params": [p for p in segmentation_loss.segmentor.parameters() if p.requires_grad],
                             "lr": opt.downstream_lr})

    if opt.weight_decay_if not in ("Yes", "No"):
        raise ValueError("weight_decay_if 必须为 Yes 或 No")

    weight_decay = opt.weight_decay if opt.weight_decay_if == "Yes" else 0.0

    if opt.optim == "Adam":
        optimizer = optim.Adam(param_groups, lr=opt.lr, betas=(opt.b1, opt.b2), weight_decay=weight_decay)
    elif opt.optim == "AdamW":
        optimizer = optim.AdamW(param_groups, lr=opt.lr, betas=(opt.b1, opt.b2), weight_decay=weight_decay)
    elif opt.optim == "SGD":
        optimizer = optim.SGD(param_groups, lr=opt.lr, momentum=0.9, weight_decay=weight_decay)
    else:
        raise ValueError("optim 必须为 Adam、AdamW 或 SGD")

    trainable_params = [p for group in optimizer.param_groups for p in group["params"]]

    def compute_task_loss(task, batch):
        if task == "fusion":
            image_a, image_b, label_img, task_label, _ = batch
            task_ids = fusion_task_ids(task_label, image_a.shape[0])
            task_names = [INDEX_TO_TASK[i] for i in task_ids]
            sampler = Fusion_Semantic_sampler
            check_key = ("fusion", tuple(sorted(set(task_ids))))
        else:
            scale = opt.det_train_scale if task == "detection" else opt.seg_train_scale
            batch = resize_downstream_train_batch(batch, task, scale)
            image_a, image_b = batch["image_a"], batch["image_b"]
            task_names = [("Object Detection" if task == "detection" else "Semantic Segmentation")] * image_a.shape[0]
            sampler = Downstream_Semantic_sampler
            check_key = (task,)

        image_a, image_b = image_a.to(device, dtype=torch.float32), image_b.to(device, dtype=torch.float32)
        cond = sample_semantics(sampler, task_names, device, opt.cond_dim)

        print(cond)

        fusion_weights = AWS_model(image_a, image_b, cond)
        print(fusion_weights)
        fused = forward_gcfn_on_its_device(
            GCFN_model,
            image_a,
            image_b,
            fusion_weights
        )

        if fused.shape != image_a.shape or fused.ndim != 4 or fused.shape[1] != 3:
            raise ValueError("融合图像必须为 [B,3,H,W]，并与输入及标签保持空间对齐")
        if not torch.isfinite(fused).all().item():
            raise ValueError("GCFN 融合输出包含 NaN 或 Inf")

        # 仅下游任务进行 Clamp 和范围检查，融合任务保留原始输出
        if task != "fusion":
            fused = fused.clamp(0.0, 1.0)
            if (fused < -1e-5).any().item() or (fused > 1 + 1e-5).any().item():
                raise ValueError("下游融合图必须在 [0,1] 范围内")

        if task == "fusion":
            # 将 GCFN 输出转移回 GPU 0，计算融合任务损失。
            fused = fused.to(device)
            loss, logs = fusion_metric_loss(
                fused, image_a, image_b, task_ids, metrics, metric_weights
            )
            return loss, True, check_key, logs

        if task == "detection":
            # 跨卡复制保留计算图，下游损失仍可回传到 cuda:0 上的 AWS。
            loss, logs = detection_loss(fused.to(downstream_device), batch["targets"])
            return loss, True, check_key, logs

        loss, logs = segmentation_loss(fused.to(downstream_device), batch["labels"])
        return loss, logs["valid_pixels"].item() > 0, check_key, logs

    train_loaders = {"fusion": fusion_train_loaders, "detection": train_detection_loader,
                     "segmentation": train_segmentation_loader}
    train_loaders = {name: loader for name, loader in train_loaders.items() if loader is not None}

    print(f"每轮更新步数：{step_counts}，总计 {sum(step_counts.values())} 步")
    if use_fusion:
        print(f"每种启用融合任务：{opt.fusion_steps // len(selected_fusion_ids)} 步")
    checked = set()

    fusion_test_datasets = [
        ("MFI-Real", MFI_Real_loader, 0), ("Lytro", Lytro_loader, 0),
        ("SCIE-HR", SCIE_HR_loader, 1), ("MEFB", MEFB_loader, 1),
        ("MSRS", MSRS_loader, 2), ("M3FD", M3FD_loader, 2), ("LLVIP", LLVIP_loader, 2),
        ("MRISPECT", MRISPECT_loader, 3),
        ("VNIRF", VNIRF_loader, 4),
        ("WV3", WV3_loader, 5),
    ] if use_fusion else []

    log_file = os.path.join(opt.save_path, "test_metrics.txt")
    with open(log_file, "w", encoding="utf-8") as f:
        f.write("Training Test Metrics Log\n")
        f.write(f"Training and validation tasks: {', '.join(selected_tasks)}\n")
        f.write("=" * 106 + "\n\n")

    aws_save_dir = Path(opt.save_path) / "AWS"
    detection_save_dir = Path(opt.save_path) / "detection"
    segmentation_save_dir = Path(opt.save_path) / "segmentation"

    aws_save_dir.mkdir(parents=True, exist_ok=True)
    if detection_loss is not None and not detection_loss.freeze_yolo:
        detection_save_dir.mkdir(parents=True, exist_ok=True)
    if segmentation_loss is not None and not segmentation_loss.freeze_segformer:
        segmentation_save_dir.mkdir(parents=True, exist_ok=True)

    det_save_name = opt.det_save_name or Path(opt.yolo_weights).stem
    seg_save_name = opt.seg_save_name

    best_map50 = float("-inf")
    best_miou = float("-inf")

    for epoch in range(opt.n_epochs):
        GCFN_model.eval()
        AWS_model.train()
        if detection_loss is not None:
            detection_loss.train()
        if segmentation_loss is not None:
            segmentation_loss.train()

        sums = {task: 0.0 for task in train_loaders}
        counts = {task: 0 for task in train_loaders}
        fusion_counts = {task_id: 0 for task_id in selected_fusion_ids}
        skipped = 0

        for step, (task, batch, retry_batch) in enumerate(
                mixed_task_batches(train_loaders, opt.task_seed + epoch, step_counts, selected_fusion_ids), start=1):
            retries = 0
            while True:
                optimizer.zero_grad(set_to_none=True)
                raw_loss, has_supervision, check_key, loss_details = compute_task_loss(task, batch)
                loss = task_weights[task] * raw_loss

                if loss.ndim != 0 or not torch.isfinite(loss).item():
                    raise RuntimeError(f"{task} 损失不是有限标量")
                if has_supervision:
                    break

                # 分割 batch 全为 ignore 时补抽样，不计入预设的有效更新次数。
                skipped += 1
                retries += 1
                if task != "segmentation" or retries >= len(train_loaders["segmentation"]):
                    raise RuntimeError("分割任务连续一轮采样均无有效监督，请检查标签")
                batch = retry_batch()

            loss.backward()

            # batch_size=1 时，分别检查六种融合任务、检测和分割的首次有效梯度。
            if check_key not in checked:
                grads = [p.grad for p in AWS_model.parameters() if p.requires_grad and p.grad is not None]
                if not grads or not torch.stack([torch.isfinite(g).all() for g in grads]).all().item():
                    raise RuntimeError(f"{check_key} 未给 AWS 产生有限梯度")
                if not torch.stack([(g != 0).any() for g in grads]).any().item():
                    raise RuntimeError(f"{check_key} 首次有效 batch 的 AWS 梯度全零，请检查训练链路")
                checked.add(check_key)

            # torch.nn.utils.clip_grad_norm_(trainable_params, opt.grad_clip, error_if_nonfinite=True)

            p = AWS_model.fc.weight
            before = p[0, 0].item()
            grad = p.grad[0, 0].abs().item()

            optimizer.step()

            after = p[0, 0].item()
            print(f"[AWS] epoch={epoch + 1}, step={step}, "
                  f"before={before:.8f}, grad={grad:.8e}, after={after:.8f}")

            # 每个 Step 打印当前任务的各项损失
            current_task = (
                INDEX_TO_TASK[fusion_task_ids(batch[3], batch[0].shape[0])[0]]
                if task == "fusion" else task
            )
            parts = ", ".join(
                f"{name}={value.item():.6f}"
                for name, value in loss_details.items()
                if name not in ("total", "acc_seg", "valid_pixels")
            )
            print(
                f"[Loss] epoch={epoch + 1}, step={step}, "
                f"task={current_task}, {parts}, "
                f"total={raw_loss.detach().item():.2f}"
            )

            sums[task] += raw_loss.detach().item()
            counts[task] += 1

            if task == "fusion":
                fusion_counts[fusion_task_ids(batch[3], batch[0].shape[0])[0]] += 1

            if step % opt.log_interval == 0:
                print(
                    f"epoch={epoch + 1}, step={step}, task={task}, raw_loss={raw_loss.detach().item():.6f}, loss={loss.detach().item():.6f}")

        means = {task: sums[task] / counts[task] if counts[task] else None for task in train_loaders}
        print(f"epoch={epoch + 1}, task_mean_losses={means}, task_updates={counts}, skipped_seg_batches={skipped}")

        if use_fusion:
            print(f"epoch={epoch + 1}, fusion_task_updates={dict(sorted(fusion_counts.items()))}")
            expected = opt.fusion_steps // len(selected_fusion_ids)
            if any(count != expected for count in fusion_counts.values()):
                raise RuntimeError(f"融合任务实际更新次数 {fusion_counts} 与预期每任务 {expected} 不一致")

        if counts != step_counts:
            raise RuntimeError(f"实际更新次数 {counts} 与预设更新次数 {step_counts} 不一致")

        fusion_results = validate_fusion_epoch(epoch, AWS_model, GCFN_model, fusion_test_datasets,
                                               Fusion_Semantic_sampler, device, semantic_seed=opt.task_seed,
                                               selected_task_ids=selected_fusion_ids)

        downstream_results = validate_downstream_epoch(
            epoch, AWS_model, GCFN_model, test_detection_loader, test_segmentation_loader,
            Downstream_Semantic_sampler, detection_loss, segmentation_loss, device,
            semantic_seed=opt.eval_semantic_seed, conf_thres=opt.eval_det_conf,
            nms_iou=opt.eval_det_nms_iou, max_det=opt.eval_det_max_det,
            det_test_scale=opt.det_test_scale)

        detection_results = downstream_results.get("detection")
        segmentation_results = downstream_results.get("segmentation")

        write_epoch_metrics(log_file, epoch, fusion_results, downstream_results)

        epoch_number = epoch + 1
        aws_path = aws_save_dir / f"epoch{epoch_number}_AWS.pth"
        torch.save(AWS_model.state_dict(), aws_path)
        print(f"[Save] Epoch {epoch_number}: AWS -> {aws_path}")

        # 检测模型：仅联合训练，且 mAP@0.5 严格刷新历史最好成绩时保存。
        if detection_loss is not None and not detection_loss.freeze_yolo:
            current_map50 = float(detection_results["map50"])

            if math.isfinite(current_map50) and current_map50 > best_map50:
                detection_path = detection_save_dir / f"epoch{epoch_number}_{det_save_name}_map0.5_{current_map50:.4f}.pt"
                detection_loss.save_detector(detection_path, overwrite=True)

                # 确认保存成功后，再更新历史最好值。
                best_map50 = current_map50
                print(f"[Save Best] Epoch {epoch_number}: mAP@0.5={current_map50:.4f} -> {detection_path}")

        # 分割模型：仅联合训练，且 mIoU 严格刷新历史最好成绩时保存。
        if segmentation_loss is not None and not segmentation_loss.freeze_segformer:
            current_miou = float(segmentation_results["miou"])

            if math.isfinite(current_miou) and current_miou > best_miou:
                segmentation_path = segmentation_save_dir / f"epoch{epoch_number}_{seg_save_name}_miou_{current_miou:.4f}.pth"
                segmentation_loss.save_segmentor(segmentation_path, overwrite=True)

                best_miou = current_miou
                print(f"[Save Best] Epoch {epoch_number}: mIoU={current_miou:.4f} -> {segmentation_path}")

    print("训练完成！")


if __name__ == "__main__":
    train()

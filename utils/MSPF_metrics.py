"""同尺寸 RGB-MS / PAN / 融合图的 QNR：4 倍双三次退化版本。

针对用户提供的 WorldView-3 RGB 数据设置：
    fused: (B,3,H,W)，融合结果。
    ms:    (B,3,H,W)，已经上采样到 PAN 尺寸的 RGB 多光谱图像。
    pan:   (B,1,H,W)，单通道 PAN。
也支持 C>=2 的其他多光谱通道数；三个输入必须配准。

空间退化约定：
    pan_lp = bicubic_up(bicubic_down(pan, ratio=4), original_size)
默认：align_corners=False，下采样 antialias=True，上采样 antialias=False。
这些是本实现显式选择的参数，并非由“WorldView-3”名称自动确定。
如果原数据用 MATLAB、OpenCV 等生成，应对齐其具体插值流程。
本实现不额外叠加高斯模糊、不裁剪插值过冲，不模拟传感器 MTF。

Q 在相同高分辨率网格上使用相同大小的不重叠局部块；不填充、不裁边。
局部 Q 平均后，clip_q=True 再将其截断到 [0,1]。
逐图计算 D_lambda、D_s、QNR，最后才对 batch 求平均。
默认 float64，仅用于评价，不保留梯度。不要对各输入独立 min-max。

这是采用上采样 MS 的双三次 QNR 评价约定，不声称与任意标准
工具箱、MTF 协议或其他插值库逐值一致。
参考：Alparone et al., 2008, DOI: 10.14358/PERS.74.2.193。
"""

from __future__ import annotations

import math
from numbers import Real
from typing import Dict, Literal, Union

import torch
import torch.nn.functional as F

Reduction = Literal["mean", "none"]
Metric = Union[float, torch.Tensor]


def _power(value: float, name: str, minimum: float) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} 必须是实数。")
    value = float(value)
    if not math.isfinite(value) or value < minimum:
        raise ValueError(f"{name} 必须有限且 >= {minimum}。")
    return value


def _convert_images(images, compute_dtype):
    if compute_dtype not in (torch.float32, torch.float64):
        raise ValueError("compute_dtype 只能是 torch.float32 或 torch.float64。")
    device = batch = None
    data = {}
    for name, image in images.items():
        if not isinstance(image, torch.Tensor):
            raise TypeError(f"{name} 必须是 torch.Tensor。")
        if image.ndim != 4 or any(size == 0 for size in image.shape):
            raise ValueError(f"{name} 必须是非空的 (B,C,H,W) 张量。")
        if image.is_complex() or image.dtype == torch.bool:
            raise TypeError(f"{name} 必须是实数图像，不能是复数或 bool。")
        if device is None:
            device, batch = image.device, image.shape[0]
        if image.device != device or image.shape[0] != batch:
            raise ValueError("所有输入必须具有相同的 device 和 batch 大小。")
        if device.type == "mps" and compute_dtype == torch.float64:
            raise ValueError("MPS 请使用 compute_dtype=torch.float32，或转到 CPU。")
        image = image.detach().to(dtype=compute_dtype)
        if not torch.isfinite(image).all().item():
            raise ValueError(f"{name} 包含 NaN 或 Inf。")
        data[name] = image
    return data


def _prepare(images, block_size, compute_dtype):
    if isinstance(block_size, bool) or not isinstance(block_size, int):
        raise TypeError("block_size 必须是整数。")
    if block_size < 2:
        raise ValueError("block_size 必须 >= 2。")
    data = _convert_images(images, compute_dtype)

    fused, ms = data["fused"], data["ms"]
    if fused.shape != ms.shape:
        raise ValueError("此版本要求 fused 与已上采样的 ms 形状完全相同。")
    batch = fused.shape[0]
    H, W = fused.shape[-2:]
    if H % block_size or W % block_size:
        raise ValueError("H、W 必须能被 block_size 整除；本实现不自动裁边或填充。")

    if "pan" in data:
        if data["pan"].shape != (batch, 1, H, W):
            raise ValueError("pan 必须是与 fused 同尺寸的单通道图像。")
    return data


def _make_pan_lowpass(pan, ratio, down_antialias, up_antialias, align_corners):
    if isinstance(ratio, bool) or not isinstance(ratio, int) or ratio < 2:
        raise ValueError("ratio 必须是 >=2 的整数；你的数据应设为 4。")
    for name, flag in (("down_antialias", down_antialias),
                       ("up_antialias", up_antialias),
                       ("align_corners", align_corners)):
        if not isinstance(flag, bool):
            raise TypeError(f"{name} 必须是 bool。")
    H, W = pan.shape[-2:]
    if H % ratio or W % ratio:
        raise ValueError("PAN 的 H、W 必须能被 ratio 整除。")

    # 先去掉共同偏置、插值后加回，使恒定输入保持精确恒定。
    # 双三次是保常量的线性重采样，此操作仅改善浮点稳定性。
    anchor = pan[..., :1, :1]
    centered = pan - anchor
    pan_small = F.interpolate(
        centered, size=(H // ratio, W // ratio), mode="bicubic",
        align_corners=align_corners, antialias=down_antialias,
    )
    pan_lp = F.interpolate(
        pan_small, size=(H, W), mode="bicubic",
        align_corners=align_corners, antialias=up_antialias,
    ) + anchor
    if not torch.isfinite(pan_lp).all().item():
        raise ValueError("PAN 插值产生了 NaN/Inf，请检查输入数值范围。")
    return pan_lp


@torch.no_grad()
def make_pan_lowpass(
        pan: torch.Tensor, ratio: int = 4, *,
        down_antialias: bool = True, up_antialias: bool = False,
        align_corners: bool = False, compute_dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    """双三次下采样再上采样，返回与 pan 同尺寸的低通 PAN。

    无需额外提供 pan_lr。下采样抗混叠参数应与选定退化协议一致；
    若原流程为 F.interpolate 的默认双三次设置，应设 down_antialias=False。
    本函数输出不做 [0,1] 截断，也不额外执行高斯滤波。
    """
    pan = _convert_images({"pan": pan}, compute_dtype)["pan"]
    if pan.shape[1] != 1:
        raise ValueError("pan 必须为单通道图像。")
    return _make_pan_lowpass(pan, ratio, down_antialias, up_antialias, align_corners)


def _safe_ratio(numerator, denominator):
    """零分母时将该相似性因子定义为 1，且不执行除零。"""
    valid = denominator > 0
    safe_denominator = torch.where(valid, denominator, torch.ones_like(denominator))
    return torch.where(valid, numerator / safe_denominator, torch.ones_like(denominator))


def _block_stats(x):
    # 先减去块内首像素，再中心化：恒定块的方差精确为零。
    anchor = x[..., :1, :1]
    offset = x - anchor
    mean_offset = offset.mean(dim=(-2, -1), keepdim=True)
    mean = (anchor + mean_offset).squeeze(-1).squeeze(-1)
    centered = offset - mean_offset
    variance = centered.square().mean(dim=(-2, -1))
    return mean, centered, variance


def _uiqi(x, y, block_size, clip_q):
    """内部局部 UIQI，返回 (B,C)；允许 y 的单通道广播。

    输入须已转换为计算 dtype，且 batch、空间尺寸已经检查。
    """
    # 同一比较对使用共同缩放因子；不改变 UIQI，也不独立归一化波段。
    scale = torch.maximum(
        x.abs().amax(dim=(-2, -1), keepdim=True),
        y.abs().amax(dim=(-2, -1), keepdim=True),
    )
    scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    x, y = x / scale, y / scale
    x = x.unfold(2, block_size, block_size).unfold(3, block_size, block_size)
    y = y.unfold(2, block_size, block_size).unfold(3, block_size, block_size)

    mx, dx, vx = _block_stats(x)
    my, dy, vy = _block_stats(y)
    covariance = (dx * dy).mean(dim=(-2, -1))
    luminance = _safe_ratio(2.0 * mx * my, mx.square() + my.square())
    contrast_structure = _safe_ratio(2.0 * covariance, vx + vy)

    # [-1,1] 截断仅处理浮点误差；非负 Q 约定在局部得分平均之后应用。
    q = (luminance * contrast_structure).clamp(-1.0, 1.0).mean(dim=(-2, -1))
    return q.clamp(0.0, 1.0) if clip_q else q


def _power_mean(values, exponent):
    """沿最后一维计算非负数的幂平均，返回逐图结果 (B,)。"""
    scale = values.amax(dim=-1, keepdim=True)
    safe_scale = torch.where(scale > 0, scale, torch.ones_like(scale))
    normalized = values / safe_scale
    return scale.squeeze(-1) * normalized.pow(exponent).mean(dim=-1).pow(1.0 / exponent)


def _spectral(data, block_size, p, clip_q):
    fused, ms = data["fused"], data["ms"]
    channels = fused.shape[1]
    if channels < 2:
        raise ValueError("D_lambda 和 QNR 至少需要两个光谱通道。")
    differences = []
    for i in range(channels - 1):
        for j in range(i + 1, channels):
            q_f = _uiqi(fused[:, i:i + 1], fused[:, j:j + 1], block_size, clip_q)
            q_m = _uiqi(ms[:, i:i + 1], ms[:, j:j + 1], block_size, clip_q)
            differences.append((q_f - q_m).abs().squeeze(1))
    return _power_mean(torch.stack(differences, dim=1), p)


def _spatial(data, pan_lp, block_size, q, clip_q):
    q_f = _uiqi(data["fused"], data["pan"], block_size, clip_q)
    q_m = _uiqi(data["ms"], pan_lp, block_size, clip_q)
    return _power_mean((q_f - q_m).abs(), q)


def _reduce(value, reduction):
    if reduction == "none":
        return value
    if reduction == "mean":
        return value.mean().item()
    raise ValueError("reduction 必须是 'mean' 或 'none'。")


@torch.no_grad()
def D_lambda(
        fused: torch.Tensor, ms: torch.Tensor, *,
        block_size: int = 32, p: float = 1.0, clip_q: bool = True,
        reduction: Reduction = "mean", compute_dtype: torch.dtype = torch.float64,
) -> Metric:
    """光谱失真，越小越好。ms 为已上采样到 fused 尺寸的 MS。

    p >= 1；reduction='mean' 返回 float，'none' 返回形状 (B,) 的张量。
    """
    p = _power(p, "p", 1.0)
    data = _prepare({"fused": fused, "ms": ms}, block_size, compute_dtype)
    return _reduce(_spectral(data, block_size, p, clip_q), reduction)


@torch.no_grad()
def D_s(
        fused: torch.Tensor, ms: torch.Tensor, pan: torch.Tensor, *,
        ratio: int = 4, block_size: int = 32, q: float = 1.0, clip_q: bool = True,
        down_antialias: bool = True, up_antialias: bool = False,
        align_corners: bool = False,
        reduction: Reduction = "mean", compute_dtype: torch.dtype = torch.float64,
) -> Metric:
    """空间失真，越小越好。只需 fused、已上采样 ms、pan 三个输入。

    同尺寸 pan_lp 在内部由 PAN 双三次下采样 ratio 倍再上采样生成。
    q >= 1。插值参数参见 make_pan_lowpass。
    """
    q = _power(q, "q", 1.0)
    data = _prepare({"fused": fused, "ms": ms, "pan": pan}, block_size, compute_dtype)
    pan_lp = _make_pan_lowpass(data["pan"], ratio, down_antialias, up_antialias, align_corners)
    return _reduce(_spatial(data, pan_lp, block_size, q, clip_q), reduction)


@torch.no_grad()
def QNR(
        fused: torch.Tensor, ms: torch.Tensor, pan: torch.Tensor,
        alpha: float = 1.0, beta: float = 1.0, *,
        ratio: int = 4, block_size: int = 32, p: float = 1.0, q: float = 1.0,
        clip_q: bool = True, reduction: Reduction = "mean",
        down_antialias: bool = True, up_antialias: bool = False,
        align_corners: bool = False,
        return_details: bool = False, compute_dtype: torch.dtype = torch.float64,
) -> Union[Metric, Dict[str, Metric]]:
    """QNR = (1-D_lambda)^alpha * (1-D_s)^beta，越大越好。

    ms 为已上采样 MS，与 fused 和 pan 具有相同空间尺寸。
    无需传入 pan_lr；本函数内部从 PAN 生成同尺寸 pan_lp。
    ratio 默认为 4，表示原始 MS/PAN 倍率，不从当前同尺寸输入推断。
    alpha,beta >= 0；p,q >= 1。clip_q=True 时结果在 [0,1] 内。
    reduction='mean'：逐图计算后平均，返回 float。
    reduction='none'：返回 (B,) 张量，不连接计算图。
    return_details=True：同时返回 QNR、D_lambda、D_s 的字典。
    clip_q=False：保留负 Q，失真可能 >1；负底数不允许非整数指数。
    """
    alpha, beta = _power(alpha, "alpha", 0.0), _power(beta, "beta", 0.0)
    p, q = _power(p, "p", 1.0), _power(q, "q", 1.0)
    data = _prepare({"fused": fused, "ms": ms, "pan": pan}, block_size, compute_dtype)
    pan_lp = _make_pan_lowpass(data["pan"], ratio, down_antialias, up_antialias, align_corners)
    d_l = _spectral(data, block_size, p, clip_q)
    d_s = _spatial(data, pan_lp, block_size, q, clip_q)

    for distortion, exponent, name in ((d_l, alpha, "alpha"), (d_s, beta, "beta")):
        if not exponent.is_integer() and (distortion > 1).any().item():
            raise ValueError(f"存在失真 >1，不能使用非整数 {name}；请检查 clip_q 约定。")

    per_image = (1.0 - d_l).pow(alpha) * (1.0 - d_s).pow(beta)
    if not torch.isfinite(per_image).all().item():
        raise ValueError("QNR 出现非有限结果，请检查指数和输入。")
    if return_details:
        return {"QNR": _reduce(per_image, reduction),
                "D_lambda": _reduce(d_l, reduction),
                "D_s": _reduce(d_s, reduction)}
    return _reduce(per_image, reduction)

# if __name__ == "__main__":
#     # ======================================================================
#     # QNR 实现的正确性 / 理论最优值测试
#     # 请用此块替换原文件中的 if __name__ == "__main__": 部分。
#     # 依赖上面已定义的 QNR、_make_pan_lowpass 等函数，无需改动。
#     # ======================================================================
#     import torch
#     import torch.nn.functional as F
#
#     torch.manual_seed(0)
#     DEVICE = "cpu"  # 测试用 CPU 即可
#     B, C, H, W = 2, 3, 64, 64
#     BLOCK, RATIO = 32, 4
#     TOL = 1e-6
#
#
#     def _report(name, actual, expected, tol=TOL):
#         ok = abs(actual - expected) <= tol
#         print(f"  [{'PASS' if ok else 'FAIL'}] {name} = {actual:.8f}  "
#               f"(期望 {expected:.8f})")
#         return ok
#
#
#     all_ok = True
#
#     # ==================================================================
#     # Test 1: 全常数图像 —— 最基础的 sanity check
#     #   理论上所有 UIQI = 1，故 D_lambda = D_s = 0, QNR = 1
#     # ==================================================================
#     print("[Test 1] 全常数图像")
#     fused = torch.full((B, C, H, W), 0.5)
#     ms = torch.full((B, C, H, W), 0.5)
#     pan = torch.full((B, 1, H, W), 0.5)
#     d = QNR(fused, ms, pan, ratio=RATIO, block_size=BLOCK,
#             return_details=True)
#     all_ok &= _report("D_lambda", d["D_lambda"], 0.0)
#     all_ok &= _report("D_s", d["D_s"], 0.0)
#     all_ok &= _report("QNR", d["QNR"], 1.0)
#
#     # ==================================================================
#     # Test 2: 非平凡自洽（ms = fused，pan 为常数）
#     #   D_lambda = 0：Q(fused_i,fused_j) = Q(ms_i,ms_j)
#     #   D_s      = 0：pan = pan_lp = 常数 → Q(fused_c,pan) = Q(ms_c,pan_lp)
#     # 这是最有力的一条：使用随机内容验证 UIQI 函数在非平凡输入下正确
#     # ==================================================================
#     print("\n[Test 2] 非平凡自洽 (ms=fused, pan=常数)")
#     fused = torch.rand(B, C, H, W)
#     ms = fused.clone()
#     pan = torch.full((B, 1, H, W), 0.5)
#     d = QNR(fused, ms, pan, ratio=RATIO, block_size=BLOCK,
#             return_details=True)
#     all_ok &= _report("D_lambda", d["D_lambda"], 0.0)
#     all_ok &= _report("D_s", d["D_s"], 0.0)
#     all_ok &= _report("QNR", d["QNR"], 1.0)
#
#     # ==================================================================
#     # Test 3: 各波段完全相同 + pan = base
#     #   D_lambda = 0：各波段间 UIQI = 1，与原始 MS 一致
#     #   D_s      > 0：pan_lp ≠ pan，Q(base,pan) 与 Q(base,pan_lp) 不等
#     # 用于验证 D_lambda 与 D_s 相互独立
#     # ==================================================================
#     print("\n[Test 3] 各波段相同, pan=base（D_lambda=0, D_s>0）")
#     base = torch.rand(B, 1, H, W)
#     fused = base.repeat(1, C, 1, 1)
#     ms = fused.clone()
#     pan = base.clone()
#     d = QNR(fused, ms, pan, ratio=RATIO, block_size=BLOCK,
#             return_details=True)
#     all_ok &= _report("D_lambda", d["D_lambda"], 0.0)
#     ds_ok = d["D_s"] > 1e-4
#     print(f"  [{'PASS' if ds_ok else 'FAIL'}] D_s = {d['D_s']:.8f}  (>0)")
#     all_ok &= ds_ok
#     qnr_ok = d["QNR"] < 1.0 - 1e-6
#     print(f"  [{'PASS' if qnr_ok else 'FAIL'}] QNR = {d['QNR']:.8f}  (<1)")
#     all_ok &= qnr_ok
#
#     # ==================================================================
#     # Test 4: 退化一致性（Wald 协议自洽性，跑通 + 数值范围检查）
#     #   fused 作为"真值"，bicubic_down+up 得到 ms_up，再一起算 QNR
#     #   不追求最优值，只检查流程能跑通、结果在合理范围
#     # ==================================================================
#     print("\n[Test 4] 退化一致性（Wald）——流程跑通检查")
#     fused = torch.rand(B, C, H, W)
#     ms_lr = F.interpolate(fused, size=(H // RATIO, W // RATIO),
#                           mode="bicubic", align_corners=False)
#     ms_up = F.interpolate(ms_lr, size=(H, W),
#                           mode="bicubic", align_corners=False)
#     pan = fused.mean(dim=1, keepdim=True)
#     d = QNR(fused, ms_up, pan, ratio=RATIO, block_size=BLOCK,
#             return_details=True)
#     print(f"  D_lambda = {d['D_lambda']:.6f}")
#     print(f"  D_s      = {d['D_s']:.6f}")
#     print(f"  QNR      = {d['QNR']:.6f}")
#     range_ok = all(0.0 - TOL <= d[k] <= 1.0 + TOL
#                    for k in ("D_lambda", "D_s", "QNR"))
#     print(f"  [{'PASS' if range_ok else 'FAIL'}] 三个指标均在 [0,1]")
#     all_ok &= range_ok
#
#     # ==================================================================
#     # Test 5: reduction='none' 的返回形状与 dtype
#     # ==================================================================
#     print("\n[Test 5] reduction='none' 形状与 dtype")
#     fused = torch.rand(B, C, H, W)
#     ms = fused.clone()
#     pan = torch.full((B, 1, H, W), 0.5)
#     out = QNR(fused, ms, pan, ratio=RATIO, block_size=BLOCK,
#               reduction="none")
#     shape_ok = tuple(out.shape) == (B,)
#     print(f"  [{'PASS' if shape_ok else 'FAIL'}] shape={tuple(out.shape)}  "
#           f"期望 ({B},)")
#     all_ok &= shape_ok
#     dtype_ok = out.dtype == torch.float64
#     print(f"  [{'PASS' if dtype_ok else 'FAIL'}] dtype={out.dtype}  "
#           f"期望 torch.float64")
#     all_ok &= dtype_ok
#
#     # ==================================================================
#     # Test 6: C=1 应抛出 ValueError
#     # ==================================================================
#     print("\n[Test 6] C=1 应抛出 ValueError")
#     try:
#         fused = torch.rand(B, 1, H, W)
#         QNR(fused, fused.clone(), fused.clone(),
#             ratio=RATIO, block_size=BLOCK)
#         print("  [FAIL] 未抛出异常")
#         all_ok = False
#     except ValueError as e:
#         print(f"  [PASS] {type(e).__name__}: {e}")
#
#     # ==================================================================
#     # Test 7: H、W 不能整除 block_size 时应抛出 ValueError
#     # ==================================================================
#     print("\n[Test 7] 尺寸不整除 block_size 应抛出 ValueError")
#     try:
#         fused = torch.rand(B, C, 63, W)
#         pan = torch.full((B, 1, 63, W), 0.5)
#         QNR(fused, fused.clone(), pan, ratio=RATIO, block_size=BLOCK)
#         print("  [FAIL] 未抛出异常")
#         all_ok = False
#     except ValueError as e:
#         print(f"  [PASS] {type(e).__name__}: {e}")
#
#     # ==================================================================
#     # Test 8: NaN 输入应抛出 ValueError
#     # ==================================================================
#     print("\n[Test 8] 含 NaN 的输入应抛出 ValueError")
#     try:
#         fused = torch.rand(B, C, H, W)
#         fused[0, 0, 0, 0] = float("nan")
#         QNR(fused, fused.clone(), fused.mean(1, keepdim=True).expand(
#             B, 1, H, W).contiguous(), ratio=RATIO, block_size=BLOCK)
#         print("  [FAIL] 未抛出异常")
#         all_ok = False
#     except ValueError as e:
#         print(f"  [PASS] {type(e).__name__}: {e}")
#
#     # ==================================================================
#     print("\n" + "=" * 54)
#     print("全部测试通过 ✓" if all_ok else "存在失败测试 ✗")
#     print("=" * 54)

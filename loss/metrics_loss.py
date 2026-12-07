import torch
import torch.nn as nn
import piq
import torch.nn.functional as F
from utils.MSPF_metrics import _spectral, _spatial, _make_pan_lowpass


class VIFLoss(torch.nn.Module):
    def __init__(self, data_range=1.0):
        super().__init__()
        self.data_range = data_range

    def forward(self, fusion, img1, img2):
        if fusion.ndim != 4 or fusion.shape[1] not in (1,
                                                       3) or fusion.shape != img1.shape or fusion.shape != img2.shape:
            raise ValueError("VIFLoss 输入必须为三个相同形状的 [B,C,H,W]，C 为 1 或 3")

        fusion = torch.clamp(fusion, 0.0, 1.0)
        img1 = torch.clamp(img1, 0.0, 1.0)
        img2 = torch.clamp(img2, 0.0, 1.0)

        # 单通道扩展为三通道，适配 PIQ 的 VIF 实现
        if fusion.shape[1] == 1:
            fusion = fusion.expand(-1, 3, -1, -1)
            img1 = img1.expand(-1, 3, -1, -1)
            img2 = img2.expand(-1, 3, -1, -1)

        vif1 = piq.vif_p(fusion, img1, data_range=self.data_range)
        vif2 = piq.vif_p(fusion, img2, data_range=self.data_range)

        vif = 0.5 * (vif1 + vif2)
        return -vif


class SSIMLoss(nn.Module):
    def __init__(self, data_range=1.0, kernel_size=7):
        super().__init__()
        self.data_range = data_range
        self.kernel_size = kernel_size

    def forward(self, fusion, img1, img2):
        fusion = torch.clamp(fusion, 0.0, 1.0)
        img1 = torch.clamp(img1, 0.0, 1.0)
        img2 = torch.clamp(img2, 0.0, 1.0)

        ssim1 = piq.ssim(
            fusion,
            img1,
            data_range=self.data_range,
            kernel_size=self.kernel_size
        )

        ssim2 = piq.ssim(
            fusion,
            img2,
            data_range=self.data_range,
            kernel_size=self.kernel_size
        )

        loss = 1.0 - 0.5 * (ssim1 + ssim2)

        return loss


class MILoss(nn.Module):
    """
    Differentiable Mutual Information Loss.

    使用 256-bin 局部线性软直方图计算互信息，保留梯度传播。

    输入:
        fusion: [B, 3, H, W]
        img1:   [B, 3, H, W]
        img2:   [B, 3, H, W]

    输出:
        标量 Tensor

    损失:
        L_MI = -0.5 * (MI(img1, fusion) + MI(img2, fusion))

    参数:
        bins: 直方图 bin 数，默认 256
        eps: 数值稳定常数
        max_pixels: 最大采样像素数，None 表示使用全部像素
    """

    def __init__(self, bins=256, eps=1e-10, max_pixels=None):
        super().__init__()

        if not isinstance(bins, int) or bins < 2:
            raise ValueError("bins 必须是 >= 2 的整数")
        if eps <= 0:
            raise ValueError("eps 必须 > 0")
        if max_pixels is not None and (not isinstance(max_pixels, int) or max_pixels < 1):
            raise ValueError("max_pixels 必须是正整数或 None")

        self.bins = bins
        self.eps = float(eps)
        self.max_pixels = max_pixels

    def _linear_bins(self, values):
        """将像素线性分配到相邻两个 bin。"""

        position = values.clamp(0.0, 1.0) * (self.bins - 1)
        index_lo = position.floor().long()
        index_hi = (index_lo + 1).clamp(max=self.bins - 1)

        weight_hi = position - index_lo.to(position.dtype)
        weight_lo = 1.0 - weight_hi

        return index_lo, index_hi, weight_lo, weight_hi

    def soft_histogram(self, x):
        """计算可微软边缘直方图，输入 [B,N]，输出 [B,bins]。"""

        if x.ndim != 2 or x.shape[1] == 0:
            raise ValueError("输入必须为非空 [B,N]")

        x = x.float()
        lo, hi, wl, wh = self._linear_bins(x)

        hist = x.new_zeros(x.shape[0], self.bins)
        hist.scatter_add_(1, lo, wl)
        hist.scatter_add_(1, hi, wh)

        return hist / x.shape[1]

    def joint_histogram(self, x, y):
        """计算可微联合直方图，输入 [B,N]，输出 [B,bins,bins]。"""

        if x.ndim != 2 or y.shape != x.shape or x.shape[1] == 0:
            raise ValueError("joint_histogram 输入必须为相同的非空 [B,N]")

        x = x.float()
        y = y.float()

        xlo, xhi, xwl, xwh = self._linear_bins(x)
        ylo, yhi, ywl, ywh = self._linear_bins(y)

        hist = x.new_zeros(x.shape[0], self.bins * self.bins)

        # 每对像素最多向四个联合 bin 贡献权重
        hist.scatter_add_(1, xlo * self.bins + ylo, xwl * ywl)
        hist.scatter_add_(1, xlo * self.bins + yhi, xwl * ywh)
        hist.scatter_add_(1, xhi * self.bins + ylo, xwh * ywl)
        hist.scatter_add_(1, xhi * self.bins + yhi, xwh * ywh)

        pxy = hist.view(x.shape[0], self.bins, self.bins)

        return pxy / x.shape[1]

    def mutual_information(self, x, y):
        """计算互信息，输入 [B,N]，输出 [B]。"""

        pxy = self.joint_histogram(x, y)

        px = pxy.sum(dim=2, keepdim=True)
        py = pxy.sum(dim=1, keepdim=True)
        px_py = px * py

        mi = torch.xlogy(pxy, (pxy + self.eps) / (px_py + self.eps)).sum(dim=(1, 2))

        return mi

    def forward(self, fusion, img1, img2):
        if fusion.ndim != 4 or fusion.shape[1] not in (1,
                                                       3) or fusion.shape != img1.shape or fusion.shape != img2.shape:
            raise ValueError("MILoss 输入必须为三个相同形状的 [B,C,H,W]，C 为 1 或 3")

        if fusion.shape[1] == 3:
            # RGB -> Y，保留原三通道转换逻辑及 fusion 的梯度
            fusion_y = (0.299 * fusion[:, 0:1] + 0.587 * fusion[:, 1:2] + 0.114 * fusion[:, 2:3]).float().flatten(1)
            with torch.no_grad():
                img1_y = (0.299 * img1[:, 0:1] + 0.587 * img1[:, 1:2] + 0.114 * img1[:, 2:3]).float().flatten(1)
                img2_y = (0.299 * img2[:, 0:1] + 0.587 * img2[:, 1:2] + 0.114 * img2[:, 2:3]).float().flatten(1)
        else:
            # 单通道输入视为已提取的 Y，直接使用原有软直方图算法
            fusion_y = fusion.float().flatten(1)
            with torch.no_grad():
                img1_y = img1.float().flatten(1)
                img2_y = img2.float().flatten(1)

        # 可选像素采样，三幅图像使用相同位置
        if self.max_pixels is not None and fusion_y.shape[1] > self.max_pixels:
            indices = torch.randperm(fusion_y.shape[1], device=fusion_y.device)[:self.max_pixels]
            fusion_y = fusion_y[:, indices]
            img1_y = img1_y[:, indices]
            img2_y = img2_y[:, indices]

        # 计算双源互信息
        mi1 = self.mutual_information(img1_y, fusion_y)
        mi2 = self.mutual_information(img2_y, fusion_y)

        # 最大化 MI -> 最小化负 MI
        loss = -0.5 * (mi1 + mi2)

        return loss.mean()


class SFLoss(nn.Module):
    """
    Spatial Frequency Loss

    SF 越大越好，因此：
        L_SF = -SF

    output:
        [B, C, H, W]
    """

    def __init__(self, eps=1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, output):
        # Horizontal difference
        diff_h = torch.diff(output, dim=-1)

        # Vertical difference
        diff_v = torch.diff(output, dim=-2)

        # Horizontal frequency
        hf = torch.sqrt(
            torch.mean(diff_h ** 2, dim=(-2, -1)) + self.eps
        )

        # Vertical frequency
        vf = torch.sqrt(
            torch.mean(diff_v ** 2, dim=(-2, -1)) + self.eps
        )

        # Spatial frequency
        sf_per_channel = torch.sqrt(
            hf ** 2 + vf ** 2 + self.eps
        )

        # Average over channels
        sf_per_sample = torch.mean(
            sf_per_channel,
            dim=-1
        )

        # Average over batch
        sf = torch.mean(sf_per_sample)

        # SF 越大越好 → loss 越小
        loss = -sf

        return loss


class AGLoss(nn.Module):
    """
    Average Gradient Loss

    AG 越大越好，因此：
        L_AG = -AG

    输入:
        image: [B, C, H, W]
    """

    def __init__(self, eps=1e-8):
        super().__init__()
        self.eps = eps

    def forward(self, image):
        image = image.float()
        if image.ndim != 4 or min(image.shape[-2:]) < 2:
            raise ValueError("AGLoss 需要 [B,C,H,W]，且 H/W 至少为 2")
        gradient_h = image[..., 1:, :-1] - image[..., :-1, :-1]
        gradient_w = image[..., :-1, 1:] - image[..., :-1, :-1]
        return -torch.sqrt(gradient_h.square() + gradient_w.square() + self.eps).mean()


class QABFLoss(nn.Module):
    """
    Differentiable QABF Loss.

    与 metrics.py 中 q_abf() 的计算定义保持一致：
    逐通道计算梯度相似度，使用源图像梯度强度加权。

    输入:
        fusion: [B, C, H, W]
        A:      [B, C, H, W]
        B:      [B, C, H, W]

    输出:
        标量 Tensor

    损失:
        L_QABF = -QABF
    """

    def __init__(self, channels=3, eps=1e-8):
        super().__init__()

        if not isinstance(channels, int) or channels < 1:
            raise ValueError("channels 必须是正整数")
        if eps <= 0:
            raise ValueError("eps 必须 > 0")

        self.channels = channels
        self.eps = eps

        sobel_x = torch.tensor([
            [-1, 0, 1],
            [-2, 0, 2],
            [-1, 0, 1]
        ], dtype=torch.float32).view(1, 1, 3, 3)

        sobel_y = torch.tensor([
            [-1, -2, -1],
            [0, 0, 0],
            [1, 2, 1]
        ], dtype=torch.float32).view(1, 1, 3, 3)

        self.register_buffer("sobel_x", sobel_x.repeat(channels, 1, 1, 1))
        self.register_buffer("sobel_y", sobel_y.repeat(channels, 1, 1, 1))

    def compute_gradient(self, img):
        """计算 Sobel 梯度幅值，输入输出均为 [B,C,H,W]。"""

        channels = img.shape[1]
        sobel_x = self.sobel_x if channels == self.channels else self.sobel_x[:1].repeat(channels, 1, 1, 1)
        sobel_y = self.sobel_y if channels == self.channels else self.sobel_y[:1].repeat(channels, 1, 1, 1)
        grad_x = F.conv2d(img, sobel_x, padding=1, groups=channels)
        grad_y = F.conv2d(img, sobel_y, padding=1, groups=channels)

        gradient = torch.linalg.vector_norm(torch.stack((grad_x, grad_y), dim=-1), dim=-1)

        return gradient

    def forward(self, fusion, A, B):
        if fusion.ndim != 4 or fusion.shape != A.shape or fusion.shape != B.shape or fusion.shape[1] not in (1, 3):
            raise ValueError("QABFLoss 输入必须为相同形状的 [B,C,H,W]，C 为 1 或 3")

        # 保留融合图像的梯度
        grad_F = self.compute_gradient(fusion.float())

        # 源图像仅作为参考
        with torch.no_grad():
            grad_A = self.compute_gradient(A.detach().float())
            grad_B = self.compute_gradient(B.detach().float())

        # 逐通道计算梯度 L2 范数 [B,C]
        norm_F = torch.linalg.vector_norm(grad_F.flatten(2), dim=2)
        norm_A = torch.linalg.vector_norm(grad_A.flatten(2), dim=2)
        norm_B = torch.linalg.vector_norm(grad_B.flatten(2), dim=2)

        # 逐通道计算融合图像与两幅源图像的梯度相似度
        numerator_A = (grad_F * grad_A).sum(dim=(2, 3))
        numerator_B = (grad_F * grad_B).sum(dim=(2, 3))

        Q_A = numerator_A / (norm_F * norm_A + self.eps)
        Q_B = numerator_B / (norm_F * norm_B + self.eps)

        # 计算各源图像的通道梯度权重 [B,C]
        w_A = grad_A.sum(dim=(2, 3))
        w_B = grad_B.sum(dim=(2, 3))

        # 逐图像进行通道加权，得到 [B]
        Q_ABF = ((w_A * Q_A + w_B * Q_B).sum(dim=1) /
                 (w_A.sum(dim=1) + w_B.sum(dim=1) + self.eps))

        # 最大化 QABF -> 最小化负 QABF
        loss = -Q_ABF.mean()

        return loss


class _PansharpeningLossBase(nn.Module):
    """共用的输入检查、类型转换与 PAN 退化操作。"""

    def __init__(self, ratio=4, block_size=32, clip_q=True,
                 down_antialias=True, up_antialias=False, align_corners=False):
        super().__init__()
        if type(ratio) is not int or ratio < 2:
            raise ValueError("ratio 必须是 >=2 的整数")
        if type(block_size) is not int or block_size < 2:
            raise ValueError("block_size 必须是 >=2 的整数")
        self.ratio = ratio
        self.block_size = block_size
        self.clip_q = clip_q
        self.down_antialias = down_antialias
        self.up_antialias = up_antialias
        self.align_corners = align_corners

    def _prepare(self, fusion, img1, img2, need_pan):
        if not all(isinstance(t, torch.Tensor) and t.ndim == 4
                   for t in (fusion, img1, img2)):
            raise ValueError("所有输入必须为 [B,C,H,W] 的 torch.Tensor")
        if fusion.shape != img1.shape or fusion.shape[1] != 3:
            raise ValueError("fusion 和 img1 应具有相同的 [B,3,H,W] 尺寸")
        if img2.shape[0] != fusion.shape[0] or img2.shape[-2:] != fusion.shape[-2:]:
            raise ValueError("PAN 与融合图像的 batch 和空间尺寸必须一致")
        if img2.shape[1] not in (1, 3):
            raise ValueError("img2 必须是单通道 PAN 或复制为三通道的 PAN")
        if not (fusion.device == img1.device == img2.device):
            raise ValueError("fusion、img1 和 img2 必须在同一个设备上")

        h, w = fusion.shape[-2:]
        if h % self.block_size or w % self.block_size:
            raise ValueError("H 和 W 必须能被 block_size 整除")
        if need_pan and (h % self.ratio or w % self.ratio):
            raise ValueError("H 和 W 必须能被 ratio 整除")

        if img2.shape[1] == 3:
            pan = img2[:, :1]
            if not torch.allclose(img2.detach(), pan.detach().expand_as(img2),
                                  rtol=1e-5, atol=1e-6):
                raise ValueError("img2 的三个通道必须是同一幅灰度 PAN 的复制")
        else:
            pan = img2

        # fusion 不 detach，损失梯度必须通过 fusion 回传到 AWS。
        return {
            "fused": fusion.float(),
            "ms": img1.detach().float(),
            "pan": pan.detach().float(),
        }

    def _pan_lowpass(self, pan):
        # 参考 PAN 退化不需要计算梯度；保留 fusion 的梯度链路。
        with torch.no_grad():
            return _make_pan_lowpass(
                pan, self.ratio, self.down_antialias,
                self.up_antialias, self.align_corners,
            )


class DLambdaLoss(_PansharpeningLossBase):
    """D_lambda 光谱失真损失；越小越好，L_Dlambda = D_lambda。"""

    def __init__(self, block_size=32, p=1.0, clip_q=True):
        super().__init__(block_size=block_size, clip_q=clip_q)
        if p < 1:
            raise ValueError("p 必须 >= 1")
        self.p = float(p)

    def forward(self, fusion, img1, img2):
        data = self._prepare(fusion, img1, img2, need_pan=False)
        d_lambda = _spectral(data, self.block_size, self.p, self.clip_q)
        return d_lambda.mean()


class DsLoss(_PansharpeningLossBase):
    """D_s 空间失真损失；越小越好，L_Ds = D_s。"""

    def __init__(self, ratio=4, block_size=32, q=1.0, clip_q=True,
                 down_antialias=True, up_antialias=False, align_corners=False):
        super().__init__(ratio, block_size, clip_q,
                         down_antialias, up_antialias, align_corners)
        if q < 1:
            raise ValueError("q 必须 >= 1")
        self.q = float(q)

    def forward(self, fusion, img1, img2):
        data = self._prepare(fusion, img1, img2, need_pan=True)
        pan_lp = self._pan_lowpass(data["pan"])
        d_s = _spatial(data, pan_lp, self.block_size, self.q, self.clip_q)
        return d_s.mean()


class QNRLoss(_PansharpeningLossBase):
    """QNR 损失；QNR 越大越好，L_QNR = 1 - QNR。"""

    def __init__(self, ratio=4, block_size=32, p=1.0, q=1.0,
                 alpha=1.0, beta=1.0, clip_q=True,
                 down_antialias=True, up_antialias=False, align_corners=False):
        super().__init__(ratio, block_size, clip_q,
                         down_antialias, up_antialias, align_corners)
        if p < 1 or q < 1:
            raise ValueError("p 和 q 必须 >= 1")
        if alpha < 0 or beta < 0:
            raise ValueError("alpha 和 beta 必须 >= 0")
        self.p, self.q = float(p), float(q)
        self.alpha, self.beta = float(alpha), float(beta)

    def forward(self, fusion, img1, img2):
        data = self._prepare(fusion, img1, img2, need_pan=True)
        pan_lp = self._pan_lowpass(data["pan"])
        d_lambda = _spectral(data, self.block_size, self.p, self.clip_q)
        d_s = _spatial(data, pan_lp, self.block_size, self.q, self.clip_q)
        qnr = ((1.0 - d_lambda).pow(self.alpha) *
               (1.0 - d_s).pow(self.beta))
        return 1.0 - qnr.mean()

# if __name__ == "__main__":
#     import numpy as np
#     import metrics as eval_metrics
#     import MSPF_metrics as eval_ps
#
#     torch.manual_seed(42)
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     print(f"\n设备: {device} | PyTorch: {torch.__version__}")
#
#
#     def evaluate(name, fusion, a, b, ms, pan):
#         """调用项目原始评价函数，SF 统一转换为 Batch 平均。"""
#         with torch.no_grad():
#             if name == "VIF": return eval_metrics.VIF(fusion, a, b)
#             if name == "SSIM": return eval_metrics.ssim(fusion, a, b)
#             if name == "MI": return eval_metrics.MI(fusion, a, b)
#             if name == "SF": return eval_metrics.SF(fusion) / fusion.shape[0]
#             if name == "AG":
#                 return float(np.mean([eval_metrics.AG(fusion[i:i + 1]) for i in range(fusion.shape[0])]))
#             if name == "QABF":
#                 return float(np.mean([eval_metrics.q_abf(fusion[i:i + 1], a[i:i + 1], b[i:i + 1])
#                                       for i in range(fusion.shape[0])]))
#             if name == "D_lambda": return eval_ps.D_lambda(fusion, ms)
#             if name == "D_s": return eval_ps.D_s(fusion, ms, pan[:, :1])
#             if name == "QNR": return eval_ps.QNR(fusion, ms, pan[:, :1])
#         raise KeyError(name)
#
#
#     def run_one_batch(batch_size):
#         H = W = 64
#         a = torch.rand(batch_size, 3, H, W, device=device)
#         b = torch.rand(batch_size, 3, H, W, device=device)
#         pan = torch.rand(batch_size, 1, H, W, device=device).repeat(1, 3, 1, 1)
#
#         fusion_normal = (0.55 * a + 0.45 * b).detach().requires_grad_(True)
#         fusion_ps = (0.70 * a + 0.30 * pan).detach().requires_grad_(True)
#
#         # 九项损失及其输入，PAN 已复制为 RGB 三通道
#         cases = [
#             ("VIF", VIFLoss().to(device), fusion_normal, (a, b)),
#             ("SSIM", SSIMLoss().to(device), fusion_normal, (a, b)),
#             ("MI", MILoss(bins=256, max_pixels=None).to(device), fusion_normal, (a, b)),
#             ("SF", SFLoss().to(device), fusion_normal, ()),
#             ("AG", AGLoss().to(device), fusion_normal, ()),
#             ("QABF", QABFLoss().to(device), fusion_normal, (a, b)),
#             ("D_lambda", DLambdaLoss().to(device), fusion_ps, (a, pan)),
#             ("D_s", DsLoss().to(device), fusion_ps, (a, pan)),
#             ("QNR", QNRLoss().to(device), fusion_ps, (a, pan)),
#         ]
#
#         exact = {"VIF", "SF", "AG", "QABF", "D_lambda", "D_s", "QNR"}
#         atol = {"VIF": 1e-5, "SF": 1e-4, "AG": 1e-4, "QABF": 1e-5,
#                 "D_lambda": 1e-4, "D_s": 1e-4, "QNR": 1e-4}
#         directions = {"VIF": 1, "SSIM": 1, "MI": 1, "SF": 1, "AG": 1,
#                       "QABF": 1, "D_lambda": -1, "D_s": -1, "QNR": 1}
#
#         print(f'\n{"=" * 86}\nB={batch_size}, C=3, H=W={H}\n{"=" * 86}')
#
#         for name, fn, fusion, src in cases:
#             # 1. 前向传播
#             loss = fn(fusion, *src)
#             assert loss.ndim == 0 and torch.isfinite(loss), f"{name}: 损失不是有限标量"
#
#             # 2. 梯度传播
#             grad, = torch.autograd.grad(loss, fusion)
#             assert torch.isfinite(grad).all(), f"{name}: 梯度出现 NaN/Inf"
#             assert grad.abs().max() > 0, f"{name}: 梯度全为零"
#
#             # 3. 与评价指标进行数值对照
#             before = evaluate(name, fusion.detach(), a, b, a, pan)
#             mapped = (2 * (1 - loss.item()) if name == "SSIM" else
#                       -2 * loss.item() if name in ("VIF", "MI") else
#                       1 - loss.item() if name == "QNR" else
#                       loss.item() if name in ("D_lambda", "D_s") else -loss.item())
#
#             error = abs(mapped - before)
#             if name in exact:
#                 assert error < atol[name], f"{name}: 与评价指标不一致，误差={error:.3e}"
#
#             # SSIM 的损失基于 PIQ，评价基于 skimage，单独检查 PIQ 公式
#             if name == "SSIM":
#                 with torch.no_grad():
#                     piq_score = (piq.ssim(fusion, a, data_range=1.0, kernel_size=7) +
#                                  piq.ssim(fusion, b, data_range=1.0, kernel_size=7)).item()
#                 assert abs(mapped - piq_score) < 1e-5, "SSIM: 损失与 PIQ 定义不一致"
#
#             # 4. Batch 损失应等于逐张损失的平均
#             if batch_size > 1:
#                 individual = [fn(fusion[i:i + 1], *(x[i:i + 1] for x in src)).item()
#                               for i in range(batch_size)]
#                 batch_error = abs(loss.item() - float(np.mean(individual)))
#                 assert batch_error < 1e-4, f"{name}: Batch 平均结果不一致"
#             else:
#                 batch_error = 0.0
#
#             # 5. 模拟梯度下降：逐步缩小学习步长，检查损失与评价方向
#             grad_scaled = grad.detach() / grad.detach().abs().max().clamp_min(1e-12)
#             after = before
#             new_loss = loss.item()
#             updated = False
#
#             with torch.no_grad():
#                 for step_size in (2e-3, 5e-4, 1e-4, 2e-5):
#                     candidate = (fusion.detach() - step_size * grad_scaled).clamp(0.0, 1.0)
#                     candidate_loss = fn(candidate, *src).item()
#
#                     if candidate_loss < loss.item() - 1e-8:
#                         after = evaluate(name, candidate, a, b, a, pan)
#                         new_loss = candidate_loss
#                         updated = True
#                         break
#
#             if not updated:
#                 print(f"[注意] {name}: 当前步长下未找到下降更新，建议检查梯度尺度")
#
#             direction_gain = directions[name] * (after - before)
#             relation = "数值一致" if name in exact else "可微代理，数值允许不同"
#
#             print(f"{name:9s} loss={loss.item():+10.6f}  eval={before:9.6f}  "
#                   f"map_diff={error:.2e}  grad_max={grad.abs().max().item():.2e}")
#             print(f"           batch_diff={batch_error:.2e}  loss_after={new_loss:+.6f}  "
#                   f"eval_change={after - before:+.3e}  expected_gain={direction_gain:+.3e}  {relation}")
#
#             if updated and direction_gain < -1e-5:
#                 print(f"           [提示] {name}: 损失下降但评价指标未同向改善，请检查代理差异或步长")
#
#         # 6. 单独检查评价函数是否正确支持 B>1
#         if batch_size > 1:
#             ag_direct = eval_metrics.AG(fusion_normal.detach())
#             ag_separate = evaluate("AG", fusion_normal.detach(), a, b, a, pan)
#             print(f"AG 评价 Batch 一致性误差: {abs(ag_direct - ag_separate):.3e}")
#
#             if abs(ag_direct - ag_separate) >= 1e-5:
#                 print("[提示] metrics.py 的 AG 可能仍是未修复的 Batch 版本")
#
#             qabf_direct = eval_metrics.q_abf(fusion_normal.detach(), a, b)
#             qabf_separate = evaluate("QABF", fusion_normal.detach(), a, b, a, pan)
#             print(f"QABF 评价 Batch 一致性误差: {abs(qabf_direct - qabf_separate):.3e}")
#
#             if abs(qabf_direct - qabf_separate) >= 1e-5:
#                 print("[提示] metrics.py 的 q_abf 可能仍是未修复的 Batch 版本")
#
#
#     for batch_size in (1, 2):
#         run_one_batch(batch_size)
#
#     print("\n全部测试执行完成。")
#     print("硬性断言通过：表示接口、梯度和可严格比较的指标数值检查通过。")
#     print("MI 与 skimage-SSIM 属于近似一致，需结合评价变化趋势进一步分析。")

import torch
import torch.nn as nn
import torch.nn.functional as F
from math import exp
import numpy as np
from scipy import stats as st


class UniColorLoss(nn.Module):
    def __init__(self, cos_weight=1.0, chroma_weight=0.2, eps=1e-8):
        super().__init__()
        self.cos_weight = cos_weight
        self.chroma_weight = chroma_weight
        self.eps = eps

    def rgb_to_ycbcr(self, x):
        matrix = torch.tensor(
            [[0.299, 0.587, 0.114],
             [-0.168736, -0.331264, 0.5],
             [0.5, -0.418688, -0.081312]],
            device=x.device, dtype=x.dtype
        )
        offset = torch.tensor([0.0, 0.5, 0.5], device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
        B, C, H, W = x.shape
        x_flat = x.permute(0, 2, 3, 1).reshape(-1, 3)
        ycbcr_flat = torch.matmul(x_flat, matrix.T) + offset.view(1, 3)
        ycbcr = ycbcr_flat.reshape(B, H, W, 3).permute(0, 3, 1, 2)
        return ycbcr

    def forward(self, fused, color_ref):
        """
        fused: (B,3,H,W) 融合图像
        color_ref: (B,3,H,W) 提供色彩参考的图像（如可见光、多光谱RGB）
        """
        # # 组件1：余弦相似度损失（对亮度鲁棒）
        # cos_sim = F.cosine_similarity(fused, color_ref, dim=1, eps=self.eps)
        # L_cos = (1 - cos_sim).mean()

        # 组件2：色度通道损失（解耦亮度）
        fused_ycbcr = self.rgb_to_ycbcr(fused)
        ref_ycbcr = self.rgb_to_ycbcr(color_ref)
        L_chroma = F.l1_loss(fused_ycbcr[:, 1:, :, :], ref_ycbcr[:, 1:, :, :])

        return L_chroma


class SSIMLoss_NoBrightness(nn.Module):
    def __init__(self, window_size=11, size_average=True, use_contrast=True):
        super().__init__()
        self.window_size = window_size
        self.size_average = size_average
        self.use_contrast = use_contrast
        self.channel = 0
        self.cached_win_size = -1
        self.window = None
        self.eps = 1e-8

    @staticmethod
    def gaussian(window_size, sigma):
        gauss = torch.Tensor([exp(-(x - window_size // 2) ** 2 / (2 * sigma ** 2)) for x in range(window_size)])
        return gauss / gauss.sum()

    def create_window(self, window_size, channel):
        _1D_window = self.gaussian(window_size, 1.5).unsqueeze(1)
        _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
        return _2D_window.expand(channel, 1, window_size, window_size).contiguous()

    def _ssim(self, img1, img2, window, window_size, channel, size_average=True):
        mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
        mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)

        sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1.pow(2)
        sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2.pow(2)
        sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1 * mu2

        sigma1_sq = torch.clamp(sigma1_sq, min=0.)
        sigma2_sq = torch.clamp(sigma2_sq, min=0.)
        sigma1 = torch.sqrt(sigma1_sq + self.eps)
        sigma2 = torch.sqrt(sigma2_sq + self.eps)

        C2 = 0.03 ** 2
        C3 = C2 / 2
        contrast_map = (2 * sigma1 * sigma2 + C2) / (sigma1_sq + sigma2_sq + C2)
        structure_map = (sigma12 + C3) / (sigma1 * sigma2 + C3)

        ssim_map = contrast_map * structure_map if self.use_contrast else structure_map
        return ssim_map.mean() if size_average else ssim_map.mean((1, 2, 3))

    def forward(self, input, target):
        _, channel, _, _ = input.shape
        if self.window is None or channel != self.channel or self.window_size != self.cached_win_size:
            self.window = self.create_window(self.window_size, channel).to(input.device).type_as(input)
            self.channel = channel
            self.cached_win_size = self.window_size
        return 1 - self._ssim(input, target, self.window, self.window_size, channel, self.size_average)


class SSIMLoss(torch.nn.Module):
    def __init__(self, window_size=11, size_average=True):
        super(SSIMLoss, self).__init__()
        self.window_size = window_size
        self.size_average = size_average
        self.channel = 1
        self.window = None

    @staticmethod
    def gaussian(window_size, sigma):
        gauss = torch.Tensor([exp(-(x - window_size // 2) ** 2 / float(2 * sigma ** 2)) for x in range(window_size)])
        return gauss / gauss.sum()

    def create_window(self, window_size, channel):
        _1D_window = self.gaussian(window_size, 1.5).unsqueeze(1)
        _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
        window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
        return window

    @staticmethod
    def _ssim(input, target, window, window_size, channel, size_average=True):
        mu1 = F.conv2d(input, window, padding=window_size // 2, groups=channel)
        mu2 = F.conv2d(target, window, padding=window_size // 2, groups=channel)

        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1 * mu2

        sigma1_sq = F.conv2d(input * input, window, padding=window_size // 2, groups=channel) - mu1_sq
        sigma2_sq = F.conv2d(target * target, window, padding=window_size // 2, groups=channel) - mu2_sq
        sigma12 = F.conv2d(input * target, window, padding=window_size // 2, groups=channel) - mu1_mu2

        C1 = 0.01 ** 2
        C2 = 0.03 ** 2

        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))

        if size_average:
            return ssim_map.mean()
        else:
            return ssim_map.mean(1).mean(1).mean(1)

    def RGBYCrCb(self, rgb_image: torch.Tensor) -> torch.Tensor:
        if rgb_image.size(1) != 3:
            raise ValueError("输入张量的通道数必须为 3（RGB 图像）")

        transform_matrix = torch.tensor([
            [0.299, 0.587, 0.114],
            [-0.168736, -0.331264, 0.5],
            [0.5, -0.418688, -0.081312]
        ], dtype=rgb_image.dtype, device=rgb_image.device)

        rgb_image = rgb_image.permute(0, 2, 3, 1)

        y = torch.tensordot(rgb_image, transform_matrix[0], dims=([-1], [0]))

        y = y.unsqueeze(1)

        return y

    def forward(self, input, target):
        # input, target = self.RGBYCrCb(input), self.RGBYCrCb(target)
        (_, channel, _, _) = input.size()

        if self.window is None or channel != self.channel:
            self.window = self.create_window(self.window_size, channel)
            self.window = self.window.to(input.device).type_as(input)
            self.channel = channel

        return 1 - self._ssim(input, target, self.window, self.window_size, channel, self.size_average)


class GradientLossSC(nn.Module):
    def __init__(self, if_th, threshold, gamma, operator='sobel'):
        super(GradientLossSC, self).__init__()
        self.if_th = if_th
        self.threshold = threshold
        self.gamma = gamma

        self.kernels = {
            'laplacian': torch.tensor([[0, 1, 0],
                                       [1, -4, 1],
                                       [0, 1, 0]], dtype=torch.float32).unsqueeze(0).unsqueeze(0).cuda(),
            'sobel_x': torch.tensor([[-1, 0, 1],
                                     [-2, 0, 2],
                                     [-1, 0, 1]], dtype=torch.float32).unsqueeze(0).unsqueeze(0).cuda(),
            'sobel_y': torch.tensor([[1, 2, 1],
                                     [0, 0, 0],
                                     [-1, -2, -1]], dtype=torch.float32).unsqueeze(0).unsqueeze(0).cuda(),
            'prewitt_x': torch.tensor([[-1, 0, 1],
                                       [-1, 0, 1],
                                       [-1, 0, 1]], dtype=torch.float32).unsqueeze(0).unsqueeze(0).cuda(),
            'prewitt_y': torch.tensor([[1, 1, 1],
                                       [0, 0, 0],
                                       [-1, -1, -1]], dtype=torch.float32).unsqueeze(0).unsqueeze(0).cuda()
        }

        self.operator = operator

    def RGBYCrCb(self, rgb_image: torch.Tensor) -> torch.Tensor:
        if rgb_image.size(1) != 3:
            raise ValueError("输入张量的通道数必须为 3（RGB 图像）")

        transform_matrix = torch.tensor([
            [0.299, 0.587, 0.114],
            [-0.168736, -0.331264, 0.5],
            [0.5, -0.418688, -0.081312]
        ], dtype=rgb_image.dtype, device=rgb_image.device)

        rgb_image = rgb_image.permute(0, 2, 3, 1)

        y = torch.tensordot(rgb_image, transform_matrix[0], dims=([-1], [0]))

        y = y.unsqueeze(1)

        return y

    def forward(self, pred, vi, ir):
        pred, vi, ir = self.RGBYCrCb(pred), self.RGBYCrCb(vi), self.RGBYCrCb(ir)
        if self.operator == 'sobel':
            gradient_pred_x = F.conv2d(pred, self.kernels['sobel_x'], padding=1, groups=1)
            gradient_pred_y = F.conv2d(pred, self.kernels['sobel_y'], padding=1, groups=1)
            gradient_vi_x = F.conv2d(vi, self.kernels['sobel_x'], padding=1, groups=1)
            gradient_vi_y = F.conv2d(vi, self.kernels['sobel_y'], padding=1, groups=1)
            gradient_ir_x = F.conv2d(ir, self.kernels['sobel_x'], padding=1, groups=1)
            gradient_ir_y = F.conv2d(ir, self.kernels['sobel_y'], padding=1, groups=1)

            gradient_pred = torch.sqrt(gradient_pred_x ** 2 + gradient_pred_y ** 2 + 1e-10)
            gradient_vi = torch.sqrt(gradient_vi_x ** 2 + gradient_vi_y ** 2 + 1e-10)
            gradient_ir = torch.sqrt(gradient_ir_x ** 2 + gradient_ir_y ** 2 + 1e-10)

        elif self.operator == 'prewitt':
            gradient_pred_x = F.conv2d(pred, self.kernels['prewitt_x'], padding=1, groups=1)
            gradient_pred_y = F.conv2d(pred, self.kernels['prewitt_y'], padding=1, groups=1)
            gradient_vi_x = F.conv2d(vi, self.kernels['prewitt_x'], padding=1, groups=1)
            gradient_vi_y = F.conv2d(vi, self.kernels['prewitt_y'], padding=1, groups=1)
            gradient_ir_x = F.conv2d(ir, self.kernels['prewitt_x'], padding=1, groups=1)
            gradient_ir_y = F.conv2d(ir, self.kernels['prewitt_y'], padding=1, groups=1)

            gradient_pred = torch.sqrt(gradient_pred_x ** 2 + gradient_pred_y ** 2 + 1e-10)
            gradient_vi = torch.sqrt(gradient_vi_x ** 2 + gradient_vi_y ** 2 + 1e-10)
            gradient_ir = torch.sqrt(gradient_ir_x ** 2 + gradient_ir_y ** 2 + 1e-10)

        else:
            gradient_pred = F.conv2d(pred, self.kernels['laplacian'], padding=1, groups=1)
            gradient_vi = F.conv2d(vi, self.kernels['laplacian'], padding=1, groups=1)
            gradient_ir = F.conv2d(ir, self.kernels['laplacian'], padding=1, groups=1)

        gradient_pred = torch.abs(gradient_pred)
        gradient_vi = torch.abs(gradient_vi)
        gradient_ir = torch.abs(gradient_ir)

        # gradient_pred = (gradient_pred - gradient_pred.min()) / (
        #         gradient_pred.max() - gradient_pred.min() + 1e-10)
        # gradient_vi = (gradient_vi - gradient_vi.min()) / (
        #         gradient_vi.max() - gradient_vi.min() + 1e-10)
        # gradient_ir = (gradient_ir - gradient_ir.min()) / (
        #         gradient_ir.max() - gradient_ir.min() + 1e-10)

        if self.if_th == 'yes':
            gradient_pred_thresh = gradient_pred.clone()
            gradient_vi_thresh = gradient_vi.clone()
            gradient_ir_thresh = gradient_ir.clone()

            gradient_pred_thresh[gradient_pred_thresh < self.threshold] = 0
            gradient_vi_thresh[gradient_vi_thresh < self.threshold] = 0
            gradient_ir_thresh[gradient_ir_thresh < self.threshold] = 0

            gradient_pred = self.gamma_correction(gradient_pred_thresh, self.gamma)
            gradient_vi = self.gamma_correction(gradient_vi_thresh, self.gamma)
            gradient_ir = self.gamma_correction(gradient_ir_thresh, self.gamma)
        else:
            gradient_pred = self.gamma_correction(gradient_pred, self.gamma)
            gradient_vi = self.gamma_correction(gradient_vi, self.gamma)
            gradient_ir = self.gamma_correction(gradient_ir, self.gamma)

        loss = F.l1_loss(gradient_pred, torch.maximum(gradient_vi, gradient_ir))

        return loss

    @staticmethod
    def gamma_correction(image, gamma):
        return torch.pow(image + 1e-10, gamma)


class GradientLoss_Sharpen(nn.Module):
    def __init__(self, if_th, threshold, gamma, sharpen_strength=2.0, pad_mode='reflect', operator='sobel',
                 sharpen_kernlen=5, sharpen_nsig=1.0):
        super(GradientLoss_Sharpen, self).__init__()
        self.if_th = if_th
        self.threshold = threshold
        self.gamma = gamma
        self.sharpen_strength = sharpen_strength
        self.pad_mode = pad_mode
        self.operator = operator

        self.sharpen_kernlen = sharpen_kernlen
        self.sharpen_nsig = sharpen_nsig

        self.kernels = {
            'laplacian': torch.tensor([[0, 1, 0],
                                       [1, -4, 1],
                                       [0, 1, 0]], dtype=torch.float32).unsqueeze(0).unsqueeze(0).repeat(3, 1, 1,
                                                                                                         1).cuda(),
            'sobel_x': torch.tensor([[-1, 0, 1],
                                     [-2, 0, 2],
                                     [-1, 0, 1]], dtype=torch.float32).unsqueeze(0).unsqueeze(0).repeat(3, 1, 1,
                                                                                                        1).cuda(),
            'sobel_y': torch.tensor([[1, 2, 1],
                                     [0, 0, 0],
                                     [-1, -2, -1]], dtype=torch.float32).unsqueeze(0).unsqueeze(0).repeat(3, 1, 1,
                                                                                                          1).cuda(),
            'prewitt_x': torch.tensor([[-1, 0, 1],
                                       [-1, 0, 1],
                                       [-1, 0, 1]], dtype=torch.float32).unsqueeze(0).unsqueeze(0).repeat(3, 1, 1,
                                                                                                          1).cuda(),
            'prewitt_y': torch.tensor([[1, 1, 1],
                                       [0, 0, 0],
                                       [-1, -1, -1]], dtype=torch.float32).unsqueeze(0).unsqueeze(0).repeat(3, 1, 1,
                                                                                                            1).cuda()
        }

    def gauss_kernel(self, x, kernlen=None, nsig=None):
        if kernlen is None:
            kernlen = self.sharpen_kernlen
        if nsig is None:
            nsig = self.sharpen_nsig

        if not isinstance(x, torch.Tensor):
            raise ValueError("Input x must be a PyTorch tensor.")

        device = x.device
        channels = x.shape[1]

        interval = (2 * nsig + 1.) / kernlen
        x_vals = np.linspace(-nsig - interval / 2., nsig + interval / 2., kernlen + 1)
        kern1d = np.diff(st.norm.cdf(x_vals))

        kernel_raw = np.sqrt(np.outer(kern1d, kern1d))
        kernel = kernel_raw / kernel_raw.sum()

        out_filter = torch.tensor(kernel, dtype=torch.float32, device=device)
        out_filter = out_filter.reshape((1, 1, kernlen, kernlen))
        out_filter = out_filter.repeat(channels, 1, 1, 1)

        pad_size = kernlen // 2
        x_pad = F.pad(x, pad=(pad_size, pad_size, pad_size, pad_size), mode=self.pad_mode)
        return F.conv2d(x_pad, out_filter, stride=1, padding=0, groups=channels)

    def enhance_sharpen(self, image_tensor):
        blurred = self.gauss_kernel(image_tensor)
        enhanced = image_tensor + (image_tensor - blurred) * self.sharpen_strength
        enhanced = torch.clamp(enhanced, 0.0, 1.0)
        return enhanced

    # def gauss_kernel(self, x, kernlen=None, nsig=None):
    #     if kernlen is None:
    #         kernlen = self.sharpen_kernlen
    #     if nsig is None:
    #         nsig = self.sharpen_nsig
    #     if not isinstance(x, torch.Tensor):
    #         raise ValueError("Input x must be a PyTorch tensor.")
    #     device = x.device
    #     channels = x.shape[1]
    #
    #     interval = (2 * nsig + 1.) / kernlen
    #     x_vals = np.linspace(-nsig - interval / 2., nsig + interval / 2., kernlen + 1)
    #     kern1d = np.diff(st.norm.cdf(x_vals))
    #     kernel_raw = np.sqrt(np.outer(kern1d, kern1d))
    #     kernel = kernel_raw / kernel_raw.sum()
    #
    #     out_filter = torch.tensor(kernel, dtype=torch.float32, device=device)
    #     out_filter = out_filter.reshape((1, 1, kernlen, kernlen))
    #     out_filter = out_filter.repeat(channels, 1, 1, 1)
    #
    #     return F.conv2d(x, out_filter, stride=1, padding=0, groups=channels)
    #
    # def enhance_sharpen(self, image_tensor):
    #     blurred = self.gauss_kernel(image_tensor)
    #     pad_size = self.sharpen_kernlen // 2
    #
    #     cropped_img = image_tensor[:, :, pad_size:-pad_size, pad_size:-pad_size]
    #
    #     enhanced = cropped_img + (cropped_img - blurred) * self.sharpen_strength
    #     enhanced = torch.clamp(enhanced, 0.0, 1.0)
    #     return enhanced

    def forward(self, pred, vi, ir):
        vi = self.enhance_sharpen(vi)
        ir = self.enhance_sharpen(ir)

        # pad_size = self.sharpen_kernlen // 2
        # pred = pred[:, :, pad_size:-pad_size, pad_size:-pad_size]

        if self.operator == 'sobel':
            gradient_pred_x = F.conv2d(pred, self.kernels['sobel_x'], padding=1, groups=3)
            gradient_pred_y = F.conv2d(pred, self.kernels['sobel_y'], padding=1, groups=3)
            gradient_vi_x = F.conv2d(vi, self.kernels['sobel_x'], padding=1, groups=3)
            gradient_vi_y = F.conv2d(vi, self.kernels['sobel_y'], padding=1, groups=3)
            gradient_ir_x = F.conv2d(ir, self.kernels['sobel_x'], padding=1, groups=3)
            gradient_ir_y = F.conv2d(ir, self.kernels['sobel_y'], padding=1, groups=3)

            gradient_pred = torch.sqrt(gradient_pred_x ** 2 + gradient_pred_y ** 2 + 1e-10)
            gradient_vi = torch.sqrt(gradient_vi_x ** 2 + gradient_vi_y ** 2 + 1e-10)
            gradient_ir = torch.sqrt(gradient_ir_x ** 2 + gradient_ir_y ** 2 + 1e-10)

        elif self.operator == 'prewitt':
            gradient_pred_x = F.conv2d(pred, self.kernels['prewitt_x'], padding=1, groups=3)
            gradient_pred_y = F.conv2d(pred, self.kernels['prewitt_y'], padding=1, groups=3)
            gradient_vi_x = F.conv2d(vi, self.kernels['prewitt_x'], padding=1, groups=3)
            gradient_vi_y = F.conv2d(vi, self.kernels['prewitt_y'], padding=1, groups=3)
            gradient_ir_x = F.conv2d(ir, self.kernels['prewitt_x'], padding=1, groups=3)
            gradient_ir_y = F.conv2d(ir, self.kernels['prewitt_y'], padding=1, groups=3)

            gradient_pred = torch.sqrt(gradient_pred_x ** 2 + gradient_pred_y ** 2 + 1e-10)
            gradient_vi = torch.sqrt(gradient_vi_x ** 2 + gradient_vi_y ** 2 + 1e-10)
            gradient_ir = torch.sqrt(gradient_ir_x ** 2 + gradient_ir_y ** 2 + 1e-10)

        else:
            gradient_pred = F.conv2d(pred, self.kernels['laplacian'], padding=1, groups=3)
            gradient_vi = F.conv2d(vi, self.kernels['laplacian'], padding=1, groups=3)
            gradient_ir = F.conv2d(ir, self.kernels['laplacian'], padding=1, groups=3)

        gradient_pred = torch.abs(gradient_pred)
        gradient_vi = torch.abs(gradient_vi)
        gradient_ir = torch.abs(gradient_ir)

        # if self.if_th == 'yes':
        #     gradient_pred_thresh = gradient_pred.clone()
        #     gradient_vi_thresh = gradient_vi.clone()
        #     gradient_ir_thresh = gradient_ir.clone()
        #
        #     gradient_pred_thresh[gradient_pred_thresh < self.threshold] = 0
        #     gradient_vi_thresh[gradient_vi_thresh < self.threshold] = 0
        #     gradient_ir_thresh[gradient_ir_thresh < self.threshold] = 0
        #
        #     gradient_pred = self.gamma_correction(gradient_pred_thresh, self.gamma)
        #     gradient_vi = self.gamma_correction(gradient_vi_thresh, self.gamma)
        #     gradient_ir = self.gamma_correction(gradient_ir_thresh, self.gamma)
        # else:
        #     gradient_pred = self.gamma_correction(gradient_pred, self.gamma)
        #     gradient_vi = self.gamma_correction(gradient_vi, self.gamma)
        #     gradient_ir = self.gamma_correction(gradient_ir, self.gamma)

        loss = F.l1_loss(gradient_pred, torch.maximum(gradient_vi, gradient_ir))
        # loss = 0.5 * F.mse_loss(pred, vi) + 0.5 * F.mse_loss(pred, ir)

        return loss

    @staticmethod
    def gamma_correction(image, gamma):
        return torch.pow(image + 1e-10, gamma)


class GradientLoss(nn.Module):
    def __init__(self, if_th, threshold, gamma, operator='sobel'):
        super(GradientLoss, self).__init__()
        self.if_th = if_th
        self.threshold = threshold
        self.gamma = gamma

        self.kernels = {
            'laplacian': torch.tensor([[0, 1, 0],
                                       [1, -4, 1],
                                       [0, 1, 0]], dtype=torch.float32).unsqueeze(0).unsqueeze(0).repeat(3, 1, 1,
                                                                                                         1).cuda(),
            'sobel_x': torch.tensor([[-1, 0, 1],
                                     [-2, 0, 2],
                                     [-1, 0, 1]], dtype=torch.float32).unsqueeze(0).unsqueeze(0).repeat(3, 1, 1,
                                                                                                        1).cuda(),
            'sobel_y': torch.tensor([[1, 2, 1],
                                     [0, 0, 0],
                                     [-1, -2, -1]], dtype=torch.float32).unsqueeze(0).unsqueeze(0).repeat(3, 1, 1,
                                                                                                          1).cuda(),
            'prewitt_x': torch.tensor([[-1, 0, 1],
                                       [-1, 0, 1],
                                       [-1, 0, 1]], dtype=torch.float32).unsqueeze(0).unsqueeze(0).repeat(3, 1, 1,
                                                                                                          1).cuda(),
            'prewitt_y': torch.tensor([[1, 1, 1],
                                       [0, 0, 0],
                                       [-1, -1, -1]], dtype=torch.float32).unsqueeze(0).unsqueeze(0).repeat(3, 1, 1,
                                                                                                            1).cuda()
        }

        self.operator = operator

    def forward(self, pred, vi, ir):
        # pred_pad = F.pad(pred, (1, 1, 1, 1), mode='reflect')
        # vi_pad = F.pad(vi, (1, 1, 1, 1), mode='reflect')
        # ir_pad = F.pad(ir, (1, 1, 1, 1), mode='reflect')

        if self.operator == 'sobel':
            gradient_pred_x = F.conv2d(pred, self.kernels['sobel_x'], padding=0, groups=3)
            gradient_pred_y = F.conv2d(pred, self.kernels['sobel_y'], padding=0, groups=3)
            gradient_vi_x = F.conv2d(vi, self.kernels['sobel_x'], padding=0, groups=3)
            gradient_vi_y = F.conv2d(vi, self.kernels['sobel_y'], padding=0, groups=3)
            gradient_ir_x = F.conv2d(ir, self.kernels['sobel_x'], padding=0, groups=3)
            gradient_ir_y = F.conv2d(ir, self.kernels['sobel_y'], padding=0, groups=3)

            gradient_pred = torch.sqrt(gradient_pred_x ** 2 + gradient_pred_y ** 2 + 1e-10)
            gradient_vi = torch.sqrt(gradient_vi_x ** 2 + gradient_vi_y ** 2 + 1e-10)
            gradient_ir = torch.sqrt(gradient_ir_x ** 2 + gradient_ir_y ** 2 + 1e-10)

        elif self.operator == 'prewitt':
            gradient_pred_x = F.conv2d(pred, self.kernels['prewitt_x'], padding=0, groups=3)
            gradient_pred_y = F.conv2d(pred, self.kernels['prewitt_y'], padding=0, groups=3)
            gradient_vi_x = F.conv2d(vi, self.kernels['prewitt_x'], padding=0, groups=3)
            gradient_vi_y = F.conv2d(vi, self.kernels['prewitt_y'], padding=0, groups=3)
            gradient_ir_x = F.conv2d(ir, self.kernels['prewitt_x'], padding=0, groups=3)
            gradient_ir_y = F.conv2d(ir, self.kernels['prewitt_y'], padding=0, groups=3)

            gradient_pred = torch.sqrt(gradient_pred_x ** 2 + gradient_pred_y ** 2 + 1e-10)
            gradient_vi = torch.sqrt(gradient_vi_x ** 2 + gradient_vi_y ** 2 + 1e-10)
            gradient_ir = torch.sqrt(gradient_ir_x ** 2 + gradient_ir_y ** 2 + 1e-10)

        else:
            gradient_pred = F.conv2d(pred, self.kernels['laplacian'], padding=0, groups=3)
            gradient_vi = F.conv2d(vi, self.kernels['laplacian'], padding=0, groups=3)
            gradient_ir = F.conv2d(ir, self.kernels['laplacian'], padding=0, groups=3)

        gradient_pred = torch.abs(gradient_pred)
        gradient_vi = torch.abs(gradient_vi)
        gradient_ir = torch.abs(gradient_ir)

        # gradient_pred = (gradient_pred - gradient_pred.min()) / (
        #         gradient_pred.max() - gradient_pred.min() + 1e-10)
        # gradient_vi = (gradient_vi - gradient_vi.min()) / (
        #         gradient_vi.max() - gradient_vi.min() + 1e-10)
        # gradient_ir = (gradient_ir - gradient_ir.min()) / (
        #         gradient_ir.max() - gradient_ir.min() + 1e-10)

        if self.if_th == 'yes':
            gradient_pred_thresh = gradient_pred.clone()
            gradient_vi_thresh = gradient_vi.clone()
            gradient_ir_thresh = gradient_ir.clone()

            gradient_pred_thresh[gradient_pred_thresh < self.threshold] = 0
            gradient_vi_thresh[gradient_vi_thresh < self.threshold] = 0
            gradient_ir_thresh[gradient_ir_thresh < self.threshold] = 0

            gradient_pred = self.gamma_correction(gradient_pred_thresh, self.gamma)
            gradient_vi = self.gamma_correction(gradient_vi_thresh, self.gamma)
            gradient_ir = self.gamma_correction(gradient_ir_thresh, self.gamma)
        else:
            gradient_pred = self.gamma_correction(gradient_pred, self.gamma)
            gradient_vi = self.gamma_correction(gradient_vi, self.gamma)
            gradient_ir = self.gamma_correction(gradient_ir, self.gamma)

        loss = F.l1_loss(gradient_pred, torch.maximum(gradient_vi, gradient_ir))

        return loss

    @staticmethod
    def gamma_correction(image, gamma):
        return torch.pow(image + 1e-10, gamma)


class CILLoss(nn.Module):
    def __init__(self, fs):
        super(CILLoss, self).__init__()
        self.fs = fs
        self.mse = nn.MSELoss()
        self.mae = nn.L1Loss()

    def forward(self, predictions, targets):
        loss = self.fs * self.mse(predictions, targets) + (1 - self.fs) * self.mae(predictions, targets)
        return loss


class IntensityLoss(nn.Module):
    def __init__(self, loss_type: str = 'mae', int_style: str = 'max', fs: float = 0.2):
        super().__init__()
        if loss_type not in ('mse', 'mae', 'cil'):
            raise ValueError("loss_type must be 'mse', 'mae' or 'cil'")
        if int_style not in ('max', 'mean', 'aa'):
            raise ValueError("int_style must be 'max', 'mean' or 'aa'")

        self.loss_type = loss_type
        self.int_style = int_style

        if loss_type == 'mse':
            self.criterion = nn.MSELoss()
        elif loss_type == 'mae':
            self.criterion = nn.L1Loss()
        else:
            if fs is None:
                raise ValueError("fs must be provided when loss_type='CIL'")
            self.criterion = CILLoss(fs=fs)

    def RGBYCrCb(self, rgb_image: torch.Tensor) -> torch.Tensor:
        if rgb_image.size(1) != 3:
            raise ValueError("输入张量的通道数必须为 3（RGB 图像）")

        transform_matrix = torch.tensor([
            [0.299, 0.587, 0.114],
            [-0.168736, -0.331264, 0.5],
            [0.5, -0.418688, -0.081312]
        ], dtype=rgb_image.dtype, device=rgb_image.device)

        rgb_image = rgb_image.permute(0, 2, 3, 1)

        y = torch.tensordot(rgb_image, transform_matrix[0], dims=([-1], [0]))

        y = y.unsqueeze(1)

        return y

    def forward(self, output: torch.Tensor, vi: torch.Tensor, ir: torch.Tensor) -> torch.Tensor:
        # output, vi, ir = self.RGBYCrCb(output), self.RGBYCrCb(vi), self.RGBYCrCb(ir)
        if self.int_style == 'max':
            loss = self.criterion(output, torch.maximum(vi, ir))
        elif self.int_style == 'mean':
            loss = self.criterion(output, (0.5 * vi + 0.5 * ir))
        else:
            loss = 0.5 * self.criterion(output, vi) + 0.5 * self.criterion(output, ir)
        return loss


class CrCbColorLoss(nn.Module):
    def __init__(self):
        super(CrCbColorLoss, self).__init__()
        self.rgb2ycbcr = torch.tensor([
            [0.299, 0.587, 0.114],
            [-0.168736, -0.331264, 0.5],
            [0.5, -0.418688, -0.081312]
        ]).float()
        self.offset = torch.tensor([0.0, 0.5, 0.5]).float()

    def rgb_to_ycbcr(self, rgb):
        B, C, H, W = rgb.shape
        rgb = rgb.permute(0, 2, 3, 1)
        ycbcr_linear = torch.matmul(rgb, self.rgb2ycbcr.T.to(rgb.device))
        ycbcr = ycbcr_linear + self.offset.to(rgb.device)
        ycbcr = ycbcr.permute(0, 3, 1, 2)
        return ycbcr

    def forward(self, fusion_img, visible_img):
        B, C, H, W = fusion_img.shape
        assert C == 3, "输入必须是3通道RGB图像"
        assert fusion_img.shape == visible_img.shape, "两个输入张量的形状必须一致"

        fusion_ycbcr = self.rgb_to_ycbcr(fusion_img)
        visible_ycbcr = self.rgb_to_ycbcr(visible_img)

        fusion_cbcr = fusion_ycbcr[:, 1:, :, :]
        visible_cbcr = visible_ycbcr[:, 1:, :, :]

        l1_element_wise = F.l1_loss(fusion_cbcr, visible_cbcr, reduction='none')
        l1_sum = l1_element_wise.sum(dim=[1, 2, 3])

        loss_per_sample = l1_sum / (H * W)
        loss = loss_per_sample.mean()

        return loss


class MultiExposureHSVColorLoss(nn.Module):

    def __init__(
            self,
            exposure_sigma=0.25,
            sat_thresh=0.05,
            hue_weight=1.0,
            sat_weight=0.6,
            eps=1e-8
    ):
        super().__init__()
        self.exposure_sigma = exposure_sigma
        self.sat_thresh = sat_thresh
        self.hue_weight = hue_weight
        self.sat_weight = sat_weight
        self.eps = eps

    def rgb_to_hsv(self, x):
        r, g, b = x[:, 0], x[:, 1], x[:, 2]

        maxc, _ = x.max(dim=1)
        minc, _ = x.min(dim=1)

        v = maxc
        delt = maxc - minc

        s = delt / (maxc + self.eps)

        rc = (maxc - r) / (delt + self.eps)
        gc = (maxc - g) / (delt + self.eps)
        bc = (maxc - b) / (delt + self.eps)

        h = torch.zeros_like(maxc)

        mask = delt > self.eps
        idx = (r == maxc) & mask
        h[idx] = (bc - gc)[idx]

        idx = (g == maxc) & mask
        h[idx] = 2.0 + (rc - bc)[idx]

        idx = (b == maxc) & mask
        h[idx] = 4.0 + (gc - rc)[idx]

        h = (h / 6.0) % 1.0
        h[~mask] = 0.0

        return h, s, v

    def exposure_weight(self, v: torch.Tensor):
        return torch.exp(-((v - 0.5) ** 2) / (self.exposure_sigma ** 2))

    def forward(self, fusion_img, exposure_imgs):
        if isinstance(exposure_imgs, list):
            exp_stack = torch.stack(exposure_imgs, dim=0)
        else:
            exp_stack = exposure_imgs
            if len(exp_stack.shape) == 4:
                exp_stack = exp_stack.unsqueeze(0)

        assert fusion_img.shape[1] == 3, f"Expected 3-channel RGB image, got {fusion_img.shape[1]} channels"
        assert exp_stack.shape[2] == 3, f"Expected 3-channel RGB exposure images, got {exp_stack.shape[2]} channels"

        N, B, C, H, W = exp_stack.shape

        Hf, Sf, Vf = self.rgb_to_hsv(fusion_img)

        exp_stack = exp_stack.view(N * B, C, H, W)
        He, Se, Ve = self.rgb_to_hsv(exp_stack)

        He = He.view(N, B, H, W)
        Se = Se.view(N, B, H, W)
        Ve = Ve.view(N, B, H, W)

        w_exp = self.exposure_weight(Ve)
        w_sat = (Se > self.sat_thresh).float()
        w = w_exp * w_sat + self.eps

        cos_h = torch.cos(2 * torch.pi * He)
        sin_h = torch.sin(2 * torch.pi * He)

        cos_ref = (w * cos_h).sum(0) / w.sum(0)
        sin_ref = (w * sin_h).sum(0) / w.sum(0)

        href = torch.atan2(sin_ref, cos_ref) / (2 * torch.pi)
        href = href % 1.0

        sref = (w * Se).sum(0) / w.sum(0)

        hue_loss = 1 - torch.cos(2 * torch.pi * (Hf - href))
        hue_loss = hue_loss.mean()

        sat_mask = (sref > self.sat_thresh).float()
        sat_loss = (torch.abs(Sf - sref) * sat_mask).mean()

        return self.hue_weight * hue_loss + self.sat_weight * sat_loss


class MultiExposureCrCbColorLoss(nn.Module):

    def __init__(self, sigma=0.25, eps=1e-8):
        super().__init__()
        self.sigma = sigma
        self.eps = eps

        matrix = torch.tensor([
            [0.2126, 0.7152, 0.0722],
            [-0.114572, -0.385428, 0.5],
            [0.5, -0.454153, -0.045847]
        ]).float()

        offset = torch.tensor([0.0, 0.5, 0.5]).float()

        self.register_buffer("rgb2ycbcr", matrix)
        self.register_buffer("offset", offset)

    def rgb_to_ycbcr(self, rgb):
        B, C, H, W = rgb.shape
        rgb = rgb.permute(0, 2, 3, 1)
        ycbcr = torch.matmul(rgb, self.rgb2ycbcr.T) + self.offset
        ycbcr = ycbcr.permute(0, 3, 1, 2)
        return ycbcr

    def exposure_weight(self, Y: torch.Tensor):
        w = torch.exp(-((Y - 0.5) ** 2) / (self.sigma ** 2))
        return w

    def forward(self, fusion_img, exposure_imgs):
        if isinstance(exposure_imgs, list):
            exp_stack = torch.stack(exposure_imgs, dim=0)
        else:
            exp_stack = exposure_imgs
            if len(exp_stack.shape) == 4:
                exp_stack = exp_stack.unsqueeze(0)

        assert fusion_img.shape[1] == 3, f"Expected 3-channel RGB image, got {fusion_img.shape[1]} channels"
        assert exp_stack.shape[2] == 3, f"Expected 3-channel RGB exposure images, got {exp_stack.shape[2]} channels"

        N, B, C, H, W = exp_stack.shape

        fusion_ycbcr = self.rgb_to_ycbcr(fusion_img)
        fusion_cbcr = fusion_ycbcr[:, 1:, :, :]

        exp_stack = exp_stack.view(N * B, C, H, W)
        exp_ycbcr = self.rgb_to_ycbcr(exp_stack)
        exp_ycbcr = exp_ycbcr.view(N, B, 3, H, W)

        exp_Y = exp_ycbcr[:, :, 0:1]
        exp_CbCr = exp_ycbcr[:, :, 1:]

        weights = self.exposure_weight(exp_Y)

        weight_sum = weights.sum(dim=0) + self.eps
        ref_cbcr = (weights * exp_CbCr).sum(dim=0) / weight_sum

        valid_mask = (exp_Y > 0.05) & (exp_Y < 0.95)
        valid_mask = valid_mask.float().mean(dim=0)

        diff = torch.abs(fusion_cbcr - ref_cbcr)
        weighted_diff = diff * valid_mask

        loss = weighted_diff.mean()
        return loss

# if __name__ == "__main__":
#     B, C, H, W = 2, 3, 64, 64
#
#     img = torch.rand(B, C, H, W)
#
#     exp_list_same = [img.clone(), img.clone(), img.clone()]
#
#     exp_list_diff = [
#         torch.clamp(img * 0.2, 0, 1),
#         img.clone(),
#         torch.clamp(img * 2.0, 0, 1)
#     ]
#
#     hs_loss_fn = MultiExposureHSColorLoss()
#     cbcr_loss_fn = ExposureAwareColorLoss()
#
#     loss_hs_same = hs_loss_fn(img, exp_list_same)
#     loss_cbcr_same = cbcr_loss_fn(img, exp_list_same)
#
#     print("\n=== SAME INPUT TEST ===")
#     print("HS Loss:", loss_hs_same.item())
#     print("CbCr Loss:", loss_cbcr_same.item())
#
#     loss_hs_mid = hs_loss_fn(exp_list_diff[1], exp_list_diff)
#     loss_cbcr_mid = cbcr_loss_fn(exp_list_diff[1], exp_list_diff)
#
#     print("\n=== MID EXPOSURE AS FUSION ===")
#     print("HS Loss:", loss_hs_mid.item())
#     print("CbCr Loss:", loss_cbcr_mid.item())
#
#     loss_hs_diff = hs_loss_fn(exp_list_diff[0], exp_list_diff)
#     loss_cbcr_diff = cbcr_loss_fn(exp_list_diff[0], exp_list_diff)
#
#     print("\n=== DIFFERENT EXPOSURE AS FUSION ===")
#     print("HS Loss:", loss_hs_diff.item())
#     print("CbCr Loss:", loss_cbcr_diff.item())

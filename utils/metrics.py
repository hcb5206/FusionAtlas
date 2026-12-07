import torch
import torch.nn.functional as F
import numpy as np
from skimage.metrics import peak_signal_noise_ratio, structural_similarity, mean_squared_error, \
    normalized_mutual_information
from math import exp
from skimage.measure import shannon_entropy
from skimage.feature import canny
from skimage import color
import piq


def mse(output: torch.Tensor, target: torch.Tensor) -> float:
    output_np = output.detach().cpu().numpy()
    target_np = target.detach().cpu().numpy()

    mse_values = [mean_squared_error(target_np[i], output_np[i]) for i in range(output_np.shape[0])]

    return float(np.mean(mse_values))


def rmse(output: torch.Tensor, target: torch.Tensor) -> float:
    output_np = output.detach().cpu().numpy()
    target_np = target.detach().cpu().numpy()

    rmse_values = [np.sqrt(mean_squared_error(target_np[i], output_np[i])) for i in range(output_np.shape[0])]

    return float(np.sum(rmse_values))


def psnr(output: torch.Tensor, target: torch.Tensor, max_val: float = 1.0) -> float:
    # up
    output_np = output.detach().cpu().numpy()
    target_np = target.detach().cpu().numpy()

    psnr_values = [peak_signal_noise_ratio(target_np[i], output_np[i], data_range=max_val) for i in
                   range(output_np.shape[0])]

    return float(np.mean(psnr_values))


def ssim(fusion, img1, img2, max_val: float = 1.0, win_size: int = 7) -> float:
    # up [0-1]
    fusion_np = fusion.detach().cpu().numpy()
    img1_np = img1.detach().cpu().numpy()
    img2_np = img2.detach().cpu().numpy()

    ssim_values_1 = [
        structural_similarity(fusion_np[i], img1_np[i], data_range=max_val, win_size=win_size, channel_axis=0)
        for i in range(fusion_np.shape[0])
    ]
    ssim_values_2 = [
        structural_similarity(fusion_np[i], img2_np[i], data_range=max_val, win_size=win_size, channel_axis=0)
        for i in range(fusion_np.shape[0])
    ]

    return float(np.mean(ssim_values_1)) + float(np.mean(ssim_values_2))


def gaussian_window(window_size: int, sigma: float):
    gauss = torch.tensor([exp(-(x - window_size // 2) ** 2 / (2 * sigma ** 2)) for x in range(window_size)],
                         dtype=torch.float32)
    return gauss / gauss.sum()


def create_window(window_size: int, channel: int, device, dtype):
    _1D_window = gaussian_window(window_size, sigma=1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).unsqueeze(0).unsqueeze(0)
    window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
    return window.to(device=device, dtype=dtype)


def _prepare_image(img):
    if not torch.is_tensor(img): raise TypeError(f"Input must be torch.Tensor, but got {type(img)}")
    if img.ndim == 2:
        img = img.unsqueeze(0).unsqueeze(0);
        had_batch = False
    elif img.ndim == 3:
        img = img.unsqueeze(0);
        had_batch = False
    elif img.ndim == 4:
        had_batch = True
    else:
        raise ValueError("Input shape must be [H,W]/[C,H,W]/[B,C,H,W], got " + str(tuple(img.shape)))
    return img, had_batch


def ssim_components(img1, img2, window, window_size, channel, size_average=True):
    mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
    mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)
    mu1_sq, mu2_sq, mu1_mu2 = mu1.pow(2), mu2.pow(2), mu1 * mu2
    sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    cs_map = (2.0 * sigma12 + C2) / (sigma1_sq + sigma2_sq + C2)
    luminance_map = (2.0 * mu1_mu2 + C1) / (mu1_sq + mu2_sq + C1)
    ssim_map = luminance_map * cs_map
    if size_average:
        return ssim_map.mean(), cs_map.mean()
    else:
        return ssim_map.mean(dim=(1, 2, 3)), cs_map.mean(dim=(1, 2, 3))


def _ms_ssim_tensor(img1, img2, window_size=11, size_average=True, weights=None):
    if img1.shape != img2.shape: raise ValueError(f"Shape mismatch {img1.shape} vs {img2.shape}")
    if img1.device != img2.device or img1.dtype != img2.dtype: raise ValueError("device/dtype not match")
    if weights is None: weights = [0.0448, 0.2856, 0.3001, 0.2363, 0.1333]
    weights = torch.tensor(weights, device=img1.device, dtype=img1.dtype)
    levels, channel = len(weights), img1.size(1)
    min_size = min(img1.shape[-2], img1.shape[-1])
    if min_size // (2 ** (levels - 1)) < 1: raise ValueError("Image too small for MS-SSIM levels")
    window = create_window(window_size, channel, img1.device, img1.dtype)
    mcs, final_ssim = [], None
    for level in range(levels):
        ssim_val, cs_val = ssim_components(img1, img2, window, window_size, channel, size_average)
        if level < levels - 1:
            mcs.append(cs_val)
            img1, img2 = F.avg_pool2d(img1, 2, 2), F.avg_pool2d(img2, 2, 2)
        else:
            final_ssim = ssim_val
    mcs = [torch.clamp(x, min=1e-8) for x in mcs]
    final_ssim = torch.clamp(final_ssim, min=1e-8)
    if size_average:
        mcs = torch.stack(mcs)
        ms_ssim_val = torch.prod(mcs ** weights[:-1]) * final_ssim ** weights[-1]
    else:
        mcs = torch.stack(mcs, dim=1)
        ms_ssim_val = torch.prod(mcs ** weights[:-1].view(1, -1), dim=1) * final_ssim ** weights[-1]
    return ms_ssim_val


# def ms_ssim(img1, img2, window_size=11, size_average=True, weights=None):
#     img1, batch1 = _prepare_image(img1);
#     img2, batch2 = _prepare_image(img2)
#     if img1.shape != img2.shape: raise ValueError("shape mismatch after preprocess")
#     result = _ms_ssim_tensor(img1, img2, window_size, size_average, weights).detach().cpu().numpy()
#     if size_average: return result
#     if not batch1 and not batch2: return result[0]
#     return result


def ms_ssim(fused, source1, source2, window_size=11, size_average=True, weights=None):
    fused, fused_batch = _prepare_image(fused)
    source1, s1b = _prepare_image(source1)
    source2, s2b = _prepare_image(source2)
    if not (fused.shape == source1.shape == source2.shape): raise ValueError("shape mismatch for fusion inputs")
    score1 = _ms_ssim_tensor(fused, source1, window_size, size_average, weights)
    score2 = _ms_ssim_tensor(fused, source2, window_size, size_average, weights)
    fusion_score = (score1 + score2).detach().cpu().numpy()
    if size_average: return fusion_score
    if not fused_batch and not s1b and not s2b: return fusion_score[0]
    return fusion_score


def EPI(images1, images2):
    # up
    edge_indices = []

    for img1, img2 in zip(images1, images2):
        img1_gray = img1.mean(0)
        img2_gray = img2.mean(0)

        grad_x1 = torch.abs(img1_gray[:, :-1] - img1_gray[:, 1:])
        grad_y1 = torch.abs(img1_gray[:-1, :] - img1_gray[1:, :])
        grad_x2 = torch.abs(img2_gray[:, :-1] - img2_gray[:, 1:])
        grad_y2 = torch.abs(img2_gray[:-1, :] - img2_gray[1:, :])

        edges1 = (grad_x1.sum() + grad_y1.sum()) / (img1_gray.shape[0] * img1_gray.shape[1] - 1)
        edges2 = (grad_x2.sum() + grad_y2.sum()) / (img2_gray.shape[0] * img2_gray.shape[1] - 1)

        epi = edges2 / (edges1 + 1e-8)
        edge_indices.append(epi.item())

    return float(torch.tensor(edge_indices))


def VIF(fusion, img1, img2):
    # up
    fusion_clipped = torch.clamp(fusion, 0, 1)
    img1_clipped = torch.clamp(img1, 0, 1)
    img2_clipped = torch.clamp(img2, 0, 1)
    return float(piq.vif_p(fusion_clipped, img1_clipped, data_range=1.0)) + float(
        piq.vif_p(fusion_clipped, img2_clipped, data_range=1.0))


def rgb_to_y(img):
    """
    Convert RGB image to Y (luminance) channel.

    Args:
        img:
            torch.Tensor
            shape: [B, 3, H, W]
            value range: usually [0,1]

    Returns:
        y:
            torch.Tensor
            shape: [B,1,H,W]
    """

    assert img.shape[1] == 3, \
        "Input image must have 3 channels (RGB)"

    r = img[:, 0:1, :, :]
    g = img[:, 1:2, :, :]
    b = img[:, 2:3, :, :]

    y = (
            0.299 * r +
            0.587 * g +
            0.114 * b
    )

    return y


def mutual_information(img1, img2, bins=256):
    """
    Calculate Mutual Information between two images.
    Now expects integer arrays (e.g. uint8).
    """

    # joint histogram
    hist_2d, _, _ = np.histogram2d(img1, img2, bins=bins)

    # total count
    total = np.sum(hist_2d)

    # joint probability
    pxy = hist_2d / total

    # marginal probabilities directly from histogram counts
    px = np.sum(hist_2d, axis=1) / total
    py = np.sum(hist_2d, axis=0) / total

    # product of marginals
    px_py = np.outer(px, py)

    # only valid positions
    mask = pxy > 0

    mi = np.sum(
        pxy[mask] *
        np.log(
            pxy[mask] / (px_py[mask] + 1e-12)
        )
    )

    return mi


def MI(fusion, img1, img2, bins=256):
    """
    Mutual Information metric for image fusion.

    Calculate MI using only Y channel.

    Args:
        fusion:
            torch.Tensor
            [B,3,H,W]

        img1:
            torch.Tensor
            [B,3,H,W]

        img2:
            torch.Tensor
            [B,3,H,W]


    Returns:
        float:
            average MI score over batch
    """

    assert (
            fusion.shape ==
            img1.shape ==
            img2.shape
    ), "All inputs must have the same size"

    fusion_y = rgb_to_y(fusion)
    img1_y = rgb_to_y(img1)
    img2_y = rgb_to_y(img2)

    fusion_np = (
        fusion_y.detach()
        .cpu()
        .numpy()
    )

    img1_np = (
        img1_y.detach()
        .cpu()
        .numpy()
    )

    img2_np = (
        img2_y.detach()
        .cpu()
        .numpy()
    )

    batch_size = fusion_np.shape[0]

    scores = []

    for i in range(batch_size):
        F = fusion_np[i, 0].flatten()
        I1 = img1_np[i, 0].flatten()
        I2 = img2_np[i, 0].flatten()

        # -----------------------
        # Normalize to [0,255] and convert to uint8
        # -----------------------

        F = np.clip(F * 255, 0, 255).astype(np.uint8)
        I1 = np.clip(I1 * 255, 0, 255).astype(np.uint8)
        I2 = np.clip(I2 * 255, 0, 255).astype(np.uint8)

        # -----------------------
        # MI calculation
        # -----------------------

        mi = (
                mutual_information(I1, F, bins=bins) +
                mutual_information(I2, F, bins=bins)
        )

        scores.append(mi)

    return float(np.mean(scores))


def SD(images):
    # up
    std_devs = []
    for img in images:
        std_dev = torch.std(img)
        std_devs.append(std_dev.item())
    return float(torch.tensor(std_devs))


def compute_entropy(image: torch.Tensor) -> float:
    if not isinstance(image, torch.Tensor) or image.ndim != 4:
        raise ValueError("EN 输入必须为 [B,C,H,W] Tensor")

    if image.shape[1] not in (1, 3):
        raise ValueError("EN 仅支持单通道或 RGB 三通道图像")

    if min(image.shape) <= 0:
        raise ValueError("EN 输入图像不能为空")

    if not torch.isfinite(image).all():
        raise ValueError("EN 输入包含 NaN 或 Inf")

    image = image.detach().float().clamp(0.0, 1.0)

    B, C, H, W = image.shape
    entropy_values = []

    for b in range(B):
        for c in range(C):
            channel = image[b, c].reshape(-1)

            hist = torch.histc(
                channel,
                bins=256,
                min=0.0,
                max=1.0
            )

            prob = hist / hist.sum()
            prob = prob[prob > 0]
            entropy = -torch.sum(prob * torch.log2(prob))
            entropy_values.append(entropy)

    return float(torch.stack(entropy_values).mean().item())


def EN(fusion: torch.Tensor) -> float:
    return compute_entropy(fusion)


def AG(image: torch.Tensor) -> float:
    if not isinstance(image, torch.Tensor) or image.ndim != 4:
        raise ValueError("AG 需要 [B,C,H,W] 格式的 torch.Tensor")

    if min(image.shape[-2:]) < 2:
        raise ValueError("AG 要求图像 H 和 W 均至少为 2")

    image = image.float()
    gradient_h = (
            image[:, :, :-1, 1:] -
            image[:, :, :-1, :-1]
    )
    gradient_v = (
            image[:, :, 1:, :-1] -
            image[:, :, :-1, :-1]
    )
    gradient_magnitude = torch.sqrt(
        gradient_h ** 2 + gradient_v ** 2
    )
    avg_gradient = gradient_magnitude.mean()

    return float(avg_gradient.item())


def SF(output: torch.Tensor) -> float:
    diff_h = torch.diff(output, dim=-1)
    diff_v = torch.diff(output, dim=-2)

    hf = torch.sqrt(torch.mean(diff_h ** 2, dim=(-2, -1)))
    vf = torch.sqrt(torch.mean(diff_v ** 2, dim=(-2, -1)))

    sf_per_channel = torch.sqrt(hf ** 2 + vf ** 2)

    sf_per_sample = torch.mean(sf_per_channel, dim=-1)

    sf_total = torch.sum(sf_per_sample).item()

    return float(sf_total)


# def SF(output: torch.Tensor) -> float:
#     output = output.float()
#     sf_per_sample = []
#     for sample in range(output.shape[0]):
#         sf_per_channel = []
#         for channel in range(output.shape[1]):
#             diff_h = (output[sample, channel, :, 1:] - output[sample, channel, :, :-1]) ** 2
#             hf = torch.sqrt(diff_h.mean())
#             diff_v = (output[sample, channel, 1:, :] - output[sample, channel, :-1, :]) ** 2
#             vf = torch.sqrt(diff_v.mean())
#             sf = torch.sqrt(hf ** 2 + vf ** 2)
#             sf_per_channel.append(sf.item())
#         sf_per_sample.append(float(torch.tensor(sf_per_channel).mean()))
#
#     return float(sum(sf_per_sample))


def calculate_entropy(image):
    histogram = torch.histc(image.flatten(), bins=256, min=0, max=255)
    histogram = histogram / histogram.sum()
    histogram = histogram[histogram > 0]
    entropy = -torch.sum(histogram * torch.log2(histogram))
    return entropy.item()


def Q_NICE(images):
    # up
    q_ncie_values = []

    for i in range(images.shape[0]):
        image = images[i].float()

        entropy_values = []
        for channel in range(image.shape[0]):
            entropy = calculate_entropy(image[channel])
            entropy_values.append(entropy)

        q_ncie = np.mean(entropy_values)
        q_ncie_values.append(q_ncie)

    return float(torch.tensor(q_ncie_values))


def q_abf(fusion, A, B) -> float:
    if not all(
            isinstance(x, torch.Tensor) and x.ndim == 4
            for x in (fusion, A, B)
    ):
        raise ValueError("q_abf 需要三个 [B,3,H,W] 格式的 torch.Tensor")

    if fusion.shape != A.shape or fusion.shape != B.shape:
        raise ValueError("fusion、A、B 的形状必须一致")

    if fusion.shape[1] != 3:
        raise ValueError("当前 q_abf 实现要求 RGB 三通道输入")

    if fusion.device != A.device or fusion.device != B.device:
        raise ValueError("fusion、A、B 必须在同一设备上")

    fusion, A, B = fusion.float(), A.float(), B.float()

    sobel_x = torch.tensor(
        [[-1, 0, 1],
         [-2, 0, 2],
         [-1, 0, 1]],
        dtype=torch.float32,
        device=fusion.device
    ).view(1, 1, 3, 3)

    sobel_y = torch.tensor(
        [[-1, -2, -1],
         [0, 0, 0],
         [1, 2, 1]],
        dtype=torch.float32,
        device=fusion.device
    ).view(1, 1, 3, 3)

    sobel_x = sobel_x.repeat(3, 1, 1, 1)
    sobel_y = sobel_y.repeat(3, 1, 1, 1)

    def compute_gradient(img):
        grad_x = F.conv2d(
            img, sobel_x, padding=1, groups=3
        )
        grad_y = F.conv2d(
            img, sobel_y, padding=1, groups=3
        )
        return torch.sqrt(grad_x ** 2 + grad_y ** 2)

    grad_A = compute_gradient(A)
    grad_B = compute_gradient(B)
    grad_F = compute_gradient(fusion)

    spatial_dims = (2, 3)

    Q_A = (grad_F * grad_A).sum(dim=spatial_dims) / (
            torch.sqrt((grad_F ** 2).sum(dim=spatial_dims))
            * torch.sqrt((grad_A ** 2).sum(dim=spatial_dims))
            + 1e-8
    )

    Q_B = (grad_F * grad_B).sum(dim=spatial_dims) / (
            torch.sqrt((grad_F ** 2).sum(dim=spatial_dims))
            * torch.sqrt((grad_B ** 2).sum(dim=spatial_dims))
            + 1e-8
    )

    w_A = grad_A.sum(dim=spatial_dims)
    w_B = grad_B.sum(dim=spatial_dims)

    Q_ABF = (
            (w_A * Q_A + w_B * Q_B).sum(dim=1)
            / (w_A.sum(dim=1) + w_B.sum(dim=1) + 1e-8)
    )
    return float(Q_ABF.mean().item())

# if __name__ == '__main__':
#     fusion = torch.rand((1, 3, 256, 256))
#     img1 = torch.rand((1, 3, 256, 256))
#     img2 = torch.rand((1, 3, 256, 256))
#
#     ssim_value = ssim(fusion, img1, img2)
#     vif_value = VIF(fusion, img1, img2)
#     mi_value = MI(fusion, img1, img2)
#     en_value = EN(fusion)
#     sf_value = SF(fusion)
#     # Q_abf = q_abf(fusion, img1, img2)
#
#     print(f"ssim: {ssim_value:.4f}")
#     print(f"vif: {vif_value:.4f}")
#     print(f"mi: {mi_value:.4f}")
#     print(f"en: {en_value:.4f}")
#     print(f"sf: {sf_value:.4f}")
#     # print(f"Q_abf: {Q_abf:.4f}")

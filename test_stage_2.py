import os

os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
import math
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from pathlib import Path

from dataloader.dataloader_all_6tasks import test_dataloader
from model.DRDB_C_W import DRDB_C_W
from model.DRDB_C_Expert import GCFN
# from model.DRDB_C_Expert_No_Gate import GCFN
# from model.DRDB_C import DRDB_C as GCFN
# from model.DRDB_C_Expert_blocks import GCFN
from utils.ycrcb import rgb_to_ycrcb, ycrcb_to_rgb
from utils.vector_sampling import TaskSemanticSampler

from utils.metrics import ssim, ms_ssim, VIF, EN, SF, q_abf, AG, MI
from utils.MSPF_metrics import D_lambda, D_s, QNR

INDEX_TO_TASK = {
    0: "Multi-focus Fusion",
    1: "Multi-exposure Fusion",
    2: "Visible-Infrared Fusion",
    3: "Multimodal Medical Fusion",
    4: "Visible-Near-Infrared Fusion",
    5: "Pansharpening Fusion"
}

COMMON_NAMES = ("vif", "mi", "en", "ms_ssim", "ssim", "sf", "q_abf", "ag")
MSPF_NAMES = ("D_lambda", "D_s", "QNR")


def forward_gcfn_on_its_device(GCFN_model, image_a, image_b, weights):
    """在 GCFN 所在的 GPU 上执行前向传播。"""
    gcfn_device = next(GCFN_model.parameters()).device
    image_a = image_a.to(gcfn_device)
    image_b = image_b.to(gcfn_device)
    weights = weights.to(gcfn_device)
    return GCFN_model(image_a, image_b, weights)


def save_fused_image(tensor_img, save_dir, sample_name):
    """将 Tensor 转换为图像并保存"""
    os.makedirs(save_dir, exist_ok=True)

    # 将 tensor 转为 numpy: [C, H, W] -> [H, W, C]
    output_np = tensor_img.cpu().numpy().squeeze()
    output_np = output_np.transpose(1, 2, 0)

    # 限制在 0-1 之间，并转为 uint8
    output_np = np.clip(output_np, 0, 1)
    img = (output_np * 255).astype(np.uint8)

    # 假设 sample_name 是字符串，若未带后缀则加上 .png
    if not sample_name.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.tif')):
        sample_name = f"{sample_name}.png"

    save_path = os.path.join(save_dir, sample_name)
    Image.fromarray(img).save(save_path)
    # print(f"Saved: {save_path}") # 避免日志过多，可选择注释


# ================= 指标计算辅助函数 =================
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
    return QNR(fused, ms, pan, return_details=True)


def format_test_metric(value):
    value = float(value)
    return f"{value:.4f}" if math.isfinite(value) else "N/A"


def crop_and_replicate_pad(x: torch.Tensor, border: int = 2) -> torch.Tensor:
    assert x.dim() in (3, 4), f"输入必须是 3D (C,H,W) 或 4D (B,C,H,W) 张量，实际维度: {x.dim()}"
    assert x.size(-1) > 2 * border and x.size(-2) > 2 * border, \
        f"输入尺寸 {tuple(x.shape[-2:])} 太小，无法裁剪 {border} 圈像素"

    squeeze = False
    if x.dim() == 3:
        x = x.unsqueeze(0)  # (C,H,W) -> (1,C,H,W)
        squeeze = True
    cropped = x[..., border:-border, border:-border]
    padded = F.pad(cropped, (border, border, border, border), mode='replicate')

    if squeeze:
        padded = padded.squeeze(0)
    return padded


@torch.no_grad()
def save_downstream_fusion(AWS_model, GCFN_model, loader, sampler, task_name, device, save_dir):
    """按下游任务语义生成并保存融合图像，不计算任何评价指标。"""
    num_images = 0
    for modal_A, modal_B, _label, _task_id, sample_names in loader:
        modal_A = modal_A.to(device, dtype=torch.float32)
        modal_B = modal_B.to(device, dtype=torch.float32)
        vectors = [sampler.sample(task_name)[0] for _ in range(modal_A.shape[0])]
        cond = torch.as_tensor(np.stack(vectors), dtype=torch.float32, device=device)
        weights = AWS_model(modal_A, modal_B, cond)
        fused = forward_gcfn_on_its_device(GCFN_model, modal_A, modal_B, weights)
        fused = fused.clamp(0.0, 1.0)
        for i in range(fused.shape[0]):
            name = sample_names[i] if isinstance(sample_names, (tuple, list)) else sample_names
            save_fused_image(fused[i:i + 1], save_dir, name)
            num_images += 1
    print(f"[{task_name}] 已保存 {num_images} 张融合图像至 {save_dir}（不计算指标）")
    return num_images


def main():
    parser = argparse.ArgumentParser(description="测试融合模型、计算指标并保存输出图像")
    # 模型权重路径
    parser.add_argument("--aws_ckpt", type=str,
                        default="",
                        help="AWS 模型权重文件路径")
    parser.add_argument("--gcfn_ckpt", type=str,
                        default="/mnt/disk1/hcb/IF_LLM_DRDB/model/GCFN/epoch_425.pth",
                        help="GCFN 模型权重文件路径")

    # 保存路径
    parser.add_argument("--save_dir", type=str,
                        default="./image_save/stage_2",
                        help="融合结果保存的根目录")
    parser.add_argument("--log_file", type=str,
                        default="./image_save/stage_2/metrics_summary.txt",
                        help="指标结果汇总保存路径")

    # 模型参数
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--input_size", type=int, default=3)
    parser.add_argument("--hidden_size", type=int, default=128)
    parser.add_argument("--cond_dim", type=int, default=2048)
    parser.add_argument("--AE_num_layers", type=int, default=3)
    parser.add_argument("--AE_num_blocks", type=int, default=2)
    parser.add_argument("--pool_size", type=int, default=128)

    args = parser.parse_args()

    # 1. 环境与设备设置
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    gcfn_device = torch.device("cuda:1" if torch.cuda.device_count() > 1 else "cpu")
    print(f"AWS 设备: {device}, GCFN 设备: {gcfn_device}")

    # 2. 加载语义采样器
    Fusion_Semantic_PATH = "utils/vector/Fusion_task_semantic_indications_doubao_2048.pkl"
    if not os.path.exists(Fusion_Semantic_PATH):
        raise FileNotFoundError(f"找不到语义采样文件: {Fusion_Semantic_PATH}")
    Fusion_Semantic_sampler = TaskSemanticSampler(scale=0.8, pkl_path=Fusion_Semantic_PATH)

    # 3. 初始化并加载模型
    print("正在加载模型...")
    GCFN_model = GCFN(input_size=3, hidden_size=256, AE_num_layers=4, pool_size=128)
    # GCFN_model = GCFN(input_size=3, hidden_size=128, cond_dim=6, AE_num_layers=4, pool_size=128, modal_sel='no').to(
    #     device)
    # GCFN_model = GCFN(input_size=3, hidden_size=128, AE_num_layers=3,
    #              decoder_num_blocks=2, pool_size=128, train_teachers=False)
    GCFN_model.load_state_dict(torch.load(args.gcfn_ckpt, map_location="cpu", weights_only=True), strict=True)
    GCFN_model = GCFN_model.to(gcfn_device)
    GCFN_model.eval()

    AWS_model = DRDB_C_W(
        input_size=args.input_size, hidden_size=args.hidden_size, cond_dim=args.cond_dim,
        AE_num_layers=args.AE_num_layers, AE_num_blocks=args.AE_num_blocks, pool_size=args.pool_size
    )
    AWS_model.load_state_dict(torch.load(args.aws_ckpt, map_location="cpu"), strict=True)
    AWS_model = AWS_model.to(device)
    AWS_model.eval()
    print("模型加载完成！")

    # 4. 加载测试数据集
    print("正在加载测试集...")
    (MFI_Real_loader, Lytro_loader, SCIE_loader, MEFB_loader, MSRS_loader, M3FD_loader, LLVIP_loader,
     M3FD_DET_loader, FMB_SEG_loader, MRISPECT_loader, VNIRF_loader, WV3_loader) = test_dataloader(
        batch_size=args.batch_size, shuffle=False, num_workers=4
    )

    fusion_test_datasets = [
        # ("MFI-Real", MFI_Real_loader, 0), ("Lytro", Lytro_loader, 0),
        # ("SCIE", SCIE_loader, 1), ("MEFB", MEFB_loader, 1),
        ("MSRS", MSRS_loader, 2), ("M3FD", M3FD_loader, 2), ("LLVIP", LLVIP_loader, 2)
        # ("MRISPECT", MRISPECT_loader, 3),
        # ("VNIRF", VNIRF_loader, 4),
        # ("WV3", WV3_loader, 5),
    ]

    # 下游数据集使用对应任务语义，仅保存融合图像。
    downstream_test_datasets = [
        ("M3FD_DET", M3FD_DET_loader, "Object Detection"),
        ("FMB_SEG", FMB_SEG_loader, "Semantic Segmentation"),
    ]
    downstream_sampler = None
    if downstream_test_datasets:
        downstream_semantic_path = "utils/vector/Downstream_task_semantic_distribution_doubao_2048.pkl"
        if not os.path.exists(downstream_semantic_path):
            raise FileNotFoundError(f"找不到下游任务语义采样文件: {downstream_semantic_path}")
        downstream_sampler = TaskSemanticSampler(scale=0.8, pkl_path=downstream_semantic_path)

    os.makedirs(os.path.dirname(args.log_file), exist_ok=True)
    with open(args.log_file, "w", encoding="utf-8") as f:
        f.write("Fusion Test Metrics Summary\n")
        f.write("=" * 80 + "\n\n")

    # 5. 开始推理、计算指标和保存
    with torch.no_grad():
        for dataset_name, loader, expected_task_id in fusion_test_datasets:
            print(f"\n开始测试数据集: {dataset_name} (任务ID: {expected_task_id})")
            dataset_save_dir = os.path.join(args.save_dir, dataset_name)

            # 初始化当前数据集的指标累加器
            totals = {name: 0.0 for name in COMMON_NAMES + MSPF_NAMES}
            num_images = 0
            num_mspf = 0

            for batch_idx, (modal_A, modal_B, _label, task_id, sample_name) in enumerate(loader):
                batch_size = modal_A.shape[0]
                ids = torch.as_tensor(task_id).reshape(-1).tolist()

                modal_A = modal_A.to(device, dtype=torch.float32)
                modal_B = modal_B.to(device, dtype=torch.float32)

                # 采样语义向量
                vectors = [Fusion_Semantic_sampler.sample(INDEX_TO_TASK[i])[0] for i in ids]
                cond = torch.as_tensor(np.stack(vectors), dtype=torch.float32, device=device)

                # 前向传播
                weights = AWS_model(modal_A, modal_B, cond)
                fused = forward_gcfn_on_its_device(GCFN_model, modal_A, modal_B, weights)
                fused = fused.to(device)

                # 逐图处理、保存并计算指标
                for i, task in enumerate(ids):
                    f_img = fused[i:i + 1]
                    a_img = modal_A[i:i + 1]
                    b_img = modal_B[i:i + 1]

                    current_name = sample_name[i] if isinstance(sample_name, (tuple, list)) else sample_name

                    w = weights[i].detach().cpu().tolist()
                    formatted_weights = [round(val, 2) for val in w]
                    print(f"[{dataset_name}] Sample: {current_name}, Fusion Weights: {formatted_weights}")

                    if task in (3, 4, 5):
                        y, _ = rgb_to_ycrcb(f_img)
                        _, crcb = rgb_to_ycrcb(a_img)
                        f_img = ycrcb_to_rgb(y, crcb)

                    # 限制范围
                    f_img = torch.clamp(f_img, 0.0, 1.0)

                    # --- 保存图像 ---
                    save_fused_image(f_img, dataset_save_dir, current_name)

                    # --- 计算指标 ---
                    values = {
                        "vif": VIF(f_img, a_img, b_img),
                        "mi": MI(f_img, a_img, b_img),
                        "en": EN(f_img),
                        "ms_ssim": ms_ssim(f_img, a_img, b_img),
                        "ssim": ssim(f_img, a_img, b_img),
                        "sf": SF(f_img),
                        "q_abf": q_abf(f_img, a_img, b_img),
                        "ag": AG(f_img)
                    }

                    for name, value in values.items():
                        totals[name] += scalar_metric(value, name)
                    num_images += 1

                    # MSPF (WV3) 额外指标
                    if task == 5:
                        extra = pansharpening_metrics(f_img, a_img, b_img)
                        for name in MSPF_NAMES:
                            totals[name] += scalar_metric(extra[name], name)
                        num_mspf += 1

            # 计算并保存当前数据集的平均指标
            if num_images == 0:
                print(f"警告: {dataset_name} 测试加载器为空！")
                continue

            result = {name: totals[name] / num_images for name in COMMON_NAMES}
            if num_mspf:
                result.update({name: totals[name] / num_mspf for name in MSPF_NAMES})

            # 格式化输出
            fields = ", ".join(f'test {key.replace("ms_ssim", "ms-ssim")}:{format_test_metric(value)}' for key, value in
                               result.items())
            print(f"[{dataset_name}] {fields}")

            # 写入 txt 文件
            with open(args.log_file, "a", encoding="utf-8") as f:
                f.write(f"[{dataset_name}]\n")
                for key, value in result.items():
                    f.write(f"{key.replace('ms_ssim', 'ms-ssim'):<10}: {format_test_metric(value)}\n")
                f.write("-" * 40 + "\n")

            # 释放显存
            del totals, result
            torch.cuda.empty_cache()

    for dataset_name, loader, task_name in downstream_test_datasets:
        save_downstream_fusion(
            AWS_model, GCFN_model, loader, downstream_sampler, task_name, device,
            os.path.join(args.save_dir, dataset_name))

    print(f"\n所有测试完成！融合图像已保存至 {args.save_dir}，指标汇总已保存至 {args.log_file}")


if __name__ == "__main__":
    main()

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch
import torch.nn.functional as F
import torch.nn as nn
from torch.utils.data import DataLoader
import random
import argparse
import numpy as np
from tqdm import tqdm
# from dataloader.dataloader_unify import test_dataloader
from dataloader.dataloader_all_6tasks import train_dataloader, test_dataloader
# from model.DRDB_C import DRDB_C
from model.DRDB_C_Expert import GCFN
# from model.DRDB_C_Expert_No_Gate import GCFN
from utils.metrics import ssim, ms_ssim, VIF, EN, SF, q_abf, AG, MI
from utils.ycrcb import rgb_to_ycrcb, ycrcb_to_rgb, rgb_y_cr_cb, y_cr_cb_rgb
from utils.Semantic_Sampler_6tasks import SemanticController
from math import exp
from PIL import Image
import csv
import time
from thop import profile

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def save_and_visualize_image(output, save_dir, sample_name):
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    output = np.clip(output, 0, 1)
    img = (output * 255).astype(np.uint8)

    image = Image.fromarray(img)
    image_filename = os.path.join(save_dir, f'{sample_name}.PNG')
    image.save(image_filename, format='PNG')

    print(f"Image saved as {image_filename}")


def Residual_Metric(output_metric, input_metric, style='sf'):
    if style == 'mse' or style == 'rmse':
        return exp(-(output_metric - input_metric)) - 1
    else:
        return exp(output_metric - input_metric) - 1


def get_task_cond_vector(task_name: str) -> torch.Tensor:
    prompt = TASK_PROMPTS[task_name]
    vec = get_test_embedding_from_text(
        text=prompt,
        model_path="./Phi-4-multimodal",
        device=device
    )
    return vec


def get_cond_mean_from_text(prompt_text, task_name):
    cond_vec = get_text_embedding(prompt_text)
    mean_vec = task_mean_vectors[task_name]
    cond_t = torch.from_numpy(cond_vec).float().unsqueeze(0).to(device)
    mean_t = torch.from_numpy(mean_vec).float().unsqueeze(0).to(device)
    return cond_t, mean_t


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


def model_test(task, model, dataloader_test, cond_vec_tensor):
    model.eval()
    test_vif = 0.0
    test_mi = 0.0
    test_en = 0.0
    test_ssim = 0.0
    test_ms_ssim = 0.0
    test_sf = 0.0
    test_q_abf = 0.0
    test_ag = 0.0

    all_flops = 0.0
    all_time = 0.0
    with torch.no_grad():
        for batch_idx, (modal_A, modal_B, label, task_id, _) in enumerate(dataloader_test):
            modal_A = modal_A.to(device)
            modal_B = modal_B.to(device)
            label = label.to(device)
            task_id = task_id.to(device)

            if task_id.item() == 0:
                start_time = time.time()
                output = model(modal_A, modal_B, cond_vec_tensor)
                end_time = time.time()
                res_time = end_time - start_time
                all_time += res_time
            elif task_id.item() == 1:
                start_time = time.time()
                output = model(modal_A, modal_B, cond_vec_tensor)
                end_time = time.time()
                res_time = end_time - start_time
                all_time += res_time
            elif task_id.item() == 2:
                start_time = time.time()
                output = model(modal_A, modal_B, cond_vec_tensor)
                end_time = time.time()
                res_time = end_time - start_time
                all_time += res_time
            else:
                start_time = time.time()
                output = model(modal_A, modal_B, cond_vec_tensor)
                end_time = time.time()
                res_time = end_time - start_time
                all_time += res_time
                _, modal_A_crcb = rgb_to_ycrcb(modal_A)
                output_y, _ = rgb_to_ycrcb(output)
                output = ycrcb_to_rgb(output_y, modal_A_crcb)

            # flops, _ = profile(model, inputs=(modal_A, modal_B, task_id))
            # all_flops += flops / 1e9

            test_vif += VIF(output, modal_A, modal_B)
            test_mi += MI(output, modal_A, modal_B)
            test_en += EN(output)
            test_ssim += ssim(output, modal_A, modal_B)
            test_ms_ssim += ms_ssim(output, modal_A, modal_B)
            test_sf += SF(output)
            test_q_abf += q_abf(output, modal_A, modal_B)
            test_ag += AG(output)

            # with open(output_csv_path, mode='a', newline='') as file:
            #     writer = csv.writer(file)
            #     writer.writerow(
            #         [batch_idx + 1, test_vif / (batch_idx + 1), test_en / (batch_idx + 1), test_ssim / (batch_idx + 1),
            #          test_sf / (batch_idx + 1), test_q_abf / (batch_idx + 1), test_ag / (batch_idx + 1)])

        test_vif_all = test_vif / len(dataloader_test)
        test_mi_all = test_mi / len(dataloader_test)
        test_en_all = test_en / len(dataloader_test)
        test_ssim_all = test_ssim / len(dataloader_test)
        test_ms_ssim_all = test_ms_ssim / len(dataloader_test)
        test_sf_all = test_sf / len(dataloader_test)
        test_q_abf_all = test_q_abf / len(dataloader_test)
        test_ag_all = test_ag / len(dataloader_test)

        avg_flops = all_flops / len(dataloader_test)
        avg_time = all_time / len(dataloader_test)
    return test_vif_all, test_mi_all, test_en_all, test_ssim_all, test_ms_ssim_all, test_sf_all, test_q_abf_all, test_ag_all, avg_flops, avg_time


def visualization(task, model, dataloader_test, cond_vec_tensor, specify_weight):
    model.eval()
    with torch.no_grad():
        for batch_idx, (modal_A, modal_B, _, task_id, sample_name) in enumerate(dataloader_test):
            modal_A = modal_A.to(device)
            modal_B = modal_B.to(device)
            task_id = task_id.to(device)

            if task_id.item() == 0:
                output = model(modal_A, modal_B, cond_vec_tensor)
                output = crop_and_replicate_pad(output)
            elif task_id.item() == 1:
                output = model(modal_A, modal_B, cond_vec_tensor)
                output = crop_and_replicate_pad(output)
            elif task_id.item() == 2:
                output = model(modal_A, modal_B, cond_vec_tensor)
                output = crop_and_replicate_pad(output)
            else:
                output = model(modal_A, modal_B, cond_vec_tensor)
                output = crop_and_replicate_pad(output)
                _, modal_A_crcb = rgb_to_ycrcb(modal_A)
                output_y, _ = rgb_to_ycrcb(output)
                output = ycrcb_to_rgb(output_y, modal_A_crcb)

            output_np = output.cpu().numpy().squeeze()
            output_np = output_np.transpose(1, 2, 0)
            save_and_visualize_image(output_np,
                                     f'{opt.image_save_path}/MFF_{specify_weight[0]}_MEF_{specify_weight[1]}_int_{specify_weight[2]}_gradient_{specify_weight[3]}_ssim_{specify_weight[4]}_color_{specify_weight[5]}/{task}',
                                     sample_name=sample_name[0])


def model_test_visualization():
    (MFI_Real_loader, Lytro_loader, SCIE_loader, MEFB_loader, MSRS_loader, M3FD_loader, LLVIP_loader,
     M3FD_DET_loader, FMB_SEG_loader, MRISPECT_loader, VNIRF_loader, WV3_loader) = test_dataloader(
        batch_size=1, shuffle=False, num_workers=0)

    model = GCFN(input_size=opt.input_size, hidden_size=opt.hidden_size, AE_num_layers=opt.AE_num_layers,
                 pool_size=opt.pool_size).to(device)

    model.load_state_dict(torch.load(opt.model_path))
    print('The total number of parameters', count_parameters(model))

    PKL_PATH = "utils/vector/fusion_task_distribution_doubao_2048_6tasks.pkl"
    controller = SemanticController(
        pkl_path=PKL_PATH,
        scale=0.8,
        coverage=0.95,
        tau0=0.8,
        beta=1.5,
        random_seed=42,
        use_dirichlet=True
    )

    specify_weight = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    _, cond_specify_w, _ = controller.sample_by_specified_weights(specify_weight)

    cond_specify_w = torch.from_numpy(np.array(cond_specify_w)).float().unsqueeze(dim=0).to(device)

    visualization('MFI-Real', model, MFI_Real_loader, cond_specify_w, specify_weight)
    visualization('Lytro', model, Lytro_loader, cond_specify_w, specify_weight)

    visualization('SCIE', model, SCIE_loader, cond_specify_w, specify_weight)
    visualization('MEFB', model, MEFB_loader, cond_specify_w, specify_weight)

    visualization('MSRS', model, MSRS_loader, cond_specify_w, specify_weight)
    visualization('M3FD', model, M3FD_loader, cond_specify_w, specify_weight)
    visualization('LLVIP', model, LLVIP_loader, cond_specify_w, specify_weight)
    visualization('M3FD_DET', model, M3FD_DET_loader, cond_specify_w, specify_weight)
    visualization('FMB_SEG', model, FMB_SEG_loader, cond_specify_w, specify_weight)

    visualization('MRISPECT', model, MRISPECT_loader, cond_specify_w, specify_weight)

    visualization('VNIRF', model, VNIRF_loader, cond_specify_w, specify_weight)

    visualization('WV3', model, WV3_loader, cond_specify_w, specify_weight)

    test_vif_all, test_mi_all, test_en_all, test_ssim_all, test_ms_ssim_all, test_sf_all, test_q_abf_all, test_ag_all, avg_flops, avg_time = \
        model_test('MFI-Real', model,
                   MFI_Real_loader,
                   cond_specify_w)
    print(f'MFI-Real:'
          f'test vif:{test_vif_all:.4f}, test mi:{test_mi_all:.4f}, test en:{test_en_all:.4f}, test ssim:{test_ssim_all:.4f}, '
          f'test ms-ssim:{test_ms_ssim_all:.4f}, test sf:{test_sf_all:.4f}, test q_abf:{test_q_abf_all:.4f}, test ag:{test_ag_all:.4f}')
    print(f'avg_flops:{avg_flops:.4f}(G), avg_time:{avg_time:.4f}(s)')

    test_vif_all, test_mi_all, test_en_all, test_ssim_all, test_ms_ssim_all, test_sf_all, test_q_abf_all, test_ag_all, avg_flops, avg_time = \
        model_test('Lytro', model,
                   Lytro_loader,
                   cond_specify_w)
    print(f'Lytro:'
          f'test vif:{test_vif_all:.4f}, test mi:{test_mi_all:.4f}, test en:{test_en_all:.4f}, test ssim:{test_ssim_all:.4f}, '
          f'test ms-ssim:{test_ms_ssim_all:.4f}, test sf:{test_sf_all:.4f}, test q_abf:{test_q_abf_all:.4f}, test ag:{test_ag_all:.4f}')
    print(f'avg_flops:{avg_flops:.4f}(G), avg_time:{avg_time:.4f}(s)')

    test_vif_all, test_mi_all, test_en_all, test_ssim_all, test_ms_ssim_all, test_sf_all, test_q_abf_all, test_ag_all, avg_flops, avg_time = \
        model_test('SICE', model,
                   SCIE_loader,
                   cond_specify_w)
    print(f'SICE:'
          f'test vif:{test_vif_all:.4f}, test mi:{test_mi_all:.4f}, test en:{test_en_all:.4f}, test ssim:{test_ssim_all:.4f}, '
          f'test ms-ssim:{test_ms_ssim_all:.4f}, test sf:{test_sf_all:.4f}, test q_abf:{test_q_abf_all:.4f}, test ag:{test_ag_all:.4f}')
    print(f'avg_flops:{avg_flops:.4f}(G), avg_time:{avg_time:.4f}(s)')

    # test_vif_all, test_mi_all, test_en_all, test_ssim_all, test_ms_ssim_all, test_sf_all, test_q_abf_all, test_ag_all, test_rmse_all, test_ssim_label_all, avg_flops, avg_time = \
    #     model_test('SCIE-HR', model,
    #                SCIE_HR_loader,
    #                cond_specify_w)
    # print(f'SCIE-HR:'
    #       f'test vif:{test_vif_all:.4f}, test mi:{test_mi_all:.4f}, test en:{test_en_all:.4f}, test ssim:{test_ssim_all:.4f}, '
    #       f'test ms-ssim:{test_ms_ssim_all:.4f}, test sf:{test_sf_all:.4f}, test q_abf:{test_q_abf_all:.4f}, test ag:{test_ag_all:.4f}')
    # print(f'avg_flops:{avg_flops:.4f}(G), avg_time:{avg_time:.4f}(s)')
    #
    # test_vif_all, test_mi_all, test_en_all, test_ssim_all, test_ms_ssim_all, test_sf_all, test_q_abf_all, test_ag_all, test_rmse_all, test_ssim_label_all, avg_flops, avg_time = \
    #     model_test('MEFB', model,
    #                MEFB_loader,
    #                cond_specify_w)
    # print(f'MEFB:'
    #       f'test vif:{test_vif_all:.4f}, test mi:{test_mi_all:.4f}, test en:{test_en_all:.4f}, test ssim:{test_ssim_all:.4f}, '
    #       f'test ms-ssim:{test_ms_ssim_all:.4f}, test sf:{test_sf_all:.4f}, test q_abf:{test_q_abf_all:.4f}, test ag:{test_ag_all:.4f}')
    # print(f'avg_flops:{avg_flops:.4f}(G), avg_time:{avg_time:.4f}(s)')

    #
    # test_vif_all, test_mi_all, test_en_all, test_ssim_all, test_ms_ssim_all, test_sf_all, test_q_abf_all, test_ag_all, test_rmse_all, test_ssim_label_all, avg_flops, avg_time = \
    #     model_test('MSRS', model,
    #                MSRS_loader,
    #                cond_specify_w)
    # print(f'MSRS:'
    #       f'test vif:{test_vif_all:.4f}, test mi:{test_mi_all:.4f}, test en:{test_en_all:.4f}, test ssim:{test_ssim_all:.4f}, '
    #       f'test ms-ssim:{test_ms_ssim_all:.4f}, test sf:{test_sf_all:.4f}, test q_abf:{test_q_abf_all:.4f}, test ag:{test_ag_all:.4f}')
    # print(f'avg_flops:{avg_flops:.4f}(G), avg_time:{avg_time:.4f}(s)')
    #
    # test_vif_all, test_mi_all, test_en_all, test_ssim_all, test_ms_ssim_all, test_sf_all, test_q_abf_all, test_ag_all, test_rmse_all, test_ssim_label_all, avg_flops, avg_time = \
    #     model_test('M3FD', model,
    #                M3FD_loader,
    #                cond_specify_w)
    # print(f'M3FD:'
    #       f'test vif:{test_vif_all:.4f}, test mi:{test_mi_all:.4f}, test en:{test_en_all:.4f}, test ssim:{test_ssim_all:.4f}, '
    #       f'test ms-ssim:{test_ms_ssim_all:.4f}, test sf:{test_sf_all:.4f}, test q_abf:{test_q_abf_all:.4f}, test ag:{test_ag_all:.4f}')
    # print(f'avg_flops:{avg_flops:.4f}(G), avg_time:{avg_time:.4f}(s)')
    #
    # test_vif_all, test_mi_all, test_en_all, test_ssim_all, test_ms_ssim_all, test_sf_all, test_q_abf_all, test_ag_all, test_rmse_all, test_ssim_label_all, avg_flops, avg_time = \
    #     model_test('LLVIP', model,
    #                LLVIP_loader,
    #                cond_specify_w)
    # print(f'M3FD:'
    #       f'test vif:{test_vif_all:.4f}, test mi:{test_mi_all:.4f}, test en:{test_en_all:.4f}, test ssim:{test_ssim_all:.4f}, '
    #       f'test ms-ssim:{test_ms_ssim_all:.4f}, test sf:{test_sf_all:.4f}, test q_abf:{test_q_abf_all:.4f}, test ag:{test_ag_all:.4f}')
    # print(f'avg_flops:{avg_flops:.4f}(G), avg_time:{avg_time:.4f}(s)')
    #
    # test_vif_all, test_en_all, test_ssim_all, test_sf_all, test_q_abf_all, test_ag_all, avg_flops, avg_time = \
    #     model_test('0037', model,
    #                loader_0037,
    #                get_task_cond_vector("VIF"))
    # print(f'0037:'
    #       f'test vif:{test_vif_all:.4f}, test en:{test_en_all:.4f}, test ssim:{test_ssim_all:.4f}, '
    #       f'test sf:{test_sf_all:.4f}, test q_abf:{test_q_abf_all:.4f}, test ag:{test_ag_all:.4f}')
    # print(f'avg_flops:{avg_flops:.4f}(G), avg_time:{avg_time:.4f}(s)')
    #
    # test_vif_all, test_en_all, test_ssim_all, test_sf_all, test_q_abf_all, test_ag_all, avg_flops, avg_time = \
    #     model_test('MRIPET', model,
    #                MRIPET_loader,
    #                get_task_cond_vector("MMF"))
    # print(f'MRIPET:'
    #       f'test vif:{test_vif_all:.4f}, test en:{test_en_all:.4f}, test ssim:{test_ssim_all:.4f}, '
    #       f'test sf:{test_sf_all:.4f}, test q_abf:{test_q_abf_all:.4f}, test ag:{test_ag_all:.4f}')
    # print(f'avg_flops:{avg_flops:.4f}(G), avg_time:{avg_time:.4f}(s)')
    #
    # test_vif_all, test_en_all, test_ssim_all, test_sf_all, test_q_abf_all, test_ag_all, avg_flops, avg_time = \
    #     model_test('MRISPECT', model,
    #                MRISPECT_loader,
    #                get_task_cond_vector("MMF"))
    # print(f'MRISPECT:'
    #       f'test vif:{test_vif_all:.4f}, test en:{test_en_all:.4f}, test ssim:{test_ssim_all:.4f}, '
    #       f'test sf:{test_sf_all:.4f}, test q_abf:{test_q_abf_all:.4f}, test ag:{test_ag_all:.4f}')
    # print(f'avg_flops:{avg_flops:.4f}(G), avg_time:{avg_time:.4f}(s)')
    #
    # test_vif_all, test_en_all, test_ssim_all, test_sf_all, test_q_abf_all, test_ag_all, avg_flops, avg_time = \
    #     model_test('tumor', model,
    #                tumor_loader,
    #                get_task_cond_vector("MMF"))
    # print(f'tumor:'
    #       f'test vif:{test_vif_all:.4f}, test en:{test_en_all:.4f}, test ssim:{test_ssim_all:.4f}, '
    #       f'test sf:{test_sf_all:.4f}, test q_abf:{test_q_abf_all:.4f}, test ag:{test_ag_all:.4f}')
    # print(f'avg_flops:{avg_flops:.4f}(G), avg_time:{avg_time:.4f}(s)')


def normalize_image(image: torch.Tensor, new_range=(0, 1)) -> torch.Tensor:
    min_val, max_val = new_range
    image = image.float()
    img_min = image.min()
    img_max = image.max()
    normalized_image = (image - img_min) / (img_max - img_min)
    normalized_image = normalized_image * (max_val - min_val) + min_val

    return normalized_image


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    # seed = 123
    # seed_everything(seed=seed)

    # torch.autograd.set_detect_anomaly(True)

    parser = argparse.ArgumentParser()
    parser.add_argument("--batch_size", type=int, default=1, help="")
    parser.add_argument("--input_size", type=int, default=3, help="")
    parser.add_argument("--hidden_size", type=int, default=256, help="")
    parser.add_argument("--cond_dim", type=int, default=6, help="")
    parser.add_argument("--AE_num_layers", type=int, default=4, help="")
    parser.add_argument("--pool_size", type=int, default=128, help="")
    parser.add_argument("--model_path", type=str,
                        default='./model/GCFN/GCFN.pth',
                        help="")
    parser.add_argument("--image_save_path", type=str,
                        default='image_save/GCFN',
                        help="")

    opt = parser.parse_args()
    print(opt)

    model_test_visualization()

import os

os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch
import torch.nn as nn
import torch.nn.init as init
from torch.utils.data import DataLoader
import torch.optim as optim
import random
import argparse
import numpy as np
from PIL import Image
import time
from tqdm import tqdm
# from dataloader.dataloader_unify import train_dataloader, test_dataloader
from dataloader.dataloader_all_6tasks import train_dataloader, test_dataloader
# from model.DRDB_C import DRDB_C
from model.DRDB_C_Expert import GCFN
# from model.DRDB_C_Expert_No_Gate import GCFN
from model.JointAE import JointAE
from loss.sub_loss import UniColorLoss, SSIMLoss_NoBrightness, CrCbColorLoss, GradientLossSC, GradientLoss, \
    GradientLoss_Sharpen, IntensityLoss, SSIMLoss
from loss.main_loss import M3Loss
from loss.main_crcb_loss import M3Loss as M3Loss_crcb
from utils.ycrcb import rgb_to_ycrcb, ycrcb_to_rgb, rgb_y_cr_cb, y_cr_cb_rgb
from utils.metrics import ssim, ms_ssim, VIF, EN, SF, q_abf, AG, MI
from utils.Semantic_Sampler_6tasks import SemanticController

INDEX_TO_TASK = {v: k for k, v in {
    "Multi-focus Fusion": 0,
    "Multi-exposure Fusion": 1,
    "Visible-Infrared Fusion": 2,
    "Multimodal Medical Fusion": 3,
    "Visible-Near-Infrared Fusion": 4,
    "Pansharpening Fusion": 5,
}.items()}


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


def model_test(task, model, dataloader_test, controller, device):
    model.eval()
    test_vif = 0.0
    test_mi = 0.0
    test_en = 0.0
    test_ms_ssim = 0.0
    test_ssim = 0.0
    test_sf = 0.0
    test_q_abf = 0.0
    test_ag = 0.0
    with torch.no_grad():
        for batch_idx, (modal_A, modal_B, label, task_id, _) in enumerate(dataloader_test):
            modal_A = modal_A.to(device)
            modal_B = modal_B.to(device)
            label = label.to(device)
            task_id = task_id.to(device)

            task_name = INDEX_TO_TASK[task_id.item()]
            if task_name == "Multi-focus Fusion":
                _, cond_vec, _ = controller.sample_by_specified_weights([1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
            elif task_name == "Multi-exposure Fusion":
                _, cond_vec, _ = controller.sample_by_specified_weights([0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
            cond_vec_tensor = torch.from_numpy(cond_vec).unsqueeze(0).float().to(device)
            if task_id.item() == 0:
                output = model(modal_A, modal_B, cond_vec_tensor)
            elif task_id.item() == 1:
                output = model(modal_A, modal_B, cond_vec_tensor)

            test_vif += VIF(output, modal_A, modal_B)
            test_mi += MI(output, modal_A, modal_B)
            test_en += EN(output)
            test_ms_ssim += ms_ssim(output, modal_A, modal_B)
            test_ssim += ssim(output, modal_A, modal_B)
            test_sf += SF(output)
            test_q_abf += q_abf(output, modal_A, modal_B)
            test_ag += AG(output)

        test_vif_all = test_vif / len(dataloader_test)
        test_mi_all = test_mi / len(dataloader_test)
        test_en_all = test_en / len(dataloader_test)
        test_ms_ssim_all = test_ms_ssim / len(dataloader_test)
        test_ssim_all = test_ssim / len(dataloader_test)
        test_sf_all = test_sf / len(dataloader_test)
        test_q_abf_all = test_q_abf / len(dataloader_test)
        test_ag_all = test_ag / len(dataloader_test)
    return test_vif_all, test_mi_all, test_en_all, test_ms_ssim_all, test_ssim_all, test_sf_all, test_q_abf_all, test_ag_all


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


def initialize_gcfn_with_teachers(
        model,
        teacher_paths,
        map_location='cpu',
        train_teachers=False,
):
    if len(teacher_paths) != model.num_tasks:
        raise ValueError(
            f"Number of teacher models ({len(teacher_paths)}) "
            f"does not match num_tasks ({model.num_tasks})."
        )

    for task_idx, teacher_path in enumerate(teacher_paths):
        print(
            f"Loading teacher {task_idx + 1}/{model.num_tasks}: "
            f"{teacher_path}"
        )
        checkpoint = torch.load(
            teacher_path,
            map_location=map_location
        )
        if isinstance(checkpoint, dict) and 'model' in checkpoint:
            state_dict = checkpoint['model']
        elif isinstance(checkpoint, dict) and 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
        else:
            state_dict = checkpoint

        clean_state_dict = {}
        for key, value in state_dict.items():
            if key.startswith('module.'):
                key = key[len('module.'):]
            clean_state_dict[key] = value
        state_dict = clean_state_dict

        encoder_A_state = {
            key.replace('encoder_A.', '', 1): value
            for key, value in state_dict.items()
            if key.startswith('encoder_A.')
        }
        encoder_B_state = {
            key.replace('encoder_B.', '', 1): value
            for key, value in state_dict.items()
            if key.startswith('encoder_B.')
        }
        reparameterize_state = {
            key.replace('Reparameterize.', '', 1): value
            for key, value in state_dict.items()
            if key.startswith('Reparameterize.')
        }

        if len(encoder_A_state) == 0:
            raise RuntimeError(
                f"No encoder_A parameters found in teacher: "
                f"{teacher_path}"
            )
        if len(encoder_B_state) == 0:
            raise RuntimeError(
                f"No encoder_B parameters found in teacher: "
                f"{teacher_path}"
            )
        if len(reparameterize_state) == 0:
            raise RuntimeError(
                f"No Reparameterize parameters found in teacher: "
                f"{teacher_path}"
            )

        expert = model.experts[task_idx]

        expert.encoder_A.load_state_dict(
            encoder_A_state,
            strict=True
        )
        expert.encoder_B.load_state_dict(
            encoder_B_state,
            strict=True
        )
        expert.Reparameterize.load_state_dict(
            reparameterize_state,
            strict=True
        )

        # 新增：根据 train_teachers 控制教师模型是否参与训练
        if train_teachers:
            for param in expert.parameters():
                param.requires_grad = True
            expert.train()
            print(
                f"Teacher {task_idx + 1} loaded and set to trainable."
            )
        else:
            for param in expert.parameters():
                param.requires_grad = False
            expert.eval()
            print(
                f"Teacher {task_idx + 1} loaded and frozen."
            )

    for name, param in model.named_parameters():
        if name.startswith('experts.'):
            continue
        if 'film' in name:
            continue
        if not param.requires_grad:
            continue

        if 'weight' in name:
            init.normal_(param, mean=0, std=0.01)
        elif 'bias' in name:
            param.data.fill_(0.0)

    print("GCFN initialization completed.")
    return model


def print_model_parameter_info(model):
    total_params = 0
    trainable_params = 0
    frozen_params = 0

    print("\n" + "=" * 80)
    print("Frozen Parameters")
    print("=" * 80)

    for name, param in model.named_parameters():

        num_params = param.numel()
        total_params += num_params

        if not param.requires_grad:
            frozen_params += num_params

            print(
                f"[Frozen] "
                f"{name:<80} "
                f"shape={str(tuple(param.shape)):<25} "
                f"params={num_params:,}"
            )

    print("\n" + "=" * 80)
    print("Trainable Parameters")
    print("=" * 80)

    for name, param in model.named_parameters():

        if param.requires_grad:
            num_params = param.numel()
            trainable_params += num_params

            print(
                f"[Trainable] "
                f"{name:<77} "
                f"shape={str(tuple(param.shape)):<25} "
                f"params={num_params:,}"
            )
    print(f"Total parameters     : {total_params:,}")
    print(f"Frozen parameters    : {frozen_params:,}")
    print(f"Trainable parameters : {trainable_params:,}")


def get_pure_ratio(epoch, total_epochs):
    if epoch < 0.1 * total_epochs:
        pure_ratio = 1.0
    elif epoch < 0.2 * total_epochs:
        pure_ratio = 0.7
    else:
        pure_ratio = 0.5
    return pure_ratio


def train():
    # seed = 123
    # seed_everything(seed=seed)

    # torch.autograd.set_detect_anomaly(True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    device_teacher = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")
    # teacher_device = torch.device("cuda:1" if torch.cuda.is_available() else "cpu")

    parser = argparse.ArgumentParser()
    parser.add_argument("--n_epochs", type=int, default=500, help="")
    parser.add_argument("--batch_size", type=int, default=1, help="")
    parser.add_argument("--input_size", type=int, default=3, help="")
    parser.add_argument("--hidden_size", type=int, default=256, help="")
    parser.add_argument("--cond_dim", type=int, default=6, help="")
    parser.add_argument("--AE_num_layers", type=int, default=4, help="")
    parser.add_argument("--pool_size", type=int, default=128, help="")
    parser.add_argument("--optim", type=str, default='AdamW', help="Adam or AdamW or SGD")
    parser.add_argument("--b1", type=float, default=0.9, help="adam: decay of fmodal_Bst order momentum of gradient")
    parser.add_argument("--b2", type=float, default=0.999, help="adam: decay of fmodal_Bst order momentum of gradient")
    parser.add_argument("--lr", type=float, default=0.0005, help="")
    parser.add_argument("--weight_decay_if", type=str, default='No', help="Yes or No")
    parser.add_argument("--weight_decay", type=float, default=0.00005, help="")
    parser.add_argument("--save_path", type=str,
                        default='./ckpt/GCFN',
                        help="")

    parser.add_argument("--PBFNet_MFF_path", type=str,
                        default='./model/teacher_model/MFF/MFF_teacher.pth',
                        help="")
    parser.add_argument("--PBFNet_MEF_path", type=str,
                        default='./model/teacher_model/MEF/MEF_teacher.pth',
                        help="")
    parser.add_argument("--PBFNet_int_path", type=str, default='./model/teacher_model/Int/Int_teacher.pth',
                        help="")
    parser.add_argument("--PBFNet_grad_path", type=str,
                        default='./model/teacher_model/Grad/Grad_teacher.pth',
                        help="")
    parser.add_argument("--PBFNet_ssim_path", type=str, default='./model/teacher_model/SSIM/SSIM_teacher.pth',
                        help="")
    parser.add_argument("--PBFNet_color_path", type=str, default='./model/teacher_model/Color/Color_teacher.pth',
                        help="")

    parser.add_argument("--pure_ratio", type=float, default=0.5,
                        help="")
    opt = parser.parse_args()
    print(opt)

    os.makedirs(opt.save_path, exist_ok=True)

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

    train_loader = train_dataloader(batch_size=opt.batch_size, shuffle=True, num_workers=8)
    (MFI_Real_loader, Lytro_loader, SCIE_loader, MEFB_loader, MSRS_loader, M3FD_loader, LLVIP_loader,
     M3FD_DET_loader, FMB_SEG_loader, MRISPECT_loader, VNIRF_loader, WV3_loader) = test_dataloader(
        batch_size=1, shuffle=False, num_workers=8)

    model = GCFN(input_size=opt.input_size, hidden_size=opt.hidden_size, AE_num_layers=opt.AE_num_layers,
                 pool_size=opt.pool_size)

    initialize_gcfn_with_teachers(model=model,
                                  teacher_paths=[opt.PBFNet_MFF_path, opt.PBFNet_MEF_path, opt.PBFNet_int_path,
                                                 opt.PBFNet_grad_path, opt.PBFNet_ssim_path, opt.PBFNet_color_path])

    model = model.to(device)
    print_model_parameter_info(model)

    PBFNet_MFF = JointAE(input_size=3, hidden_size=64, AE_num_layers=4, pool_size=64, modal_sel='no').to(device_teacher)
    PBFNet_MFF.load_state_dict(torch.load(opt.PBFNet_MFF_path))

    PBFNet_MEF = JointAE(input_size=3, hidden_size=64, AE_num_layers=4, pool_size=64, modal_sel='no').to(
        device_teacher)
    PBFNet_MEF.load_state_dict(torch.load(opt.PBFNet_MEF_path))

    PBFNet_int = JointAE(input_size=3, hidden_size=64, AE_num_layers=4, pool_size=64, modal_sel='no').to(device_teacher)
    PBFNet_int.load_state_dict(torch.load(opt.PBFNet_int_path))

    PBFNet_grad = JointAE(input_size=3, hidden_size=64, AE_num_layers=4, pool_size=64, modal_sel='no').to(
        device_teacher)
    PBFNet_grad.load_state_dict(torch.load(opt.PBFNet_grad_path))

    PBFNet_ssim = JointAE(input_size=3, hidden_size=64, AE_num_layers=4, pool_size=64, modal_sel='no').to(
        device_teacher)
    PBFNet_ssim.load_state_dict(torch.load(opt.PBFNet_ssim_path))

    PBFNet_color = JointAE(input_size=3, hidden_size=64, AE_num_layers=4, pool_size=64, modal_sel='no').to(
        device_teacher)
    PBFNet_color.load_state_dict(torch.load(opt.PBFNet_color_path))

    criterion_main = nn.L1Loss()
    criterion_ssim = SSIMLoss().to(device)
    criterion_color = CrCbColorLoss().to(device)
    criterion_grad = GradientLoss_Sharpen(if_th='yes', threshold=0.1, gamma=0.9, sharpen_strength=2.0,
                                          pad_mode='reflect').to(device)
    criterion_int = IntensityLoss(loss_type='mse', int_style='max').to(device)

    criterion_teacher = nn.L1Loss()

    mff_weight = 1.0
    mef_weight = 1.0
    int_weight = 1.0
    grad_weight = 5.0
    ssim_weight = 1.0
    color_weight = 10.0

    if opt.weight_decay_if == 'Yes':
        if opt.optim == 'Adam':
            optimizer = optim.Adam(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=opt.lr,
                betas=(opt.b1, opt.b2),
                weight_decay=opt.weight_decay)
        elif opt.optim == 'AdamW':
            optimizer = optim.AdamW(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=opt.lr,
                betas=(opt.b1, opt.b2),
                weight_decay=opt.weight_decay)
        elif opt.optim == 'SGD':
            optimizer = optim.SGD(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=opt.lr,
                momentum=0.9,
                weight_decay=opt.weight_decay)
        else:
            raise ValueError(f"optim must be either 'Adam' or 'AdamW' or 'SGD'!")
    elif opt.weight_decay_if == 'No':
        if opt.optim == 'Adam':
            optimizer = optim.Adam(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=opt.lr,
                betas=(opt.b1, opt.b2))
        elif opt.optim == 'AdamW':
            optimizer = optim.AdamW(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=opt.lr,
                betas=(opt.b1, opt.b2))
        elif opt.optim == 'SGD':
            optimizer = optim.SGD(
                filter(lambda p: p.requires_grad, model.parameters()),
                lr=opt.lr,
                momentum=0.9)
        else:
            raise ValueError(f"optim must be either 'Adam' or 'AdamW' or 'SGD'!")

    else:
        raise ValueError(f"weight_decay_if must be either 'Yes' or 'No'!")

    # scheduler = CosineAnnealingWarmRestarts(
    #     optimizer,
    #     T_0=50,
    #     T_mult=2,
    #     eta_min=1e-6
    # )
    # scheduler = CosineAnnealingLR(
    #     optimizer,
    #     T_max=opt.n_epochs,
    #     eta_min=5e-5,
    #     last_epoch=-1
    # )

    log_file = os.path.join(opt.save_path, 'test_metrics.txt')

    with open(log_file, 'w') as f:
        f.write("Training Test Metrics Log\n")
        f.write("=" * 50 + "\n\n")

    for epoch in range(opt.n_epochs):
        model.train()
        for expert in model.experts:
            expert.eval()
        PBFNet_MFF.eval()
        PBFNet_MEF.eval()
        PBFNet_int.eval()
        PBFNet_grad.eval()
        PBFNet_ssim.eval()
        PBFNet_color.eval()

        current_pure_ratio = get_pure_ratio(
            epoch,
            opt.n_epochs
        )

        running_loss = 0.0
        progress_bar_train = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{opt.n_epochs}", unit="batch")
        for batch_idx, (modal_A, modal_B, label, task_label, _) in enumerate(train_loader):
            modal_A = modal_A.to(device)
            modal_B = modal_B.to(device)

            modal_A_teacher, modal_B_teacher = modal_A.to(device_teacher), modal_B.to(device_teacher)

            label = label.to(device)
            task_label = task_label.to(device)

            if controller._sampling_rng.rand() < current_pure_ratio:
                _, cond_w, _ = controller.sample_pure_batch(1)
            else:
                _, cond_w, _ = controller.sample_transition_online(n_samples=1)

            cond_w = torch.from_numpy(cond_w).float().to(device)

            output = model(modal_A, modal_B, cond_w)

            with torch.no_grad():
                if task_label.item() == 0:
                    teacher_mef_out = PBFNet_MEF(modal_A_teacher, modal_B_teacher).detach().to(device)
                    teacher_int_out = PBFNet_int(modal_A_teacher, modal_B_teacher).detach().to(device)
                    teacher_grad_out = PBFNet_grad(modal_A_teacher, modal_B_teacher).detach().to(device)
                    teacher_ssim_out = PBFNet_ssim(modal_A_teacher, modal_B_teacher).detach().to(device)
                    teacher_color_out = PBFNet_color(modal_A_teacher, modal_B_teacher).detach().to(device)

                elif task_label.item() == 1:
                    teacher_mff_out = PBFNet_MFF(modal_A_teacher, modal_B_teacher).detach().to(device)
                    teacher_int_out = PBFNet_int(modal_A_teacher, modal_B_teacher).detach().to(device)
                    teacher_grad_out = PBFNet_grad(modal_A_teacher, modal_B_teacher).detach().to(device)
                    teacher_ssim_out = PBFNet_ssim(modal_A_teacher, modal_B_teacher).detach().to(device)
                    teacher_color_out = PBFNet_color(modal_A_teacher, modal_B_teacher).detach().to(device)

                else:
                    teacher_mff_out = PBFNet_MFF(modal_A_teacher, modal_B_teacher).detach().to(device)
                    teacher_mef_out = PBFNet_MEF(modal_A_teacher, modal_B_teacher).detach().to(device)
                    teacher_int_out = PBFNet_int(modal_A_teacher, modal_B_teacher).detach().to(device)
                    teacher_grad_out = PBFNet_grad(modal_A_teacher, modal_B_teacher).detach().to(device)
                    teacher_ssim_out = PBFNet_ssim(modal_A_teacher, modal_B_teacher).detach().to(device)
                    teacher_color_out = PBFNet_color(modal_A_teacher, modal_B_teacher).detach().to(device)

            if task_label.item() == 0:
                mff_loss = mff_weight * criterion_main(output, label)
                mef_loss = mef_weight * criterion_teacher(output, teacher_mef_out)
                int_loss = int_weight * (
                        criterion_int(output, modal_A, modal_B) + 0.5 * criterion_teacher(output, teacher_int_out))
                grad_loss = grad_weight * (criterion_grad(output, modal_A, modal_B) + 0.5 * criterion_teacher(output,
                                                                                                              teacher_grad_out))
                ssim_loss = ssim_weight * (0.5 * criterion_ssim(output, modal_A) + 0.5 * criterion_ssim(output,
                                                                                                        modal_B) + 0.5 * criterion_teacher(
                    output, teacher_ssim_out))
                color_loss = color_weight * (
                        criterion_color(output, label) + 0.5 * criterion_teacher(output, teacher_color_out))

                is_pure = torch.sum(cond_w[0] > 0.999) == 1
                if is_pure:
                    pure_idx = torch.argmax(cond_w[0]).item()
                    if pure_idx == 0:
                        loss = mff_loss
                    elif pure_idx == 1:
                        loss = mef_loss
                    elif pure_idx == 2:
                        loss = int_loss
                    elif pure_idx == 3:
                        loss = grad_loss
                    elif pure_idx == 4:
                        loss = ssim_loss
                    elif pure_idx == 5:
                        loss = color_loss
                else:
                    loss = (cond_w[0, 0] * mff_loss +
                            cond_w[0, 1] * mef_loss +
                            cond_w[0, 2] * int_loss +
                            cond_w[0, 3] * grad_loss +
                            cond_w[0, 4] * ssim_loss +
                            cond_w[0, 5] * color_loss)

            elif task_label.item() == 1:
                mff_loss = mff_weight * criterion_teacher(output, teacher_mff_out)
                mef_loss = mef_weight * criterion_main(output, label)
                int_loss = int_weight * (
                        criterion_int(output, modal_A, modal_B) + 0.5 * criterion_teacher(output, teacher_int_out))
                grad_loss = grad_weight * (criterion_grad(output, modal_A, modal_B) + 0.5 * criterion_teacher(output,
                                                                                                              teacher_grad_out))
                ssim_loss = ssim_weight * (0.5 * criterion_ssim(output, modal_A) + 0.5 * criterion_ssim(output,
                                                                                                        modal_B) + 0.5 * criterion_teacher(
                    output, teacher_ssim_out))
                color_loss = color_weight * (
                        criterion_color(output, label) + 0.5 * criterion_teacher(output, teacher_color_out))

                is_pure = torch.sum(cond_w[0] > 0.999) == 1
                if is_pure:
                    pure_idx = torch.argmax(cond_w[0]).item()
                    if pure_idx == 0:
                        loss = mff_loss
                    elif pure_idx == 1:
                        loss = mef_loss
                    elif pure_idx == 2:
                        loss = int_loss
                    elif pure_idx == 3:
                        loss = grad_loss
                    elif pure_idx == 4:
                        loss = ssim_loss
                    elif pure_idx == 5:
                        loss = color_loss
                else:
                    loss = (cond_w[0, 0] * mff_loss +
                            cond_w[0, 1] * mef_loss +
                            cond_w[0, 2] * int_loss +
                            cond_w[0, 3] * grad_loss +
                            cond_w[0, 4] * ssim_loss +
                            cond_w[0, 5] * color_loss)

            elif task_label.item() == 2:
                mff_loss = mff_weight * criterion_teacher(output, teacher_mff_out)
                mef_loss = mef_weight * criterion_teacher(output, teacher_mef_out)
                int_loss = int_weight * (
                        criterion_int(output, modal_A, modal_B) + 0.5 * criterion_teacher(output, teacher_int_out))
                grad_loss = grad_weight * (criterion_grad(output, modal_A, modal_B) + 0.5 * criterion_teacher(output,
                                                                                                              teacher_grad_out))
                ssim_loss = ssim_weight * (0.5 * criterion_ssim(output, modal_A) + 0.5 * criterion_ssim(output,
                                                                                                        modal_B) + 0.5 * criterion_teacher(
                    output, teacher_ssim_out))
                color_loss = color_weight * (
                        criterion_color(output, label) + 0.5 * criterion_teacher(output, teacher_color_out))

                is_pure = torch.sum(cond_w[0] > 0.999) == 1
                if is_pure:
                    pure_idx = torch.argmax(cond_w[0]).item()
                    if pure_idx == 0:
                        loss = mff_loss
                    elif pure_idx == 1:
                        loss = mef_loss
                    elif pure_idx == 2:
                        loss = int_loss
                    elif pure_idx == 3:
                        loss = grad_loss
                    elif pure_idx == 4:
                        loss = ssim_loss
                    elif pure_idx == 5:
                        loss = color_loss
                else:
                    loss = (cond_w[0, 0] * mff_loss +
                            cond_w[0, 1] * mef_loss +
                            cond_w[0, 2] * int_loss +
                            cond_w[0, 3] * grad_loss +
                            cond_w[0, 4] * ssim_loss +
                            cond_w[0, 5] * color_loss)

            else:
                raise ValueError(f"Task id {task_label.item()} not supported!")

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            progress_bar_train.update(1)
            progress_bar_train.set_postfix(loss=running_loss / (batch_idx + 1))
        train_loss = running_loss / len(train_loader)
        progress_bar_train.close()
        # scheduler.step()
        print(f'Epoch {epoch + 1}/{opt.n_epochs}, train loss: {train_loss:.4f}')

        if (epoch + 1) % 1 == 0:
            vif_mfi_real, mi_mfi_real, en_mfi_real, ms_ssim_mfi_real, ssim_mfi_real, sf_mfi_real, qabf_mfi_real, ag_mfi_real = model_test(
                'MFF', model,
                MFI_Real_loader,
                controller,
                device)
            print(
                f'MFI-Real: test vif:{vif_mfi_real:.4f}, test mi:{mi_mfi_real:.4f}, test en:{en_mfi_real:.4f}, test ms-ssim:{ms_ssim_mfi_real:.4f}, test ssim:{ssim_mfi_real:.4f}, '
                f'test sf:{sf_mfi_real:.4f}, test q_abf:{qabf_mfi_real:.4f}, test ag:{ag_mfi_real:.4f}')

            vif_Lytro, mi_Lytro, en_Lytro, ms_ssim_Lytro, ssim_Lytro, sf_Lytro, qabf_Lytro, ag_Lytro = model_test(
                'MFF', model,
                Lytro_loader,
                controller,
                device)
            print(
                f'Lytro: test vif:{vif_Lytro:.4f}, test mi:{mi_Lytro:.4f}, test en:{en_Lytro:.4f}, test ms-ssim:{ms_ssim_Lytro:.4f}, test ssim:{ssim_Lytro:.4f}, '
                f'test sf:{sf_Lytro:.4f}, test q_abf:{qabf_Lytro:.4f}, test ag:{ag_Lytro:.4f}')

            vif_scie, mi_scie, en_scie, ms_ssim_scie, ssim_scie, sf_scie, qabf_scie, ag_scie = model_test(
                'MEF',
                model,
                SCIE_HR_loader,
                controller,
                device)
            print(
                f'SCIE: test vif:{vif_scie:.4f}, test mi:{mi_scie:.4f}, test en:{en_scie:.4f}, test ms-ssim:{ms_ssim_scie:.4f}, test ssim:{ssim_scie:.4f}, '
                f'test sf:{sf_scie:.4f}, test q_abf:{qabf_scie:.4f}, test ag:{ag_scie:.4f}')

            file_name = f"epoch_{epoch + 1}.pth"
            file_path = os.path.join(opt.save_path, file_name)
            torch.save(model.state_dict(), file_path)

            with open(log_file, 'a') as f:
                f.write(f"epoch {epoch + 1}:\n")
                f.write(
                    f"MFI-Real:: vif:{vif_mfi_real:.4f} mi:{mi_mfi_real:.4f} en:{en_mfi_real:.4f} ms-ssim:{ms_ssim_mfi_real:.4f} ssim:{ssim_mfi_real:.4f} "
                    f"sf:{sf_mfi_real:.4f} q_abf:{qabf_mfi_real:.4f} ag:{ag_mfi_real:.4f}\n")
                f.write(
                    f"Lytro:: vif:{vif_Lytro:.4f} mi:{mi_Lytro:.4f} en:{en_Lytro:.4f} ms-ssim:{ms_ssim_Lytro:.4f} ssim:{ssim_Lytro:.4f} "
                    f"sf:{sf_Lytro:.4f} q_abf:{qabf_Lytro:.4f} ag:{ag_Lytro:.4f}\n")
                f.write(
                    f"SCIE:: vif:{vif_scie:.4f} mi:{mi_scie:.4f} en:{en_scie:.4f} ms-ssim:{ms_ssim_scie:.4f} ssim:{ssim_scie:.4f} "
                    f"sf:{sf_scie:.4f} q_abf:{qabf_scie:.4f} ag:{ag_scie:.4f}\n")
                f.write("\n")

    print("训练完成！")


if __name__ == "__main__":
    train()

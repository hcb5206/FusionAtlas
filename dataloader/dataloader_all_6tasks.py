import os
from torch.utils.data import Dataset, DataLoader, ConcatDataset
from PIL import Image
import torch
import torchvision.transforms as transforms
import math
import random
from pathlib import Path

TASK_MAP = {
    "MFF": 0,
    "MEF": 1,
    "VIF": 2,
    'MMF': 3,
    'VNIF': 4,
    'MSPF': 5
}


class ResizeKeepRatio:
    def __init__(self, downsample=1.0, divisible=2):
        self.downsample = downsample
        self.divisible = divisible

    def __call__(self, img):
        w, h = img.size
        factor = 1.0 / self.downsample
        new_w = max(1, self.make_divisible(round(w * factor), self.divisible))
        new_h = max(1, self.make_divisible(round(h * factor), self.divisible))
        return transforms.Resize((new_h, new_w))(img)

    def make_divisible(self, x, divisible):
        return round(x / divisible) * divisible


class MFFDataset(Dataset):
    def __init__(self, near_focus_dir, far_focus_dir, labels_dir,
                 transform=None, transform_resize=None, task_encoding="id"):
        super().__init__()
        self.near_focus_dir = near_focus_dir
        self.far_focus_dir = far_focus_dir
        self.labels_dir = labels_dir
        self.transform = transform
        self.transform_resize = transform_resize
        self.task_encoding = task_encoding
        self.task_id = TASK_MAP["MFF"]
        self.num_tasks = len(TASK_MAP)

        self.near_images = sorted(os.listdir(near_focus_dir))
        self.far_images = sorted(os.listdir(far_focus_dir))
        self.label_images = sorted(os.listdir(labels_dir))

        assert len(self.near_images) == len(self.far_images) == len(self.label_images), \
            "远焦、近焦和标签图像的数量不一致"

        self.near_paths = [os.path.join(near_focus_dir, f) for f in self.near_images]
        self.far_paths = [os.path.join(far_focus_dir, f) for f in self.far_images]
        self.label_paths = [os.path.join(labels_dir, f) for f in self.label_images]

    def __len__(self):
        return len(self.near_images)

    def __getitem__(self, idx):
        near_path = self.near_paths[idx]
        far_path = self.far_paths[idx]
        label_path = self.label_paths[idx]

        img1 = Image.open(near_path).convert('RGB')
        img2 = Image.open(far_path).convert('RGB')
        gt = Image.open(label_path).convert('RGB')

        width, height = img1.size
        total_pixels = width * height
        threshold_pixels = 920 * 920

        if total_pixels > threshold_pixels:
            if self.transform_resize is not None:
                img1 = self.transform_resize(img1)
                img2 = self.transform_resize(img2)
                gt = self.transform_resize(gt)
        else:
            if self.transform is not None:
                img1 = self.transform(img1)
                img2 = self.transform(img2)
                gt = self.transform(gt)

        if self.task_encoding == "id":
            task_label = self.task_id
        elif self.task_encoding == "one-hot":
            task_label = torch.zeros(self.num_tasks)
            task_label[self.task_id] = 1.0
        else:
            raise ValueError("task_encoding 仅支持 'id' 或 'one-hot'")

        # 新增：获取不带扩展名的样本名（以 near_images 的文件名为准）
        sample_name = os.path.splitext(self.near_images[idx])[0]

        # 新增：加入 sample_name
        return img1, img2, gt, task_label, sample_name


class MEFDataset(Dataset):
    """多曝光融合数据集，适配 sample/ 文件夹结构，每次随机抽取两张曝光图像作为 A/B"""

    def __init__(self, root_dir, transform=None, task_encoding="id"):
        super().__init__()
        self.root_dir = Path(root_dir)
        self.transform = transform
        self.task_encoding = task_encoding
        self.task_id = TASK_MAP["MEF"]
        self.num_tasks = len(TASK_MAP)

        sample_dir = self.root_dir / "sample"
        self.sample_names = sorted([d.name for d in sample_dir.iterdir() if d.is_dir()])
        if not self.sample_names:
            raise RuntimeError(f"未在 {sample_dir} 中找到任何样本文件夹")

    def __len__(self):
        return len(self.sample_names)

    def __getitem__(self, idx):
        sample_name = self.sample_names[idx]
        sample_folder = self.root_dir / "sample" / sample_name

        image_paths = []
        for ext in ('.JPG', '.jpg', '.PNG', '.png', '.JPEG', '.jpeg'):
            image_paths.extend(sample_folder.glob(f'*{ext}'))
        if len(image_paths) < 2:
            raise RuntimeError(f"样本 {sample_name} 图像数量不足 2 张")

        img1_path, img2_path = random.sample(image_paths, 2)
        img1 = Image.open(img1_path).convert('RGB')
        img2 = Image.open(img2_path).convert('RGB')

        gt_path = None
        for ext in ('.JPG', '.jpg', '.PNG', '.png', '.JPEG', '.jpeg'):
            p = self.root_dir / "label" / f"{sample_name}{ext}"
            if p.exists():
                gt_path = p
                break
        if gt_path is None:
            raise FileNotFoundError(f"找不到 GT 图像: {sample_name}")
        gt = Image.open(gt_path).convert('RGB')

        if self.transform:
            img1 = self.transform(img1)
            img2 = self.transform(img2)
            gt = self.transform(gt)

        if self.task_encoding == "id":
            task_label = self.task_id
        elif self.task_encoding == "one-hot":
            task_label = torch.zeros(self.num_tasks)
            task_label[self.task_id] = 1.0
        else:
            raise ValueError("task_encoding 仅支持 'id' 或 'one-hot'")

        # 新增：加入 sample_name（这里原本就是文件夹名字，无扩展名）
        return img1, img2, gt, task_label, sample_name


class UnifyFusionDataset(Dataset):
    def __init__(self, task_name, A_dir, B_dir, label_dir, transform=None, task_encoding="id"):
        if task_name not in TASK_MAP:
            raise ValueError(f"无效任务名：{task_name}，可选任务：{list(TASK_MAP.keys())}")

        self.task_name = task_name
        self.A_dir = A_dir
        self.B_dir = B_dir
        self.label_dir = label_dir
        self.transform = transform
        self.task_encoding = task_encoding

        self.task_id = TASK_MAP[task_name]
        self.num_tasks = len(TASK_MAP)

        self.A_images = sorted(os.listdir(A_dir))
        self.B_images = sorted(os.listdir(B_dir))
        self.label_images = sorted(os.listdir(label_dir))

        assert len(self.A_images) == len(self.B_images), \
            f"{self.task_name}任务：modal_A和modal_B图像的数量不一致"
        assert len(self.A_images) == len(self.label_images), \
            f"{self.task_name}任务：modal_A和label图像的数量不一致"

    def __len__(self):
        return len(self.A_images)

    def __getitem__(self, idx):
        A_img_path = os.path.join(self.A_dir, self.A_images[idx])
        B_img_path = os.path.join(self.B_dir, self.B_images[idx])
        label_img_path = os.path.join(self.label_dir, self.label_images[idx])

        A_img = Image.open(A_img_path).convert('RGB')
        B_img = Image.open(B_img_path).convert('RGB')
        label_img = Image.open(label_img_path).convert('RGB')

        if self.transform:
            A_img = self.transform(A_img)
            B_img = self.transform(B_img)
            label_img = self.transform(label_img)

        if self.task_encoding == "id":
            task_label = self.task_id
        elif self.task_encoding == "one-hot":
            task_label = torch.zeros(self.num_tasks)
            task_label[self.task_id] = 1.0
        else:
            raise ValueError("task_encoding仅支持'id'或'one-hot'")

        # 新增：获取不带扩展名的样本名
        sample_name = os.path.splitext(self.A_images[idx])[0]

        # 新增：加入 sample_name
        return A_img, B_img, label_img, task_label, sample_name


def train_dataloader(batch_size=1, shuffle=True, num_workers=0):
    transform = transforms.Compose([
        transforms.ToTensor(),
        # transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    # transform_resize = transforms.Compose([
    #     transforms.Resize((240, 192)),
    #     transforms.ToTensor(),
    #     # transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    # ])

    transform_mff = transforms.Compose([
        ResizeKeepRatio(downsample=2.0),
        # transforms.Resize((312, 216)),
        transforms.ToTensor(),
        # transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    ])
    transform_mff_resize = transforms.Compose([
        ResizeKeepRatio(downsample=3.0),
        # transforms.Resize((312, 216)),
        transforms.ToTensor(),
        # transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    ])
    transform_mef = transforms.Compose([
        ResizeKeepRatio(downsample=3.0),
        # transforms.Resize((353, 235)),
        transforms.ToTensor(),
        # transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    ])
    transform_vif_llvip = transforms.Compose([
        ResizeKeepRatio(downsample=3.0),
        # transforms.Resize((426, 342)),
        transforms.ToTensor(),
        # transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    ])
    transform_vif_msrs = transforms.Compose([
        ResizeKeepRatio(downsample=2.0),
        # transforms.Resize((426, 342)),
        transforms.ToTensor(),
        # transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    ])
    transform_vif_m3fd = transforms.Compose([
        ResizeKeepRatio(downsample=3.0),
        # transforms.Resize((426, 342)),
        transforms.ToTensor(),
        # transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    ])
    transform_vnif = transforms.Compose([
        ResizeKeepRatio(downsample=2.0),
        # transforms.Resize((353, 235)),
        transforms.ToTensor(),
        # transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    ])

    mff_train_dataset = MFFDataset(
        near_focus_dir="/mnt/disk1/hcb/datasets/image_fusion/train_unify/MFF/near",
        far_focus_dir="/mnt/disk1/hcb/datasets/image_fusion/train_unify/MFF/far",
        labels_dir='/mnt/disk1/hcb/datasets/image_fusion/train_unify/MFF/label',
        transform=transform_mff,
        transform_resize=transform_mff_resize,
        task_encoding="id"
    )
    mff_dataset = ConcatDataset([mff_train_dataset])

    mef_train_dataset = UnifyFusionDataset(
        task_name="MEF",
        A_dir="/mnt/disk1/hcb/datasets/image_fusion/train_unify/MEF/under",
        B_dir="/mnt/disk1/hcb/datasets/image_fusion/train_unify/MEF/over",
        label_dir='/mnt/disk1/hcb/datasets/image_fusion/train_unify/MEF/label',
        transform=transform_mef,
        task_encoding="id"
    )
    mef_dataset = ConcatDataset([mef_train_dataset])

    vif_llvip = UnifyFusionDataset(
        task_name="VIF",
        A_dir="/mnt/disk1/hcb/datasets/image_fusion/VIF/LLVIP_train/train_dataset/vi",
        B_dir="/mnt/disk1/hcb/datasets/image_fusion/VIF/LLVIP_train/train_dataset/ir",
        label_dir="/mnt/disk1/hcb/datasets/image_fusion/VIF/LLVIP_train/train_dataset/vi",
        transform=transform_vif_llvip,
        task_encoding="id"
    )
    vif_m3fd = UnifyFusionDataset(
        task_name="VIF",
        A_dir="/mnt/disk1/hcb/datasets/image_fusion/VIF/M3FD/vi",
        B_dir="/mnt/disk1/hcb/datasets/image_fusion/VIF/M3FD/ir",
        label_dir="/mnt/disk1/hcb/datasets/image_fusion/VIF/M3FD/vi",
        transform=transform_vif_m3fd,
        task_encoding="id"
    )
    vif_msrs = UnifyFusionDataset(
        task_name="VIF",
        A_dir="/mnt/disk1/hcb/datasets/image_fusion/VIF/MSRS_train/vi",
        B_dir="/mnt/disk1/hcb/datasets/image_fusion/VIF/MSRS_train/ir",
        label_dir="/mnt/disk1/hcb/datasets/image_fusion/VIF/MSRS_train/vi",
        transform=transform_vif_msrs,
        task_encoding="id"
    )
    vif_dataset = ConcatDataset([vif_llvip, vif_m3fd, vif_msrs])

    mmf_train_dataset = UnifyFusionDataset(
        task_name="MMF",
        A_dir="/mnt/disk1/hcb/datasets/image_fusion/train_unify/MMF/PET-SPECT",
        B_dir="/mnt/disk1/hcb/datasets/image_fusion/train_unify/MMF/MRI",
        label_dir='/mnt/disk1/hcb/datasets/image_fusion/train_unify/MMF/PET-SPECT',
        transform=transform,
        task_encoding="id"
    )
    mmf_dataset = ConcatDataset([mmf_train_dataset])

    vnif_train_dataset = UnifyFusionDataset(
        task_name="VNIF",
        A_dir="/mnt/disk1/hcb/datasets/image_fusion/train_unify/VNIF/vi",
        B_dir="/mnt/disk1/hcb/datasets/image_fusion/train_unify/VNIF/nir",
        label_dir='/mnt/disk1/hcb/datasets/image_fusion/train_unify/VNIF/vi',
        transform=transform_vnif,
        task_encoding="id"
    )
    vnif_dataset = ConcatDataset([vnif_train_dataset])

    mspf_train_dataset = UnifyFusionDataset(
        task_name="MSPF",
        A_dir="/mnt/disk1/hcb/datasets/image_fusion/train_unify/MSPF/lsm",
        B_dir="/mnt/disk1/hcb/datasets/image_fusion/train_unify/MSPF/pan",
        label_dir='/mnt/disk1/hcb/datasets/image_fusion/train_unify/MSPF/lsm',
        transform=transform,
        task_encoding="id"
    )
    mspf_dataset = ConcatDataset([mspf_train_dataset])

    unified_dataset = ConcatDataset([mff_dataset, mef_dataset, vif_dataset])
    # unified_dataset = ConcatDataset([mff_dataset, mef_dataset, vif_dataset, mmf_dataset, vnif_dataset, mspf_dataset])

    # print(f"MFF dataset:{len(mff_dataset)}, MEF dataset:{len(mef_dataset)}, VIF dataset:{len(vif_dataset)}, "
    #       f"MMF dataset:{len(mmf_dataset)}, VNIF dataset:{len(vnif_dataset)}, MSPF dataset:{len(mspf_dataset)}")

    train_loader = DataLoader(
        unified_dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False
    )

    # print("=" * 60)
    # print("📊 数据集合并信息")
    # print("=" * 60)
    # for task, size in dataset_sizes.items():
    #     print(f"  - {task}：{size} 个样本")
    # print("=" * 60)

    return train_loader


def test_dataloader(batch_size=1, shuffle=False, num_workers=0):
    transform = transforms.Compose([
        # ResizeKeepRatio(downsample=1.5),
        transforms.ToTensor(),
        # transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    ])
    # transform_SICE_HR = transforms.Compose([
    #     ResizeKeepRatio(downsample=1.5),
    #     transforms.ToTensor(),
    #     # transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    # ])
    # transform_MEFB = transforms.Compose([
    #     ResizeKeepRatio(downsample=1.2),
    #     transforms.ToTensor(),
    #     # transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    # ])
    # transform_LLVIP = transforms.Compose([
    #     ResizeKeepRatio(downsample=1.3),
    #     transforms.ToTensor(),
    #     # transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    # ])
    # transform_VNIR = transforms.Compose([
    #     ResizeKeepRatio(downsample=1.5),
    #     transforms.ToTensor(),
    #     # transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
    # ])
    # transform_SCIE_all = transforms.Compose([
    #     ResizeKeepRatio(downsample=5),
    #     # transforms.Resize((426, 342)),
    #     transforms.ToTensor(),
    #     # transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
    # ])
    test_MFI_Real = UnifyFusionDataset(
        task_name="MFF",
        A_dir="/mnt/disk1/hcb/datasets/image_fusion/test_datasets/MFF/MFI-Real/near",
        B_dir="/mnt/disk1/hcb/datasets/image_fusion/test_datasets/MFF/MFI-Real/far",
        label_dir='/mnt/disk1/hcb/datasets/image_fusion/test_datasets/MFF/MFI-Real/label',
        transform=transform,
        task_encoding="id"
    )
    MFI_Real_loader = DataLoader(
        test_MFI_Real,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False
    )

    test_Lytro = UnifyFusionDataset(
        task_name="MFF",
        A_dir="/mnt/disk1/hcb/datasets/image_fusion/test_datasets/MFF/Lytro/near",
        B_dir="/mnt/disk1/hcb/datasets/image_fusion/test_datasets/MFF/Lytro/far",
        label_dir="/mnt/disk1/hcb/datasets/image_fusion/test_datasets/MFF/Lytro/far",
        transform=transform,
        task_encoding="id"
    )
    Lytro_loader = DataLoader(
        test_Lytro,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False
    )

    test_SCIE = UnifyFusionDataset(
        task_name="MEF",
        A_dir="/mnt/disk1/hcb/datasets/image_fusion/test_datasets/MEF/SCIE/under",
        B_dir="/mnt/disk1/hcb/datasets/image_fusion/test_datasets/MEF/SCIE/over",
        label_dir='/mnt/disk1/hcb/datasets/image_fusion/test_datasets/MEF/SCIE/label',
        transform=transform,
        task_encoding="id"
    )
    SCIE_loader = DataLoader(
        test_SCIE,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False
    )

    test_MEFB = UnifyFusionDataset(
        task_name="MEF",
        A_dir="/mnt/disk1/hcb/datasets/image_fusion/test_datasets/MEF/MEFB/under",
        B_dir="/mnt/disk1/hcb/datasets/image_fusion/test_datasets/MEF/MEFB/over",
        label_dir="/mnt/disk1/hcb/datasets/image_fusion/test_datasets/MEF/MEFB/over",
        transform=transform,
        task_encoding="id"
    )
    MEFB_loader = DataLoader(
        test_MEFB,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False
    )

    test_MSRS = UnifyFusionDataset(
        task_name="VIF",
        A_dir="/mnt/disk1/hcb/datasets/image_fusion/test_datasets/VIF/MSRS/vi",
        B_dir="/mnt/disk1/hcb/datasets/image_fusion/test_datasets/VIF/MSRS/ir",
        label_dir="/mnt/disk1/hcb/datasets/image_fusion/test_datasets/VIF/MSRS/vi",
        transform=transform,
        task_encoding="id"
    )
    MSRS_loader = DataLoader(
        test_MSRS,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False
    )

    test_M3FD = UnifyFusionDataset(
        task_name="VIF",
        A_dir="/mnt/disk1/hcb/datasets/image_fusion/test_datasets/VIF/M3FD/vi",
        B_dir="/mnt/disk1/hcb/datasets/image_fusion/test_datasets/VIF/M3FD/ir",
        label_dir="/mnt/disk1/hcb/datasets/image_fusion/test_datasets/VIF/M3FD/vi",
        transform=transform,
        task_encoding="id"
    )
    M3FD_loader = DataLoader(
        test_M3FD,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False
    )

    test_LLVIP = UnifyFusionDataset(
        task_name="VIF",
        A_dir="/mnt/disk1/hcb/datasets/image_fusion/test_datasets/VIF/LLVIP/vi",
        B_dir="/mnt/disk1/hcb/datasets/image_fusion/test_datasets/VIF/LLVIP/ir",
        label_dir="/mnt/disk1/hcb/datasets/image_fusion/test_datasets/VIF/LLVIP/vi",
        transform=transform,
        task_encoding="id"
    )
    LLVIP_loader = DataLoader(
        test_LLVIP,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False
    )

    test_M3FD_DET = UnifyFusionDataset(
        task_name="VIF",
        A_dir="/mnt/disk1/hcb/datasets/image_fusion/VIF/M3FD_Detection/test/vi",
        B_dir="/mnt/disk1/hcb/datasets/image_fusion/VIF/M3FD_Detection/test/ir",
        label_dir="/mnt/disk1/hcb/datasets/image_fusion/VIF/M3FD_Detection/test/vi",
        transform=transform,
        task_encoding="id"
    )
    M3FD_DET_loader = DataLoader(
        test_M3FD_DET,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False
    )

    test_FMB_SEG = UnifyFusionDataset(
        task_name="VIF",
        A_dir="/mnt/disk1/hcb/datasets/image_fusion/VIF/FMB/test/test/vi",
        B_dir="/mnt/disk1/hcb/datasets/image_fusion/VIF/FMB/test/test/ir",
        label_dir="/mnt/disk1/hcb/datasets/image_fusion/VIF/FMB/test/test/vi",
        transform=transform,
        task_encoding="id"
    )
    FMB_SEG_loader = DataLoader(
        test_FMB_SEG,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False
    )

    test_MRISPECT = UnifyFusionDataset(
        task_name="MMF",
        A_dir="/mnt/disk1/hcb/datasets/image_fusion/test_datasets/MMF/SPECT/SPECT",
        B_dir="/mnt/disk1/hcb/datasets/image_fusion/test_datasets/MMF/SPECT/MRI",
        label_dir="/mnt/disk1/hcb/datasets/image_fusion/test_datasets/MMF/SPECT/SPECT",
        transform=transform,
        task_encoding="id"
    )
    MRISPECT_loader = DataLoader(
        test_MRISPECT,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False
    )

    test_VNIRF = UnifyFusionDataset(
        task_name="VNIF",
        A_dir="/mnt/disk1/hcb/datasets/image_fusion/test_datasets/VNIRF/VI",
        B_dir="/mnt/disk1/hcb/datasets/image_fusion/test_datasets/VNIRF/NIR",
        label_dir="/mnt/disk1/hcb/datasets/image_fusion/test_datasets/VNIRF/VI",
        transform=transform,
        task_encoding="id"
    )
    VNIRF_loader = DataLoader(
        test_VNIRF,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False
    )

    test_WV3 = UnifyFusionDataset(
        task_name="MSPF",
        A_dir="/mnt/disk1/hcb/datasets/image_fusion/test_datasets/MS-PAN/WV3/LMS",
        B_dir="/mnt/disk1/hcb/datasets/image_fusion/test_datasets/MS-PAN/WV3/PAN",
        label_dir="/mnt/disk1/hcb/datasets/image_fusion/test_datasets/MS-PAN/WV3/LMS",
        transform=transform,
        task_encoding="id"
    )
    WV3_loader = DataLoader(
        test_WV3,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False
    )

    return (MFI_Real_loader, Lytro_loader, SCIE_loader, MEFB_loader, MSRS_loader, M3FD_loader, LLVIP_loader,
            M3FD_DET_loader, FMB_SEG_loader, MRISPECT_loader, VNIRF_loader, WV3_loader)


def denormalize(tensor, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
    if len(tensor.shape) == 4:
        tensor = tensor.squeeze(0)

    mean_tensor = torch.tensor(mean).view(3, 1, 1).to(tensor.device)
    std_tensor = torch.tensor(std).view(3, 1, 1).to(tensor.device)

    denorm_tensor = tensor * std_tensor + mean_tensor

    denorm_tensor = torch.clamp(denorm_tensor, 0.0, 1.0)

    return denorm_tensor

# if __name__ == "__main__":
#     train_loader = train_dataloader(
#         batch_size=1,
#         shuffle=True,
#         num_workers=0
#     )
#
#     print(len(train_loader))

# print("\n🔍 测试合并后的数据加载（前5个样本）")
# print("=" * 60)
# task_count = {0: 0, 1: 0, 2: 0, 3: 0}
# for idx, (A_img, B_img, _, task_label) in enumerate(train_loader):
#     if idx >= 30:
#         break
#     task_id = task_label.item()
#     task_count[task_id] += 1
#
#     task_name = [k for k, v in TASK_MAP.items() if v == task_id][0]
#     print(f"样本 {idx + 1}：")
#     print(f"  - 任务类型：{task_name}（ID={task_id}）")
#     print(f"  - A图像形状：{A_img.shape}")
#     print(f"  - B图像形状：{B_img.shape}")
#
# print("\n📈 前5个样本的任务分布：")
# for task_id, count in task_count.items():
#     task_name = [k for k, v in TASK_MAP.items() if v == task_id][0]
#     print(f"  - {task_name}：{count} 个")

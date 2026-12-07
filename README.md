# FusionAtlas

Training and testing instructions for **FusionAtlas: Learning a Continuous Capability Space for Task-Adaptive Image Fusion**.

## Installation

Place `requirement.txt` in the project root. The following setup targets Linux, Python 3.10, and the paper's PyTorch 2.9.1 / CUDA 12.8 configuration. The Python version is a setup choice, not a version specified by the paper.

```bash
conda create -n fusionatlas python=3.10 -y
conda activate fusionatlas
python -m pip install --upgrade pip setuptools wheel
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu128
```

The PyTorch pairing and CUDA index follow the [official installation commands](https://pytorch.org/get-started/previous-versions/#v291).

Install full `mmcv==2.1.0` with compiled operators for this exact PyTorch/CUDA environment before installing the remaining dependencies. Do not substitute `mmcv-lite` or install both packages. A compatible prebuilt MMCV wheel has not been verified for this configuration; if unavailable, a source build requires the CUDA toolkit, a C++ compiler, and the [MMCV build procedure](https://mmcv.readthedocs.io/en/latest/get_started/build.html). Building MMCV 2.1.0 against PyTorch 2.9.1 must be validated on the target machine; this dependency file does not establish that compatibility.

After the matching MMCV build is installed, run:

```bash
python -m pip install -r requirement.txt
python -m pip check
```

The code requires exactly `ultralytics==8.4.184`. MMSegmentation is pinned to 1.2.2 and MMCV to 2.1.0; the package's [version checks](https://github.com/open-mmlab/mmsegmentation/blob/v1.2.2/mmseg/__init__.py) exclude MMCV 2.2.0 and newer.

Check the installed environment before training:

```bash
python -c "import torch, torchvision; print('PyTorch:', torch.__version__); print('Torchvision:', torchvision.__version__); print('CUDA:', torch.version.cuda); print('GPUs:', torch.cuda.device_count()); assert torch.cuda.is_available(); assert torch.cuda.device_count() >= 2"
python -c "import mmcv, mmengine, mmseg; import mmcv.ops; from mmseg.apis import init_model; print('MMCV:', mmcv.__version__, 'MMEngine:', mmengine.__version__, 'MMSegmentation:', mmseg.__version__)"
python -c "import ultralytics, piq, thop, scipy, skimage, joblib; from volcenginesdkarkruntime import Ark; from ultralytics.utils.nms import non_max_suppression; assert ultralytics.__version__ == '8.4.184'; print('Dependency imports passed')"
```

`requirement.txt` was derived from the project imports and explicit version checks. It has not been validated by a clean installation and full training run. The downloaded semantic `.pkl` files are sufficient for training and testing; an `ARK_API_KEY` is needed only when generating new language embeddings with the encoding scripts.

## Model Files

Download the pretrained models and semantic distribution files [here](https://drive.google.com/drive/folders/1jer29nMlTs_u1Hhv7qP7Ze69i4P_155M).


Place the six teacher checkpoints in the following locations:

```text
model/teacher_model/MFF/MFF_teacher.pth
model/teacher_model/MEF/MEF_teacher.pth
model/teacher_model/Int/Int_teacher.pth
model/teacher_model/Grad/Grad_teacher.pth
model/teacher_model/SSIM/SSIM_teacher.pth
model/teacher_model/Color/Color_teacher.pth
```

Place the semantic distribution files in:

```text
utils/vector/fusion_task_distribution_doubao_2048_6tasks.pkl
utils/vector/Fusion_task_semantic_indications_doubao_2048.pkl
utils/vector/Downstream_task_semantic_distribution_doubao_2048.pkl
```

For the commands below, place the released CSF and TCM checkpoints at `model/GCFN/GCFN.pth` and `model/AWS/AWS.pth`, respectively. Place `yolo11s.pt` at `model/yolo/yolo11s.pt`, and the full Cityscapes SegFormer-B4 checkpoint at `model/segformer/segformer_b4_cityscapes.pth`.

## Before Running

Run all commands from the FusionAtlas project root in a configured Python environment. The training scripts use CUDA devices 0 and 1. Use batch size 1 and keep model architecture arguments consistent with the selected checkpoints.

Update the training and testing paths in `dataloader/dataloader_all_6tasks.py` to match your local datasets. Its test loader constructs all listed datasets, including datasets that are not selected for reporting.

For CSF training, keep `unified_dataset` restricted to MFF, MEF, and VIF. Before TCM training with fusion tasks, change that assignment to include all six existing task datasets:

```python
unified_dataset = ConcatDataset([
    mff_dataset, mef_dataset, vif_dataset,
    mmf_dataset, vnif_dataset, mspf_dataset
])
```

The commands use `/path/to/M3FD_Detection`, `/path/to/FMB`, and `/path/to/mmsegmentation` as placeholders. Replace them with your local paths. Use the full MMSegmentation configuration directory, including the inherited `_base_` files, for SegFormer-B4.

## CSF: Capability Space Fusion

### Testing

To generate fused images with the pretrained CSF model, run:

```bash
python model_test_expert.py --model_path model/GCFN/GCFN.pth --image_save_path image_save/GCFN --batch_size 1 --hidden_size 256 --AE_num_layers 4 --pool_size 128
```

Set `specify_weight` in `model_test_expert.py` before running. Its six entries follow the order **MFF, MEF, intensity, gradient, structure, and color**. Use nonnegative weights that sum to 1. The current setting `[1, 0, 0, 0, 0, 0]` selects the MFF capability. The script saves fused images and prints fusion quality metrics.

### Training

To train CSF from the six pretrained teacher models, run:

```bash
python main_expert.py --n_epochs 500 --batch_size 1 --hidden_size 256 --AE_num_layers 4 --pool_size 128 --optim AdamW --lr 0.0005 --weight_decay_if Yes --weight_decay 0.00001 --save_path ckpt/GCFN
```

Checkpoints are saved as `ckpt/GCFN/epoch_1.pth`, `epoch_2.pth`, and so on. Select a trained checkpoint for `--GCFN_ckpt_path` in the second stage.

## TCM: Task-to-Capability Mapping

### Testing

To test task-adaptive fusion with pretrained CSF and TCM models, run:

```bash
python test_stage_2.py --gcfn_ckpt model/GCFN/GCFN.pth --aws_ckpt model/AWS/AWS.pth --batch_size 1 --hidden_size 128 --cond_dim 2048 --AE_num_layers 3 --AE_num_blocks 2 --pool_size 128 --save_dir image_save/stage_2 --log_file image_save/stage_2/metrics_summary.txt
```

The current `fusion_test_datasets` list enables MSRS, M3FD, and LLVIP. To test the other fusion tasks, edit this list in `test_stage_2.py` and enable the corresponding entries. The task IDs are MFF: `0`, MEF: `1`, VIF: `2`, MMF: `3`, VNIF: `4`, and MSPF: `5`. Keep entries comma-separated.

Fused images are written to `image_save/stage_2`, and metrics are recorded in `image_save/stage_2/metrics_summary.txt`.

### Training

After preparing all six fusion datasets and the downstream datasets, run:

```bash
python main_stage_2.py --train_tasks ALL --GCFN_ckpt_path model/GCFN/GCFN.pth --n_epochs 500 --batch_size 1 --hidden_size 128 --cond_dim 2048 --AE_num_layers 3 --AE_num_blocks 2 --pool_size 128 --optim AdamW --lr 0.0001 --weight_decay_if Yes --weight_decay 0.00001 --freeze_yolo --freeze_segformer --yolo_weights model/yolo/yolo11s.pt --m3fd_detection_root /path/to/M3FD_Detection --fmb_segmentation_root /path/to/FMB --segformer_config /path/to/mmsegmentation/configs/segformer/segformer_mit-b4_8xb1-160k_cityscapes-1024x1024.py --segformer_checkpoint model/segformer/segformer_b4_cityscapes.pth --save_path ckpt/stage_2
```

This command freezes CSF and both downstream models while training TCM. The explicit `--n_epochs 500` follows the approximate training duration described in the paper; the current second-stage script defaults to 100 epochs.

TCM checkpoints are saved as `ckpt/stage_2/AWS/epoch1_AWS.pth`, `epoch2_AWS.pth`, and so on. Use the selected checkpoint as `--aws_ckpt` when testing.

To train on selected tasks, replace `--train_tasks ALL` in the command above with the desired task names, for example:

```text
--train_tasks MFF MEF VIF MMF VNIF MSPF
--train_tasks DET SEG
--train_tasks VIF DET SEG
```


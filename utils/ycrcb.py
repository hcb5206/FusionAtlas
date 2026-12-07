import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import random
import numpy as np


def rgb_to_ycrcb(rgb_tensor):
    rgb_to_ycrcb_matrix = torch.tensor([
        [0.299, 0.587, 0.114],
        [-0.168736, -0.331264, 0.5],
        [0.5, -0.418688, -0.081312]
    ]).T.to(rgb_tensor.device)

    shift = torch.tensor([0.0, 0.5, 0.5]).to(rgb_tensor.device)

    ycrcb = torch.tensordot(rgb_tensor.permute(0, 2, 3, 1), rgb_to_ycrcb_matrix, dims=1) + shift
    ycrcb = ycrcb.permute(0, 3, 1, 2)

    y = ycrcb[:, 0:1, :, :]
    crcb = ycrcb[:, 1:, :, :]

    return y, crcb


def ycrcb_to_rgb(y, crcb):
    ycrcb_to_rgb_matrix = torch.tensor([
        [1.0, 0.0, 1.402],
        [1.0, -0.344136, -0.714136],
        [1.0, 1.772, 0.0]
    ]).T.to(y.device)

    shift = torch.tensor([0.0, -0.5, -0.5]).to(y.device)

    ycrcb = torch.cat([y, crcb], dim=1)
    ycrcb = ycrcb.permute(0, 2, 3, 1)

    rgb = torch.tensordot(ycrcb + shift, ycrcb_to_rgb_matrix, dims=1)
    rgb = rgb.permute(0, 3, 1, 2)

    rgb = torch.clamp(rgb, 0.0, 1.0)

    return rgb


def rgb_y_cr_cb(rgb_tensor):
    rgb_to_ycrcb_matrix = torch.tensor([
        [0.299, 0.587, 0.114],
        [-0.168736, -0.331264, 0.5],
        [0.5, -0.418688, -0.081312]
    ]).T.to(rgb_tensor.device)

    shift = torch.tensor([0.0, 0.5, 0.5]).to(rgb_tensor.device)

    ycrcb = torch.tensordot(rgb_tensor.permute(0, 2, 3, 1), rgb_to_ycrcb_matrix, dims=1) + shift

    ycrcb = ycrcb.permute(0, 3, 1, 2)

    y = ycrcb[:, 0:1, :, :]
    cr = ycrcb[:, 1:2, :, :]
    cb = ycrcb[:, 2:3, :, :]

    return y, cr, cb


def y_cr_cb_rgb(y_fused, cr1, cr2, cb1, cb2):
    B, _, H, W = cb1.shape

    cb_fused = torch.ones((B, 1, H, W), device=cb1.device)
    cr_fused = torch.ones((B, 1, H, W), device=cb1.device)

    cb_diff1 = torch.abs(cb1 - 0.5)
    cb_diff2 = torch.abs(cb2 - 0.5)
    cr_diff1 = torch.abs(cr1 - 0.5)
    cr_diff2 = torch.abs(cr2 - 0.5)

    cb_mask = (cb_diff1 + cb_diff2) == 0
    cr_mask = (cr_diff1 + cr_diff2) == 0

    cb_fused[cb_mask] = 0.5
    cr_fused[cr_mask] = 0.5

    cb_fused[~cb_mask] = (
                                 cb1[~cb_mask] * cb_diff1[~cb_mask] + cb2[~cb_mask] * cb_diff2[~cb_mask]
                         ) / (cb_diff1[~cb_mask] + cb_diff2[~cb_mask])

    cr_fused[~cr_mask] = (
                                 cr1[~cr_mask] * cr_diff1[~cr_mask] + cr2[~cr_mask] * cr_diff2[~cr_mask]
                         ) / (cr_diff1[~cr_mask] + cr_diff2[~cr_mask])

    ycbcr_fused = torch.cat((y_fused, cr_fused, cb_fused), dim=1)

    ycbcr_to_rgb_matrix = torch.tensor([
        [1.0, 0.0, 1.402],
        [1.0, -0.344136, -0.714136],
        [1.0, 1.772, 0.0]
    ], device=y_fused.device).T.to(y_fused.device)

    shift = torch.tensor([0.0, -0.5, -0.5], device=y_fused.device).view(1, 3, 1, 1)

    rgb = torch.tensordot((ycbcr_fused + shift), ycbcr_to_rgb_matrix, dims=([1], [0]))
    rgb = rgb.permute(0, 3, 1, 2)
    rgb = torch.clamp(rgb, 0.0, 1.0)

    return rgb

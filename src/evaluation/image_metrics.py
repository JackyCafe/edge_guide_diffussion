"""影像 PSNR、SSIM 與 MAE 指標。

本檔案使用繁體中文說明研究程式的用途。"""
import torch
import torch.nn.functional as F
from src.losses.diffusion_loss import boundary_mask

def masked_psnr(pred, gt, mask):
    """masked_psnr：執行此模組的對應運算或資料處理。"""
    error = ((pred.clamp(-1, 1) - gt) ** 2 * mask).sum((1, 2, 3))
    mse = error / (mask.sum((1, 2, 3)) * pred.shape[1]).clamp_min(1)
    return (10 * torch.log10(4 / mse.clamp_min(1e-10))).mean().item()

def masked_mae(pred, gt, mask):
    """masked_mae：執行此模組的對應運算或資料處理。"""
    error = (pred.clamp(-1, 1) - gt).abs()
    return ((error * mask).sum((1, 2, 3)) / (mask.sum((1, 2, 3)) * pred.shape[1]).clamp_min(1)).mean().item()

def masked_ssim(pred, gt, mask, window=11):
    """計算指定區域內的平均 SSIM。

    影像範圍由 [-1, 1] 轉換至 [0, 1]。
    Mask 用於選擇 SSIM Map 的有效位置。
    """
    if window < 1 or window % 2 != 1:
        raise ValueError("SSIM window 必須為正奇數。")

    x = (pred.clamp(-1, 1) + 1) / 2
    y = (gt.clamp(-1, 1) + 1) / 2

    def pool(z):
        return F.avg_pool2d(
            z,
            window,
            stride=1,
            padding=window // 2,
            count_include_pad=False,
        )

    ux = pool(x)
    uy = pool(y)

    vx = (pool(x * x) - ux * ux).clamp_min(0)
    vy = (pool(y * y) - uy * uy).clamp_min(0)
    cov = pool(x * y) - ux * uy

    c1 = 0.01 ** 2
    c2 = 0.03 ** 2

    numerator = (
        (2 * ux * uy + c1)
        * (2 * cov + c2)
    )

    denominator = (
        (ux.square() + uy.square() + c1)
        * (vx + vy + c2)
    )

    ssim_map = numerator / denominator.clamp_min(1e-12)

    pixels = mask.sum(dim=(1, 2, 3))
    valid = pixels > 0

    if not valid.any():
        return float("nan")

    scores = (
        (ssim_map * mask).sum(dim=(1, 2, 3))
        / (pixels * x.shape[1]).clamp_min(1)
    )

    return scores[valid].mean().item()

def boundary_mae(pred, gt, mask, kernel=11):
    """boundary_mae：執行此模組的對應運算或資料處理。"""
    band = boundary_mask(mask, kernel)
    valid = band.sum((1, 2, 3)) > 0
    if not valid.any():
        return float('nan')
    err = ((pred - gt).abs() * band).sum((1, 2, 3)) / (band.sum((1, 2, 3)) * gt.shape[1]).clamp_min(1)
    return err[valid].mean().item()

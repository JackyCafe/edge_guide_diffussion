"""Edge-Diffusion Stage 1 / Stage 2：以 Loss 為核心的訓練監控。

特色：
    1. 分別追蹤各項原始 Loss、加權 Loss 與 Generator / Discriminator Loss。
    2. 保留 Loss 權重、學習率及驗證指標。
    3. 顯示最近五個 Epoch 的預覽影像。
    4. 自動跳過缺失、NaN 與無限大的 CSV 數值。
    5. 保留 update_dashboard(csv_path, png_path, stage) 原介面。
"""

import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator
from PIL import Image


STAGE_CONFIG = {
    1: {
        "title": "Stage 1 - Edge Generator / Discriminator",
        "losses": [
            ("train_g_loss", "Generator Total Loss"),
            ("train_d_loss", "Discriminator Loss"),
            ("train_wbce", "WBCE Loss"),
            ("train_dice", "Dice Loss"),
            ("train_fm", "Feature Matching Loss"),
            ("train_adv", "Adversarial Loss"),
        ],
        "components": ["wbce", "dice", "fm", "adv"],
        "metrics": [
            ("f1", "Pixel F1"),
            ("tolerance_f1", "Tolerance F1 (2px)"),
            ("iou", "IoU"),
        ],
    },
    2: {
        "title": "Stage 2 - Diffusion Inpainting",
        "losses": [
            ("train_g_loss", "Generator Total Loss"),
            ("train_noise", "Noise Loss"),
            ("train_hole", "Hole Loss"),
            ("train_boundary", "Boundary Loss"),
            ("train_vgg", "VGG Perceptual Loss"),
            ("train_adv", "Adversarial Loss"),
        ],
        "components": ["noise", "hole", "boundary", "vgg", "adv", "fm"],
        "metrics": [
            ("psnr", "PSNR (dB)"),
            ("ssim", "SSIM"),
            ("mae", "MAE"),
            ("boundary_mae", "Boundary MAE"),
        ],
    },
}

# 相容不同 Trainer 可能使用的欄位名稱；先以左側名稱為準。
FIELD_ALIASES = {
    "train_g_loss": ("train_g_loss", "train_loss", "g_loss"),
    "train_d_loss": ("train_d_loss", "d_loss"),
    "train_wbce": ("train_wbce", "wbce_loss", "loss_wbce"),
    "train_dice": ("train_dice", "dice_loss", "loss_dice"),
    "train_fm": ("train_fm", "fm_loss", "loss_fm"),
    "train_adv": ("train_adv", "adv_loss", "loss_adv"),
    "train_noise": ("train_noise", "noise_loss", "loss_noise"),
    "train_hole": ("train_hole", "hole_loss", "loss_hole"),
    "train_boundary": ("train_boundary", "boundary_loss", "loss_boundary"),
    "train_vgg": ("train_vgg", "vgg_loss", "loss_vgg"),
}


def read_metrics(csv_path):
    """讀取 CSV；檔案不存在或內容為空時回傳空列表。"""
    csv_path = Path(csv_path)
    if not csv_path.is_file():
        return []

    with csv_path.open("r", newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def _parse_number(value):
    """將有效字串轉為有限浮點數。"""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _get_value(row, key):
    """依照欄位別名尋找第一個有效數值。"""
    for alias in FIELD_ALIASES.get(key, (key,)):
        number = _parse_number(row.get(alias))
        if number is not None:
            return number
    return None


def get_metric_pairs(rows, key):
    """取得 (Epoch, 數值)，並按 Epoch 排序。"""
    pairs = []
    for row in rows:
        epoch = _parse_number(row.get("epoch"))
        value = _get_value(row, key)
        if epoch is None or value is None:
            continue
        pairs.append((int(epoch) + 1, value))
    return sorted(pairs, key=lambda item: item[0])


def _draw_line(ax, pairs, label=None, color=None, marker=False):
    """繪製折線；最後一個點額外標記。"""
    if not pairs:
        return False
    epochs, values = zip(*pairs)
    ax.plot(
        epochs,
        values,
        linewidth=1.8,
        label=label,
        color=color,
        marker="o" if marker else None,
        markersize=3,
    )
    ax.scatter(epochs[-1], values[-1], s=24, color=color, zorder=3)
    return True


def _format_axis(ax, title, xlabel="Epoch", ylabel=None):
    """統一子圖標題、網格及刻度。"""
    ax.set_title(title, fontsize=10, fontweight="semibold", pad=8)
    ax.set_xlabel(xlabel, fontsize=8)
    if ylabel:
        ax.set_ylabel(ylabel, fontsize=8)
    ax.grid(True, linestyle="--", alpha=0.22)
    ax.tick_params(axis="both", labelsize=8)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6))


def _draw_single_loss(ax, rows, key, title):
    """繪製單項原始 Loss；若缺少欄位則明確提示。"""
    pairs = get_metric_pairs(rows, key)
    _draw_line(ax, pairs)
    _format_axis(ax, title, ylabel="Loss")
    if not pairs:
        ax.text(
            0.5, 0.5, "No recorded data",
            ha="center", va="center", transform=ax.transAxes,
            color="gray", fontsize=9,
        )


def _weighted_pairs(rows, component):
    """計算每個 Epoch 的 weight × raw loss。"""
    pairs = []
    for row in rows:
        epoch = _parse_number(row.get("epoch"))
        raw_loss = _get_value(row, f"train_{component}")
        weight = _get_value(row, f"weight_{component}")
        if epoch is None or raw_loss is None or weight is None:
            continue
        pairs.append((int(epoch) + 1, raw_loss * weight))
    return sorted(pairs, key=lambda item: item[0])


def _draw_weighted_contributions(ax, rows, components):
    """呈現每個 Loss 對總 G Loss 的實際加權貢獻。"""
    for component in components:
        pairs = _weighted_pairs(rows, component)
        if pairs:
            _draw_line(ax, pairs, label=component.upper())
    ax.axhline(0.0, linewidth=0.8, color="gray", alpha=0.6)
    _format_axis(ax, "Weighted Loss Contributions", ylabel="Weight × Loss")
    if ax.lines and len(ax.lines) > 1:
        ax.legend(fontsize=7, ncol=2, loc="best")
    else:
        ax.text(
            0.5, 0.5, "Requires raw Loss and weight columns",
            ha="center", va="center", transform=ax.transAxes,
            fontsize=8, color="gray",
        )


def _draw_loss_comparison(ax, rows, stage):
    """Stage 1 比較 G/D；Stage 2 額外顯示 FM。"""
    keys = [("train_g_loss", "G Total")]
    if stage == 1:
        keys.append(("train_d_loss", "D Loss"))
    else:
        keys.append(("train_fm", "FM Loss"))
    for key, label in keys:
        _draw_line(ax, get_metric_pairs(rows, key), label=label)
    _format_axis(ax, "G / D Loss" if stage == 1 else "Total / FM Loss", ylabel="Loss")
    if ax.lines:
        ax.legend(fontsize=8)


def _draw_recent_loss(ax, rows, window=10):
    """比較 G Loss 與最近幾個 Epoch 的移動平均。"""
    pairs = get_metric_pairs(rows, "train_g_loss")
    _draw_line(ax, pairs, label="G Loss")
    if pairs:
        epochs, values = zip(*pairs)
        smoothed = []
        for index in range(len(values)):
            start = max(0, index - window + 1)
            smoothed.append((epochs[index], float(np.mean(values[start:index + 1]))))
        _draw_line(ax, smoothed, label=f"Moving Avg ({window})")
    _format_axis(ax, "Generator Loss Trend", ylabel="Loss")
    if ax.lines:
        ax.legend(fontsize=8)


def _draw_weights(ax, rows, components):
    """繪製所有有效 Loss 權重，包含後期才啟用的 GAN/FM。"""
    for component in components:
        pairs = get_metric_pairs(rows, f"weight_{component}")
        if pairs:
            _draw_line(ax, pairs, label=component.upper())
    _format_axis(ax, "Loss Weights", ylabel="Weight")
    if ax.lines:
        ax.legend(fontsize=7, ncol=3, loc="best")


def _draw_learning_rates(ax, rows):
    """使用科學記號顯示 G/D Learning Rate。"""
    for key, label in (("g_lr", "G LR"), ("d_lr", "D LR")):
        pairs = get_metric_pairs(rows, key)
        if pairs:
            _draw_line(ax, pairs, label=label)
    _format_axis(ax, "Learning Rates", ylabel="LR")
    ax.ticklabel_format(axis="y", style="sci", scilimits=(0, 0))
    if ax.lines:
        ax.legend(fontsize=8)


def _draw_validation(ax, rows, metrics, stage):
    """顯示驗證指標；不同量綱不強行正規化。"""
    for key, label in metrics:
        pairs = get_metric_pairs(rows, key)
        if pairs:
            _draw_line(ax, pairs, label=label)
    _format_axis(ax, "Validation Metrics", ylabel="Score")
    if stage == 1:
        ax.set_ylim(0.0, 1.0)
    if ax.lines:
        ax.legend(fontsize=7, ncol=2, loc="best")
    if stage == 2:
        ax.text(
            0.02, 0.02, "Different units: use individual charts for exact comparison",
            transform=ax.transAxes, fontsize=7, color="gray",
        )


def _draw_previews(fig, grid, preview_paths):
    """保留最近五個 Epoch 的預覽圖。"""
    for index, path in enumerate(preview_paths):
        ax = fig.add_subplot(grid[5 + index, :])
        with Image.open(path) as source:
            image = source.convert("RGB")
            ax.imshow(image)
        ax.set_title(path.stem, fontsize=10, pad=5)
        ax.axis("off")


def _stage_number(stage):
    """接受 1、2、Stage 1、Stage 2 等格式。"""
    value = str(stage).strip().lower().replace(" ", "")
    if value in ("1", "stage1"):
        return 1
    if value in ("2", "stage2"):
        return 2
    raise ValueError(f"不支援的 Stage：{stage!r}")

def _update_stage2_dashboard(rows, png_path, previews):
    """Stage 2 影像重建品質與 Loss 監控。"""

    config = STAGE_CONFIG[2]

    height = 23 + 2.7 * len(previews)

    fig = plt.figure(
        figsize=(18, height),
        constrained_layout=True,
    )

    grid = fig.add_gridspec(
        7 + len(previews),
        3,
        height_ratios=[1.0] * 6
        + [0.18]
        + [1.3] * len(previews),
    )

    # ========================================
    # A. Reconstruction Quality
    # ========================================

    metric_groups = [
        (
            "PSNR",
            "dB",
            [
                ("psnr", "Full PSNR"),
                ("hole_psnr", "Hole PSNR"),
            ],
        ),
        (
            "SSIM",
            "SSIM",
            [
                ("ssim", "Full SSIM"),
                ("hole_ssim", "Hole SSIM"),
            ],
        ),
        (
            "MAE",
            "MAE",
            [
                ("mae", "Full MAE"),
                ("hole_mae", "Hole MAE"),
            ],
        ),
        (
            "Boundary MAE",
            "MAE",
            [
                ("boundary_mae", "Boundary MAE"),
            ],
        ),
        (
            "Known Region MAE",
            "MAE",
            [
                ("known_mae", "Known MAE"),
            ],
        ),
        (
            "Noise MSE by Region",
            "MSE",
            [
                ("train_noise_hole", "Hole Noise"),
                ("train_noise_known", "Known Noise"),
            ],
        ),
    ]

    for index, (title, ylabel, metrics) in enumerate(
        metric_groups
    ):
        ax = fig.add_subplot(
            grid[index // 3, index % 3]
        )

        _draw_metric_group(
            ax,
            rows,
            metrics,
            title,
            ylabel,
        )

    # ========================================
    # B. Training Loss
    # ========================================

    losses = [
        ("train_g_loss", "Generator Total Loss"),
        ("train_noise", "Noise Loss"),
        ("train_hole", "Hole Loss"),
        ("train_boundary", "Boundary Loss"),
        ("train_vgg", "VGG Perceptual Loss"),
    ]

    for index, (key, title) in enumerate(losses):
        ax = fig.add_subplot(
            grid[2 + index // 3, index % 3]
        )

        _draw_single_loss(ax, rows, key, title)

    ax = fig.add_subplot(grid[3, 2])

    _draw_metric_group(
        ax,
        rows,
        [
            ("train_adv", "Adversarial"),
            ("train_fm", "Feature Matching"),
        ],
        "Adversarial / FM Loss",
        "Loss",
    )

    # ========================================
    # C. Optimization Analysis
    # ========================================

    ax = fig.add_subplot(grid[4, 0])

    _draw_weighted_contributions(
        ax,
        rows,
        config["components"],
    )

    ax = fig.add_subplot(grid[4, 1])
    _draw_recent_loss(ax, rows)

    ax = fig.add_subplot(grid[4, 2])

    _draw_single_loss(
        ax,
        rows,
        "train_d_loss",
        "Discriminator Loss",
    )

    ax = fig.add_subplot(grid[5, 0])
    _draw_weights(ax, rows, config["components"])

    ax = fig.add_subplot(grid[5, 1])
    _draw_learning_rates(ax, rows)

    ax = fig.add_subplot(grid[5, 2])

    _draw_metric_group(
        ax,
        rows,
        [("epoch_seconds", "Epoch Runtime")],
        "Epoch Runtime",
        "Seconds",
    )

    # ========================================
    # D. Visual Reconstruction
    # ========================================

    heading = fig.add_subplot(grid[6, :])
    heading.axis("off")

    heading.text(
        0.5,
        0.5,
        "LATEST EPOCH VISUAL FEEDBACK",
        ha="center",
        va="center",
        fontsize=12,
        fontweight="bold",
    )

    for index, path in enumerate(previews):
        ax = fig.add_subplot(grid[7 + index, :])

        with Image.open(path) as source:
            image = source.convert("RGB")
            ax.imshow(image)

        ax.set_title(path.stem, fontsize=10)
        ax.axis("off")

    fig.suptitle(
        "Edge-Diffusion Stage 2 | "
        "Reconstruction & Loss Monitor V2",
        fontsize=16,
        fontweight="bold",
    )

    png_path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    fig.savefig(png_path, dpi=130)
    plt.close(fig)


def _draw_metric_group(ax, rows, metrics, title, ylabel):
    """繪製相同量綱的指標，並標示缺少的資料。"""
    missing = []
    plotted = False

    for key, label in metrics:
        pairs = get_metric_pairs(rows, key)

        if pairs:
            _draw_line(ax, pairs, label=label)
            plotted = True
        else:
            missing.append(label)

    _format_axis(ax, title, ylabel=ylabel)

    if plotted:
        ax.legend(fontsize=8, loc="best")

    if missing:
        ax.text(
            0.02,
            0.02,
            "N/A: " + ", ".join(missing),
            transform=ax.transAxes,
            fontsize=8,
            color="gray",
        )


def update_dashboard(csv_path, png_path, stage):
    """更新 Loss-Centric Dashboard；保留原有 Trainer 呼叫方式。"""
    csv_path = Path(csv_path)
    png_path = Path(png_path)
    rows = read_metrics(csv_path)
    if not rows:
        return

    stage_id = _stage_number(stage)
    config = STAGE_CONFIG[stage_id]
    visual_dir = png_path.parent / "visuals"
    previews = sorted(visual_dir.glob("epoch_*_preview.png"))[-5:]

    # Stage 2 使用獨立的 Reconstruction Dashboard。
    if stage_id == 2:
        _update_stage2_dashboard(
            rows,
            png_path,
            previews,
        )
        return
    return

    # 四排三欄監控圖 + Preview 區域標題 + 最多五排影像。
    height = 15.5 + 2.7 * len(previews)
    fig = plt.figure(figsize=(18, height), constrained_layout=True)
    grid = fig.add_gridspec(
        5 + len(previews),
        3,
        height_ratios=[1.0, 1.0, 1.1, 1.1, 0.18] + [1.3] * len(previews),
    )

    for index, (key, title) in enumerate(config["losses"]):
        ax = fig.add_subplot(grid[index // 3, index % 3])
        _draw_single_loss(ax, rows, key, title)

    ax = fig.add_subplot(grid[2, 0])
    _draw_weighted_contributions(ax, rows, config["components"])

    ax = fig.add_subplot(grid[2, 1])
    _draw_loss_comparison(ax, rows, stage_id)

    ax = fig.add_subplot(grid[2, 2])
    _draw_recent_loss(ax, rows)

    ax = fig.add_subplot(grid[3, 0])
    _draw_weights(ax, rows, config["components"])

    ax = fig.add_subplot(grid[3, 1])
    _draw_learning_rates(ax, rows)

    ax = fig.add_subplot(grid[3, 2])
    _draw_validation(ax, rows, config["metrics"], stage_id)

    heading = fig.add_subplot(grid[4, :])
    heading.axis("off")
    heading.text(
        0.5, 0.5, "LATEST EPOCH VISUAL FEEDBACK",
        ha="center", va="center", fontsize=12, fontweight="bold",
    )
    _draw_previews(fig, grid, previews)

    fig.suptitle(
        f"Edge-Diffusion {config['title']} | Loss-Centric Monitor",
        fontsize=16, fontweight="bold",
    )
    png_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(png_path, dpi=130)
    plt.close(fig)

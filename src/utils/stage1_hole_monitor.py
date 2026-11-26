"""Stage 1 驗證預覽：固定樣本池輪替與遮罩內 TP/FP/FN 監控。

本模組只負責視覺化，不修改驗證指標、訓練權重或 Checkpoint 選擇。
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import torch


def select_preview_index(
    epoch, dataset_size, pool_size=20, seed=42, dataset=None,
    min_gt_edges=10, empty_fraction=0.1,
):
    """使用固定種子建立樣本池，每個 Epoch 輪替一張驗證影像。

    epoch 為 0-based，dataset_size 必須大於零。
    """
    if dataset_size < 1:
        raise ValueError("Validation Dataset 不可為空")
    if pool_size < 1:
        raise ValueError("pool_size 必須大於零")

    generator = torch.Generator().manual_seed(seed)
    indices = torch.randperm(dataset_size, generator=generator).tolist()
    pool_size = min(pool_size, dataset_size)

    if dataset is None:
        return indices[epoch % pool_size]

    # 優先選有真實邊緣的樣本，保留少量空白樣本做負例監控。
    # 使用固定順序和固定驗證遮罩，確保每次執行可重現。
    cache_key = (id(dataset), dataset_size, pool_size, seed,
                 min_gt_edges, empty_fraction)
    cache = getattr(select_preview_index, "_cache", {})
    if cache_key in cache:
        selected = cache[cache_key]
        return selected[epoch % len(selected)]

    nonempty = []
    empty = []
    for index in indices:
        sample = dataset[index]
        hole = sample["mask"] >= 0.5
        gt = sample["edge"] >= 0.5
        edge_count = int((hole & gt).sum().item())
        if edge_count >= min_gt_edges:
            nonempty.append(index)
        else:
            empty.append(index)
        if len(nonempty) >= pool_size and len(empty) >= pool_size:
            break

    empty_slots = min(
        len(empty),
        int(round(pool_size * max(0.0, min(1.0, empty_fraction)))),
    )
    selected = nonempty[:pool_size - empty_slots]
    selected.extend(empty[:empty_slots])
    if len(selected) < pool_size:
        used = set(selected)
        selected.extend(index for index in indices if index not in used)
        selected = selected[:pool_size]
    cache[cache_key] = selected
    select_preview_index._cache = cache
    return selected[epoch % len(selected)]


def _single_channel(tensor):
    """將 1×H×W 或 H×W Tensor 轉為 NumPy 影像。"""
    tensor = tensor.detach().float().cpu()
    if tensor.ndim == 3 and tensor.shape[0] == 1:
        tensor = tensor[0]
    if tensor.ndim != 2:
        raise ValueError(f"預期單通道影像，實際 shape={tuple(tensor.shape)}")
    return tensor.numpy()


def _original_image(image):
    """將 [-1, 1] 的灰階或 RGB Tensor 轉為 [0, 1]。"""
    image = image.detach().float().cpu().clamp(-1, 1)
    image = (image + 1) / 2
    if image.shape[0] == 1:
        return image[0].numpy(), "gray"
    if image.shape[0] == 3:
        return image.permute(1, 2, 0).numpy(), None
    raise ValueError("原始影像只支援 1ch 或 3ch")


def save_stage1_hole_preview(
    path,
    original,
    mask,
    edge_gt,
    edge_probability,
    threshold=0.5,
    sample_index=None,
    return_stats=False,
):
    """繪製六欄 Stage 1 預覽，最後一欄只評估遮罩內像素。

    所有輸入均為單張 CHW Tensor；mask/edge_gt/probability 在 [0, 1]。
    紅色 FP、綠色 TP、藍色 FN；遮罩外維持黑色。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    original_array, original_cmap = _original_image(original)
    mask_array = _single_channel(mask)
    gt_array = _single_channel(edge_gt)
    prob_array = _single_channel(edge_probability)

    if not (original_array.shape[:2] == mask_array.shape ==
            gt_array.shape == prob_array.shape):
        raise ValueError("Original、Mask、GT、Probability 尺寸不一致")

    hole = mask_array >= 0.5
    gt = gt_array >= 0.5
    predicted = prob_array >= threshold

    # 遮罩外使用已知 GT，避免把原始影像區域誤當成模型預測成果。
    completed_probability = np.where(hole, prob_array, gt_array)
    completed_binary = np.where(hole, predicted, gt)

    tp = hole & predicted & gt
    fp = hole & predicted & ~gt
    fn = hole & ~predicted & gt
    overlay = np.zeros((*hole.shape, 3), dtype=np.float32)
    overlay[tp] = (0.15, 0.85, 0.25)
    overlay[fp] = (1.0, 0.20, 0.20)
    overlay[fn] = (0.20, 0.45, 1.0)

    fig, axes = plt.subplots(1, 6, figsize=(21, 3.9))
    axes[0].imshow(original_array, cmap=original_cmap, vmin=0, vmax=1)
    axes[1].imshow(mask_array, cmap="gray", vmin=0, vmax=1)
    axes[2].imshow(gt_array, cmap="gray", vmin=0, vmax=1)
    axes[3].imshow(completed_probability, cmap="gray", vmin=0, vmax=1)
    axes[4].imshow(completed_binary, cmap="gray", vmin=0, vmax=1)
    axes[5].imshow(overlay)

    titles = [
        "Original", "Mask", "Canny GT", "Completed Probability",
        f"Completed Binary (t={threshold:.2f})", "Hole-only: TP / FP / FN",
    ]
    for ax, title in zip(axes, titles):
        ax.set_title(title, fontsize=10)
        ax.axis("off")

    tp_count = int(tp.sum())
    fp_count = int(fp.sum())
    fn_count = int(fn.sum())
    gt_count = int((hole & gt).sum())
    pred_count = int((hole & predicted).sum())
    hole_pixels = int(hole.sum())
    denominator = 2 * tp_count + fp_count + fn_count
    # 空 GT 不給予 1.0；F1 留為 NaN，避免誤認為完美重建。
    hole_f1 = 2 * tp_count / denominator if gt_count and denominator else float("nan")
    precision = tp_count / (tp_count + fp_count) if pred_count else float("nan")
    recall = tp_count / gt_count if gt_count else float("nan")
    density = pred_count / hole_pixels if hole_pixels else float("nan")
    status = "Empty GT" if gt_count == 0 else f"Hole F1={hole_f1:.3f}"
    sample_text = f" | validation index={sample_index}" if sample_index is not None else ""
    fig.suptitle(
        f"Stage 1 Edge Preview{sample_text} | {status}"
        f" | GT={gt_count} Pred={pred_count}"
        " | Green=TP  Red=FP  Blue=FN",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    stats = {
        "hole_f1": float(hole_f1),
        "hole_precision": float(precision),
        "hole_recall": float(recall),
        "predicted_edge_density": float(density),
        "gt_edge_count": gt_count,
        "pred_edge_count": pred_count,
        "empty_gt": int(gt_count == 0),
    }
    return stats if return_stats else float(hole_f1)

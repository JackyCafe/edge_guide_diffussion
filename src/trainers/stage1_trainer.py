
"""Stage 1：Edge Generator / Discriminator 訓練與評估。

Loss:
    G1 = WBCE + Dice + Feature Matching + Hinge GAN
    D1 = Hinge Discriminator Loss

每個 Epoch 輸出：
    - gradient_stats.csv / gradient_dashboard.png
    - metrics.csv
    - TensorBoard
    - Preview PNG
    - Dashboard PNG
    - Best / Latest Checkpoint
"""

import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.optim import Adam
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from src.models.edge_generator import build_edge_generator
from src.models.edge_discriminator import EdgeDiscriminator

from src.losses.edge_loss import edge_losses, feature_matching
from src.losses.adversarial import hinge_d, hinge_g

from src.strategies.lr_scheduler import learning_rate
from src.strategies.cosine import CosineWeights

from src.evaluation.evaluator import evaluate_stage1

from src.utils.checkpoint import save_checkpoint
from src.utils.logging import append_metrics
from src.utils.dashboard import update_dashboard
from src.utils.stage1_hole_monitor import (
    save_stage1_hole_preview,
    select_preview_index,
)
from src.utils.gradient_metrics import (
    compute_loss_gradient_stats,
    average_gradient_stats,
    update_gradient_dashboard,
    parameter_gradient_norm,
)

class Stage1Trainer:
    """管理 Stage 1 G1 / D1 訓練、驗證與輸出。"""

    def __init__(
        self,
        cfg,
        train_loader,
        val_loader,
        device,
        run_dir
    ):
        self.cfg = cfg
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device

        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)

        self.visual_dir = self.run_dir / "visuals"
        self.visual_dir.mkdir(parents=True, exist_ok=True)

        self.metrics_path = self.run_dir / "metrics.csv"
        self.probability_path = self.run_dir / "probability_stats.csv"

        self.gradient_path = self.run_dir / "gradient_stats.csv"
        gradient_cfg = cfg.get("logging", {}).get("gradient", {})
        self.gradient_enabled = gradient_cfg.get("enabled", True)
        self.gradient_interval = int(gradient_cfg.get("every_n_steps", 100))
        self.gradient_cosine = gradient_cfg.get("cosine_similarity", True)
        self.gradient_dashboard = gradient_cfg.get("save_dashboard", True)
        if self.gradient_interval < 1:
            raise ValueError("gradient.every_n_steps must be >= 1")

        self.writer = SummaryWriter(
            log_dir=str(self.run_dir / "tensorboard")
        )

        base = cfg["model"]["base_channels"]
        channels = int(cfg["dataset"]["resolved_channels"])
        if channels not in (1, 3):
            raise ValueError("Stage 1 只支援 1ch 灰階或 3ch RGB")
        self.image_channels = channels
        self._validate_loader_channels()

        self.G = build_edge_generator(cfg, channels).to(device)

        self.D = EdgeDiscriminator(
            base=base
        ).to(device)

        lr = cfg["training"]["lr"]

        self.d_lr_ratio = cfg["training"].get(
            "d_lr_ratio",
            0.2
        )

        self.opt_g = Adam(
            self.G.parameters(),
            lr=lr,
            betas=(0.5, 0.9)
        )

        self.opt_d = Adam(
            self.D.parameters(),
            lr=lr * self.d_lr_ratio,
            betas=(0.5, 0.9)
        )

        self.best = -1.0
        self.best_threshold = 0.5

    def state_dict(self):
        """取得完整訓練狀態。"""
        return {
            "G": self.G.state_dict(),
            "D": self.D.state_dict(),
            "opt_g": self.opt_g.state_dict(),
            "opt_d": self.opt_d.state_dict(),
            "best": self.best,
            "best_threshold": self.best_threshold
        }

    def load_state_dict(self, state):
        """恢復完整訓練狀態。"""
        self.G.load_state_dict(state["G"])
        self.D.load_state_dict(state["D"])

        self.opt_g.load_state_dict(state["opt_g"])
        self.opt_d.load_state_dict(state["opt_d"])

        self.best = state.get("best", -1.0)
        self.best_threshold = state.get("best_threshold", 0.5)

    def _get_weights(self, epoch, weights):
        """取得目前 Epoch 的 Loss 權重。"""
        if self.cfg["strategy"]["kind"] != "cosine":
            return dict(weights)

        strategy = self.cfg["strategy"]

        scheduler = CosineWeights(
            strategy["start"],
            strategy["end"],
            self.cfg["training"]["epochs"] - 1
        )

        return scheduler.get_weights(epoch)

    def _get_learning_rate(self, epoch):
        """取得目前 Epoch 的 Learning Rate。"""
        training = self.cfg["training"]

        if self.cfg["strategy"]["kind"] == "cosine":
            strategy = self.cfg["strategy"]

            progress = epoch / max(
                1,
                training["epochs"] - 1
            )

            return learning_rate(
                epoch,
                training["epochs"],
                training["lr"],
                training["warmup_epochs"],
                training["min_lr_ratio"]
            )

        return learning_rate(
            epoch,
            training["epochs"],
            training["lr"],
            training["warmup_epochs"],
            training["min_lr_ratio"]
        )

    def _set_learning_rate(self, lr):
        """更新 G1 與 D1 的 Learning Rate。"""
        for group in self.opt_g.param_groups:
            group["lr"] = lr

        for group in self.opt_d.param_groups:
            group["lr"] = lr * self.d_lr_ratio

    def _validate_loader_channels(self):
        """確認 Train / Validation 與 G1 使用相同影像通道數。"""
        for name, loader in (
            ("Train", self.train_loader),
            ("Validation", self.val_loader),
        ):
            dataset = loader.dataset
            actual = getattr(dataset, "channels", None)
            if actual is None:
                raise ValueError(
                    f"{name} Dataset 缺少 channels 屬性，無法驗證通道數"
                )
            if int(actual) != self.image_channels:
                raise ValueError(
                    f"{name} Dataset 通道不一致："
                    f"G1 預期 {self.image_channels}ch，"
                    f"Dataset 實際 {actual}ch。"
                    "請將灰階與 RGB 分開 DataLoader 與訓練任務。"
                )

    def _validate_image_batch(self, image, mask, edge, known):
        """在送入 G1 前確認影像與邊緣條件的維度。"""
        if image.ndim != 4 or image.shape[1] != self.image_channels:
            raise ValueError(
                f"G1 影像通道錯誤：預期 (B, {self.image_channels}, H, W)，"
                f"實際 {tuple(image.shape)}"
            )
        expected = (image.shape[0], 1, *image.shape[-2:])
        for name, tensor in (
            ("Mask", mask),
            ("Edge", edge),
            ("Known Edge", known),
        ):
            if tuple(tensor.shape) != expected:
                raise ValueError(
                    f"{name} 必須是單通道 {expected}，"
                    f"實際 {tuple(tensor.shape)}"
                )

    def _to_gray(self, image):
        """將 RGB 轉為單通道，灰階影像保持不變。"""
        if image.shape[1] == 1:
            return image

        if image.shape[1] != 3:
            raise ValueError("D1 灰階轉換只接受 1ch 或 3ch 影像")

        return (
            image[:, 0:1] * 0.299
            + image[:, 1:2] * 0.587
            + image[:, 2:3] * 0.114
        )

    @staticmethod
    @torch.no_grad()
    def _analyze_edge_probability(logits, target, mask):
        """統計 Hole 內正類與負類的預測機率，空集合以 NaN 表示。"""
        probability = torch.sigmoid(logits.float())
        target = target.to(device=probability.device)
        mask = mask.to(device=probability.device)

        hole = (mask > 0.5).expand_as(probability)
        positive = hole & (target > 0.5)
        negative = hole & (target <= 0.5)

        stats = {
            "positive_pixels": int(positive.sum().item()),
            "negative_pixels": int(negative.sum().item()),
            "positive_mean": float("nan"),
            "negative_mean": float("nan"),
            "negative_above_05": float("nan"),
            "negative_above_07": float("nan"),
        }

        if positive.any().item():
            stats["positive_mean"] = probability[positive].mean().item()

        if negative.any().item():
            negative_probability = probability[negative]
            stats["negative_mean"] = negative_probability.mean().item()
            stats["negative_above_05"] = (
                (negative_probability >= 0.5).float().mean().item()
            )
            stats["negative_above_07"] = (
                (negative_probability >= 0.7).float().mean().item()
            )

        return stats

    def _save_preview(self, epoch, metrics):
        """輪替固定驗證樣本池，儲存含 Hole-only TP/FP/FN 的六欄圖。

        只更換視覺化樣本；正式 Validation F1 仍使用完整 val_loader。
        """
        val_dataset = self.val_loader.dataset
        sample_index = select_preview_index(
            epoch=epoch,
            dataset_size=len(val_dataset),
            pool_size=self.cfg.get("preview", {}).get("pool_size", 20),
            seed=self.cfg.get("preview", {}).get("seed", 42),
            dataset=val_dataset,
            min_gt_edges=self.cfg.get("preview", {}).get("min_gt_edges", 10),
            empty_fraction=self.cfg.get("preview", {}).get("empty_fraction", 0.1),
        )
        fixed_index = self.cfg.get("preview", {}).get("fixed_index")
        if fixed_index is not None:
            sample_index = int(fixed_index)
            if not 0 <= sample_index < len(val_dataset):
                raise ValueError("preview.fixed_index out of range")
        sample = val_dataset[sample_index]
        actual_channels = int(sample["image"].shape[0])
        if actual_channels != self.image_channels:
            raise ValueError(
                f"Validation Preview 通道不一致："
                f"G1 預期 {self.image_channels}ch，"
                f"樣本 {sample_index} 實際 {actual_channels}ch"
            )

        masked = sample["masked_image"].unsqueeze(0).to(self.device)
        mask = sample["mask"].unsqueeze(0).to(self.device)
        known = sample["known_edge"].unsqueeze(0).to(self.device)

        self._validate_image_batch(
            masked,
            mask,
            sample["edge"].unsqueeze(0).to(self.device),
            known,
        )

        self.G.eval()
        with torch.inference_mode():
            logits = self.G(torch.cat([masked, mask, known], dim=1))
            probability = torch.sigmoid(logits)[0].cpu()

        # 這些數值只來自當次 Preview 樣本，不代表整個 Validation Set。
        probability_stats = self._analyze_edge_probability(
            logits=logits,
            target=sample["edge"].unsqueeze(0).to(self.device),
            mask=mask,
        )

        append_metrics(
            self.probability_path,
            {
                "epoch": epoch + 1,
                "sample_index": sample_index,
                **probability_stats,
            },
        )

        for name, value in probability_stats.items():
            if math.isfinite(float(value)):
                self.writer.add_scalar(
                    f"probability/{name}", float(value), epoch + 1
                )

        print(
            f"[Stage 1 Probability] Epoch {epoch + 1} "
            f"sample={sample_index} "
            f"pos_mean={probability_stats['positive_mean']:.4f} "
            f"neg_mean={probability_stats['negative_mean']:.4f} "
            f"neg>=0.5={probability_stats['negative_above_05']:.2%} "
            f"neg>=0.7={probability_stats['negative_above_07']:.2%}",
            flush=True,
        )

        # 使用當次完整驗證集 threshold sweep 的最佳閾值。
        threshold = float(metrics["threshold"])
        preview_path = (
            self.visual_dir / f"epoch_{epoch + 1:04d}_preview.png"
        )
        preview_stats = save_stage1_hole_preview(
            path=preview_path,
            original=sample["image"],
            mask=sample["mask"],
            edge_gt=sample["edge"],
            edge_probability=probability,
            threshold=threshold,
            sample_index=sample_index,
            return_stats=True,
        )

        # Preview 指標只用於診斷，不參與 Best Checkpoint 選擇。
        for name, value in preview_stats.items():
            if math.isfinite(float(value)):
                self.writer.add_scalar(
                    f"preview/{name}", float(value), epoch + 1
                )
        self.writer.add_scalar(
            "preview/sample_index", sample_index, epoch + 1
        )
        self.writer.flush()

    def _save_tensorboard(self, epoch, metrics):
        """將 Epoch 指標寫入 TensorBoard。"""
        for name, value in metrics.items():
            if isinstance(value, (int, float)):
                self.writer.add_scalar(
                    name,
                    value,
                    epoch + 1
                )

        self.writer.flush()

    def train_epochs(
        self,
        start,
        end,
        weights,
        save_artifacts=True
    ):
        """執行 Stage 1 訓練與驗證。"""

        metrics = {}

        for epoch in range(start, end):
            epoch_start_time = time.perf_counter()

            if hasattr(self.train_loader.dataset, "set_epoch"):
                self.train_loader.dataset.set_epoch(epoch)

            self.G.train()
            self.D.train()

            current_weights = self._get_weights(
                epoch,
                weights
            )

            lr = self._get_learning_rate(epoch)
            self._set_learning_rate(lr)

            use_d = (
                current_weights.get("adv", 0.0) > 0
                or current_weights.get("fm", 0.0) > 0
            )

            loss_sums = {
                "train_g_loss": 0.0,
                "train_d_loss": 0.0,
                "train_wbce": 0.0,
                "train_dice": 0.0,
                "train_fm": 0.0,
                "train_adv": 0.0
            }

            epoch_samples = 0
            gradient_records = []

            progress = tqdm(
                self.train_loader,
                desc=f"S1 Epoch {epoch + 1}",
                leave=False
            )

            for batch_idx, batch in enumerate(progress):
                image = batch["masked_image"].to(self.device)
                mask = batch["mask"].to(self.device)
                edge = batch["edge"].to(self.device)
                known = batch["known_edge"].to(self.device)

                batch_size = image.shape[0]
                epoch_samples += batch_size

                self._validate_image_batch(image, mask, edge, known)

                g_input = torch.cat(
                    [image, mask, known],
                    dim=1
                )

                gray = self._to_gray(image)

                logits = self.G(g_input)

                fake = (
                    known * (1.0 - mask)
                    + torch.sigmoid(logits) * mask
                )

                real_input = torch.cat(
                    [gray, edge, mask],
                    dim=1
                )

                fake_input = torch.cat(
                    [gray, fake, mask],
                    dim=1
                )

                sigma = (
                    self.cfg["loss"].get(
                        "instance_noise",
                        0.05
                    )
                    * max(
                        0.0,
                        1.0 - epoch / self.cfg["training"]["epochs"]
                    )
                )

                if use_d and sigma > 0:
                    real_edge = (
                        edge
                        + torch.randn_like(edge) * sigma
                    ).clamp(0.0, 1.0)

                    fake_edge = (
                        fake
                        + torch.randn_like(fake) * sigma
                    ).clamp(0.0, 1.0)

                    real_input = torch.cat(
                        [gray, real_edge, mask],
                        dim=1
                    )

                    fake_input = torch.cat(
                        [gray, fake_edge, mask],
                        dim=1
                    )

                # ---------------------------------
                # 1. 更新 Discriminator
                # ---------------------------------
                d_loss_value = 0.0

                if use_d:
                    self.opt_d.zero_grad(set_to_none=True)

                    real_score, _ = self.D(real_input)

                    fake_score, _ = self.D(
                        fake_input.detach()
                    )

                    d_loss = hinge_d(
                        real_score,
                        fake_score
                    )

                    d_loss.backward()
                    self.opt_d.step()

                    d_loss_value = d_loss.detach().item()

                    for parameter in self.D.parameters():
                        parameter.requires_grad_(False)

                # ---------------------------------
                # 2. 更新 Generator
                # ---------------------------------
                self.opt_g.zero_grad(set_to_none=True)

                parts = edge_losses(
                    logits,
                    edge,
                    mask,
                    self.cfg["loss"]["pos_weight"]
                )

                wbce_loss = parts["wbce"]
                dice_loss = parts["dice"]

                fm_loss = torch.zeros(
                    (),
                    device=self.device
                )

                adv_loss = torch.zeros(
                    (),
                    device=self.device
                )

                g_loss = (
                    current_weights.get("wbce", 1.0)
                    * wbce_loss
                    + current_weights.get("dice", 0.0)
                    * dice_loss
                )

                if use_d:
                    fake_score, fake_features = self.D(
                        fake_input
                    )

                    if current_weights.get("adv", 0.0) > 0:
                        adv_loss = hinge_g(fake_score)

                        g_loss = (
                            g_loss
                            + current_weights["adv"] * adv_loss
                        )

                    if current_weights.get("fm", 0.0) > 0:
                        with torch.no_grad():
                            _, real_features = self.D(
                                real_input
                            )

                        fm_loss = feature_matching(
                            fake_features,
                            real_features
                        )

                        g_loss = (
                            g_loss
                            + current_weights["fm"] * fm_loss
                        )

                monitor_gradient = (
                    save_artifacts
                    and self.gradient_enabled
                    and batch_idx % self.gradient_interval == 0
                )
                if monitor_gradient:
                    gradient_stats = compute_loss_gradient_stats(
                        self.G,
                        {
                            "wbce": wbce_loss,
                            "dice": dice_loss,
                            "fm": fm_loss,
                            "adv": adv_loss,
                        },
                        {
                            "wbce": current_weights.get("wbce", 1.0),
                            "dice": current_weights.get("dice", 0.0),
                            "fm": current_weights.get("fm", 0.0),
                            "adv": current_weights.get("adv", 0.0),
                        },
                        cosine_similarity=self.gradient_cosine,
                    )

                g_loss.backward()

                pre_clip_norm = nn.utils.clip_grad_norm_(
                    self.G.parameters(),
                    max_norm=1.0
                )

                if monitor_gradient:
                    gradient_stats["total_pre_clip"] = pre_clip_norm.item()
                    gradient_stats["total_post_clip"] = parameter_gradient_norm(
                        self.G.parameters()
                    )
                    gradient_stats["clip_fraction"] = float(
                        pre_clip_norm.item() > 1.0
                    )
                    gradient_records.append(gradient_stats)

                self.opt_g.step()

                if use_d:
                    for parameter in self.D.parameters():
                        parameter.requires_grad_(True)

                # ---------------------------------
                # 3. 累計每個 Batch 的 Loss
                # ---------------------------------
                batch_losses = {
                    "train_g_loss": g_loss.detach().item(),
                    "train_d_loss": d_loss_value,
                    "train_wbce": wbce_loss.detach().item(),
                    "train_dice": dice_loss.detach().item(),
                    "train_fm": fm_loss.detach().item(),
                    "train_adv": adv_loss.detach().item()
                }

                for name, value in batch_losses.items():
                    loss_sums[name] += value * batch_size

                progress.set_postfix(
                    g_loss=f"{g_loss.item():.4f}",
                    d_loss=f"{d_loss_value:.4f}"
                )

            # ---------------------------------
            # 4. Validation
            # ---------------------------------
            metrics = evaluate_stage1(
                self.G,
                self.val_loader,
                self.device
            )

            for name, value in loss_sums.items():
                metrics[name] = (
                    value / max(epoch_samples, 1)
                )

            # 保留原本 Dashboard 需要的欄位
            metrics["train_loss"] = metrics["train_g_loss"]

            for name, value in current_weights.items():
                metrics[f"weight_{name}"] = value

            metrics["g_lr"] = self.opt_g.param_groups[0]["lr"]
            metrics["d_lr"] = self.opt_d.param_groups[0]["lr"]

            metrics["epoch_seconds"] = (
                time.perf_counter() - epoch_start_time
            )

            # ---------------------------------
            # 5. 儲存 CSV / TensorBoard
            # ---------------------------------
            if save_artifacts:
                append_metrics(
                    self.metrics_path,
                    {
                        "epoch": epoch,
                        **metrics
                    }
                )

                if gradient_records:
                    gradient_summary = average_gradient_stats(gradient_records)
                    append_metrics(
                        self.gradient_path,
                        {
                            "epoch": epoch + 1,
                            "sampled_batches": len(gradient_records),
                            **gradient_summary,
                        },
                    )
                    for name, value in gradient_summary.items():
                        if math.isfinite(value):
                            self.writer.add_scalar(
                                f"gradient/{name}", value, epoch + 1
                            )
                    if self.gradient_dashboard:
                        update_gradient_dashboard(
                            self.gradient_path,
                            self.run_dir / "gradient_dashboard.png",
                        )

                self._save_tensorboard(
                    epoch,
                    metrics
                )

            # ---------------------------------
            # 6. Best F1 Checkpoint
            # ---------------------------------
            if metrics["f1"] > self.best:
                self.best = metrics["f1"]
                self.best_threshold = float(metrics["threshold"])

                if save_artifacts:
                    save_checkpoint(
                        self.run_dir / "G1_best_f1.pth",
                        epoch=epoch,
                        **self.state_dict()
                    )

            # ---------------------------------
            # 7. Latest Checkpoint
            # ---------------------------------
            checkpoint_every = self.cfg["training"].get(
                "checkpoint_every",
                1
            )

            if (
                save_artifacts
                and checkpoint_every > 0
                and (epoch + 1) % checkpoint_every == 0
            ):
                save_checkpoint(
                    self.run_dir / "G1_latest.pth",
                    epoch=epoch,
                    **self.state_dict()
                )

            # ---------------------------------
            # 8. Preview / Dashboard
            # ---------------------------------
            if save_artifacts:
                self._save_preview(
                    epoch,
                    metrics
                )

                update_dashboard(
                    self.metrics_path,
                    self.run_dir / "dashboard_latest.png",
                    "Stage 1"
                )

            print(
                f"[Stage 1] Epoch {epoch + 1}/{end} "
                f"G={metrics['train_g_loss']:.4f} "
                f"D={metrics['train_d_loss']:.4f} "
                f"P={metrics['precision']:.4f} "
                f"R={metrics['recall']:.4f} "
                f"F1={metrics['f1']:.4f} "
                f"IoU={metrics['iou']:.4f} "
                f"TolF1={metrics['tolerance_f1']:.4f} "
                f"Th={metrics['threshold']:.2f} "
                f"LR={metrics['g_lr']:.2e}",
                flush=True
            )

        if save_artifacts:
            self.writer.flush()

        return metrics

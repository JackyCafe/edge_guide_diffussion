"""Stage 2 分階段訓練、驗證與最佳 PSNR 管理。

本檔案使用繁體中文說明研究程式的用途。"""
import csv
import math
from pathlib import Path
import torch
from torch import nn
from torch.optim import AdamW
from tqdm import tqdm
from src.models.diffusion_unet import build_diffusion_unet
from src.models.image_discriminator import ImageDiscriminator
from src.models.edge_generator import build_edge_generator
from src.diffusion.schedule import DiffusionSchedule
from src.diffusion.forward import noise_images, predict_x0
from src.losses.diffusion_loss import diffusion_losses, per_image_masked_mean
from src.losses.perceptual import VGGPerceptual
from src.losses.adversarial import hinge_d, hinge_g
from src.strategies.lr_scheduler import learning_rate
from src.evaluation.evaluator import evaluate_stage2
from src.utils.checkpoint import load_checkpoint, save_checkpoint
from src.utils.logging import append_metrics
from src.utils.dashboard import update_dashboard
from src.utils.preview import save_preview
from src.diffusion.sampler import ddim_sample
from src.strategies.phase import effective_weights
from src.strategies.cosine import CosineWeights

class Stage2Trainer:
    """管理 Stage 2 Diffusion 訓練、後期 GAN/FM 與最佳 PSNR。"""

    def __init__(self, cfg, train_loader, val_loader, device, run_dir):
        """初始化 G2、D2、凍結的 G1、擴散排程與優化器。"""
        self.cfg = cfg
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.run_dir = Path(run_dir)
        self.run_dir.mkdir(parents=True, exist_ok=True)
        base = cfg['model']['base_channels']
        channels = cfg['dataset']['resolved_channels']
        self.G = build_diffusion_unet(cfg, channels).to(device)
        self.D = ImageDiscriminator(in_channels=channels, base=base).to(device)
        self.G1 = build_edge_generator(cfg, channels).to(device)
        ckpt = load_checkpoint(cfg['checkpoint']['stage1'], device)
        self.G1.load_state_dict(ckpt['G'] if 'G' in ckpt else ckpt)
        self.G1.eval().requires_grad_(False)
        self.schedule = DiffusionSchedule(
            timesteps=cfg['diffusion']['timesteps'],
            beta_start=cfg['diffusion']['beta_start'],
            beta_end=cfg['diffusion']['beta_end']).to(device
        )
        self.opt_g = AdamW(
            self.G.parameters(),
            lr=cfg['training']['lr'],
            weight_decay=0.0001
        )
        self.opt_d = AdamW(self.D.parameters(), lr=cfg['training']['lr'] * 0.2)
        self.vgg = VGGPerceptual(
            ).to(device) if cfg['loss'].get('vgg_enabled',
            False
        ) else None
        self.best = float('-inf')
        self.best_hole = float('-inf')
        self.best_ssim = float('-inf')
        self.best_hole_ssim = float('-inf')
        self.best_hole_mae = float('inf')
        self.best_boundary = float('inf')

    def state_dict(self):
        """state_dict：執行此模組的對應運算或資料處理。"""
        return {
            'G': self.G.state_dict(),
            'D': self.D.state_dict(),
            'opt_g': self.opt_g.state_dict(),
            'opt_d': self.opt_d.state_dict(),
            'best_hole': self.best_hole,
            'best_ssim': self.best_ssim,
            'best_hole_ssim': self.best_hole_ssim,
            'best_hole_mae': self.best_hole_mae,
            'best_boundary': self.best_boundary,
            'best': self.best
        }

    def load_state_dict(self, s):
        """load_state_dict：執行此模組的對應運算或資料處理。"""
        self.G.load_state_dict(s['G'])
        self.D.load_state_dict(s['D'])
        self.opt_g.load_state_dict(s['opt_g'])
        self.opt_d.load_state_dict(s['opt_d'])
        self.best = s.get('best', float('-inf'))
        self.best_hole = s.get('best_hole', float('-inf'))
        self.best_ssim = s.get('best_ssim', float('-inf'))
        self.best_hole_ssim = s.get('best_hole_ssim', float('-inf'))
        self.best_hole_mae = s.get('best_hole_mae', float('inf'))
        self.best_boundary = s.get('best_boundary', float('inf'))

    def train_epochs(self, start, end, weights, save_artifacts=True):
        """依設定執行訓練，並更新驗證指標及模型檢查點。"""
        import time
        accum = self.cfg['training'].get('accumulation', 1)
        # 依 Epoch 套用對應的 Loss 權重與學習率。
        for epoch in range(start, end):
            started = time.monotonic()
            self.train_loader.dataset.set_epoch(epoch)
            self.G.train()
            self.D.train()
            if self.cfg['strategy']['kind'] == 'cosine':
                strategy = self.cfg['strategy']
                weights = CosineWeights(
                    strategy['start'],
                    strategy['end'],
                    self.cfg['training']['epochs'] - 1).get_weights(epoch
                )
            weights_epoch = effective_weights(
                2, epoch, weights,
                gan_start=self.cfg['loss'].get('gan_start_epoch', 150),
                gan_warmup=self.cfg['loss'].get('gan_warmup_epochs', 20),
            )
            lr = learning_rate(
                epoch,
                self.cfg['training']['epochs'],
                self.cfg['training']['lr'],
                self.cfg['training']['warmup_epochs'],
                self.cfg['training']['min_lr_ratio']
            )
            if self.cfg['strategy']['kind'] == 'cosine':
                strategy = self.cfg['strategy']
                progress = epoch / max(1, self.cfg['training']['epochs'] - 1)
                lr = strategy['lr_end'] + 0.5 * (strategy['lr_start'] - strategy['lr_end']) * (1 + math.cos(math.pi * progress))
            for pg in self.opt_g.param_groups:
                pg['lr'] = lr
            for pg in self.opt_d.param_groups:
                pg['lr'] = lr * 0.2
            self.opt_g.zero_grad(set_to_none=True)
            epoch_loss_sum = 0.0
            epoch_samples = 0
            keys = ('noise', 'hole', 'boundary', 'vgg', 'adv', 'fm', 'd_loss')
            sums = dict.fromkeys(keys, 0.0)
            hole_noise_sum = 0.0
            known_noise_sum = 0.0
            group_samples = 0
            for idx, batch in enumerate(tqdm(self.train_loader, desc=f'S2 epoch {epoch}', leave=False)):
                image = batch['image'].to(self.device)
                masked = batch['masked_image'].to(self.device)
                mask = batch['mask'].to(self.device)
                known = batch['known_edge'].to(self.device)
                with torch.no_grad():
                    edge = known + self.G1(torch.cat([masked, mask, known], 1)).sigmoid() * mask
                condition = torch.cat([masked, mask, edge], 1)
                t = torch.randint(
                    0,
                    self.schedule.timesteps,
                    (image.shape[0],),
                    device=self.device
                )
                xt, noise = noise_images(image, t, self.schedule)
                eps = self.G(xt, t, condition)
                # 僅監控區域去噪誤差，不改變訓練目標。
                with torch.no_grad():
                    noise_error = (eps.detach().float() - noise.float()).square()
                    hole_noise_sum += per_image_masked_mean(
                        noise_error, mask.float()
                    ).sum().item()
                    known_noise_sum += per_image_masked_mean(
                        noise_error, 1.0 - mask.float()
                    ).sum().item()
                # 訓練期以單步 x0 計算像素損失，不等於完整 DDIM 取樣。
                x0 = predict_x0(xt, t, eps, self.schedule)
                parts = diffusion_losses(
                    eps,
                    noise,
                    x0,
                    image,
                    mask,
                    t,
                    self.schedule,
                    self.vgg if weights_epoch.get('vgg', 0) > 0 else None,
                    self.cfg['loss']['snr_gamma'],
                    self.cfg['loss']['snr_weighting'],
                    self.cfg['loss'].get('vgg_max_t', 500),
                    self.cfg['loss'].get('boundary_kernel', 11)
                )
                loss = sum((weights_epoch.get(k, 0) * v for k, v in parts.items()))
                use_gan = weights_epoch.get(
                    'adv',
                    0) > 0 or weights_epoch.get('fm',
                    0
                ) > 0
                parts.update({k: loss.new_zeros(()) for k in ('adv', 'fm', 'd_loss')})
                if use_gan:
                    low = t < self.schedule.timesteps // 5
                    if low.any():
                        fake = x0[low]
                        real = image[low]
                        self.opt_d.zero_grad(set_to_none=True)
                        ld = hinge_d(self.D(real), self.D(fake.detach()))
                        parts['d_loss'] = ld.detach()
                        ld.backward()
                        self.opt_d.step()
                        for p in self.D.parameters():
                            p.requires_grad_(False)
                        fake_score, fake_features = self.D(fake, return_features=True)
                        parts['adv'] = hinge_g(fake_score)
                        loss = loss + weights_epoch.get('adv', 0) * parts['adv']
                        if weights_epoch.get('fm', 0) > 0:
                            with torch.no_grad():
                                _, real_features = self.D(real, return_features=True)
                            fm = sum(((a - b.detach()).abs().mean() for a, b in zip(fake_features, real_features))) / len(fake_features)
                            parts['fm'] = fm
                            loss = loss + weights_epoch['fm'] * fm
                        for p in self.D.parameters():
                            p.requires_grad_(True)
                epoch_loss_sum += loss.detach().item() * image.shape[0]
                epoch_samples += image.shape[0]
                for key in keys:
                    sums[key] += parts[key].detach().item() * image.shape[0]
                group_samples += image.shape[0]
                (loss * image.shape[0]).backward()
                if (idx + 1) % accum == 0 or idx + 1 == len(self.train_loader):
                    for parameter in self.G.parameters():
                        if parameter.grad is not None:
                            parameter.grad.div_(group_samples)
                    group_samples = 0
                    nn.utils.clip_grad_norm_(self.G.parameters(), 1)
                    self.opt_g.step()
                    self.opt_g.zero_grad(set_to_none=True)
            # 最佳 PSNR 必須由完整驗證集的反向取樣結果決定。
            metric_keys = ('psnr', 'ssim', 'mae', 'hole_psnr', 'hole_ssim', 'hole_mae',
                           'boundary_mae', 'known_mae')
            metrics = dict.fromkeys(metric_keys, float('nan'))
            every = max(1, self.cfg['training'].get('val_every', 1))
            validate = (epoch + 1) % every == 0 or epoch + 1 == end
            if validate:
                metrics.update(evaluate_stage2(
                    self.G, self.G1, self.schedule, self.val_loader,
                    self.device, self.cfg['diffusion']['sample_steps'],
                ))
            metrics['train_loss'] = epoch_loss_sum / max(epoch_samples, 1)
            metrics['train_hole_noise'] = hole_noise_sum / max(epoch_samples, 1)
            metrics['train_known_noise'] = known_noise_sum / max(epoch_samples, 1)
            for key in keys:
                metrics[f'train_{key}'] = sums[key] / max(epoch_samples, 1)
            for key in keys[:-1]:
                metrics[f'weighted_{key}'] = (
                    metrics[f'train_{key}'] * weights_epoch.get(key, 0)
                )
            metrics.update({f'weight_{k}': weights_epoch.get(k, 0) for k in keys[:-1]})
            metrics['g_lr'] = self.opt_g.param_groups[0]['lr']
            metrics['d_lr'] = self.opt_d.param_groups[0]['lr']
            metrics['epoch_seconds'] = time.monotonic() - started
            score = metrics['psnr']
            if save_artifacts:
                csv_path = self.run_dir / 'metrics.csv'
                row = {'epoch': epoch, **metrics, 'score': score}
                # 避免舊版 CSV 欄位與新版資料錯位。
                if csv_path.exists() and csv_path.stat().st_size:
                    with csv_path.open(newline='', encoding='utf-8') as stream:
                        header = next(csv.reader(stream), [])
                    if header != list(row):
                        raise ValueError(
                            'metrics.csv 欄位不相容；請使用新的 run-dir，'
                            '或先備份並遷移舊 CSV。'
                        )
                append_metrics(csv_path, row)
            improved = []
            if validate:
                for key, attr, filename, maximize in (
                    ('psnr', 'best', 'G2_best_psnr.pth', True),
                    ('hole_psnr', 'best_hole', 'G2_best_hole_psnr.pth', True),
                    ('ssim', 'best_ssim', 'G2_best_ssim.pth', True),
                    ('hole_ssim', 'best_hole_ssim', 'G2_best_hole_ssim.pth', True),
                    ('hole_mae', 'best_hole_mae', 'G2_best_hole_mae.pth', False),
                    ('boundary_mae', 'best_boundary', 'G2_best_boundary.pth', False),
                ):
                    value = metrics[key]
                    if not math.isfinite(value):
                        continue
                    previous = getattr(self, attr)
                    better = value > previous if maximize else value < previous
                    if better:
                        setattr(self, attr, value)
                        improved.append(filename)
            if save_artifacts:
                for filename in improved:
                    save_checkpoint(self.run_dir / filename, epoch=epoch,
                                    **self.state_dict())
                if (epoch + 1) % self.cfg['training']['checkpoint_every'] == 0 or epoch + 1 == end:
                    save_checkpoint(self.run_dir / 'G2_latest.pth', epoch=epoch,
                                    **self.state_dict())
                if epoch + 1 == self.cfg['training']['epochs']:
                    save_checkpoint(self.run_dir / 'G2_final.pth', epoch=epoch,
                                    **self.state_dict())
            if save_artifacts:
                self.G.eval()
                batch = next(iter(self.val_loader))
                with torch.no_grad():
                    original = batch['image'][:1].to(self.device)
                    masked = batch['masked_image'][:1].to(self.device)
                    mask = batch['mask'][:1].to(self.device)
                    known = batch['known_edge'][:1].to(self.device)
                    guide = known + self.G1(torch.cat([masked, mask, known], 1)).sigmoid() * mask
                    condition = torch.cat([masked, mask, guide], 1)
                    sampled = ddim_sample(
                        self.G,
                        self.schedule,
                        condition,
                        steps=self.cfg['diffusion']['sample_steps'],
                        known_image=original,
                        mask=mask,
                        seed=self.cfg['seed']
                    )
                save_preview(
                    self.run_dir / 'visuals' / f'epoch_{epoch + 1:04d}_preview.png',
                    [original[0], masked[0], mask[0] * 2 - 1, guide[0] * 2 - 1, sampled[0]],
                    ['Original', 'Masked', 'Mask', 'G1 Edge Guide', 'DDIM Sampling']
                )
                update_dashboard(
                    self.run_dir / 'metrics.csv',
                    self.run_dir / 'dashboard_latest.png',
                    'Stage 2'
                )
            print('S2', epoch, metrics)
        return {'score': score, **metrics}

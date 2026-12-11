"""Stage 2 時間條件 U-Net。

本檔案使用繁體中文說明研究程式的用途。"""
import math
import torch
from torch import nn
import torch.nn.functional as F

class TimeEmbedding(nn.Module):
    """TimeEmbedding：封裝對應模型或研究流程。"""

    def __init__(self, dim):
        """初始化元件並儲存必要的模型參數與執行狀態。"""
        super().__init__()
        self.dim = dim
        self.net = nn.Sequential(
            nn.Linear(dim, dim * 2),
            nn.SiLU(),
            nn.Linear(dim * 2, dim)
        )

    def forward(self, t):
        """執行模型前向傳播，回傳對應的預測張量。"""
        half = self.dim // 2
        freq = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / max(1, half - 1))
        angles = t.float()[:, None] * freq[None]
        emb = torch.cat([angles.sin(), angles.cos()], 1)
        if emb.shape[1] < self.dim:
            emb = F.pad(emb, (0, self.dim - emb.shape[1]))
        return self.net(emb)

class TimeBlock(nn.Module):
    """TimeBlock：封裝對應模型或研究流程。"""

    def __init__(self, inc, outc, td):
        """初始化元件並儲存必要的模型參數與執行狀態。"""
        super().__init__()
        self.conv1 = nn.Conv2d(inc, outc, 3, padding=1)
        self.conv2 = nn.Conv2d(outc, outc, 3, padding=1)
        self.tproj = nn.Linear(td, outc)
        self.norm1 = nn.GroupNorm(8, outc)
        self.norm2 = nn.GroupNorm(8, outc)
        self.skip = nn.Conv2d(inc, outc, 1) if inc != outc else nn.Identity()

    def forward(self, x, t):
        """執行模型前向傳播，回傳對應的預測張量。"""
        h = F.silu(self.norm1(self.conv1(x)))
        h = h + self.tproj(t)[:, :, None, None]
        h = F.silu(self.norm2(self.conv2(h)))
        return h + self.skip(x)

class DiffusionUNet(nn.Module):
    """多尺度時間條件 U-Net；depth=1 保留舊版架構。"""

    def __init__(self, in_channels=8, out_channels=3, base=32,
                 time_dim=128, depth=1):
        super().__init__()
        if depth not in (1, 4):
            raise ValueError("depth must be 1 or 4")
        self.depth = depth
        self.time = TimeEmbedding(time_dim)
        self.down1 = TimeBlock(in_channels, base, time_dim)
        self.down2 = TimeBlock(base, base * 2, time_dim)
        self.up1 = TimeBlock(base * 3, base, time_dim)
        if depth == 4:
            self.down3 = TimeBlock(base * 2, base * 4, time_dim)
            self.down4 = TimeBlock(base * 4, base * 8, time_dim)
            self.down5 = TimeBlock(base * 8, base * 8, time_dim)
            self.mid = TimeBlock(base * 8, base * 8, time_dim)
            self.up4 = TimeBlock(base * 16, base * 8, time_dim)
            self.up3 = TimeBlock(base * 12, base * 4, time_dim)
            self.up2 = TimeBlock(base * 6, base * 2, time_dim)
        else:
            self.mid = TimeBlock(base * 2, base * 2, time_dim)
        self.out = nn.Conv2d(base, out_channels, 3, padding=1)

    @staticmethod
    def _up(x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="nearest")
        return torch.cat([x, skip], dim=1)

    def forward(self, x_t, t, condition):
        te = self.time(t)
        a = self.down1(torch.cat([x_t, condition], dim=1), te)
        b = self.down2(F.avg_pool2d(a, 2), te)
        if self.depth == 4:
            c = self.down3(F.avg_pool2d(b, 2), te)
            d = self.down4(F.avg_pool2d(c, 2), te)
            e = self.down5(F.avg_pool2d(d, 2), te)
            m = self.mid(e, te)
            m = self.up4(self._up(m, d), te)
            m = self.up3(self._up(m, c), te)
            m = self.up2(self._up(m, b), te)
        else:
            m = self.mid(b, te)
        return self.out(self.up1(self._up(m, a), te))


def build_diffusion_unet(cfg, channels):
    model = cfg["model"]
    return DiffusionUNet(
        in_channels=2 * channels + 2,
        out_channels=channels,
        base=model["base_channels"],
        time_dim=model["time_dim"],
        depth=model.get("diffusion_unet", {}).get("depth", 1),
    )

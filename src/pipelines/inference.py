"""以 G1 邊緣條件執行 DDIM 修補。"""
import torch
from src.data.edges import canny_edge
from src.diffusion.sampler import ddim_sample


@torch.no_grad()
def inpaint(image, mask, g1, g2, schedule, steps=50, seed=42,
            edge_options=None):
    masked = image * (1 - mask) - mask
    # 僅使用可見影像；避免以完整 GT 影像推論而洩漏孔洞資訊。
    edge = torch.stack([
        canny_edge(item, **(edge_options or {})) for item in masked
    ]).to(image.device)
    known = edge * (1 - mask)
    guide = known + g1(torch.cat([masked, mask, known], 1)).sigmoid() * mask
    condition = torch.cat([masked, mask, guide], 1)
    output = ddim_sample(g2, schedule, condition, steps, seed,
                         known_image=image, mask=mask)
    return output, guide

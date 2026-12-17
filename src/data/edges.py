"""Canny 邊緣擷取與 Gaussian 前處理。"""

import cv2
import numpy as np
import torch


def canny_edge(
    image_tensor,
    low=100,
    high=200,
    gaussian_enabled=False,
    gaussian_kernel=5,
    gaussian_sigma=1.0,
):
    """支援灰階及 RGB 影像的 Canny 邊緣擷取。"""

    if (
        image_tensor.ndim != 3
        or image_tensor.shape[0] not in (1, 3)
    ):
        raise ValueError(
            "Expected CHW tensor with 1 or 3 channels"
        )

    pixels = (
        (image_tensor.detach().cpu().float() + 1)
        * 127.5
    ).clamp(0, 255).byte()

    if pixels.shape[0] == 1:
        gray = pixels[0].numpy()
    else:
        rgb = pixels.permute(1, 2, 0).numpy()
        gray = cv2.cvtColor(
            rgb,
            cv2.COLOR_RGB2GRAY,
        )

    if not 0 <= low < high:
        raise ValueError(
            "Canny requires 0 <= low < high"
        )

    gray = np.ascontiguousarray(gray)

    if gaussian_enabled:
        if gaussian_kernel < 3 or gaussian_kernel % 2 == 0:
            raise ValueError(
                "Gaussian kernel must be odd and >= 3"
            )

        if gaussian_sigma < 0:
            raise ValueError(
                "Gaussian sigma must be nonnegative"
            )

        gray = cv2.GaussianBlur(
            gray,
            (gaussian_kernel, gaussian_kernel),
            sigmaX=gaussian_sigma,
        )

    edge = cv2.Canny(
        gray,
        low,
        high,
    )

    return (
        torch.from_numpy(edge.copy())
        .unsqueeze(0)
        .float()
        / 255.0
    )
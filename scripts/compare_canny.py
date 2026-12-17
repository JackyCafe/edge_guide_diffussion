"""比較同一批影像的 Canny 前處理，輸出 PNG 與統計 CSV。"""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from src.data.edges import canny_edge
from src.data.transforms import image_tensor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', default='datasets/manifests/val.csv')
    parser.add_argument('--out', default='outputs/stage1_v2/canny_preprocessing')
    parser.add_argument('--limit', type=int, default=50)
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(args.manifest, encoding='utf-8', newline='') as f:
        paths = [row['path'] for row in csv.DictReader(f)][:args.limit]
    settings = [(0, 0), (3, 0.8), (5, 1.0), (5, 1.4), (7, 2.0)]
    with (out / 'stats.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.writer(f)
        writer.writerow(['path', 'kernel', 'sigma', 'edge_density', 'components', 'short_component_pixel_ratio'])
        for index, path in enumerate(paths):
            with Image.open(path) as im:
                x = image_tensor(im, 512)
            panels = []
            for kernel, sigma in settings:
                edge = canny_edge(x, gaussian_enabled=kernel > 0,
                                  gaussian_kernel=kernel, gaussian_sigma=sigma)
                arr = (edge[0].numpy() * 255).astype(np.uint8)
                count, _, stats, _ = cv2.connectedComponentsWithStats(arr, connectivity=8)
                sizes = stats[1:, cv2.CC_STAT_AREA]
                writer.writerow([path, kernel, sigma, edge.mean().item(), count - 1,
                                 sizes[sizes < 10].sum() / max(1, sizes.sum())])
                panel = cv2.copyMakeBorder(arr, 30, 0, 0, 0, cv2.BORDER_CONSTANT)
                cv2.putText(panel, f'kernel={kernel} sigma={sigma}', (8, 20),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, 255, 1)
                panels.append(panel)
            cv2.imwrite(str(out / f'{index:04d}.png'), np.concatenate(panels, axis=1))


if __name__ == '__main__':
    main()

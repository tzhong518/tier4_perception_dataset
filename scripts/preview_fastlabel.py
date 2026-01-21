"""
Preview a FastLabel JSON directly (no T4 conversion).

Draws polygons (and bboxes if type == "bbox") with titles.

Usage:
  python preview_fastlabel.py \
    --anno /path/to/fastlabel.json \
    --images-root /path/to/images_root

By default, it assumes image paths are relative like CAM_xxx/xxxxx.jpg
under images-root/data/. Override with --image if you want to point to a specific image.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, Rectangle
import matplotlib.cm as cm
import numpy as np
from PIL import Image


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--anno", required=True, help="FastLabel JSON file")
    parser.add_argument("--images-root", required=True, help="Root folder containing images")
    parser.add_argument("--image", default=None, help="Override image path")
    args = parser.parse_args()

    anno_path = Path(args.anno)
    images_root = Path(args.images_root)

    annos = json.loads(anno_path.read_text())
    if not annos:
        raise ValueError("Annotation file is empty")

    entry = annos[0]
    anns = entry.get("annotations", [])
    if not anns:
        raise ValueError("No annotations found in file")

    # Color map per title
    titles = [a.get("title", "") for a in anns]
    cmap = cm.get_cmap("tab20", max(len(set(titles)), 1))
    color_map = {t: cmap(i % cmap.N) for i, t in enumerate(sorted(set(titles)))}

    # Pick image path
    if args.image:
        img_path = Path(args.image)
    else:
        name = entry.get("name") or anns[0].get("name")
        if not name:
            raise ValueError("No 'name' field found in annotations; pass --image to specify the file.")
        img_path = images_root / "data" / name

    if not img_path.exists():
        raise FileNotFoundError(f"Image not found: {img_path}")

    img = np.array(Image.open(img_path))

    fig, ax = plt.subplots(figsize=(12, 7))
    ax.imshow(img)

    for a in anns:
        title = a.get("title", "")
        # polygons
        if "points" in a:
            pts_struct = a["points"]
            # If points is a flat list, wrap it
            if pts_struct and isinstance(pts_struct[0], (int, float)):
                pts_struct = [pts_struct]
            color = color_map.get(title, (0, 1, 0, 0.25))
            for poly in pts_struct:
                if not poly:
                    continue
                # poly may be a flat list of coords or [outer, hole1, ...]
                if isinstance(poly[0], (int, float)):
                    outer = poly
                else:
                    outer = poly[0]
                if len(outer) < 4:
                    continue
                xs = outer[0::2]
                ys = outer[1::2]
                poly_pts = np.stack([xs, ys], axis=1)
                ax.add_patch(
                    Polygon(
                        poly_pts,
                        closed=True,
                        fill=True,
                        facecolor=color,
                        edgecolor=color,
                        linewidth=1,
                        alpha=0.3,
                    )
                )
        # bbox
        if a.get("type") == "bbox" and "points" in a:
            p = a["points"]
            if len(p) == 4:
                x1, y1, x2, y2 = p
                ax.add_patch(
                    Rectangle(
                        (x1, y1), x2 - x1, y2 - y1, fill=False, edgecolor="yellow", linewidth=1
                    )
                )
        if title and "points" in a:
            try:
                ax.text(
                    xs[0],
                    ys[0] - 2,
                    title,
                    color="yellow",
                    fontsize=8,
                    ha="left",
                    va="bottom",
                    bbox=dict(facecolor="black", alpha=0.5, edgecolor="none", pad=1),
                )
            except Exception:
                pass

    ax.set_title(str(img_path))
    plt.axis("off")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()


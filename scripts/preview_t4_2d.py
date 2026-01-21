"""
Quick 2D preview for a generated T4 dataset.

Loads sample_data.json and object_ann.json, picks a frame, and overlays
bboxes and masks on the image using matplotlib.

Usage:
    python preview_t4_2d.py \
      --root /path/to/t4_dataset \
      --camera CAM_FRONT_WIDE \
      --filename 00022.jpg   # optional; defaults to first frame of camera
"""

import argparse
import base64
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import matplotlib.cm as cm
import numpy as np
from PIL import Image
import pycocotools.mask as maskUtils
try:
    from scipy.ndimage import binary_erosion, binary_dilation
    _HAS_SCIPY = True
except Exception:
    _HAS_SCIPY = False


def load_data(root: Path):
    sd = json.loads((root / "annotation" / "sample_data.json").read_text())
    objs = json.loads((root / "annotation" / "object_ann.json").read_text())
    cats_path = root / "annotation" / "category.json"
    cat_map = {}
    if cats_path.exists():
        cats = json.loads(cats_path.read_text())
        for c in cats:
            cat_map[c["token"]] = c.get("name", "")
    return sd, objs, cat_map


def bbox_from_mask(rle: dict):
    counts = rle.get("counts")
    rle_norm = dict(rle)
    if isinstance(counts, str):
        try:
            rle_norm["counts"] = base64.b64decode(counts)
        except Exception:
            rle_norm["counts"] = counts.encode("ascii")
    try:
        m = maskUtils.decode(rle_norm)
        if m.ndim == 3:
            m = m[..., 0]
        ys, xs = np.nonzero(m)
        if len(xs) == 0:
            return None
        return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]
    except Exception:
        return None


def decode_mask(rle: dict):
    counts = rle.get("counts")
    rle_norm = dict(rle)
    if isinstance(counts, str):
        try:
            rle_norm["counts"] = base64.b64decode(counts)
        except Exception:
            rle_norm["counts"] = counts.encode("ascii")
    m = maskUtils.decode(rle_norm)
    if m.ndim == 3:
        m = m[..., 0]
    return m


def smooth_and_filter_mask(m: np.ndarray, min_area: int = 50, iters: int = 1) -> np.ndarray:
    """Apply simple opening/closing and area filter to clean noise."""
    if m is None or m.size == 0:
        return m
    m = (m > 0).astype(np.uint8)
    if _HAS_SCIPY and iters > 0:
        m = binary_erosion(m, iterations=iters)
        m = binary_dilation(m, iterations=iters)
    if m.sum() < min_area:
        return np.zeros_like(m)
    return m


def pick_entry(sd, camera: str, filename: str | None):
    if filename:
        match = [d for d in sd if camera in d["filename"] and filename in d["filename"]]
        if not match:
            raise ValueError(f"No entry for camera={camera} filename fragment={filename}")
        return match[0]
    match = [d for d in sd if camera in d["filename"]]
    if not match:
        raise ValueError(f"No entry for camera={camera}")
    return match[0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, help="Path to t4_dataset folder")
    parser.add_argument("--camera", default="CAM_FRONT_WIDE", help="Camera name to filter")
    parser.add_argument("--filename", default=None, help="Filename fragment (e.g., 00022.jpg)")
    args = parser.parse_args()

    root = Path(args.root)
    sd, objs, cat_map = load_data(root)

    # Build a color palette per category token
    tokens = list(cat_map.keys())
    cmap = cm.get_cmap("tab20", max(len(tokens), 1))
    color_map = {tok: cmap(i % cmap.N) for i, tok in enumerate(tokens)}  # RGBA

    allowed = {
        "unknown",
        "car",
        "truck",
        "bus",
        "trailer",
        "motorcycle",
        "pedestrian",
        "bicycle",
        "animal",
    }

    entry = pick_entry(sd, args.camera, args.filename)
    img_path = root / entry["filename"]
    if not img_path.exists():
        raise FileNotFoundError(f"Image not found: {img_path}")
    img = np.array(Image.open(img_path))

    objs_for_frame = [o for o in objs if o.get("sample_data_token") == entry["token"]]
    img_h, img_w = img.shape[:2]

    fig, ax = plt.subplots(figsize=(12, 7))
    ax.imshow(img)

    for o in objs_for_frame:
        token = o.get("category_token", "")
        inst = o.get("instance_token", "")
        obj_tok = o.get("token", "")
        label = o.get("category_name") or cat_map.get(token, token)
        color = color_map.get(token, (0, 1, 0, 1))  # default to green if unknown
        bbox = o.get("bbox")
        if not bbox and o.get("mask"):
            bbox = bbox_from_mask(o["mask"])
        if bbox and label in allowed:
            x1, y1, x2, y2 = bbox
            ax.add_patch(
                Rectangle(
                    (x1, y1),
                    x2 - x1,
                    y2 - y1,
                    linewidth=1,
                    edgecolor=color,
                    facecolor="none",
                )
            )
            if label:
                ax.text(
                    x1,
                    y1 - 2,
                    f"{label} ({obj_tok})" if obj_tok else str(label),
                    color="yellow",
                    fontsize=8,
                    ha="left",
                    va="bottom",
                    bbox=dict(facecolor="black", alpha=0.5, edgecolor="none", pad=1),
                )
        # Optional: overlay mask for allowed classes
        if o.get("mask"):
            try:
                m = decode_mask(o["mask"])
                m = smooth_and_filter_mask(m, min_area=50, iters=1)
                if m.sum() == 0:
                    continue
                ax.imshow(
                    np.ma.masked_where(m == 0, m),
                    alpha=0.5,
                    cmap=cm.colors.ListedColormap([color]),
                )
            except Exception as exc:
                print(f"Skip mask decode for {entry['filename']} (obj {obj_tok}): {exc}")

    ax.set_title(f"{args.camera} {entry['filename']}")
    plt.axis("off")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()


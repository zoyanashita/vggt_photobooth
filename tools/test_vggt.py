"""
VGGT feasibility test for The Watchers.

Usage (from the repo's top folder, with the booth environment active):
    python tools/test_vggt.py photos/                 # clean images
    python tools/test_vggt.py photos/ --degrade       # mimic cheap camera modules
    python tools/test_vggt.py photos/ --conf 50       # keep only the most confident 50% of points

Outputs a .ply point cloud you can open in Blender.
"""
import argparse
import glob
import io
import os
import sys
import tempfile
import time

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")  # let unsupported ops fall back to CPU

# VGGT's code lives in ../third_party/vggt (relative to this file)
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "third_party", "vggt"))

import numpy as np
import torch
from PIL import Image, ImageOps

from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def prepare(paths, degrade=False, width=320, jpeg_quality=20):
    """Apply the phone's EXIF rotation (iPhone photos are stored sideways otherwise),
    and optionally downscale + heavily JPEG-compress, roughly like a cheap camera module."""
    out_dir = tempfile.mkdtemp(prefix="vggt_prepared_")
    out_paths = []
    for p in paths:
        img = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
        if degrade:
            h = int(img.height * width / img.width)
            img = img.resize((width, h), Image.BILINEAR)
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=jpeg_quality)
            buf.seek(0)
            img = Image.open(buf).convert("RGB")
        out = os.path.join(out_dir, os.path.basename(p).rsplit(".", 1)[0] + ".png")
        img.save(out)
        out_paths.append(out)
    return out_paths


def save_ply(path, points, colors):
    """Write a simple ASCII PLY (no extra dependencies)."""
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\n")
        f.write(f"element vertex {len(points)}\n")
        f.write("property float x\nproperty float y\nproperty float z\n")
        f.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        f.write("end_header\n")
        for (x, y, z), (r, g, b) in zip(points, colors):
            f.write(f"{x:.5f} {y:.5f} {z:.5f} {r} {g} {b}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", help="folder of photos (jpg/png)")
    ap.add_argument("--degrade", action="store_true", help="simulate low-res cheap cameras")
    ap.add_argument("--conf", type=float, default=30.0,
                    help="drop the lowest-confidence N percent of points (default 30)")
    ap.add_argument("--repeat", type=int, default=1,
                    help="run the reconstruction N times to measure steady-state speed")
    args = ap.parse_args()

    paths = sorted(
        p for ext in ("jpg", "jpeg", "png", "JPG", "JPEG", "PNG")
        for p in glob.glob(os.path.join(args.folder, f"*.{ext}"))
    )
    if len(paths) < 2:
        raise SystemExit("Need at least 2 images in the folder.")
    print(f"{len(paths)} views: {[os.path.basename(p) for p in paths]}")

    paths = prepare(paths, degrade=args.degrade)

    device = pick_device()
    print(f"Device: {device}")

    t0 = time.time()
    model = VGGT.from_pretrained("facebook/VGGT-1B").to(device).eval()
    print(f"Model loaded in {time.time() - t0:.1f}s")

    images = load_and_preprocess_images(paths).to(device)

    def run_once():
        with torch.no_grad():
            if device == "cuda":
                # bfloat16 on NVIDIA Ampere+ (e.g. RTX 30xx): faster, half the memory
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    out = model(images)
            else:
                out = model(images)  # float32 on Mac / CPU
        if device == "cuda":
            torch.cuda.synchronize()
        elif device == "mps":
            torch.mps.synchronize()
        return out

    times = []
    for _ in range(max(1, args.repeat)):
        t1 = time.time()
        preds = run_once()
        times.append(time.time() - t1)
    print(f"Reconstruction, {len(paths)} views: first run {times[0]:.3f}s")
    if len(times) > 1:
        steady = times[1:]
        print(f"  steady state over {len(steady)} runs: mean {np.mean(steady):.3f}s "
              f"(~{1 / np.mean(steady):.1f} reconstructions/sec)")
    if device == "cuda":
        print(f"  peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")

    pts = preds["world_points"][0].float().cpu().numpy()        # (S, H, W, 3)
    conf = preds["world_points_conf"][0].float().cpu().numpy()  # (S, H, W)
    imgs = images.float().cpu().numpy().transpose(0, 2, 3, 1)   # (S, H, W, 3), 0..1

    pts = pts.reshape(-1, 3)
    conf = conf.reshape(-1)
    cols = (np.clip(imgs.reshape(-1, 3), 0, 1) * 255).astype(np.uint8)

    keep = conf >= np.percentile(conf, args.conf)
    pts, cols = pts[keep], cols[keep]
    print(f"Kept {len(pts):,} points after confidence filter")

    tag = "degraded" if args.degrade else "clean"
    name = os.path.basename(os.path.normpath(args.folder))
    out = f"{name}_{len(paths)}views_{tag}.ply"
    save_ply(out, pts, cols)
    print(f"Saved {out}  ->  open in Blender (File > Import > Stanford PLY)")


if __name__ == "__main__":
    main()
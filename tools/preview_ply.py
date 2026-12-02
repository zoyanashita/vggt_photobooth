"""
Quick preview of a VGGT point cloud: true color + sparse "glow" look, from 3 angles.

Usage:
    python tools/preview_ply.py photos_4views_clean.ply
    python tools/preview_ply.py photos_4views_clean.ply --glow-points 8000
"""
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_ascii_ply(path):
    with open(path) as f:
        header_lines = 0
        for line in f:
            header_lines += 1
            if line.strip() == "end_header":
                break
    data = np.loadtxt(path, skiprows=header_lines)
    return data[:, :3], data[:, 3:6] / 255.0


def trim_outliers(pts, cols, lo=2, hi=98):
    keep = np.ones(len(pts), dtype=bool)
    for i in range(3):
        a, b = np.percentile(pts[:, i], [lo, hi])
        keep &= (pts[:, i] >= a) & (pts[:, i] <= b)
    return pts[keep], cols[keep]


def project(pts, angle_deg):
    """Rotate around the vertical axis, then orthographic view from the first camera.
    VGGT/OpenCV coords: x right, y down, z forward (away from camera)."""
    c = np.median(pts, axis=0)
    t = np.radians(angle_deg)
    R = np.array([[np.cos(t), 0, np.sin(t)],
                  [0, 1, 0],
                  [-np.sin(t), 0, np.cos(t)]])
    p = (pts - c) @ R.T
    order = np.argsort(-p[:, 2])  # far points first, near points drawn on top
    return p[order, 0], -p[order, 1], order


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ply")
    ap.add_argument("--glow-points", type=int, default=15000,
                    help="how many points to keep for the sparse glow version")
    args = ap.parse_args()

    pts, cols = load_ascii_ply(args.ply)
    pts, cols = trim_outliers(pts, cols, lo=0.5, hi=99.5)
    print(f"{len(pts):,} points after trimming outliers")

    rng = np.random.default_rng(0)
    n = min(args.glow_points, len(pts))
    idx = rng.choice(len(pts), n, replace=False)
    g_pts = pts[idx]
    lum = (cols[idx] @ np.array([0.299, 0.587, 0.114]))[:, None]
    g_cols = np.clip(np.array([0.65, 0.9, 1.0]) * (0.35 + 0.9 * lum), 0, 1)

    angles = [-35, 0, 35]
    fig, axes = plt.subplots(2, 3, figsize=(15, 10), facecolor="black")
    for j, a in enumerate(angles):
        x, y, order = project(pts, a)
        ax = axes[0, j]
        ax.scatter(x, y, c=cols[order], s=0.3, linewidths=0)
        ax.set_title(f"true color, {a:+d}°", color="white")

        x, y, order = project(g_pts, a)
        ax = axes[1, j]
        ax.scatter(x, y, c=g_cols[order], s=1.2, alpha=0.85, linewidths=0)
        ax.set_title(f"sparse glow ({n:,} pts), {a:+d}°", color="white")

    for ax in axes.flat:
        ax.set_facecolor("black")
        ax.set_aspect("equal")
        ax.axis("off")

    out = os.path.splitext(args.ply)[0] + "_preview.png"
    plt.tight_layout()
    plt.savefig(out, dpi=130, facecolor="black")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
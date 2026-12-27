"""Optional offline step. Fit the near-field height samples from an aligned XYZ cloud.

Run with Blender's Python. The scene builder reads the supplied CSV directly.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from mathutils.kdtree import KDTree


def nearest(xy, queries, k):
    """Find horizontal neighbors. Rerank the KD-tree candidates in double precision."""
    if len(xy) < k:
        raise ValueError(f"Need at least {k} points to estimate local support")
    tree = KDTree(len(xy))
    for i, (x, y) in enumerate(xy):
        tree.insert((x, y, 0), i)
    tree.balance()
    size = min(k + 4, len(xy))
    candidates = np.array([[i for _, i, _ in tree.find_n((x, y, 0), size)] for x, y in queries])
    offset = xy[candidates] - queries[:, None]
    dist_sq = (offset**2).sum(axis=2)
    order = np.argsort(dist_sq, axis=1)[:, :k]
    return (
        np.sqrt(np.take_along_axis(dist_sq, order, axis=1)),
        np.take_along_axis(candidates, order, axis=1),
    )


def near_path(cloud, path):
    """Keep points below the camera and reject isolated points and sharp height outliers."""
    dist, idx = nearest(path[:, :2], cloud[:, :2], 1)
    drop = path[idx[:, 0], 2] - cloud[:, 2]
    points = cloud[(dist[:, 0] < 1.5) & (drop > 0.26) & (drop < 3.6)]
    dist, idx = nearest(points[:, :2], points[:, :2], 12)
    deviations = points[:, 2] - np.median(points[idx, 2], axis=1)
    return points[(dist[:, -1] < 0.23) & (np.abs(deviations) < 0.04)]


def fit(cloud, guide):
    """Estimate heights at four-centimetre intervals and constrain the four axe plants."""
    points = near_path(cloud, np.asarray(guide["poses"])[:, :3])
    x, y = np.meshgrid(np.arange(-3.3, 3, 0.04), np.arange(-4, 10.8, 0.04))
    xy = np.column_stack((x.ravel(), y.ravel()))
    dist, idx = nearest(points[:, :2], xy, 20)
    z = points[idx, 2]
    weights = 1 / (dist**2 + 0.0016)
    weights[np.abs(z - np.median(z, axis=1)[:, None]) > 0.09] *= 0.003
    weights /= weights.sum(axis=1)[:, None]
    height = (z * weights).sum(axis=1)
    keep = (dist[:, 0] < 0.18) & (dist[:, 7] < 0.31)
    for anchor in guide["anchors"]:
        p, n = np.array(anchor["location"]), np.array(anchor["normal"])
        offset = xy - p[:2]
        d = np.linalg.norm(offset, axis=1)
        plane = p[2] - (offset @ n[:2]) / n[2]
        influence = np.clip((0.115 - d) / 0.065, 0, 1)
        height = height * (1 - influence) + influence * plane
        keep[d < 0.08] = True
    # Exclude the patch the procedural ridge replaces in the final scene.
    x, y = xy.T
    keep &= ~((x > 1.13) & (y > -1.18) & (y < 0.66))
    return np.column_stack((xy, height))[keep]


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cloud", type=Path, help="aligned x_m,y_m,z_m CSV with header")
    parser.add_argument("destination", type=Path, help="new output CSV")
    args = parser.parse_args(argv)
    guide = json.loads((Path(__file__).resolve().parent / "data/guide.json").read_text())
    cloud = np.loadtxt(args.cloud, delimiter=",", skiprows=1, ndmin=2)
    if cloud.shape[1] != 3 or not np.isfinite(cloud).all():
        parser.error("Expected three finite coordinates per row")
    xyz = fit(cloud, guide)
    args.destination.parent.mkdir(parents=True, exist_ok=True)
    with args.destination.open("x", encoding="utf-8", newline="") as stream:
        stream.write("x_m,y_m,z_m\n")
        for row in xyz.tolist():
            stream.write(",".join(map(str, row)) + "\n")
    print(f"Wrote {len(xyz)} samples to {args.destination}")


if __name__ == "__main__":
    main(sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else [])

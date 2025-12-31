#!/usr/bin/env python3
"""
3D deformation visualizer for BridgeJointSuite results.

This script reads:
- NODE_COORDS.out:  node_id, x, y, z
- GLOBAL_DISP.out:  time, (dx,dy,dz) for every node, in ascending node tag order

Usage examples:
    python visualizer.py --run results/run_20251231_153704
    python visualizer.py --results-root results --scale 20 --stride 2
"""

from __future__ import annotations

import argparse
import os
import glob
from typing import Tuple, Optional

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider, Button


def _latest_run_dir(results_root: str) -> Optional[str]:
    pattern = os.path.join(results_root, "run_*")
    dirs = [d for d in glob.glob(pattern) if os.path.isdir(d)]
    if not dirs:
        return None
    dirs.sort(key=lambda d: os.path.getmtime(d))
    return dirs[-1]


def _resolve_run_dir(run: Optional[str], results_root: str) -> str:
    if run:
        run_dir = run
    else:
        run_dir = _latest_run_dir(results_root)
        if run_dir is None:
            raise FileNotFoundError(f"No run directories found under: {results_root}")
    if not os.path.isdir(run_dir):
        raise FileNotFoundError(f"Run directory does not exist: {run_dir}")
    return run_dir


def _load_nodes(coords_path: str) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns:
        node_ids: (N,) int
        coords:   (N,3) float [x,y,z]
    """
    data = np.loadtxt(coords_path, dtype=float)
    if data.ndim == 1:
        data = data.reshape(1, -1)
    node_ids = data[:, 0].astype(int)
    coords = data[:, 1:4].astype(float)

    # Ensure ascending node order
    order = np.argsort(node_ids)
    node_ids = node_ids[order]
    coords = coords[order]
    return node_ids, coords


def _read_first_line_ncols(path: str) -> int:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        line = f.readline().strip()
    if not line:
        raise ValueError(f"Empty file: {path}")
    return len(line.split())


def _load_displacements(disp_path: str, n_nodes: int, stride: int = 1, max_steps: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns:
        t:    (T,) float
        disp: (T,N,3) float
    """
    ncols = _read_first_line_ncols(disp_path)

    expected = 1 + 3 * n_nodes
    if ncols != expected:
        raise ValueError(
            f"Column count mismatch in {os.path.basename(disp_path)}.\n"
            f"Found ncols={ncols}, expected {expected} (1 + 3*N, N={n_nodes}).\n"
            f"This usually means the recorder did not include the same node set as NODE_COORDS.out."
        )

    # Fast text load
    raw = np.fromfile(disp_path, sep=" ", dtype=float)
    if raw.size % ncols != 0:
        raise ValueError(f"File size is not divisible by ncols={ncols}: {disp_path}")

    nrows = raw.size // ncols
    raw = raw.reshape((nrows, ncols))

    if stride > 1:
        raw = raw[::stride, :]

    if max_steps and raw.shape[0] > max_steps:
        raw = raw[:max_steps, :]

    t = raw[:, 0]
    disp = raw[:, 1:].reshape((raw.shape[0], n_nodes, 3))
    return t, disp


def run_viewer(run_dir: str, scale_init: float, stride: int, max_steps: int) -> None:
    coords_path = os.path.join(run_dir, "NODE_COORDS.out")
    disp_path = os.path.join(run_dir, "GLOBAL_DISP.out")

    if not os.path.exists(coords_path):
        raise FileNotFoundError(f"Missing NODE_COORDS.out in: {run_dir}")
    if not os.path.exists(disp_path):
        raise FileNotFoundError(f"Missing GLOBAL_DISP.out in: {run_dir}")

    node_ids, coords = _load_nodes(coords_path)
    t, disp = _load_displacements(disp_path, n_nodes=len(node_ids), stride=stride, max_steps=max_steps)

    # Map model axes to plot axes:
    # Model: X=length, Y=vertical, Z=width
    # Plot:  X=length, Y=width,   Z=vertical
    x0 = coords[:, 0]
    y0 = coords[:, 2]
    z0 = coords[:, 1]

    fig = plt.figure(figsize=(11, 7))
    ax = fig.add_subplot(111, projection="3d")
    plt.subplots_adjust(bottom=0.22)

    scat = ax.scatter(x0, y0, z0, s=5, alpha=0.7)

    ax.set_xlabel("X (Length)")
    ax.set_ylabel("Z (Width)")
    ax.set_zlabel("Y (Vertical)")
    ax.set_title(f"3D Deformation Viewer  |  {os.path.basename(run_dir)}")

    # Fix axis limits
    ax.set_xlim(x0.min(), x0.max())
    ax.set_ylim(y0.min() - 0.1 * (y0.ptp() + 1e-9), y0.max() + 0.1 * (y0.ptp() + 1e-9))
    ax.set_zlim(z0.min() - 0.2 * (z0.ptp() + 1e-9), z0.max() + 0.2 * (z0.ptp() + 1e-9))

    # UI controls
    ax_step = plt.axes([0.16, 0.12, 0.70, 0.03])
    ax_scale = plt.axes([0.16, 0.07, 0.70, 0.03])
    ax_play = plt.axes([0.02, 0.07, 0.10, 0.08])

    s_step = Slider(ax_step, "Step", 0, disp.shape[0] - 1, valinit=0, valstep=1)
    s_scale = Slider(ax_scale, "Scale", 0.0, max(10.0, scale_init * 5.0), valinit=scale_init)

    btn = Button(ax_play, "Play/Pause")
    state = {"playing": False, "timer": None}

    def _update(step_idx: int, scale: float) -> None:
        d = disp[step_idx] * scale
        xd = coords[:, 0] + d[:, 0]
        yd = coords[:, 2] + d[:, 2]
        zd = coords[:, 1] + d[:, 1]
        scat._offsets3d = (xd, yd, zd)
        ax.set_title(f"3D Deformation Viewer  |  {os.path.basename(run_dir)}  |  t={t[step_idx]:.6g}")
        fig.canvas.draw_idle()

    def on_slider_change(_):
        _update(int(s_step.val), float(s_scale.val))

    s_step.on_changed(on_slider_change)
    s_scale.on_changed(on_slider_change)

    def _tick():
        if not state["playing"]:
            return
        nxt = int(s_step.val) + 1
        if nxt >= disp.shape[0]:
            nxt = 0
        s_step.set_val(nxt)

    def on_button_clicked(_):
        state["playing"] = not state["playing"]
        if state["timer"] is None:
            timer = fig.canvas.new_timer(interval=60)  # ms
            timer.add_callback(_tick)
            state["timer"] = timer
            timer.start()

    btn.on_clicked(on_button_clicked)

    _update(0, scale_init)
    plt.show()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default=None, help="Run directory containing NODE_COORDS.out and GLOBAL_DISP.out")
    ap.add_argument("--results-root", default="results", help="Results root containing run_* folders")
    ap.add_argument("--scale", type=float, default=20.0, help="Initial deformation scale factor")
    ap.add_argument("--stride", type=int, default=1, help="Use every Nth step from GLOBAL_DISP.out (downsample)")
    ap.add_argument("--max-steps", type=int, default=0, help="Optional cap on number of steps loaded (0 = no cap)")
    args = ap.parse_args()

    run_dir = _resolve_run_dir(args.run, args.results_root)
    run_viewer(run_dir=run_dir, scale_init=args.scale, stride=max(1, args.stride), max_steps=max(0, args.max_steps))


if __name__ == "__main__":
    main()

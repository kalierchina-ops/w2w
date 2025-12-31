"""PyVista-based 3D deformation viewer.

This viewer reads:
  - NODE_COORDS.out  (NodeID X Y Z)
  - GLOBAL_DISP.out  (Time dx dy dz ... for all nodes, ordered by NodeID)

It is designed to work with the results folder structure:
  results/run_YYYYMMDD_HHMMSS/

Dependencies (install one of these options):
  pip install pyvista pyvistaqt
  # or
  pip install pyvista PyQt5
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Tuple

import numpy as np


def _find_latest_run(results_root: Path) -> Path:
    if not results_root.exists():
        raise FileNotFoundError(f"Results folder not found: {results_root}")
    runs = [p for p in results_root.iterdir() if p.is_dir() and p.name.startswith("run_")]
    if not runs:
        raise FileNotFoundError(f"No run_* folders found in: {results_root}")
    runs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return runs[0]


def _load_nodes(run_dir: Path) -> Tuple[np.ndarray, np.ndarray]:
    coords_file = run_dir / "NODE_COORDS.out"
    if not coords_file.exists():
        raise FileNotFoundError(f"Missing file: {coords_file}")

    # [NodeID, X, Y, Z]
    nodes = np.loadtxt(coords_file)
    if nodes.ndim == 1:
        nodes = nodes.reshape(1, -1)

    node_ids = nodes[:, 0].astype(np.int64)
    coords = nodes[:, 1:4].astype(np.float64)

    return node_ids, coords


def _load_displacements(run_dir: Path, num_nodes: int, stride: int = 1, cache: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    disp_file = run_dir / "GLOBAL_DISP.out"
    if not disp_file.exists():
        raise FileNotFoundError(f"Missing file: {disp_file}")

    cache_file = run_dir / "GLOBAL_DISP_cache.npz"
    if cache and cache_file.exists():
        data = np.load(cache_file)
        t = data["t"]
        d = data["d"]
        return t, d

    raw = np.loadtxt(disp_file)
    if raw.ndim == 1:
        raw = raw.reshape(1, -1)

    if stride > 1:
        raw = raw[::stride, :]

    t = raw[:, 0].astype(np.float64)
    vals = raw[:, 1:]

    expected = num_nodes * 3
    if vals.shape[1] != expected:
        raise ValueError(
            f"Displacement column mismatch. Expected {expected} columns after time, got {vals.shape[1]}.\n"
            f"This usually means NODE_COORDS.out ordering/count does not match recorder ordering."
        )

    d = vals.reshape(vals.shape[0], num_nodes, 3).astype(np.float64)

    if cache:
        np.savez_compressed(cache_file, t=t, d=d)

    return t, d


def main() -> None:
    parser = argparse.ArgumentParser(description="PyVista 3D deformation viewer")
    parser.add_argument("--run", default="", help="Path to a run_... folder. If omitted, picks latest.")
    parser.add_argument("--results", default="results", help="Results root folder (default: results)")
    parser.add_argument("--scale", type=float, default=20.0, help="Initial deformation scale")
    parser.add_argument("--stride", type=int, default=1, help="Downsample time steps (use 2,3,...) to speed up")
    parser.add_argument("--no-cache", action="store_true", help="Disable caching of parsed displacements")
    args = parser.parse_args()

    run_dir = Path(args.run) if args.run else _find_latest_run(Path(args.results))
    if not run_dir.exists():
        raise FileNotFoundError(f"Run folder not found: {run_dir}")

    node_ids, points0 = _load_nodes(run_dir)
    t, disp = _load_displacements(run_dir, num_nodes=len(node_ids), stride=max(1, args.stride), cache=(not args.no_cache))

    # Lazy import so users without PyVista can still run other tools.
    import pyvista as pv

    pv.set_plot_theme("document")

    cloud = pv.PolyData(points0.copy())
    cloud["node_id"] = node_ids.astype(np.float32)
    cloud["disp_mag"] = np.zeros(len(node_ids), dtype=np.float32)

    p = pv.Plotter()
    p.add_axes()
    p.show_grid()
    p.add_text(f"Run: {run_dir.name}", font_size=10)

    actor = p.add_mesh(
        cloud,
        scalars="disp_mag",
        point_size=6.0,
        render_points_as_spheres=True,
        show_scalar_bar=True,
    )

    state = {
        "step": 0,
        "scale": float(args.scale),
        "playing": False,
        "timer_id": None,
    }

    def _apply(step: int) -> None:
        step = int(np.clip(step, 0, disp.shape[0] - 1))
        state["step"] = step

        d = disp[step] * state["scale"]
        new_points = points0 + d
        cloud.points = new_points

        mag = np.linalg.norm(d, axis=1)
        cloud["disp_mag"] = mag.astype(np.float32)

        p.render()

    def _toggle_play() -> None:
        state["playing"] = not state["playing"]

    def _tick() -> None:
        if not state["playing"]:
            return
        nxt = state["step"] + 1
        if nxt >= disp.shape[0]:
            nxt = 0
        step_slider.SetValue(nxt)

    def _on_step(value: float) -> None:
        _apply(int(value))

    def _on_scale(value: float) -> None:
        state["scale"] = float(value)
        _apply(state["step"])

    # Sliders
    step_slider = p.add_slider_widget(
        callback=_on_step,
        rng=[0, int(disp.shape[0] - 1)],
        value=0,
        title="Time Step",
        pointa=(0.25, 0.08),
        pointb=(0.75, 0.08),
        style="modern",
    )

    p.add_slider_widget(
        callback=_on_scale,
        rng=[0.0, 100.0],
        value=float(args.scale),
        title="Scale",
        pointa=(0.25, 0.02),
        pointb=(0.75, 0.02),
        style="modern",
    )

    # Keyboard controls
    p.add_key_event("space", _toggle_play)
    p.add_key_event("Left", lambda: step_slider.SetValue(max(0, state["step"] - 1)))
    p.add_key_event("Right", lambda: step_slider.SetValue(min(disp.shape[0] - 1, state["step"] + 1)))

    # Timer callback (~30 FPS)
    p.add_callback(_tick, interval=33)

    # Initial render
    _apply(0)

    print("Viewer controls: SPACE=Play/Pause, Left/Right=Step, sliders=Step/Scale")
    p.show()


if __name__ == "__main__":
    main()

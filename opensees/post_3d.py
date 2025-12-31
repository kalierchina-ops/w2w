# -*- coding: utf-8 -*-
"""
Post-processing utilities for 3D OpenSees analysis.

3D Model characteristics:
- ndm = 3, ndf = 6 (Ux, Uy, Uz, Rx, Ry, Rz)
- Section deformation: [eps, kappa_y, kappa_z, gamma_yz, gamma_xz, gamma_xy]
- Section force: [N, My, Mz, Vyz, Vxz, T]
- Node reactions: [Rx, Ry, Rz, Mx, My, Mz]

Files expected in run_dir/results:
- curve_disp.out : columns (lam, dispY_mm)
- curve_load.out : columns (lam, R_Ly_N, R_My_N, R_Ry_N)
- mphi_*_def.out : columns (time, eps, kappa_y, kappa_z, gamma_yz, gamma_xz, gamma_xy)
- mphi_*_force.out : columns (time, N, My, Mz, Vyz, Vxz, T)
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple, Dict


def _read_cols(path: Path) -> List[List[float]]:
    """Read whitespace-separated numeric columns, skipping non-numeric lines."""
    rows: List[List[float]] = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        try:
            rows.append([float(x) for x in parts])
        except Exception:
            continue
    return rows


def read_p_delta_3d(run_dir: str | Path, which: str = "L", pref_total_N: float | None = None) -> Tuple[List[float], List[float], Dict]:
    """Return displacement (mm) and total load (kN) for plotting P-δ.

    3D specific: reads vertical displacement (DOF 2 = Y) and vertical reactions.
    """
    run_dir = Path(run_dir)
    results_dir = run_dir / "results"

    disp_file = results_dir / "curve_disp.out"
    if not disp_file.exists():
        disp_file = results_dir / f"disp_{which}.out"

    reac_file = results_dir / "curve_load.out"
    if not reac_file.exists():
        reac_file = results_dir / "reactions.out"

    disp = _read_cols(disp_file)
    reac = _read_cols(reac_file)

    # Align by row index (step order)
    n = len(disp)
    if reac:
        n = min(n, len(reac))

    delta_mm: List[float] = []
    P_kN: List[float] = []
    P_from_lambda_kN: List[float] = []
    P_from_reac_kN: List[float] = []

    can_use_lambda = pref_total_N is not None and float(pref_total_N) > 0.0
    use_reactions = bool(reac)
    used = "reactions" if use_reactions else ("lambda" if can_use_lambda else "none")

    for i in range(n):
        drow = disp[i]
        if len(drow) < 2:
            continue

        lam = float(drow[0])
        uy = float(drow[1])
        delta_mm.append(abs(uy))  # positive magnitude

        if use_reactions:
            rrow = reac[i]
            if len(rrow) >= 4:
                # 3D: reactions are vertical (Y direction)
                RL, RM, RR = float(rrow[1]), float(rrow[2]), float(rrow[3])
                P_N = RL + RM + RR
            elif len(rrow) >= 2:
                P_N = float(rrow[1])
            else:
                P_N = 0.0
            P_from_reac_kN.append(abs(P_N) / 1000.0)
            P_kN.append(P_from_reac_kN[-1])
        else:
            if can_use_lambda:
                P_from_lambda_kN.append(abs(lam) * float(pref_total_N) / 1000.0)
                P_kN.append(P_from_lambda_kN[-1])
            else:
                P_kN.append(0.0)

    diag: Dict = {
        "disp_file": str(disp_file),
        "reac_file": str(reac_file),
        "n_steps": len(P_kN),
        "used": used,
        "mode": "3D",
    }

    # Additional diagnostics (signed reactions + optional guided-loading drift)
    try:
        if reac:
            RL_s = [float(r[1]) for r in reac if len(r) >= 4]
            RR_s = [float(r[3]) for r in reac if len(r) >= 4]
            diag["has_uplift"] = any((rl < 0.0) or (rr < 0.0) for rl, rr in zip(RL_s, RR_s))
            if RL_s:
                diag["R_L_min_kN"] = min(RL_s) / 1000.0
                diag["R_L_last_kN"] = RL_s[-1] / 1000.0
            if RR_s:
                diag["R_R_min_kN"] = min(RR_s) / 1000.0
                diag["R_R_last_kN"] = RR_s[-1] / 1000.0
            # If the Tcl curve_load file has extra columns (uLoadLx, uLoadRx, uLoadLz, uLoadRz), store max abs values
            if len(reac[0]) >= 8:
                uLx = [float(r[4]) for r in reac]
                uRx = [float(r[5]) for r in reac]
                uLz = [float(r[6]) for r in reac]
                uRz = [float(r[7]) for r in reac]
                diag["uLoadLx_maxAbs_mm"] = max(abs(v) for v in uLx) if uLx else 0.0
                diag["uLoadRx_maxAbs_mm"] = max(abs(v) for v in uRx) if uRx else 0.0
                diag["uLoadLz_maxAbs_mm"] = max(abs(v) for v in uLz) if uLz else 0.0
                diag["uLoadRz_maxAbs_mm"] = max(abs(v) for v in uRz) if uRz else 0.0
    except Exception:
        pass
    if use_reactions and can_use_lambda and disp and reac:
        lam_last = float(disp[n-1][0])
        diag["P_last_lambda_kN"] = abs(lam_last) * float(pref_total_N) / 1000.0
        diag["P_last_reac_kN"] = P_from_reac_kN[-1] if P_from_reac_kN else None
        if diag["P_last_reac_kN"] is not None:
            denom = max(1e-9, abs(diag["P_last_lambda_kN"]))
            diag["P_mismatch_rel"] = abs(diag["P_last_reac_kN"] - diag["P_last_lambda_kN"]) / denom

    return delta_mm, P_kN, diag


def read_reactions_3d(run_dir: str | Path, times: List[float]) -> Tuple[List[float], List[float], List[float]]:
    """Return (R_L_kN, R_M_kN, R_R_kN) aligned to displacement step order.
    
    3D specific: reads vertical reactions (DOF 2 = Y).
    """
    run_dir = Path(run_dir)
    reac_file = run_dir / "results" / "curve_load.out"
    if not reac_file.exists():
        reac_file = run_dir / "results" / "reactions.out"

    reac = _read_cols(reac_file)
    n = min(len(times), len(reac)) if reac else 0

    RL, RM, RR = [], [], []
    for i in range(n):
        rrow = reac[i]
        if len(rrow) >= 4:
            RL.append(float(rrow[1]) / 1000.0)
            RM.append(float(rrow[2]) / 1000.0)
            RR.append(float(rrow[3]) / 1000.0)
        else:
            RL.append(0.0)
            RM.append(0.0)
            RR.append(0.0)
    return RL, RM, RR


def _mphi_from_files_3d(def_path: Path, force_path: Path) -> dict:
    """Return moment-curvature curve from 3D section deformation & force files.

    3D format (FiberSection3d):
      deformation rows: time  eps  kappa_y  kappa_z  gamma_yz  gamma_xz  gamma_xy
      force rows:       time  N    My       Mz       Vyz       Vxz       T
      
    For vertical bending about Z axis:
      - kappa_z (column 3, index 3) is the curvature
      - Mz (column 3, index 3) is the bending moment
    """
    drows = _read_cols(def_path)
    frows = _read_cols(force_path)
    if not drows or not frows:
        return {"phi_1_per_mm": [], "M_kNm": []}

    n = min(len(drows), len(frows))
    phi = []
    M = []
    for i in range(n):
        d = drows[i]
        f = frows[i]
        
        # 3D case: need at least 4 columns (time, eps, kappa_y, kappa_z)
        if len(d) >= 4 and len(f) >= 4:
            kappa = float(d[3])  # kappa_z (1/mm) - bending about Z
            mom = float(f[3])    # Mz (N·mm) - moment about Z
        elif len(d) >= 3 and len(f) >= 3:
            # Fallback to a compact section-recorder format if file is shorter
            kappa = float(d[2])
            mom = float(f[2])
        else:
            continue
            
        phi.append(kappa)
        M.append(mom / 1.0e6)  # -> kN·m
    return {"phi_1_per_mm": phi, "M_kNm": M}


def read_mphi_3d(run_dir: str | Path) -> dict:
    """Read M-φ curves for hogging and sagging sections (3D analysis)."""
    run_dir = Path(run_dir)
    rdir = run_dir / "results"

    # Per-side curves
    curves = {}
    for key in ["hog_L", "hog_R", "sag_L", "sag_R"]:
        defp = rdir / f"mphi_{key}_def.out"
        forp = rdir / f"mphi_{key}_force.out"
        curves[key] = _mphi_from_files_3d(defp, forp)

    # Combine to single hogging/sagging curves
    def _combine(a: dict, b: dict) -> dict:
        pa, pb = a.get("phi_1_per_mm", []), b.get("phi_1_per_mm", [])
        if len(pa) >= len(pb):
            return a
        return b

    hogging = _combine(curves["hog_L"], curves["hog_R"])
    sagging = _combine(curves["sag_L"], curves["sag_R"])

    return {
        "hogging": hogging,
        "sagging": sagging,
        "per_side": curves,
        "mode": "3D",
    }


def read_node_displacements_3d(run_dir: str | Path) -> dict:
    """Read all node displacements (3D: Ux, Uy, Uz)."""
    run_dir = Path(run_dir)
    disp_file = run_dir / "results" / "Node_displacements.out"
    
    if not disp_file.exists():
        return {"times": [], "nodes": {}, "mode": "3D"}
    
    rows = _read_cols(disp_file)
    if not rows:
        return {"times": [], "nodes": {}, "mode": "3D"}
    
    # First column is time, then 3 DOFs per node (Ux, Uy, Uz)
    times = [r[0] for r in rows]
    n_dofs = len(rows[0]) - 1
    n_nodes = n_dofs // 3
    
    nodes = {}
    for i in range(n_nodes):
        base = 1 + i * 3
        if base + 2 < len(rows[0]):
            nodes[i] = {
                "Ux": [r[base] for r in rows],
                "Uy": [r[base + 1] for r in rows],
                "Uz": [r[base + 2] for r in rows],
            }
    
    return {"times": times, "nodes": nodes, "mode": "3D"}


def read_node_rotations_3d(run_dir: str | Path) -> dict:
    """Read all node rotations (3D: Rx, Ry, Rz)."""
    run_dir = Path(run_dir)
    rot_file = run_dir / "results" / "Node_rotations.out"
    
    if not rot_file.exists():
        return {"times": [], "nodes": {}, "mode": "3D"}
    
    rows = _read_cols(rot_file)
    if not rows:
        return {"times": [], "nodes": {}, "mode": "3D"}
    
    times = [r[0] for r in rows]
    n_dofs = len(rows[0]) - 1
    n_nodes = n_dofs // 3
    
    nodes = {}
    for i in range(n_nodes):
        base = 1 + i * 3
        if base + 2 < len(rows[0]):
            nodes[i] = {
                "Rx": [r[base] for r in rows],
                "Ry": [r[base + 1] for r in rows],
                "Rz": [r[base + 2] for r in rows],
            }
    
    return {"times": times, "nodes": nodes, "mode": "3D"}


def read_force_reactions_3d(run_dir: str | Path) -> dict:
    """Read support force reactions (3D: Rx, Ry, Rz)."""
    run_dir = Path(run_dir)
    reac_file = run_dir / "results" / "Node_forceReactions.out"
    
    if not reac_file.exists():
        return {"times": [], "supports": {}, "mode": "3D"}
    
    rows = _read_cols(reac_file)
    if not rows:
        return {"times": [], "supports": {}, "mode": "3D"}
    
    times = [r[0] for r in rows]
    n_dofs = len(rows[0]) - 1
    n_supports = n_dofs // 3
    
    supports = {}
    support_names = ["Left", "Middle", "Right"]
    for i in range(min(n_supports, 3)):
        base = 1 + i * 3
        name = support_names[i] if i < len(support_names) else f"Support_{i}"
        if base + 2 < len(rows[0]):
            supports[name] = {
                "Rx_N": [r[base] for r in rows],
                "Ry_N": [r[base + 1] for r in rows],
                "Rz_N": [r[base + 2] for r in rows],
            }
    
    return {"times": times, "supports": supports, "mode": "3D"}


def read_moment_reactions_3d(run_dir: str | Path) -> dict:
    """Read support moment reactions (3D: Mx, My, Mz)."""
    run_dir = Path(run_dir)
    reac_file = run_dir / "results" / "Node_momentReactions.out"
    
    if not reac_file.exists():
        return {"times": [], "supports": {}, "mode": "3D"}
    
    rows = _read_cols(reac_file)
    if not rows:
        return {"times": [], "supports": {}, "mode": "3D"}
    
    times = [r[0] for r in rows]
    n_dofs = len(rows[0]) - 1
    n_supports = n_dofs // 3
    
    supports = {}
    support_names = ["Left", "Middle", "Right"]
    for i in range(min(n_supports, 3)):
        base = 1 + i * 3
        name = support_names[i] if i < len(support_names) else f"Support_{i}"
        if base + 2 < len(rows[0]):
            supports[name] = {
                "Mx_Nmm": [r[base] for r in rows],
                "My_Nmm": [r[base + 1] for r in rows],
                "Mz_Nmm": [r[base + 2] for r in rows],
            }
    
    return {"times": times, "supports": supports, "mode": "3D"}


def summarize_3d(run_dir: str | Path) -> dict:
    """Return a summary dict of analysis results (3D)."""
    run_dir = Path(run_dir)
    
    delta, P, diag = read_p_delta_3d(run_dir)
    
    peak_delta = max(delta) if delta else 0.0
    peak_P = max(P) if P else 0.0
    
    summary = {
        "run_dir": str(run_dir),
        "n_steps": len(delta),
        "delta_max_mm": peak_delta,
        "P_max_kN": peak_P,
        "peak_delta_mm": peak_delta,  # kept for GUI compatibility
        "peak_P_kN": peak_P,          # kept for GUI compatibility
        "mode": "3D",
    }
    
    # Reactions at max load
    if delta and P:
        idx_max = P.index(max(P))
        times = list(range(len(delta)))
        RL, RM, RR = read_reactions_3d(run_dir, times)
        if idx_max < len(RL):
            summary["R_L_kN"] = RL[idx_max]
            summary["R_M_kN"] = RM[idx_max]
            summary["R_R_kN"] = RR[idx_max]
    
    # 3D specific: read force and moment reactions
    force_reac = read_force_reactions_3d(run_dir)
    moment_reac = read_moment_reactions_3d(run_dir)
    
    if force_reac.get("supports"):
        summary["force_reactions"] = force_reac["supports"]
    if moment_reac.get("supports"):
        summary["moment_reactions"] = moment_reac["supports"]
    
    return summary

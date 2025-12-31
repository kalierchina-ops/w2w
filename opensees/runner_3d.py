# -*- coding: utf-8 -*-
"""
Runner for 3D OpenSees analysis.

3D Model characteristics:
- ndm = 3, ndf = 6 (Ux, Uy, Uz, Rx, Ry, Rz)
- Uses tcl_builder_3d.py for model generation
- Uses post_3d.py for results processing
"""
from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any

from .tcl_builder_3d import build_two_span_pointload_tcl_3d
from .post_3d import (
    read_p_delta_3d,
    read_reactions_3d,
    read_mphi_3d,
    summarize_3d,
    read_force_reactions_3d,
    read_moment_reactions_3d,
    read_node_displacements_3d,
    read_node_rotations_3d
)

from .post import calculate_moment_redistribution


def _read_disp_times_3d(run_dir: Path, which: str = "L") -> list[float]:
    """Read time column from results/curve_disp.out safely (3D)."""
    disp_file = run_dir / "results" / "curve_disp.out"
    if not disp_file.exists():
        disp_file = run_dir / "results" / f"disp_{which}.out"
    times: list[float] = []
    try:
        for line in disp_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) >= 2:
                try:
                    times.append(float(parts[0]))
                except Exception:
                    pass
    except Exception:
        pass
    return times


def _summarize_mphi(phi_list: list, M_list: list) -> dict:
    """Summarize M-phi curve."""
    if not phi_list or not M_list:
        return {"phi_max": 0.0, "M_max": 0.0, "n_points": 0}
    return {
        "phi_max": max(abs(p) for p in phi_list) if phi_list else 0.0,
        "M_max": max(abs(m) for m in M_list) if M_list else 0.0,
        "n_points": len(phi_list)
    }


def run_opensees_3d(
    params: Dict[str, Any],
    exe_path: str | Path,
    results_root: str | Path = "results",
    tcl_library: Optional[Path] = None
) -> Dict[str, Any]:
    """
    Run 3D OpenSees analysis.
    
    This function:
    1. Creates run directory
    2. Builds 3D TCL model using tcl_builder_3d.py
    3. Runs OpenSees
    4. Reads results using post_3d.py
    
    Parameters:
    -----------
    params : dict
        Analysis parameters (geometry, materials, loads, etc.)
    exe_path : str or Path
        Path to OpenSees executable
    results_root : str or Path
        Root directory for results
    tcl_library : Path, optional
        Path to TCL library
        
    Returns:
    --------
    dict : Analysis results including:
        - delta_mm: displacement history (vertical Y)
        - P_kN: load history
        - Rleft_kN, Rmid_kN, Rright_kN: vertical reactions
        - mphi: moment-curvature data
        - force_reactions: 3D force reactions at supports
        - moment_reactions: 3D moment reactions at supports
        - model_dim: "3D"
    """
    exe = Path(exe_path)
    if not exe.exists():
        raise FileNotFoundError(f"OpenSees executable not found: {exe}")
    
    results_root = Path(results_root)
    results_root.mkdir(parents=True, exist_ok=True)
    
    # Create unique run directory
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = results_root / f"run_3d_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "results").mkdir(exist_ok=True)
    
    # Save params with model dimension marker
    params_with_dim = params.copy()
    params_with_dim["analysis"] = params_with_dim.get("analysis", {}).copy()
    params_with_dim["analysis"]["model_dim"] = "3D"
    (run_dir / "meta.json").write_text(json.dumps(params_with_dim, indent=2), encoding="utf-8")
    
    # Build 3D TCL model
    tcl_path = run_dir / "model.tcl"
    print(f"[3D Analysis] Building TCL model...")
    build_info = build_two_span_pointload_tcl_3d(params, str(tcl_path))
    
    print(f"[3D Analysis] TCL file: {tcl_path}")
    print(f"[3D Analysis] Run directory: {run_dir}")
    print(f"[3D Analysis] Running OpenSees...")
    
    # Setup environment
    env = os.environ.copy()
    if tcl_library:
        env["TCL_LIBRARY"] = str(tcl_library)
    env["RESULTS_DIR"] = str((run_dir / "results").resolve())
    
    # Run OpenSees
    proc = subprocess.run(
        [str(exe.resolve()), "model.tcl"],
        cwd=str(run_dir),
        env=env,
        capture_output=True,
        text=True,
    )
    
    # Save logs
    (run_dir / "opensees_stdout.txt").write_text(proc.stdout or "", encoding="utf-8")
    (run_dir / "opensees_stderr.txt").write_text(proc.stderr or "", encoding="utf-8")
    
    print(f"[3D Analysis] Return code: {proc.returncode}")
    if proc.stderr:
        print(f"[3D Analysis] STDERR:\n{proc.stderr[:500]}")
    
    # Check for errors
    if proc.returncode != 0:
        raise RuntimeError(
            f"3D OpenSees analysis failed (return code {proc.returncode}).\n"
            f"Check: {run_dir / 'opensees_stdout.txt'}"
        )
    
    # Check output files
    disp_file = run_dir / "results" / "curve_disp.out"
    if not disp_file.exists():
        disp_file = run_dir / "results" / "Node_displacements.out"
    if not disp_file.exists():
        results_folder = run_dir / "results"
        if results_folder.exists():
            files = list(results_folder.iterdir())
            print(f"[3D Analysis] Files in results: {[f.name for f in files]}")
        raise RuntimeError(
            f"3D OpenSees ran but no output files created.\n"
            f"Run dir: {run_dir}"
        )
    
    # Check if analysis produced meaningful results
    disp_content = disp_file.read_text().strip()
    n_lines = len(disp_content.split('\n')) if disp_content else 0
    print(f"[3D Analysis] Output has {n_lines} data lines")
    
    if n_lines < 2:
        stdout_content = (run_dir / "opensees_stdout.txt").read_text()
        error_msg = "3D Analysis failed at first step (convergence issue).\n"
        if "WARNING" in stdout_content:
            warnings = [line for line in stdout_content.split('\n') if 'WARNING' in line]
            error_msg += f"Warnings: {warnings[:5]}\n"
        raise RuntimeError(error_msg)
    
    # Read results using 3D post-processor
    try:
        load_span = str(params.get("analysis", {}).get("load_span", "Left")).strip().lower()
        n_load_nodes = 2 if load_span.startswith("b") else 1
        pref_total_N = float(n_load_nodes) * 1.0
        
        delta_mm, P_kN, pdiag = read_p_delta_3d(run_dir, which="L", pref_total_N=pref_total_N)
        delta_mm = [abs(x) for x in delta_mm]
        
        disp_times = _read_disp_times_3d(run_dir, which="L")
        if disp_times:
            Rl_kN, Rm_kN, Rr_kN = read_reactions_3d(run_dir, disp_times)
        else:
            Rl_kN, Rm_kN, Rr_kN = ([], [], [])
        
        mphi = read_mphi_3d(run_dir)
        summ = summarize_3d(run_dir)
        
        # 3D specific: detailed reactions
        force_reac = read_force_reactions_3d(run_dir)
        moment_reac = read_moment_reactions_3d(run_dir)
        node_disp = read_node_displacements_3d(run_dir)
        node_rot = read_node_rotations_3d(run_dir)
        
    except Exception as e:
        raise RuntimeError(f"Failed to read 3D results: {e}\nCheck: {run_dir}")
    
    # M-phi summary
    hog = mphi.get('hogging', {}) or {}
    sag = mphi.get('sagging', {}) or {}
    hog_s = _summarize_mphi(hog.get('phi_1_per_mm', []), hog.get('M_kNm', []))
    sag_s = _summarize_mphi(sag.get('phi_1_per_mm', []), sag.get('M_kNm', []))
    
    out = {
        "run_dir": str(run_dir),
        "tcl_path": str(tcl_path),
        "model_dim": "3D",
        "delta_mm": delta_mm,
        "P_kN": P_kN,
        "pdiag": pdiag,
        "Rleft_kN": Rl_kN,
        "Rmid_kN": Rm_kN,
        "Rright_kN": Rr_kN,
        "mphi": mphi,
        "stress_strain": {},  # 3D stress-strain not implemented yet
        "mphi_hog_summary": hog_s,
        "mphi_sag_summary": sag_s,
        "node_ids": build_info.get("node_ids", {}),
        "coords": build_info.get("x", {}),
        "opensees_returncode": proc.returncode,
        # 3D specific outputs
        "force_reactions_3d": force_reac,
        "moment_reactions_3d": moment_reac,
        "node_displacements_3d": node_disp,
        "node_rotations_3d": node_rot,
    }
    out.update(summ)

    # Moment redistribution diagnostic (β)
    try:
        span_L_mm = float(params.get("beam", {}).get("span_L_mm", params.get("beam", {}).get("span_mm", 0.0)))
        if span_L_mm > 0.0:
            out["moment_redistribution"] = calculate_moment_redistribution(
                run_dir,
                span_L_mm=span_L_mm,
                load_span=str(params.get("analysis", {}).get("load_span", "Both"))
            )
    except Exception:
        pass
    
    print(f"[3D Analysis] Completed successfully!")
    print(f"[3D Analysis] Max deflection: {max(delta_mm) if delta_mm else 0:.2f} mm")
    print(f"[3D Analysis] Max load: {max(P_kN) if P_kN else 0:.2f} kN")
    
    return out

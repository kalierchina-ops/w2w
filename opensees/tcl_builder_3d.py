
# -*- coding: utf-8 -*-
"""
OpenSees Tcl builder for a **3D** PCBBSC two-span beam with a central epoxy joint layer,
U-plate (top + 2 side plates), symmetric bolt/anchor generation, and robust outputs.

Global axes:
- X : along beam length
- Y : vertical (deflection Uy)
- Z : out-of-plane (beam width)

Key modeling choices (stable + research-friendly):
1) RC spans: forceBeamColumn (3D, ndf=6) with fiber section with a consistent fiber layout.
2) Epoxy gap: elasticBeamColumn (3D) spanning the joint faces (xJL→xM→xJR).
3) U-plate: 3 elastic spines (top at y=+h/2, sides at z=±b/2) + rigidLinks forming U cross-section.
4) Web bolts: generated from pattern list; each row uses symmetric Y offsets; connected by zeroLength shear springs
   (force-deformation) between plate node and concrete surface node.
5) Top anchors: generated from pattern list; each row uses symmetric Z offsets; hybrid behavior via a
   zeroLength element (shear in X/Z + axial in Y) between plate node and an embedded concrete node at y=+h/2-embed.
   from plate node to an embedded concrete node at y=+h/2-embed; the embedded node is rigidly tied to RC centerline.

This builder is designed to "just run" and keep outputs compatible with existing post-processing.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Any
import math


def _safe_float(x, default=0.0):
    try:
        return float(x)
    except Exception:
        return float(default)


def _parse_pattern_list(v) -> List[int]:
    """
    Accept: list/tuple of ints, or comma-separated string "2,2,1,0".
    Returns list of ints (zeros kept; builder will skip rows with <=0).
    """
    if v is None:
        return []
    if isinstance(v, (list, tuple)):
        out = []
        for a in v:
            try:
                out.append(int(a))
            except Exception:
                pass
        return out
    if isinstance(v, str):
        parts = [p.strip() for p in v.replace(";", ",").split(",")]
        out = []
        for p in parts:
            if p == "":
                continue
            try:
                out.append(int(float(p)))
            except Exception:
                continue
        return out
    return []


def symmetric_offsets(n: int, pitch: float) -> List[float]:
    """n points symmetric about 0. For even n, no point exactly at 0."""
    n = int(n)
    if n <= 0 or pitch <= 0:
        return []
    offs: List[float] = []
    if n % 2 == 1:
        offs.append(0.0)
        kmax = (n - 1) // 2
        for k in range(1, kmax + 1):
            offs += [k * pitch, -k * pitch]
    else:
        kmax = n // 2
        for k in range(1, kmax + 1):
            v = (k - 0.5) * pitch
            offs += [v, -v]
    return sorted(offs)


def trim_symmetric_about_center(vals: List[float], center: float, vmin: float, vmax: float, tol: float = 1e-6) -> List[float]:
    """
    Enforce symmetric pairs about 'center' after trimming to [vmin, vmax].
    Keeps center if present and within range.
    """
    raw = [v for v in vals if (vmin - tol) <= v <= (vmax + tol)]
    if not raw:
        return []
    s = set([round(v, 6) for v in raw])
    keep: List[float] = []
    for v in raw:
        if abs(v - center) <= tol:
            if vmin <= v <= vmax:
                keep.append(center)
            continue
        partner = 2.0 * center - v
        if round(partner, 6) in s:
            if vmin <= v <= vmax and vmin <= partner <= vmax:
                keep.append(v)
    keep = sorted(set([round(v, 6) for v in keep]))
    return keep


def build_two_span_pointload_tcl_3d(params: dict, tcl_path: str | Path) -> dict:
    """Write a 3D Tcl model. Returns build info for post-processing."""
    tcl_path = Path(tcl_path)
    tcl_path.parent.mkdir(parents=True, exist_ok=True)

    beam = params.get("beam", {}) or {}
    plate = params.get("plate", {}) or {}
    mats = params.get("materials", {}) or {}
    reb = params.get("rebar", {}) or {}
    conn = params.get("connection", {}) or {}
    ana = params.get("analysis", {}) or {}

    # Optional: middle support bearing pad (vertical spring) for research-grade support modeling
    support_bearing = ana.get("support_bearing", {}) or {}
    enable_bearing = bool(support_bearing.get("enabled", False))
    k_bear = float(support_bearing.get("k_bear", 3000.0))  # N/mm
    tie_ux_support = bool(support_bearing.get("tie_ux", True))

    # ---- Geometry ----
    b = float(beam.get("b", 250.0))               # width (Z)
    h = float(beam.get("h", 500.0))               # depth (Y)
    span_L = float(beam.get("span_L", 1500.0))
    end_off = float(beam.get("end_offset", 100.0))
    gap = float(beam.get("joint_gap", 10.0))
    cover = float(beam.get("cover", 35.0))

    # Plate geometry (interface coordinates at concrete surface)
    Lp = float(plate.get("Lp", 800.0))
    bp = float(plate.get("bp", b))                # top plate width (Z)
    t_top = float(plate.get("t_top", 12.0))
    t_side = float(plate.get("t_side", 10.0))

    # ---- Analysis settings ----
    n_elem = int(ana.get("n_elem_per_span", 12))
    max_steps = int(ana.get("max_steps", 300))
    dU = float(ana.get("dU_mm", 0.5))
    target_disp = float(ana.get("target_disp_mm", -30.0))
    load_span = str(ana.get("load_span", "Both"))
    control_node_pref = str(ana.get("control_node", "Auto"))
    guided_loading = ana.get("guided_loading", True)
    # normalize guided_loading to bool (accept true/false strings)
    if isinstance(guided_loading, str):
        guided_loading = guided_loading.strip().lower() in ("1","true","yes","y","on")
    else:
        guided_loading = bool(guided_loading)

    # ---- Materials ----
    fc = float(mats.get("fc", 30.0))
    Ec = float(mats.get("Ec", 30000.0))
    epsc0 = float(mats.get("epsc0", 0.002))
    
    # Crushing strength: typically 0.2*fc to 0.3*fc
    # Reference: OpenSees Concrete02 examples
    fcu_input = mats.get("fcu", None)
    if fcu_input is None:
        fcu = 0.2 * fc  # 20% of peak strength at crushing
    else:
        fcu = float(fcu_input)
    
    # Ultimate strain: typically 0.003 to 0.006 for unconfined, up to 0.02 for confined
    epscu = float(mats.get("epscu", 0.004))
    
    # Validate: epscu > epsc0
    if abs(epscu) <= abs(epsc0):
        epscu = 2.0 * abs(epsc0)
    
    # Tensile strength: compute from fc using Eurocode 2 (EN 1992-1-1) if not provided
    # fctm = 0.30 * fck^(2/3) for fck <= 50 MPa (Table 3.1)
    ft_input = mats.get("ft", None)
    if ft_input is None:
        ft = 0.30 * (fc ** (2.0/3.0))  # Eurocode 2 formula
    else:
        ft = float(ft_input)
        if ft <= 0:
            ft = 0.30 * (fc ** (2.0/3.0))
    
    # Tension softening stiffness
    # Reference: Portwood Digital - Making Sense Out of Concrete02
    # Ets ≈ ft / 0.002 (strain at zero tension stress)
    Ets_input = mats.get("Ets", None)
    if Ets_input is None or float(Ets_input) <= 0:
        Ets = ft / 0.002 if ft > 0 else 200.0
    else:
        Ets = float(Ets_input)
    
    # Lambda: ratio of unloading slope (typically 0.1)
    lambda_c = float(mats.get("lambda", 0.1))

    fy = float(mats.get("fy", 420.0))
    Es = float(mats.get("Es", 200000.0))
    b_steel = float(mats.get("b_steel", 0.01))

    plate_m = mats.get("plate", {}) or {}
    Es_plate = float(plate_m.get("Es", 200000.0))
    fy_plate = float(plate_m.get("fy", 275.0))

    bolt_m = mats.get("bolt", {}) or {}
    # Default to common high-strength bolt steel (e.g., 8.8 class yield ≈ 640 MPa)
    Es_bolt = float(bolt_m.get("Es", 200000.0))
    fy_bolt = float(bolt_m.get("fy", 640.0))
    b_bolt = float(bolt_m.get("b", b_steel))

    epoxy = conn.get("epoxy", {}) or {}
    E_ep = float(epoxy.get("E", 3000.0))
    nu_ep = float(epoxy.get("nu", 0.30))
    epoxy_factor = float(epoxy.get("area_factor", 1.0))

    # bolts / anchors inputs (existing semantics)
    web = conn.get("web_bolts", {}) or {}
    top = conn.get("top_anchors", {}) or {}
    web_pat = _parse_pattern_list(web.get("pattern", []))
    top_pat = _parse_pattern_list(top.get("pattern", []))

    web_edge = float(web.get("edge_x", 50.0))
    web_pitch = float(web.get("pitch_x", 80.0))
    gage_y = float(web.get("gage_y", 100.0))
    d_web = float(web.get("bolt_d", web.get("diameter", 16.0)))

    top_edge = float(top.get("edge_x", 60.0))
    top_pitch = float(top.get("pitch_x", 120.0))
    gage_z = float(top.get("gage_z", 150.0))
    d_anchor = float(top.get("anchor_d", top.get("diameter", 20.0)))
    embed = float(top.get("embed", 150.0))

    # Derived clearances (scientific defaults)
    edge_clear_y = max(cover + d_web / 2.0, 25.0)
    edge_clear_z = max(cover + d_anchor / 2.0, 25.0)

    y_min_bolt = -h / 2.0 + edge_clear_y
    y_max_bolt = +h / 2.0 - edge_clear_y

    z_min_anchor = -bp / 2.0 + edge_clear_z
    z_max_anchor = +bp / 2.0 - edge_clear_z

    # ---- Key x stations ----
    # Interpretation:
    #   span_L   : total segment length from the beam end (x=0) to the joint center (middle support).
    #   end_off  : distance from the beam end to the end support (support offset / overhang).
    #
    # Clear span (support-to-support) per side:
    #   L_clear = span_L - end_off
    L_clear = span_L - end_off
    if L_clear <= 0:
        raise ValueError("Invalid geometry: span_L must be greater than end_off.")

    x0 = 0.0
    xL_end = end_off
    xM = span_L
    xR_end = 2.0 * span_L - end_off
    xEnd = 2.0 * span_L

    xJL = xM - gap / 2.0
    xJR = xM + gap / 2.0

    # Plate extent about joint center
    xP0 = xM - Lp / 2.0
    xP1 = xM + Lp / 2.0

    # Load points (centered in the clear spans)
    xLoadL = xL_end + 0.5 * L_clear
    xLoadR = xM + 0.5 * L_clear

    # ---- Build bolt/anchor row specs (x + multiplicity) with auto-trim to plate length ----
    web_rows: List[Tuple[float, int]] = []
    if web_pat:
        for side in (-1.0, +1.0):  # left/right of joint along X
            for i, nmult in enumerate(web_pat):
                nmult = int(nmult)
                if nmult <= 0:
                    continue
                x = (xJR + web_edge + i * web_pitch) if side > 0 else (xJL - web_edge - i * web_pitch)
                if xP0 - 1e-6 <= x <= xP1 + 1e-6:
                    web_rows.append((float(x), nmult))

    top_rows: List[Tuple[float, int]] = []
    if top_pat:
        for side in (-1.0, +1.0):
            for i, nmult in enumerate(top_pat):
                nmult = int(nmult)
                if nmult <= 0:
                    continue
                x = (xJR + top_edge + i * top_pitch) if side > 0 else (xJL - top_edge - i * top_pitch)
                if xP0 - 1e-6 <= x <= xP1 + 1e-6:
                    top_rows.append((float(x), nmult))

    # ---- Mesh x positions for RC beam (include all needed x locations) ----
    def _lin(a, b, n):
        if n <= 1:
            return [a, b]
        return [a + (b - a) * i / (n - 1) for i in range(n)]

    xs: List[float] = []
    xs += _lin(x0, xLoadL, max(3, n_elem // 2))[:-1]
    xs += _lin(xLoadL, xJL, max(3, n_elem // 2))[:-1]
    xs += [xJL, xJR]
    xs += _lin(xJR, xLoadR, max(3, n_elem // 2))[:-1]
    xs += _lin(xLoadR, xEnd, max(3, n_elem // 2))
    xs += [xL_end, xM, xR_end, xP0, xP1, xLoadL, xLoadR, x0, xEnd]
    xs += [x for x,_ in web_rows] + [x for x,_ in top_rows]
    xs = sorted(set([round(x, 6) for x in xs]))
    xs_rc = [x for x in xs if (x <= xJL + 1e-9) or (x >= xJR - 1e-9)]

    # Plate spines x nodes
    xp = sorted(set([round(x, 6) for x in ([xP0, xP1, xM, xJL, xJR] + [x for x,_ in web_rows] + [x for x,_ in top_rows])]))

    # ---- Node tags ----
    tag = 1
    def new_tag():
        nonlocal tag
        t = tag
        tag += 1
        return t

    node_ids: Dict[str, int] = {}

    # ---- Tcl writing ----
    out_lines: List[str] = []
    def w(line=""):
        out_lines.append(line)

    # Track all created node tags (for FeView-friendly recorders)
    node_tags: List[int] = []
    def wn(n: int, x: float, y: float, z: float):
        """Write a 3D node and track its tag for recorders."""
        node_tags.append(n)
        w(f"node {n} {x:.6g} {y:.6g} {z:.6g}")


    w("model BasicBuilder -ndm 3 -ndf 6")
    w("")
    w("# ---- Folders ----")
    w("if {[info exists ::env(RESULTS_DIR)]} {")
    w("    set resultsDir $::env(RESULTS_DIR)")
    w("} else {")
    w("    set resultsDir \"results\"")
    w("}")
    w("file mkdir $resultsDir")
    w("")

    # ---- Nodes: RC centerline ----
    rc_nodes: Dict[float, int] = {}
    for x in xs_rc:
        n = new_tag()
        rc_nodes[round(x,6)] = n
        wn(n, x, 0.0, 0.0)

    # ---- Ensure support nodes exist ----
    # Left support node
    nLS = rc_nodes.get(round(xL_end, 6))
    if nLS is None:
        nLS = new_tag()
        rc_nodes[round(xL_end, 6)] = nLS
        wn(nLS, xL_end, 0.0, 0.0)
        w(f"# NOTE: Created left support node {nLS} at x={xL_end:.6g}")
    
    # Right support node
    nRS = rc_nodes.get(round(xR_end, 6))
    if nRS is None:
        nRS = new_tag()
        rc_nodes[round(xR_end, 6)] = nRS
        wn(nRS, xR_end, 0.0, 0.0)
        w(f"# NOTE: Created right support node {nRS} at x={xR_end:.6g}")
    
    # Middle support node (always inside gap, create epoxy mid node)
    nMS_ep = new_tag()
    wn(nMS_ep, xM, 0.0, 0.0)
    
    # Joint faces
    nJL = rc_nodes.get(round(xJL, 6))
    if nJL is None:
        nJL = new_tag()
        rc_nodes[round(xJL, 6)] = nJL
        wn(nJL, xJL, 0.0, 0.0)
        w(f"# NOTE: Created left joint face node {nJL} at x={xJL:.6g}")
    
    nJR = rc_nodes.get(round(xJR, 6))
    if nJR is None:
        nJR = new_tag()
        rc_nodes[round(xJR, 6)] = nJR
        wn(nJR, xJR, 0.0, 0.0)
        w(f"# NOTE: Created right joint face node {nJR} at x={xJR:.6g}")
    


    # ---- Guarantee load/control nodes BEFORE element generation ----
    # IMPORTANT: We must never create new load/control nodes *after* RC elements are generated,
    # otherwise those nodes will be isolated (not connected to the beam) and deflection/reaction
    # readings become meaningless.
    def _nearest_rc_node(target_x: float, tol_mm: float = 1.0):
        if not rc_nodes:
            return None
        key = round(float(target_x), 6)
        if key in rc_nodes:
            return rc_nodes[key]
        # Nearest existing node (guard against float rounding mismatch)
        best_key = min(rc_nodes.keys(), key=lambda k: abs(k - float(target_x)))
        if abs(best_key - float(target_x)) <= tol_mm:
            return rc_nodes[best_key]
        return None

    # Load nodes (midspan of each span)
    nLoadL = _nearest_rc_node(xLoadL)
    if nLoadL is None:
        nLoadL = new_tag()
        rc_nodes[round(xLoadL, 6)] = nLoadL
        wn(nLoadL, xLoadL, 0.0, 0.0)
        w(f"# NOTE: Forced creation of left load node {nLoadL} at x={xLoadL:.6g} (added to mesh)")

    nLoadR = _nearest_rc_node(xLoadR)
    if nLoadR is None:
        nLoadR = new_tag()
        rc_nodes[round(xLoadR, 6)] = nLoadR
        wn(nLoadR, xLoadR, 0.0, 0.0)
        w(f"# NOTE: Forced creation of right load node {nLoadR} at x={xLoadR:.6g} (added to mesh)")

    # Control node selection (must be an EXISTING beam node)
    _ls = str(load_span).strip().lower()
    _pref = str(control_node_pref).strip().lower()
    if _ls.startswith('r'):
        ctl_x = xLoadR
    elif _ls.startswith('l'):
        ctl_x = xLoadL
    else:
        ctl_x = xLoadL  # default for Both/Auto

    if _pref.startswith('r'):
        ctl_x = xLoadR
    elif _pref.startswith('l'):
        ctl_x = xLoadL

    ctl_node = _nearest_rc_node(ctl_x)
    if ctl_node is None:
        # Fallback: use the active load node (always connected)
        ctl_node = nLoadL if abs(ctl_x - xLoadL) <= abs(ctl_x - xLoadR) else nLoadR
        ctl_x = xLoadL if ctl_node == nLoadL else xLoadR
        w(f"# WARNING: control x not found on mesh; using load node {ctl_node} at x={ctl_x:.6g}")


    node_ids.update({
        "nLS": nLS, 
        "nMS": nMS_ep, 
        "nRS": nRS, 
        "nJL": nJL, 
        "nJR": nJR,
        "xL_end": xL_end,
        "xM": xM,
        "xR_end": xR_end,
    })
    w("")
    w(f"# Support nodes: nLS={nLS} at x={xL_end:.6g}, nMS={nMS_ep} at x={xM:.6g}, nRS={nRS} at x={xR_end:.6g}")
    w("")

    # ---- Constraints (supports) ----
    # Fix pattern (Ux Uy Uz Rx Ry Rz)  -- 1=fixed, 0=free
    # 3D Beam along X axis:
    #   - DOF 1 (Ux): Axial direction
    #   - DOF 2 (Uy): Vertical (gravity direction)
    #   - DOF 3 (Uz): Lateral (out of plane)
    # Roller: allows axial movement (Ux free), prevents vertical and lateral movement (Uy/Uz fixed)
    # Pin: prevents all translations
    w("# Left support: roller in Ux, rigid in Uy/Uz, torsion restrained (Rx)")
    w(f"fix {nLS} 0 1 1 1 0 0")

    # Middle support: either rigid pin (original), or a bearing pad spring in Uy to a fixed ground node.
    # IMPORTANT: if bearing pad is enabled, reactions at the middle support MUST be read from the fixed ground node.
    mid_reac_node = nMS_ep
    if enable_bearing:
        nMS_fixed = nMS_ep + 900000
        e_bear = 900000 + nMS_ep  # unique-ish element tag
        w(f"# Bearing pad enabled at middle support: k_vert = {k_bear:.6g} N/mm (mat 41)")
        w(f"uniaxialMaterial Elastic 41 {k_bear:.6g}")
        w(f"node {nMS_fixed} {xM:.6g} 0.0 0.0  ;# Ground node (coincident with nMS_ep)")
        w(f"fix {nMS_fixed} 1 1 1 1 1 1")
        # Keep Ux and Uz restrained for global stability; release Uy to be carried by the spring; rotations free.
        w(f"fix {nMS_ep} 1 0 1 1 0 0")
        w(f"element zeroLength {e_bear} {nMS_fixed} {nMS_ep} -mat 41 -dir 2")
        mid_reac_node = nMS_fixed
        node_ids.update({"nMS_fixed": nMS_fixed})
    else:
        w("# Middle support: rigid (Ux,Uy,Uz fixed) with torsion restrained (Rx); Ry/Rz free")
        w(f"fix {nMS_ep} 1 1 1 1 0 0")

    # Right support: roller in Ux, rigid in Uy/Uz, torsion restrained (Rx)
    w(f"fix {nRS} 0 1 1 1 0 0")
    w("")
    node_ids.update({"nMS_reac": mid_reac_node})
    # ---- Transformations ----
    # Vector in global coords that lies in local x-z plane (use global Z)
    w("geomTransf Linear 1 0 0 1")
    w("")

    # ---- RC Materials & Sections (Fiber) ----
    # Concrete02 (compression + tension stiffening) + Steel02 for rebar
    # Reference: OpenSees Manual - Concrete02 Material
    # Syntax: uniaxialMaterial Concrete02 $matTag $fpc $epsc0 $fpcu $epsU $lambda $ft $Ets
    # Note: fpc, fpcu are NEGATIVE (compression), but epsc0, epsU are POSITIVE (magnitude)
    # This matches the section naming convention
    w("# Materials")
    w(f"# Concrete02: fc={fc:.1f} MPa, epsc0={epsc0:.4f}, fcu={fcu:.1f} MPa, epscu={epscu:.4f}")
    w(f"# lambda={lambda_c:.2f}, ft={ft:.2f} MPa, Ets={Ets:.1f} MPa")
    w(f"uniaxialMaterial Concrete02 1 {-abs(fc):.6g} {abs(epsc0):.6g} {-abs(fcu):.6g} {abs(epscu):.6g} {lambda_c:.4g} {ft:.6g} {Ets:.6g}")
    w(f"# Steel02: fy={fy:.1f} MPa, Es={Es:.0f} MPa, b={b_steel:.3f}")
    w(f"uniaxialMaterial Steel02 2 {fy:.6g} {Es:.6g} {b_steel:.6g} 18 0.925 0.15")
    w("")

    # Section (rectangular fiber, coarse but stable)
    # Use minimal discretization to avoid convergence issues in large models
    nfY = int(beam.get("nfY", 16))
    nfZ = int(beam.get("nfZ", 16))

    # --- Torsion for 3D fiber section (GJ) ---
    # OpenSees requires torsion for FiberSection3d. Even for a mostly planar loading case,
    # the 3D beam element queries torsion DOF, so we must provide a GJ.
    # We use an elastic torsion based on Ec and a rectangular torsion constant J.
    nu_c = float(mats.get("nu_c", 0.20))
    Gc = Ec / (2.0 * (1.0 + max(nu_c, 1e-6)))

    def _rect_torsion_J(bz: float, hy: float) -> float:
        """Saint-Venant torsion constant J for a solid rectangular section.

        Reference: Roark's Formulas for Stress & Strain, 7th Edition
        Reference: Timoshenko & Goodier, Theory of Elasticity
        Reference: Wikipedia - Torsion constant

        For a rectangle with sides a (longer) and b (shorter):
        J = β × a × b³
        
        Where β is given by the approximate formula (error < 4%):
        β ≈ 1/3 - 0.21×(b/a)×(1 - b⁴/(12a⁴))
        
        Or equivalently:
        J ≈ a×b³×[1/3 - 0.21×(b/a)×(1 - b⁴/(12a⁴))]
        
        Args:
            bz: width in local z-direction (mm)
            hy: depth in local y-direction (mm)
        Returns:
            J: torsion constant (mm⁴)
        """
        # a = longer side, b = shorter side
        a = float(max(abs(bz), abs(hy)))  # longer side
        b_short = float(min(abs(bz), abs(hy)))  # shorter side
        
        if a <= 0.0 or b_short <= 0.0:
            return 1.0
        
        # Roark's approximation for solid rectangle
        # J = a × b³ × β where β = 1/3 - 0.21×(b/a)×(1 - b⁴/(12a⁴))
        ratio = b_short / a  # b/a ≤ 1
        beta = (1.0/3.0) - 0.21 * ratio * (1.0 - (ratio ** 4) / 12.0)
        J = a * (b_short ** 3) * beta
        
        return max(J, 1.0)

    J_rc = _rect_torsion_J(b, h)
    GJ_rc = max(Gc * J_rc, 1.0)
    
    # Reinforcement layout - read from nested structure
    # The config may have: rebar.hogging.top_layers / rebar.sagging.bottom_layers
    # Or simple: rebar.n_top, rebar.dia_top, etc.
    def get_rebar_params(reb_dict, section="hogging"):
        """Extract rebar parameters from nested or flat structure."""
        # Try nested structure first
        sec_data = reb_dict.get(section, {})
        if sec_data:
            top_layers = sec_data.get("top_layers", [])
            bot_layers = sec_data.get("bottom_layers", [])
            
            n_top = sum(layer.get("n", 0) for layer in top_layers) if top_layers else 4
            n_bot = sum(layer.get("n", 0) for layer in bot_layers) if bot_layers else 4
            dia_top = top_layers[0].get("dia", 20.0) if top_layers else 20.0
            dia_bot = bot_layers[0].get("dia", 20.0) if bot_layers else 20.0
        else:
            # Try flat structure
            n_top = int(reb_dict.get("n_top", 4))
            n_bot = int(reb_dict.get("n_bot", 4))
            dia_top = float(reb_dict.get("dia_top", 20.0))
            dia_bot = float(reb_dict.get("dia_bot", 20.0))
        
        return n_top, n_bot, dia_top, dia_bot
    
    # Use hogging section for the joint region (negative moment)
    n_bars_top_hog, n_bars_bot_hog, dia_top_hog, dia_bot_hog = get_rebar_params(reb, "hogging")
    # Use sagging section for midspan (positive moment)
    n_bars_top_sag, n_bars_bot_sag, dia_top_sag, dia_bot_sag = get_rebar_params(reb, "sagging")
    
    # If sagging not defined separately, use same as hogging but swapped
    if n_bars_top_sag == 0 and n_bars_bot_sag == 0:
        n_bars_top_sag = n_bars_bot_hog
        n_bars_bot_sag = n_bars_top_hog
        dia_top_sag = dia_bot_hog
        dia_bot_sag = dia_top_hog
    
    # Hogging section areas
    As_top_hog = math.pi * (dia_top_hog**2) / 4.0
    As_bot_hog = math.pi * (dia_bot_hog**2) / 4.0
    
    # Sagging section areas
    As_top_sag = math.pi * (dia_top_sag**2) / 4.0
    As_bot_sag = math.pi * (dia_bot_sag**2) / 4.0
    
    # Bar positions for hogging
    y_top_hog = h/2.0 - cover - dia_top_hog/2.0
    y_bot_hog = -h/2.0 + cover + dia_bot_hog/2.0
    z_start_hog = -b/2.0 + cover + max(dia_top_hog, dia_bot_hog)/2.0
    z_end_hog = b/2.0 - cover - max(dia_top_hog, dia_bot_hog)/2.0
    
    # Bar positions for sagging
    y_top_sag = h/2.0 - cover - dia_top_sag/2.0
    y_bot_sag = -h/2.0 + cover + dia_bot_sag/2.0
    z_start_sag = -b/2.0 + cover + max(dia_top_sag, dia_bot_sag)/2.0
    z_end_sag = b/2.0 - cover - max(dia_top_sag, dia_bot_sag)/2.0
    
    # ---- HOGGING SECTION (Section 10/11) ----
    w("# Fiber Section (RC) - HOGGING (negative moment region)")
    w("# Reference: OpenSees Manual - Fiber Section for 3D beam elements")
    w(f"# Top bars: {n_bars_top_hog} x dia {dia_top_hog} mm, Bot bars: {n_bars_bot_hog} x dia {dia_bot_hog} mm")
    w(f"# GJ_rc = {GJ_rc:.6g} (for torsion)")
    w(f"section Fiber 10 -GJ {GJ_rc:.6g} {{")
    w(f"  # Concrete patch: numSubdivY={nfY}, numSubdivZ={nfZ}")
    w(f"  patch rect 1 {nfY} {nfZ} {-h/2:.6g} {-b/2:.6g} {h/2:.6g} {b/2:.6g}")
    w("")
    w("  # Top reinforcement layer (tension in hogging)")
    if n_bars_top_hog > 0:
        w(f"  layer straight 2 {n_bars_top_hog} {As_top_hog:.6g} {y_top_hog:.6g} {z_start_hog:.6g} {y_top_hog:.6g} {z_end_hog:.6g}")
    w("  # Bottom reinforcement layer (compression in hogging)")
    if n_bars_bot_hog > 0:
        w(f"  layer straight 2 {n_bars_bot_hog} {As_bot_hog:.6g} {y_bot_hog:.6g} {z_start_hog:.6g} {y_bot_hog:.6g} {z_end_hog:.6g}")
    w("}")
    w("")

    # Add torsion (T) to hogging section
    tors_mat = 901
    w(f"uniaxialMaterial Elastic {tors_mat} {GJ_rc:.6g}")
    w(f"section Aggregator 11 {tors_mat} T -section 10")
    w("")
    
    # ---- SAGGING SECTION (Section 20/21) ----
    w("# Fiber Section (RC) - SAGGING (positive moment region)")
    w(f"# Top bars: {n_bars_top_sag} x dia {dia_top_sag} mm, Bot bars: {n_bars_bot_sag} x dia {dia_bot_sag} mm")
    w(f"section Fiber 20 -GJ {GJ_rc:.6g} {{")
    w(f"  patch rect 1 {nfY} {nfZ} {-h/2:.6g} {-b/2:.6g} {h/2:.6g} {b/2:.6g}")
    w("")
    w("  # Top reinforcement layer (compression in sagging)")
    if n_bars_top_sag > 0:
        w(f"  layer straight 2 {n_bars_top_sag} {As_top_sag:.6g} {y_top_sag:.6g} {z_start_sag:.6g} {y_top_sag:.6g} {z_end_sag:.6g}")
    w("  # Bottom reinforcement layer (tension in sagging)")
    if n_bars_bot_sag > 0:
        w(f"  layer straight 2 {n_bars_bot_sag} {As_bot_sag:.6g} {y_bot_sag:.6g} {z_start_sag:.6g} {y_bot_sag:.6g} {z_end_sag:.6g}")
    w("}")
    w("")
    w(f"section Aggregator 21 {tors_mat} T -section 20")
    w("")

    # Beam integrations
    # Integration 1 = Hogging section (11)
    # Integration 2 = Sagging section (21)
    w("beamIntegration Lobatto 1 11 5  ;# Hogging")
    w("beamIntegration Lobatto 2 21 5  ;# Sagging")
    w("")

    # ---- RC Elements (skip epoxy region) ----
    # Use hogging section (1) near joint, sagging section (2) elsewhere
    w("# RC span elements (forceBeamColumn)")
    w("# Elements use hogging section near joint, sagging at midspan")
    ele = 1000
    rc_xs = sorted(rc_nodes.keys())
    
    # Define hogging zone: within hog_zone_len from joint faces
    hog_zone_len = float(ana.get("hog_zone_len", L_clear * 0.15))  # default 15% of clear span
    
    # Store element info for M-phi recorders
    rc_element_info: List[Dict] = []  # list of {ele_tag, xa, xb, xc, is_hogging}
    
    # Midspan positions for sagging element selection
    xMidL = (xL_end + xJL) / 2.0
    xMidR = (xJR + xR_end) / 2.0
    
    # Track elements for M-phi recorders
    hog_ele_L = None
    hog_ele_R = None
    sag_ele_L = None
    sag_ele_R = None
    sag_ele_L_xc = 1e9
    sag_ele_R_xc = 1e9
    
    for xa, xb in zip(rc_xs[:-1], rc_xs[1:]):
        a = float(xa); bxx = float(xb)
        # skip inside epoxy gap
        if (a >= xJL - 1e-9) and (bxx <= xJR + 1e-9):
            continue
        if (a < xJL - 1e-9 and bxx > xJL + 1e-9 and bxx < xJR - 1e-9):
            bxx = xJL
        if (a > xJL + 1e-9 and a < xJR - 1e-9 and bxx > xJR + 1e-9):
            a = xJR
        na = rc_nodes.get(round(a,6))
        nb = rc_nodes.get(round(bxx,6))
        if na is None or nb is None or na == nb:
            continue
        
        # Determine section type based on location
        xc = (a + bxx) / 2.0  # element center
        # Hogging zone: near joint faces (negative moment)
        is_hogging = (abs(xc - xJL) < hog_zone_len) or (abs(xc - xJR) < hog_zone_len)
        integ = 1 if is_hogging else 2  # 1=hogging, 2=sagging
        
        # element forceBeamColumn $eleTag $iNode $jNode $transfTag $beamIntegrTag
        w(f"element forceBeamColumn {ele} {na} {nb} 1 {integ}")
        
        # Store for M-phi recorder selection
        rc_element_info.append({
            "ele_tag": ele,
            "xa": a,
            "xb": bxx,
            "xc": xc,
            "is_hogging": is_hogging,
            "na": na,
            "nb": nb,
        })
        
        # Select elements for M-phi recorders
        # Hogging: element at joint face
        if is_hogging:
            if xc < xM and hog_ele_L is None:
                hog_ele_L = ele  # left span hogging
            elif xc >= xM and hog_ele_R is None:
                hog_ele_R = ele  # right span hogging
        else:
            # Sagging: element closest to midspan
            if xc < xM:  # left span
                if abs(xc - xMidL) < abs(sag_ele_L_xc - xMidL):
                    sag_ele_L = ele
                    sag_ele_L_xc = xc
            else:  # right span
                if abs(xc - xMidR) < abs(sag_ele_R_xc - xMidR):
                    sag_ele_R = ele
                    sag_ele_R_xc = xc
        
        ele += 1
    
    w("")
    w(f"# M-phi elements: hog_L={hog_ele_L}, hog_R={hog_ele_R}, sag_L={sag_ele_L}, sag_R={sag_ele_R}")
    w("")

    # ---- Epoxy elements across the gap ----
    w("# Epoxy layer elements (elasticBeamColumn 3D)")
    # Equivalent properties (factor scales stiffness)
    A_ep = max(b * h * epoxy_factor, 1.0)
    Iz_ep = max(b * (h ** 3) / 12.0 * epoxy_factor, 1.0)  # about Z (vertical bending)
    Iy_ep = max(h * (b ** 3) / 12.0 * epoxy_factor, 1.0)  # about Y
    G_ep = max(E_ep / (2.0 * (1.0 + max(nu_ep, 1e-6))), 1.0)
    # Simple torsion constant (rectangle approx)
    J_ep = max(0.1 * b * h * (b*b + h*h) / 12.0 * epoxy_factor, 1.0)

    # Ensure joint face nodes exist
    if nJL is None or nJR is None:
        raise RuntimeError("3D builder: joint face nodes not found (check xJL/xJR grid).")

    w(f"element elasticBeamColumn {ele} {nJL} {nMS_ep} {A_ep:.6g} {E_ep:.6g} {G_ep:.6g} {J_ep:.6g} {Iy_ep:.6g} {Iz_ep:.6g} 1")
    ele += 1
    w(f"element elasticBeamColumn {ele} {nMS_ep} {nJR} {A_ep:.6g} {E_ep:.6g} {G_ep:.6g} {J_ep:.6g} {Iy_ep:.6g} {Iz_ep:.6g} 1")
    ele += 1
    w("")

    # ---- Plate spines (Top + Side) ----
    w("# Plate spines (elasticBeamColumn 3D)")
    # Top spine at y=+h/2, z=0
    yTop = +h / 2.0
    # Side spines at z=±b/2, y=0
    zL = -b / 2.0
    zR = +b / 2.0

    plate_top_nodes: Dict[float,int] = {}
    plate_L_nodes: Dict[float,int] = {}
    plate_R_nodes: Dict[float,int] = {}

    for x in xp:
        nt = new_tag(); nl = new_tag(); nr = new_tag()
        plate_top_nodes[round(x,6)] = nt
        plate_L_nodes[round(x,6)] = nl
        plate_R_nodes[round(x,6)] = nr
        wn(nt, x, yTop, 0.0)
        wn(nl, x, 0.0, zL)
        wn(nr, x, 0.0, zR)

        # Rigid links to form U shape at that x
        w(f"rigidLink beam {nt} {nl}")
        w(f"rigidLink beam {nt} {nr}")

    # Plate elastic properties (simple)
    A_top = max(bp * t_top, 1.0)
    Iz_top = max(bp * (t_top**3) / 12.0, 1.0)
    Iy_top = max(t_top * (bp**3) / 12.0, 1.0)
    Gs = max(Es_plate / (2.0 * (1.0 + 0.30)), 1.0)
    J_top = max(0.1 * bp * t_top * (bp*bp + t_top*t_top) / 12.0, 1.0)

    # Side spines (approx using full depth)
    A_side = max(h * t_side, 1.0)
    Iz_side = max(t_side * (h**3) / 12.0, 1.0)
    Iy_side = max(h * (t_side**3) / 12.0, 1.0)
    J_side = max(0.1 * h * t_side * (h*h + t_side*t_side) / 12.0, 1.0)

    # Build elements along xp for top spine only (sides move with rigidLink from top, so optional).
    ele_plate = 20000
    xs_p = sorted(plate_top_nodes.keys())
    for xa, xb in zip(xs_p[:-1], xs_p[1:]):
        na = plate_top_nodes[xa]; nb = plate_top_nodes[xb]
        w(f"element elasticBeamColumn {ele_plate} {na} {nb} {A_top:.6g} {Es_plate:.6g} {Gs:.6g} {J_top:.6g} {Iy_top:.6g} {Iz_top:.6g} 1")
        ele_plate += 1
    w("")

    # ---- Concrete surface tie nodes + springs / anchors ----
    w("# Concrete surface nodes + fasteners")
    # Helper: get RC node at x or nearest face for points inside the gap
    def rc_ref_node_for_x(x: float) -> int:
        if x < xJL - 1e-6:
            return rc_nodes[round(x,6)]
        if x > xJR + 1e-6:
            return rc_nodes[round(x,6)]
        # inside gap: attach to nearest face
        return rc_nodes[round(xJL if x < xM else xJR, 6)]

    # Materials for web fasteners (force-deformation stiffness + yield)
    # Use k = G*A/L, and Vy = 0.6*fy*Ab (simple shear yield surrogate).
    G_bolt = max(Es_bolt / (2.0 * (1.0 + 0.30)), 1.0)
    Ab_web = (math.pi*(d_web**2)/4.0)
    L_web = max(d_web, 1.0)
    k_web = max(G_bolt * Ab_web / L_web, 1.0)  # N/mm
    Vy_web = max(0.60 * fy_bolt * Ab_web, 1.0)  # N
    # Optional efficiency factors (useful for inverse analysis / fitting to tests)
    bolt_k_global = float((conn.get("bolt_stiffness_factor", 1.0) if isinstance(conn, dict) else 1.0) or 1.0)
    bolt_s_global = float((conn.get("bolt_strength_factor", 1.0) if isinstance(conn, dict) else 1.0) or 1.0)

    web_k_fac = float(((conn.get("web_bolts", {}) or {}).get("stiffness_factor", bolt_k_global)) or bolt_k_global)
    top_k_fac = float(((conn.get("top_bolts", {}) or {}).get("stiffness_factor", bolt_k_global)) or bolt_k_global)
    web_s_fac = float(((conn.get("web_bolts", {}) or {}).get("strength_factor", bolt_s_global)) or bolt_s_global)
    top_s_fac = float(((conn.get("top_bolts", {}) or {}).get("strength_factor", bolt_s_global)) or bolt_s_global)

    web_k_fac = max(0.0, web_k_fac)
    top_k_fac = max(0.0, top_k_fac)
    web_s_fac = max(0.0, web_s_fac)
    top_s_fac = max(0.0, top_s_fac)

    k_web *= web_k_fac
    Vy_web *= web_s_fac

    fy_bolt_top_eff = fy_bolt * top_s_fac
    Es_bolt_top_eff = max(1.0, Es_bolt * top_k_fac)

    mat_webx = 5001
    mat_weby = 5002
    mat_webz = 5003
    w(f"uniaxialMaterial ElasticPP {mat_webx} {k_web:.6g} {Vy_web:.6g}")
    w(f"uniaxialMaterial ElasticPP {mat_weby} {k_web:.6g} {Vy_web:.6g}")
    w(f"uniaxialMaterial ElasticPP {mat_webz} {k_web:.6g} {Vy_web:.6g}")

    # Top anchors: hybrid zeroLength springs (shear in X/Z + axial in Y) between plate and embedded concrete.
    anchor_A = math.pi * (d_anchor**2) / 4.0

    # Keep ids for key result points (already guaranteed earlier)
    w(f"# Control node: {ctl_node} at x={ctl_x:.6g}")
    w(f"# Load nodes: nLoadL={nLoadL} at x={xLoadL:.6g}, nLoadR={nLoadR} at x={xLoadR:.6g}")
    w("")

    node_ids.update({"nLoadL": nLoadL, "nLoadR": nLoadR, "ctl_node": ctl_node})

    # ---- Optional: Guided loading (lock translations at load/control points) ----
    # Purpose: prevent unintended axial drift / span overlap in X during displacement-controlled loading,
    # and mimic a guided actuator/head that does not allow horizontal movement at the loading point.
    # 3D DOFs: (Ux Uy Uz Rx Ry Rz). We lock Ux and Uz and allow Uy only (rotations remain free).
    if guided_loading:
        w("# Guided loading: lock Ux and Uz at active load point(s) and at control node; allow Uy only.")
        guided_nodes = set()
        if load_span in ("Left", "Both"):
            guided_nodes.add(nLoadL)
        if load_span in ("Right", "Both"):
            guided_nodes.add(nLoadR)
        guided_nodes.add(ctl_node)
        for nn in sorted(guided_nodes):
            # lock Ux and Uz permanently (translations only); Uy free; rotations free
            w(f"fix {nn} 1 0 1 0 0 0")
        w("")

    # Generate web bolts
    e_fast = 30000
    for x, nmult in web_rows:
        # y positions symmetric around 0
        y_offs = symmetric_offsets(nmult, gage_y)
        y_vals = [0.0 + dy for dy in y_offs]
        y_vals = trim_symmetric_about_center(y_vals, 0.0, y_min_bolt, y_max_bolt)
        if not y_vals:
            continue

        for yb in y_vals:
            for z_plate in (zL, zR):
                # Plate bolt node (already part of U rigid assembly? no, create local node and rigidLink to side spine at same x)
                # Use the side spine node at that x as master:
                master = plate_L_nodes.get(round(x,6)) if z_plate < 0 else plate_R_nodes.get(round(x,6))
                if master is None:
                    continue
                nP = new_tag()
                wn(nP, x, yb, z_plate)
                w(f"rigidLink beam {master} {nP}")

                # Concrete surface node at same coordinate, tied to RC centerline
                nC = new_tag()
                wn(nC, x, yb, z_plate)
                nRC = rc_ref_node_for_x(x)
                w(f"rigidLink beam {nRC} {nC}")

                # Shear spring between plate and concrete (X slip + Y slip + Z slip for stability)
                w(f"element zeroLength {e_fast} {nP} {nC} -mat {mat_webx} {mat_weby} {mat_webz} -dir 1 2 3")
                e_fast += 1

    # Generate top anchors (hybrid shear + tension springs)
    # Model: zeroLength element between plate node and embedded concrete node.
    # dir 1 (X): shear slip, dir 2 (Y): axial/tension, dir 3 (Z): shear slip.
    top_anc = (conn.get("top_anchors", {}) or {}) if isinstance(conn, dict) else {}
    shear_factor = float(top_anc.get("shear_factor", (conn.get("k_stud_factor", 1.0) if isinstance(conn, dict) else 1.0)) or 1.0)
    shear_k0 = float(top_anc.get("shear_k0", 15000.0) or 15000.0)   # N/mm
    shear_vy0 = float(top_anc.get("shear_vy0", 50000.0) or 50000.0) # N

    # Apply factor to both stiffness and strength (factor=0 disables shear action)
    k_shear = shear_k0 * max(0.0, shear_factor)
    Vy_shear = shear_vy0 * max(0.0, shear_factor)

    # Axial (tension) spring properties derived from anchor steel.
    # Use k = E*A/L and Fy = fy*A.
    L_anchor = max(float(embed), 1.0e-6)  # mm
    k_tens = (Es_bolt_top_eff * anchor_A) / L_anchor  # N/mm
    Fy_tens = (fy_bolt_top_eff * anchor_A)           # N

    # Ensure non-zero values for numerical stability (near-zero acts as "disabled")
    def _nz(x: float, eps: float = 1.0e-6) -> float:
        try:
            xx = float(x)
        except Exception:
            return eps
        return xx if xx > eps else eps

    mat_top_shear_x = 6101
    mat_top_tens = 6102
    mat_top_shear_z = 6103
    w(f"uniaxialMaterial ElasticPP {mat_top_shear_x} {_nz(k_shear):.6g} {_nz(Vy_shear):.6g}")
    w(f"uniaxialMaterial ElasticPP {mat_top_shear_z} {_nz(k_shear):.6g} {_nz(Vy_shear):.6g}")
    w(f"uniaxialMaterial ElasticPP {mat_top_tens} {_nz(k_tens):.6g} {_nz(Fy_tens):.6g}")

    for x, nmult in top_rows:
        z_offs = symmetric_offsets(nmult, gage_z)
        z_vals = [0.0 + dz for dz in z_offs]
        z_vals = trim_symmetric_about_center(z_vals, 0.0, z_min_anchor, z_max_anchor)
        if not z_vals:
            continue

        # master top spine node at this x
        master = plate_top_nodes.get(round(x,6))
        if master is None:
            continue

        for zA in z_vals:
            # Plate node at top surface
            nP = new_tag()
            wn(nP, x, yTop, zA)
            w(f"rigidLink beam {master} {nP}")

            # Embedded concrete node at y=+h/2-embed, tied to RC
            nE = new_tag()
            yE = yTop - embed
            wn(nE, x, yE, zA)
            nRC = rc_ref_node_for_x(x)
            w(f"rigidLink beam {nRC} {nE}")

            # Hybrid connector: shear (X,Z) + axial (Y)
            w(f"element zeroLength {e_fast} {nP} {nE} -mat {mat_top_shear_x} {mat_top_tens} {mat_top_shear_z} -dir 1 2 3")
            e_fast += 1
    w("")

    # ---- Loads ----
    # Reference load magnitude (for post-processing)
    w("timeSeries Linear 1")
    w("pattern Plain 1 1 {")
    if load_span in ("Left", "Both"):
        n = rc_nodes.get(round(xLoadL,6))
        if n is not None:
            w(f"  load {n} 0.0 -1.0 0.0  0.0 0.0 0.0")
    if load_span in ("Right", "Both"):
        n = rc_nodes.get(round(xLoadR,6))
        if n is not None:
            w(f"  load {n} 0.0 -1.0 0.0  0.0 0.0 0.0")
    w("}")
    w("")

    # ---- Analysis setup ----
    # Reference: OpenSees documentation and best practices for post-peak analysis
    w("constraints Transformation")
    w("numberer RCM")
    w("system UmfPack")
    w("")
    w("# Define convergence test - relaxed tolerance for post-peak")
    w("test NormDispIncr 1.0e-6 50 0")
    w("")
    w("# Initial algorithm")
    w("algorithm Newton")
    w("integrator LoadControl 0.0")
    w("analysis Static")
    w("")
    w("# ---- Adaptive convergence procedure ----")
    w("# Procedure to try multiple algorithms if Newton fails")
    w("proc tryAnalysis {dU_try} {")
    w("    set ok 0")
    w("    # Try Newton first")
    w("    algorithm Newton")
    w("    set ok [analyze 1]")
    w("    if {$ok != 0} {")
    w("        # Try Newton with Initial Stiffness")
    w("        algorithm Newton -initial")
    w("        set ok [analyze 1]")
    w("    }")
    w("    if {$ok != 0} {")
    w("        # Try Modified Newton")
    w("        algorithm ModifiedNewton")
    w("        set ok [analyze 1]")
    w("    }")
    w("    if {$ok != 0} {")
    w("        # Try Newton with Line Search")
    w("        algorithm NewtonLineSearch 0.8")
    w("        set ok [analyze 1]")
    w("    }")
    w("    if {$ok != 0} {")
    w("        # Try Broyden")
    w("        algorithm Broyden 8")
    w("        set ok [analyze 1]")
    w("    }")
    w("    if {$ok != 0} {")
    w("        # Try BFGS")
    w("        algorithm BFGS")
    w("        set ok [analyze 1]")
    w("    }")
    w("    if {$ok != 0} {")
    w("        # Last resort: reduce step size")
    w("        algorithm Newton")
    w("        test NormDispIncr 1.0e-5 100 0")
    w("        set ok [analyze 1]")
    w("        test NormDispIncr 1.0e-6 50 0")
    w("    }")
    w("    # Restore Newton for next step")
    w("    algorithm Newton")
    w("    return $ok")
    w("}")
    w("")

    # ---- Standard recorders (FeView-friendly) ----
    # Record all node DOFs (disp=translations+rotations) and support reactions.
    w(f"set allNodes {{{' '.join(map(str, node_tags))}}}")
    support_nodes = [n for n in [nLS, nMS_ep, nRS] if n is not None]
    w(f"set supportNodes {{{' '.join(map(str, support_nodes))}}}")
    w('recorder Node -file "$resultsDir/Node_displacements.out" -time -node {*}$allNodes -dof 1 2 3 disp')
    w('recorder Node -file "$resultsDir/Node_rotations.out" -time -node {*}$allNodes -dof 4 5 6 disp')
    w('recorder Node -file "$resultsDir/Node_forceReactions.out" -time -node {*}$supportNodes -dof 1 2 3 reaction')
    w('recorder Node -file "$resultsDir/Node_momentReactions.out" -time -node {*}$supportNodes -dof 4 5 6 reaction')
    w("")
    
    
    # ---- Visualization export (full-field) ----
    # Optional: export all node coordinates + time history of (Ux, Uy, Uz) for post-processing.
    viz_cfg = (params.get("analysis", {}) or {}).get("viz_export", {}) if isinstance(params.get("analysis", {}), dict) else {}
    viz_enabled = bool(viz_cfg.get("enabled", False))
    viz_dt = float(viz_cfg.get("dt", 0.0) or 0.0)
    if viz_enabled:
        node_max = tag - 1  # last allocated node tag (node tags are sequential from 1)
        w("")
        w("# ---- VISUALIZATION EXPORT ----")
        w(f"set nodeMax {node_max}")
        # Node coordinates (original / undeformed)
        w('set nodeFile [open "$resultsDir/NODE_COORDS.out" w]')
        w('foreach n [lsort -integer [getNodeTags]] {')
        w('    set c [nodeCoord $n]')
        w('    puts $nodeFile "$n [lindex $c 0] [lindex $c 1] [lindex $c 2]"')
        w('}')
        w('close $nodeFile')
        w("")
        # Full-field displacements (time, then Dx Dy Dz for each node in ascending tag order)
        if viz_dt > 0.0:
            w(f'recorder Node -file "$resultsDir/GLOBAL_DISP.out" -time -dT {viz_dt:.6g} -nodeRange 1 $nodeMax -dof 1 2 3 disp')
        else:
            w('recorder Node -file "$resultsDir/GLOBAL_DISP.out" -time -nodeRange 1 $nodeMax -dof 1 2 3 disp')
        w("# ---- END VISUALIZATION EXPORT ----")
        w("")
# ---- Element recorders for M-phi curves ----
    # Use elements selected during element creation
    # Record section force/deformation at integration point 3 (middle of element)
    ip = 3
    w(f"# M-phi recorder elements: hog_L={hog_ele_L}, hog_R={hog_ele_R}, sag_L={sag_ele_L}, sag_R={sag_ele_R}")
    if hog_ele_L:
        w(f'recorder Element -file "$resultsDir/mphi_hog_L_def.out" -time -ele {hog_ele_L} section {ip} deformation')
        w(f'recorder Element -file "$resultsDir/mphi_hog_L_force.out" -time -ele {hog_ele_L} section {ip} force')
    if hog_ele_R:
        w(f'recorder Element -file "$resultsDir/mphi_hog_R_def.out" -time -ele {hog_ele_R} section {ip} deformation')
        w(f'recorder Element -file "$resultsDir/mphi_hog_R_force.out" -time -ele {hog_ele_R} section {ip} force')
    if sag_ele_L:
        w(f'recorder Element -file "$resultsDir/mphi_sag_L_def.out" -time -ele {sag_ele_L} section {ip} deformation')
        w(f'recorder Element -file "$resultsDir/mphi_sag_L_force.out" -time -ele {sag_ele_L} section {ip} force')
    if sag_ele_R:
        w(f'recorder Element -file "$resultsDir/mphi_sag_R_def.out" -time -ele {sag_ele_R} section {ip} deformation')
        w(f'recorder Element -file "$resultsDir/mphi_sag_R_force.out" -time -ele {sag_ele_R} section {ip} force')
    w("")

    # ---- Output files (compatible names) ----
    w('set fhDispL [open "$resultsDir/disp_L.out" w]')
    w('set fhDispR [open "$resultsDir/disp_R.out" w]')
    w('set fhCurveDisp [open "$resultsDir/curve_disp.out" w]')
    w('set fhCurveLoad [open "$resultsDir/curve_load.out" w]')
    w('puts $fhDispL "# lam disp_y(mm) (down=-)"')
    w('puts $fhDispR "# lam disp_y(mm) (down=-)"')
    w('puts $fhCurveDisp "# lam disp_y(mm) (down=-) (Both=avg of midspans)"')
    w('puts $fhCurveLoad "# lam R_Ly(N) R_My(N) R_Ry(N) uLoadLx(mm) uLoadRx(mm) uLoadLz(mm) uLoadRz(mm)"')
    w("")

    # ---- Displacement control loop with adaptive stepping ----
    w(f"set controlNode {ctl_node}")
    w("set controlDOF 2")
    w(f"set dU_init {dU:.6g}")
    w("set dU_curr $dU_init")
    w("set dU_min [expr $dU_init/16.0]")
    w("set ok 0")
    w("set totalDisp 0.0")
    w(f"set targetDisp {abs(target_disp):.6g}")
    w("set failCount 0")
    w("set maxFail 5")
    w("")
    w(f"for {{set i 1}} {{$i <= {max_steps}}} {{incr i}} {{")
    w("  # Check if target displacement reached")
    w("  if {abs($totalDisp) >= $targetDisp} {")
    w('    puts "Target displacement reached at step $i"')
    w("    break")
    w("  }")
    w("")
    w("  integrator DisplacementControl $controlNode $controlDOF [expr -$dU_curr]")
    w("")
    w("  # Try analysis with adaptive algorithms")
    w("  set ok [tryAnalysis $dU_curr]")
    w("")
    w("  if {$ok != 0} {")
    w("    # Reduce step size and retry")
    w("    set dU_curr [expr $dU_curr/2.0]")
    w("    incr failCount")
    w('    puts "Step $i: Failed - reducing step to $dU_curr"')
    w("    if {$dU_curr < $dU_min || $failCount > $maxFail} {")
    w('      puts "Step $i: Cannot converge - stopping analysis"')
    w("      break")
    w("    }")
    w("    continue")
    w("  }")
    w("")
    w("  # Success - update total displacement")
    w("  set totalDisp [expr $totalDisp + $dU_curr]")
    w("")
    w("  # Try to increase step size if converging well")
    w("  if {$dU_curr < $dU_init && $failCount == 0} {")
    w("    set dU_curr [expr min($dU_curr*1.5, $dU_init)]")
    w("  }")
    w("  set failCount 0")
    w("")
    w("  # Record results")
    w("  reactions")
    w("  # Ensure reactions are updated (important with MP constraints)")
    w("  reactions")
    w("  set lam [getTime]")
    w(f"  set dL [nodeDisp {nLoadL} 2]")
    w(f"  set dR [nodeDisp {nLoadR} 2]")
    # Use a consistent deflection measure for curve_disp:
    # - If load_span == Both: average of left/right midspan deflections
    # - Otherwise: use the selected control node deflection
    if load_span.lower().startswith('b'):
        w(f"  set dC_L [nodeDisp {nLoadL} 2]")
        w(f"  set dC_R [nodeDisp {nLoadR} 2]")
        w("  set dC [expr 0.5*($dC_L + $dC_R)]")
    else:
        w("  set dC [nodeDisp $controlNode 2]")
    w("  set dC_mm [expr {$dC}]")
    w("  # reactions at supports (vertical Y = DOF 2)")
    w(f"  set RL [nodeReaction {nLS} 2]")
    w(f"  set RM [nodeReaction {mid_reac_node} 2]")
    w(f"  set RR [nodeReaction {nRS} 2]")
    w('  puts $fhDispL "$lam $dL"')
    w('  puts $fhDispR "$lam $dR"')
    w('  puts $fhCurveDisp "$lam $dC_mm"')
    w(f"  set uLoadLx [nodeDisp {nLoadL} 1]")
    w(f"  set uLoadRx [nodeDisp {nLoadR} 1]")
    w(f"  set uLoadLz [nodeDisp {nLoadL} 3]")
    w(f"  set uLoadRz [nodeDisp {nLoadR} 3]")
    w('  puts $fhCurveLoad "$lam $RL $RM $RR $uLoadLx $uLoadRx $uLoadLz $uLoadRz"')
    w('  puts "Step $i: disp=$dC_mm, Load=$lam"')
    w("}")
    w("")
    w("close $fhDispL")
    w("close $fhDispR")
    w("close $fhCurveDisp")
    w("close $fhCurveLoad")
    w('puts "Analysis completed"')
    w("")
    # ---- Write RC section zoning map (for verification) ----
    try:
        map_path = tcl_path.parent / "rc_section_map.out"
        with open(map_path, "w", encoding="utf-8") as fh:
            fh.write("# RC section map (3D)\n")
            fh.write("# eleTag, xa, xb, xc, integ (1=hogging,2=sagging)\n")
            for info in rc_element_info:
                fh.write(
                    f"{int(info.get('ele_tag'))} "
                    f"{float(info.get('xa')):.6g} {float(info.get('xb')):.6g} {float(info.get('xc')):.6g} "
                    f"{1 if bool(info.get('is_hogging')) else 2}\n"
                )
    except Exception:
        pass


    # Write file
    tcl_path.write_text("\n".join(out_lines), encoding="utf-8")

    return {
        "node_ids": node_ids,
        "x": {"xJL": xJL, "xJR": xJR, "xM": xM, "xLoadL": xLoadL, "xLoadR": xLoadR, "xP0": xP0, "xP1": xP1},
        "mode": "3D",
    }

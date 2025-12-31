# -*- coding: utf-8 -*-
"""
AI-based inverse analysis (parameter calibration) for BridgeJointSuite.

This module uses Optuna to calibrate model parameters against experimental
load–deflection data (CSV). It repeatedly runs OpenSees through the existing
runner and minimizes the curve error (RMSE) between simulation and experiment.

Dependencies (install once):
    pip install optuna pandas scipy
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple, Any, List
import copy
import os
import shutil

# Heavy dependencies are imported lazily inside methods to keep the GUI usable
# even if Optuna/Pandas/Scipy are not installed yet.

from opensees.runner import run_opensees_case


@dataclass
class ParamSpec:
    """A single parameter search specification.

    Attributes:
        path: Dot-separated parameter path (or a logical name for special kinds).
        low/high: Search bounds.
        log: Use log-uniform sampling for floats (Optuna suggest_float(..., log=True)).
        kind:
            - "float": Continuous float parameter written to `path`.
            - "int": Integer parameter written to `path`.
            - "web_bolt_rows": Integer parameter controlling the number of web-bolt rows.
              It rebuilds `connection.web_bolts.pattern` as a constant-multiplicity list.
    """
    path: str
    low: float
    high: float
    log: bool = False
    kind: str = "float"

class InverseAnalyzer:
    """
    Runs inverse analysis (calibration) by minimizing RMSE between experimental
    and simulated P-δ curves.

    - base_params: a params dict produced by the GUI (_collect_params()).
    - experimental_csv_path: CSV with displacement (mm) in column 1 and load (kN) in column 2.
    - param_specs: list of ParamSpec (dot-path into base_params).
    - exe_path: optional OpenSees executable path.
    - results_root: root folder to place temporary trial results.
    - log_cb: optional callback for logging (string -> None).
    """

    def __init__(
        self,
        base_params: Dict[str, Any],
        experimental_csv_path: str,
        param_specs: List[ParamSpec],
        exe_path: Optional[str] = None,
        results_root: str = "temp_calib",
        log_cb: Optional[Callable[[str], None]] = None,
        clean_results: bool = True,
        seed: Optional[int] = None,
    ) -> None:
        self.base_params = copy.deepcopy(base_params)
        self.experimental_csv_path = str(experimental_csv_path)
        self.param_specs = list(param_specs)

        # Infer a default bolt multiplicity (bolts per longitudinal row) from the base pattern.
        # This is used if an optimization variable changes the number of bolt rows.
        self._default_web_bolt_mult = 2
        try:
            base_pat = (((self.base_params.get("connection") or {}).get("web_bolts") or {}).get("pattern") or [])
            for v in base_pat:
                iv = int(v)
                if iv > 0:
                    self._default_web_bolt_mult = iv
                    break
        except Exception:
            pass
        self.exe_path = exe_path
        self.results_root = str(results_root)
        self.log_cb = log_cb
        self.clean_results = bool(clean_results)
        self.seed = seed

        self._exp_disp = None
        self._exp_load = None
        self._exp_interp = None
        self._max_exp_disp = None

        self._load_experimental_curve()

    def _log(self, msg: str) -> None:
        if self.log_cb:
            self.log_cb(msg)

    def _load_experimental_curve(self) -> None:
        try:
            import pandas as pd
            import numpy as np
            from scipy.interpolate import interp1d
        except Exception as e:
            raise RuntimeError(
                "Missing dependencies for AI calibration. Install with:\n"
                "  pip install optuna pandas scipy\n"
                f"Details: {e}"
            )

        if not os.path.isfile(self.experimental_csv_path):
            raise FileNotFoundError(f"Experimental CSV not found: {self.experimental_csv_path}")

        df = pd.read_csv(self.experimental_csv_path)

        if df.shape[1] < 2:
            raise ValueError("Experimental CSV must have at least two columns: disp_mm, load_kN")

        disp = df.iloc[:, 0].to_numpy(dtype=float)
        load = df.iloc[:, 1].to_numpy(dtype=float)

        # Ensure monotonic displacement for interpolation
        # Remove NaNs and sort by displacement
        mask = (~np.isnan(disp)) & (~np.isnan(load))
        disp = disp[mask]
        load = load[mask]

        if disp.size < 5:
            raise ValueError("Experimental CSV must contain at least 5 valid data rows.")

        order = np.argsort(disp)
        disp = disp[order]
        load = load[order]

        # Ensure curve starts at (0,0) for robustness
        if abs(disp[0]) > 1e-9:
            disp = np.insert(disp, 0, 0.0)
            load = np.insert(load, 0, 0.0)
        if abs(load[0]) > 1e-9 and abs(disp[0]) < 1e-9:
            load[0] = 0.0

        self._exp_disp = disp
        self._exp_load = load
        self._max_exp_disp = float(disp.max())

        # Linear interpolation of experimental load at given displacement
        self._exp_interp = interp1d(
            disp, load, kind="linear", fill_value="extrapolate", bounds_error=False
        )

    @staticmethod
    def _set_nested_value(d: Dict[str, Any], key_path: str, value: Any) -> None:
        """Set a nested dict value given a dot-separated path."""
        keys = key_path.split(".")
        cur: Any = d
        for k in keys[:-1]:
            if k not in cur or not isinstance(cur[k], dict):
                cur[k] = {}
            cur = cur[k]
        cur[keys[-1]] = value

    def _objective(self, trial) -> float:
        try:
            import numpy as np
            from scipy.interpolate import interp1d
        except Exception:
            return 1.0e9

        # Build trial params
        params = copy.deepcopy(self.base_params)

        # Apply parameter suggestions
        for spec in self.param_specs:
            try:
                kind = (spec.kind or "float").lower()
            except Exception:
                kind = "float"

            if kind == "int":
                val = trial.suggest_int(spec.path, int(round(spec.low)), int(round(spec.high)))
                self._set_nested_value(params, spec.path, int(val))
                continue

            if kind in ("web_bolt_rows", "bolt_rows", "webboltrows"):
                n_rows = trial.suggest_int(spec.path, int(round(spec.low)), int(round(spec.high)))
                n_rows = max(1, int(n_rows))
                mult = max(1, int(getattr(self, "_default_web_bolt_mult", 2)))
                # Rebuild the web-bolt longitudinal pattern to a constant multiplicity list.
                self._set_nested_value(params, "connection.web_bolts.pattern", [mult] * n_rows)
                continue

            # Default: float parameter
            if bool(getattr(spec, "log", False)):
                val = trial.suggest_float(spec.path, float(spec.low), float(spec.high), log=True)
            else:
                val = trial.suggest_float(spec.path, float(spec.low), float(spec.high))
            self._set_nested_value(params, spec.path, float(val))
        # If bearing stiffness is being calibrated, ensure bearing is enabled
        if any(s.path.startswith("connection.support_bearing.k_vert") for s in self.param_specs):
            self._set_nested_value(params, "connection.support_bearing.enabled", True)

        # Run simulation
        trial_root = os.path.join(self.results_root, f"trial_{trial.number:04d}")
        try:
            out = run_opensees_case(params, exe_path=self.exe_path, results_root=trial_root)
        except Exception:
            return 1.0e9

        sim_disp = np.array(out.get("delta_mm", []), dtype=float)
        sim_load = np.array(out.get("P_kN", []), dtype=float)

        if sim_disp.size < 5 or np.nanmax(np.abs(sim_disp)) < 1.0:
            return 1.0e9

        # Compare curves on a common displacement grid
        max_compare = min(self._max_exp_disp, float(np.nanmax(np.abs(sim_disp))))
        if max_compare < 1.0:
            return 1.0e9

        eval_disps = np.linspace(0.0, max_compare, 60)

        # Interpolate simulated load at eval points
        # Use absolute values for magnitude comparison (robust to sign conventions)
        x_sim = np.abs(sim_disp)
        y_sim = np.abs(sim_load)

        # Ensure increasing x for interpolation (remove duplicates)
        order = np.argsort(x_sim)
        x_sim = x_sim[order]
        y_sim = y_sim[order]

        # Drop near-duplicate x values
        keep = np.concatenate(([True], np.diff(x_sim) > 1e-9))
        x_sim = x_sim[keep]
        y_sim = y_sim[keep]
        if x_sim.size < 5:
            return 1.0e9

        sim_interp = interp1d(x_sim, y_sim, kind="linear", fill_value="extrapolate", bounds_error=False)

        P_sim = sim_interp(eval_disps)
        P_exp = self._exp_interp(eval_disps)

        rmse = float(np.sqrt(np.mean((P_sim - P_exp) ** 2)))
        if not np.isfinite(rmse):
            return 1.0e9
        return rmse
    def run(self, n_trials: int = 30, timeout_sec: Optional[int] = None) -> Tuple[Dict[str, float], float]:
        """
        Run the Optuna study and return (best_params, best_rmse).
        """
        try:
            import optuna
        except Exception as e:
            raise RuntimeError(
                "Optuna is required for AI calibration. Install with:\n"
                "  pip install optuna pandas scipy\n"
                f"Details: {e}"
            )

        if self.clean_results:
            # Clean old temp results to avoid unbounded growth
            if os.path.isdir(self.results_root):
                try:
                    shutil.rmtree(self.results_root, ignore_errors=True)
                except Exception:
                    pass

        os.makedirs(self.results_root, exist_ok=True)

        self._log(f"Starting calibration: {int(n_trials)} trials")
        sampler = optuna.samplers.TPESampler(seed=self.seed)
        study = optuna.create_study(direction="minimize", sampler=sampler)

        def _cb(study_obj, trial_obj):
            try:
                self._log(
                    f"Trial {trial_obj.number}: RMSE={trial_obj.value:.6g} | best={study_obj.best_value:.6g}"
                )
            except Exception:
                pass

        study.optimize(self._objective, n_trials=int(n_trials), timeout=timeout_sec, callbacks=[_cb])

        best = dict(study.best_params)
        best_value = float(study.best_value)

        self._log(f"Calibration finished. Best RMSE = {best_value:.6g}")
        return best, best_value

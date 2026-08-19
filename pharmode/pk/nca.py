"""
NCA — Non-Compartmental Analysis
=================================
Extracts fundamental PK parameters from data without fitting a compartmental model.
This module always runs first — provides input to model selection.

Parameters:
    Cmax   : Maximum concentration
    Tmax   : Time to reach Cmax
    AUC    : Area under the curve (trapezoidal)
    AUClast: AUC up to last observed time point
    AUCinf : Extrapolation to infinity
    t_half : Elimination half-life
    CL     : Clearance (for IV)
    Vd     : Volume of distribution
    MRT    : Mean residence time
    lambda_z: Terminal elimination rate constant
"""

import numpy as np
from pharmode._compat import trapezoid
from scipy.stats import linregress
from typing import Optional
import warnings


class NCAResult:
    """Carries NCA analysis results."""

    def __init__(self, params: dict, time: np.ndarray, conc: np.ndarray, dose: float, route: str):
        self.params = params
        self.time = time
        self.conc = conc
        self.dose = dose
        self.route = route

    def __getattr__(self, name):
        if name in self.params:
            return self.params[name]
        raise AttributeError(f"NCAResult has no attribute '{name}'")

    def summary(self) -> str:
        lines = [
            "=" * 50,
            "  PharmODE — NCA (Non-Compartmental Analysis)",
            "=" * 50,
            f"  Route of administration : {self.route.upper()}",
            f"  Dose          : {self.dose}",
            "-" * 50,
        ]
        labels = {
            "Cmax":      ("Cmax",         "concentration units"),
            "Tmax":      ("Tmax",         "time units"),
            "AUClast":   ("AUC_last",     "conc·time"),
            "AUCinf":    ("AUC_inf",      "conc·time"),
            "t_half":    ("t½",           "time units"),
            "lambda_z":  ("λz",           "1/time"),
            "CL":        ("CL",           "volume/time"),
            "Vd":        ("Vd",           "volume"),
            "MRT":       ("MRT",          "time units"),
        }
        for key, (label, unit) in labels.items():
            val = self.params.get(key)
            if val is not None:
                lines.append(f"  {label:<12}: {val:>10.4f}  ({unit})")
            else:
                lines.append(f"  {label:<12}: {'N/A':>10}")
        lines.append("=" * 50)
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return self.params.copy()


class NCA:
    """
    Non-compartmental analysis engine.

    Example usage:
        nca = NCA(time, concentration, dose=100, route='oral')
        result = nca.run()
        print(result.summary())
    """

    def __init__(
        self,
        time: np.ndarray,
        concentration: np.ndarray,
        dose: float,
        route: str = "oral",
        n_terminal: int = 3,
    ):
        """
        Parameters
        ----------
        time          : Time points (hours)
        concentration : Plasma concentration (ng/mL or appropriate units)
        dose          : Administered dose
        route         : 'iv', 'oral', 'sc', etc.
        n_terminal    : Number of points to use for the terminal phase (≥3)
        """
        self.time = np.asarray(time, dtype=float)
        self.conc = np.asarray(concentration, dtype=float)
        self.dose = float(dose)
        self.route = route.lower()
        self.n_terminal = max(n_terminal, 3)

        self._validate_input()

    def _validate_input(self):
        if len(self.time) != len(self.conc):
            raise ValueError("time and concentration must have the same length.")
        if len(self.time) < 3:
            raise ValueError("At least 3 data points required for NCA.")
        if np.any(self.conc < 0):
            warnings.warn("Negative concentration values found — clipped to zero.")
            self.conc = np.clip(self.conc, 0, None)
        if not np.all(np.diff(self.time) > 0):
            raise ValueError("Time points must be sorted and unique.")

    def _cmax_tmax(self):
        idx = np.argmax(self.conc)
        return self.conc[idx], self.time[idx]

    def _auc_linear_trapezoidal(self, t, c):
        """AUC by linear trapezoidal method."""
        return float(trapezoid(c, t))

    def _terminal_phase(self):
        """
        Determines the terminal elimination phase by log-linear regression.
        Uses the last n_terminal points, excluding those where the concentration is zero.
        """
        # Take the last points that are positive
        mask = self.conc > 0
        t_valid = self.time[mask]
        c_valid = self.conc[mask]

        if len(t_valid) < self.n_terminal:
            warnings.warn("Insufficient positive points for terminal phase estimation.")
            return None, None, None

        t_term = t_valid[-self.n_terminal:]
        c_term = c_valid[-self.n_terminal:]

        # log(C) vs t regression
        log_c = np.log(c_term)
        slope, intercept, r, p, se = linregress(t_term, log_c)

        if slope >= 0:
            warnings.warn("Terminal phase slope is positive — elimination could not be detected.")
            return None, None, None

        lambda_z = -slope          # elimination rate constant (positive)
        c_last = c_term[-1]
        t_last = t_term[-1]
        return lambda_z, c_last, t_last

    def _auc_extrapolated(self, auc_last, lambda_z, c_last):
        """AUC_last → AUC_inf extrapolation."""
        if lambda_z is None or lambda_z <= 0:
            return None
        return auc_last + c_last / lambda_z

    def _half_life(self, lambda_z):
        if lambda_z is None or lambda_z <= 0:
            return None
        return np.log(2) / lambda_z

    def _clearance(self, auc_inf):
        """For IV: CL = Dose / AUC_inf"""
        if auc_inf is None or auc_inf <= 0:
            return None
        if self.route == "iv":
            return self.dose / auc_inf
        return None  # For oral: CL/F without knowing F

    def _apparent_clearance(self, auc_inf):
        """For oral/SC: apparent CL = Dose / AUC_inf (= CL/F)"""
        if auc_inf is None or auc_inf <= 0:
            return None
        return self.dose / auc_inf

    def _volume_of_distribution(self, cl, lambda_z):
        """Vd = CL / lambda_z"""
        if cl is None or lambda_z is None or lambda_z <= 0:
            return None
        return cl / lambda_z

    def _mrt(self, aumc, auc_inf):
        """
        MRT = AUMC / AUC_inf
        AUMC: First moment area under the curve (∫t·C dt)
        """
        if auc_inf is None or auc_inf <= 0:
            return None
        aumc = float(trapezoid(self.time * self.conc, self.time))
        return aumc / auc_inf

    def run(self) -> NCAResult:
        """
        Runs the NCA analysis and returns an NCAResult.
        """
        params = {}

        # 1. Cmax, Tmax
        cmax, tmax = self._cmax_tmax()
        params["Cmax"] = cmax
        params["Tmax"] = tmax

        # 2. AUC_last (trapezoidal)
        auc_last = self._auc_linear_trapezoidal(self.time, self.conc)
        params["AUClast"] = auc_last

        # 3. Terminal phase
        lambda_z, c_last, t_last = self._terminal_phase()
        params["lambda_z"] = lambda_z

        # 4. AUC_inf
        auc_inf = self._auc_extrapolated(auc_last, lambda_z, c_last)
        params["AUCinf"] = auc_inf

        # 5. t½
        params["t_half"] = self._half_life(lambda_z)

        # 6. CL ve Vd
        if self.route == "iv":
            cl = self._clearance(auc_inf)
            params["CL"] = cl
            params["Vd"] = self._volume_of_distribution(cl, lambda_z)
        else:
            cl_f = self._apparent_clearance(auc_inf)
            params["CL_F"] = cl_f        # apparent CL (CL/F)
            params["CL"] = None          # Cannot be calculated without knowing F
            params["Vd"] = self._volume_of_distribution(cl_f, lambda_z)

        # 7. MRT
        aumc = float(trapezoid(self.time * self.conc, self.time))
        params["MRT"] = self._mrt(aumc, auc_inf)

        return NCAResult(params, self.time, self.conc, self.dose, self.route)

"""
SINDy — Sparse Identification of Nonlinear Dynamics
=====================================================
Provide data → automatically discover the ODE structure.

Classical approach: asks 'Is this 1-cmt or 2-cmt?'
SINDy:            Provide data; let it find which mathematical terms
                  explain the dynamics.

Method (Brunton et al., 2016):
    1. Estimate the concentration derivative (dC/dt)
    2. Build a candidate term library: [C, C², √C, C/(K+C), …]
    3. Use sparse regression (LASSO/STRidge) to find
       which terms are active
    4. Discovered equation → interpretable ODE

What this means in Scope and reliability
---------------------
SINDy is the most experimental component of PharmODE. Its output is governed
by the quality of the estimated dC/dt, which for sparse or noisy profiles is
poorly determined; in that regime the discovered equation may fit well while
containing terms with no mechanistic meaning. Treat it as a hypothesis
generator over dense, low-noise data, and confirm any structure it suggests
against the compartmental models in `pharmode.models`.

PK/PD context:
    - Linear term (C)      → first-order elimination
    - MM term (C/(K+C))    → Michaelis-Menten kinetics
    - Quadratic term (C²)  → second-order dynamics
    - Constant term        → zero-order process (infusion etc.)

Usage:
    from pharmode.advanced.sindy import SINDyDiscovery

    sindy = SINDyDiscovery(time, concentration)
    result = sindy.discover()
    print(result.equation)      # "dC/dt = -0.231*C - 0.045*C²/(5.2+C)"
    print(result.active_terms)  # ['C', 'C_mm']
"""

import numpy as np
from typing import List, Optional, Dict, Tuple
from scipy.interpolate import UnivariateSpline
import warnings


# ─────────────────────────────────────────────
# Candidate term library
# ─────────────────────────────────────────────

class TermLibrary:
    """
    SINDy term library specialised for PK/PD.
    Each term is a (name, function, PK interpretation) triple.
    """

    def __init__(self, km_values: List[float] = None):
        """
        Parameters
        ----------
        km_values : Km values to try for the MM term
                    (None → automatic based on data range)
        """
        self.km_values = km_values or []

    def build(self, C: np.ndarray) -> Tuple[np.ndarray, List[str], List[str]]:
        """
        Builds the feature matrix from the concentration array.

        Returns
        -------
        Theta     : Feature matrix [n_time x n_terms]
        names     : Term names
        pk_labels : PK interpretations
        """
        C      = np.clip(C, 1e-10, None)
        n      = len(C)
        cols   = []
        names  = []
        labels = []

        # 1. Constant (zero-order process / infusion)
        cols.append(np.ones(n))
        names.append("1")
        labels.append("Constant (zero-order)")

        # 2. Linear — first-order elimination
        cols.append(C)
        names.append("C")
        labels.append("First-order elimination")

        # 3. Quadratic — second-order interaction
        cols.append(C ** 2)
        names.append("C²")
        labels.append("Second-order dynamics")

        # 4. Square-root — slow kinetics
        cols.append(np.sqrt(C))
        names.append("√C")
        labels.append("Half-order kinetics")

        # 5. Logarithmic — logarithmic kinetics
        cols.append(np.log(C))
        names.append("log(C)")
        labels.append("Logarithmic kinetics")

        # 6. Michaelis-Menten terms — at different Km values
        if not self.km_values:
            # Automatic: 10%, 30%, 50%, 70% of Cmax
            cmax = C.max()
            self.km_values = [cmax * f for f in [0.2, 0.5]]

        for km in self.km_values:
            mm_term = C / (km + C)
            cols.append(mm_term)
            names.append(f"C/(C+{km:.2f})")
            labels.append(f"Michaelis-Menten (Km={km:.2f})")

        # 7. Hill term (n=2)
        for km in self.km_values[:1]:
            hill_term = C**2 / (km**2 + C**2)
            cols.append(hill_term)
            names.append(f"C²/(C²+{km:.2f}²)")
            labels.append(f"Hill n=2 (Km={km:.2f})")

        Theta = np.column_stack(cols)
        return Theta, names, labels


# ─────────────────────────────────────────────
# STRidge — Sequentially Thresholded Ridge Regression
# ─────────────────────────────────────────────

def _stridge(
    Theta: np.ndarray,
    dCdt: np.ndarray,
    threshold: float = 0.05,
    alpha: float = 1e-3,
    max_iter: int = 100,
) -> np.ndarray:
    """
    Sequentially Thresholded Ridge Regression (STRidge).
    Forces sparsity by iteratively zeroing small coefficients.

    Parameters
    ----------
    Theta     : Feature matrix
    dCdt      : Derivative vector (target)
    threshold : Threshold — coefficients below this are zeroed
    alpha     : Ridge regularisation parameter
    max_iter  : Maximum number of iterations

    Returns
    -------
    xi : Sparse coefficient vector
    """
    n, k  = Theta.shape
    xi    = np.zeros(k)
    active = np.ones(k, dtype=bool)  # All terms active initially

    for _ in range(max_iter):
        if active.sum() == 0:
            break

        # Ridge solution — with active terms only
        Th_a = Theta[:, active]
        # (ThT*Th + alpha*I) * xi = ThT * dCdt
        A    = Th_a.T @ Th_a + alpha * np.eye(active.sum())
        b    = Th_a.T @ dCdt
        try:
            xi_a = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            xi_a = np.linalg.lstsq(A, b, rcond=None)[0]

        # Write back into the active positions
        xi[active] = xi_a

        # Thresholding — relative to the largest coefficient, so that
        # collinear libraries do not retain every correlated term.
        scale = np.max(np.abs(xi)) if np.max(np.abs(xi)) > 0 else 1.0
        new_active = np.abs(xi) > threshold * scale
        if np.array_equal(new_active, active):
            break  # Converged
        active = new_active

    # Zero out truly zeroed coefficients
    xi[~active] = 0.0
    return xi


# ─────────────────────────────────────────────
# Best-subset selection
# ─────────────────────────────────────────────

def _best_subset(Theta: np.ndarray, y: np.ndarray, max_terms: int = 3) -> np.ndarray:
    """
    Exhaustive best-subset regression scored by BIC.

    Sequential thresholding loses its sparsity when the candidate library is
    strongly collinear, which is exactly the situation here: every term is a
    function of the same concentration variable. For the small libraries used
    in this module an exhaustive search over subsets up to `max_terms` is
    cheap and yields genuinely interpretable equations.

    Returns
    -------
    xi : full-length coefficient vector, zero outside the selected subset
    """
    from itertools import combinations

    n, k = Theta.shape
    max_terms = max(1, min(int(max_terms), k))

    best_bic, best_idx, best_coef = np.inf, (0,), np.zeros(1)
    for size in range(1, max_terms + 1):
        for idx in combinations(range(k), size):
            A = Theta[:, idx]
            try:
                coef, *_ = np.linalg.lstsq(A, y, rcond=None)
            except np.linalg.LinAlgError:
                continue
            rss = float(np.sum((y - A @ coef) ** 2))
            bic = n * np.log(max(rss, 1e-12) / n) + size * np.log(n)
            if bic < best_bic:
                best_bic, best_idx, best_coef = bic, idx, coef

    xi = np.zeros(k)
    xi[list(best_idx)] = best_coef
    return xi


# ─────────────────────────────────────────────
# SINDy Result
# ─────────────────────────────────────────────

class SINDyResult:
    """SINDy discovery result."""

    def __init__(
        self,
        coefficients: np.ndarray,
        term_names: List[str],
        pk_labels: List[str],
        active_mask: np.ndarray,
        r2: float,
        rmse: float,
        time: np.ndarray,
        dCdt_obs: np.ndarray,
        dCdt_pred: np.ndarray,
    ):
        self.coefficients = coefficients
        self.term_names   = term_names
        self.pk_labels    = pk_labels
        self.active_mask  = active_mask
        self.r2           = r2
        self.rmse         = rmse
        self.time         = time
        self.dCdt_obs     = dCdt_obs
        self.dCdt_pred    = dCdt_pred

    @property
    def active_terms(self) -> List[str]:
        return [name for name, active in zip(self.term_names, self.active_mask) if active]

    @property
    def active_coefficients(self) -> Dict[str, float]:
        return {
            name: float(coef)
            for name, coef, active in zip(self.term_names, self.coefficients, self.active_mask)
            if active
        }

    @property
    def equation(self) -> str:
        """Human-readable ODE equation."""
        terms = []
        for name, coef, active in zip(self.term_names, self.coefficients, self.active_mask):
            if not active:
                continue
            sign = "+" if coef >= 0 else "-"
            terms.append(f"{sign} {abs(coef):.4f}×{name}")
        if not terms:
            return "dC/dt = 0"
        eq = " ".join(terms).lstrip("+ ").lstrip()
        return f"dC/dt = {eq}"

    @property
    def pk_interpretation(self) -> str:
        """PK mechanism interpretation."""
        parts = []
        for name, coef, active, label in zip(
            self.term_names, self.coefficients, self.active_mask, self.pk_labels
        ):
            if not active:
                continue
            direction = "increase" if coef > 0 else "decrease"
            parts.append(f"  {label} ({direction}, coefficient={coef:.4f})")
        return "\n".join(parts) if parts else "  No active terms found"

    def summary(self) -> str:
        lines = [
            "=" * 60,
            "  PharmODE — SINDy ODE Discovery Result",
            "=" * 60,
            f"  Discovered Equation:",
            f"    {self.equation}",
            f"  R²   : {self.r2:.4f}",
            f"  RMSE : {self.rmse:.6f}",
            "-" * 60,
            f"  Active Terms ({len(self.active_terms)}):",
        ]
        for term, coef in self.active_coefficients.items():
            lines.append(f"    {term:<25}: {coef:+.6f}")
        lines += [
            "-" * 60,
            "  PK Mechanism Interpretation:",
            self.pk_interpretation,
            "=" * 60,
        ]
        return "\n".join(lines)


# ─────────────────────────────────────────────
# Main SINDy engine
# ─────────────────────────────────────────────

class SINDyDiscovery:
    """
    Automatic PK ODE structure discovery based on SINDy.

    Usage:
        sindy = SINDyDiscovery(time, concentration)
        result = sindy.discover()
        print(result.equation)
        print(result.summary())

    Parameter scan:
        result = sindy.discover(threshold_range=[0.01, 0.05, 0.1, 0.5])
    """

    def __init__(
        self,
        time: np.ndarray,
        concentration: np.ndarray,
        smooth: bool = True,
        smooth_k: int = 3,          # Spline degree
        smooth_s: Optional[float] = None,  # Spline smoothing
        km_values: Optional[List[float]] = None,
    ):
        self.time  = np.asarray(time, dtype=float)
        self.conc  = np.asarray(concentration, dtype=float)
        self.smooth     = smooth
        self.smooth_k   = smooth_k
        self.smooth_s   = smooth_s
        self.km_values  = km_values

        if len(self.time) < 5:
            raise ValueError("SINDy requires at least 5 data points.")

    def _estimate_derivative(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Estimates the dC/dt derivative.
        Noise is suppressed by spline fit, then analytical derivative is taken.
        """
        if self.smooth:
            try:
                # Smoothing is scaled to the estimated noise level, not to the
                # variance of the signal. Using the signal variance over-smooths
                # clean data badly enough to bias the derivative and, with it,
                # the discovered equation.
                if self.smooth_s is not None:
                    s = self.smooth_s
                elif len(self.conc) > 4:
                    # Noise level estimated from third differences, which
                    # cancel smooth trends up to quadratic order and so do not
                    # mistake curvature for noise. Scaling the spline penalty
                    # to the signal variance instead — the previous behaviour —
                    # over-smoothed clean profiles badly enough to bias the
                    # derivative and, with it, the discovered equation.
                    d3 = np.diff(self.conc, n=3)
                    mad = np.median(np.abs(d3 - np.median(d3)))
                    sigma = 1.4826 * mad / np.sqrt(20.0)
                    s = len(self.conc) * sigma ** 2
                else:
                    s = 0.0
                spline = UnivariateSpline(self.time, self.conc, k=self.smooth_k, s=s)
                C_smooth = spline(self.time)
                dCdt     = spline.derivative()(self.time)
                return C_smooth, dCdt
            except Exception:
                warnings.warn("Spline derivative estimation failed, using numerical derivative.")

        # Fallback: central difference
        C    = self.conc
        dCdt = np.gradient(C, self.time)
        return C, dCdt

    def _compute_r2(self, dCdt_obs: np.ndarray, dCdt_pred: np.ndarray) -> float:
        ss_res = np.sum((dCdt_obs - dCdt_pred) ** 2)
        ss_tot = np.sum((dCdt_obs - np.mean(dCdt_obs)) ** 2)
        return float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0

    def discover(
        self,
        threshold: float = 0.05,
        threshold_range: Optional[List[float]] = None,
        alpha: float = 1e-3,
        max_terms: Optional[int] = 3,
    ) -> SINDyResult:
        """
        Discovers the ODE structure.

        Parameters
        ----------
        threshold       : STRidge threshold value
        threshold_range : Try multiple thresholds, select best R²
        alpha           : Ridge regularisation

        Returns
        -------
        SINDyResult
        """
        C_smooth, dCdt = self._estimate_derivative()

        # Term library
        library = TermLibrary(km_values=self.km_values)
        Theta, names, labels = library.build(C_smooth)

        # Standardise
        dCdt_norm = (dCdt - dCdt.mean()) / (dCdt.std() + 1e-10)
        Theta_norm = (Theta - Theta.mean(axis=0)) / (Theta.std(axis=0) + 1e-10)

        # Default path: exhaustive best-subset selection scored by BIC.
        # Set max_terms=None to fall back to sequential thresholding.
        if max_terms is not None:
            xi = _best_subset(Theta_norm, dCdt_norm, max_terms=max_terms)

        # Threshold scan
        elif threshold_range:
            best_result = None
            n_obs = len(dCdt_norm)
            best_bic = np.inf
            for th in threshold_range:
                xi   = _stridge(Theta_norm, dCdt_norm, threshold=th, alpha=alpha)
                pred = Theta_norm @ xi
                rss  = float(np.sum((dCdt_norm - pred) ** 2))
                k    = int((np.abs(xi) > 1e-10).sum())
                # Bayesian information criterion: rewards fit, penalises terms
                bic = n_obs * np.log(max(rss, 1e-12) / n_obs) + k * np.log(n_obs)
                if bic < best_bic:
                    best_bic    = bic
                    best_result = (xi, th)
            xi, threshold = best_result
        else:
            xi = _stridge(Theta_norm, dCdt_norm, threshold=threshold, alpha=alpha)

        # Back-transform to original scale
        dCdt_std   = dCdt.std() + 1e-10
        dCdt_mean  = dCdt.mean()
        Theta_std  = Theta.std(axis=0) + 1e-10
        Theta_mean = Theta.mean(axis=0)

        # xi_orig such that dCdt = Theta @ xi_orig
        # dCdt_norm = (dCdt - mean) / std = (Theta_norm @ xi)
        # dCdt = dCdt_mean + dCdt_std * Theta_norm @ xi
        # Theta_norm_i = (Theta_i - mean_i) / std_i
        xi_orig = xi * dCdt_std / Theta_std
        intercept = dCdt_mean - np.sum(xi_orig * Theta_mean)

        # Update the constant term
        xi_orig[0] += intercept

        active_mask = np.abs(xi_orig) > 1e-8

        # Prediction
        dCdt_pred = Theta @ xi_orig
        r2   = self._compute_r2(dCdt, dCdt_pred)
        rmse = float(np.sqrt(np.mean((dCdt - dCdt_pred) ** 2)))

        return SINDyResult(
            coefficients=xi_orig,
            term_names=names,
            pk_labels=labels,
            active_mask=active_mask,
            r2=r2,
            rmse=rmse,
            time=self.time,
            dCdt_obs=dCdt,
            dCdt_pred=dCdt_pred,
        )

    def scan_complexity(
        self,
        thresholds: Optional[List[float]] = None,
    ) -> List[dict]:
        """
        Scans model complexity and accuracy at different threshold values.
        Shows the parsimony-accuracy tradeoff to the user.

        Returns
        -------
        list of dicts: threshold, n_terms, r2, equation
        """
        if thresholds is None:
            thresholds = [0.001, 0.005, 0.01, 0.05, 0.1, 0.3, 0.5, 1.0]

        results = []
        for th in thresholds:
            result = self.discover(threshold=th)
            results.append({
                "threshold": th,
                "n_terms":   len(result.active_terms),
                "r2":        result.r2,
                "rmse":      result.rmse,
                "equation":  result.equation,
                "terms":     result.active_terms,
            })

        return results

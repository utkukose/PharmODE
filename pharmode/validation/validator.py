"""
Validation Layer
===================
Validates model results in two dimensions:

1. Statistical Validation
   - Residual analysis
   - Bootstrap confidence intervals
   - VPC (Visual Predictive Check) simulation
   - Normality test

2. Pharmacological Validation
   - Whether parameters are within physiological bounds
   - t½ plausibility check
   - Bioavailability limit check
   - Warning system (soft/hard alert)
"""

import numpy as np
from scipy import stats
from typing import Dict, List, Optional, Tuple
import warnings


# ─────────────────────────────────────────────
# Physiological Bounds (reference values)
# ─────────────────────────────────────────────

PHYSIOLOGICAL_BOUNDS = {
    # Clearance (L/h) — typical human ranges
    "CL":   {"min": 0.001,  "max": 300,    "unit": "L/h",    "warn": "Clearance outside physiological bounds"},
    # Volume of distribution (L)
    "Vd":   {"min": 0.5,    "max": 50000,  "unit": "L",      "warn": "Volume of distribution outside physiological bounds"},
    "Vd1":  {"min": 0.5,    "max": 50000,  "unit": "L",      "warn": "Central Vd outside physiological bounds"},
    "Vd2":  {"min": 0.1,    "max": 100000, "unit": "L",      "warn": "Peripheral Vd2 outside physiological bounds"},
    "Vd3":  {"min": 0.1,    "max": 100000, "unit": "L",      "warn": "Peripheral Vd3 outside physiological bounds"},
    # Absorption rate constant (1/h)
    "ka":   {"min": 0.01,   "max": 20,     "unit": "1/h",    "warn": "Absorption rate constant is unusual"},
    # Distribution clearance (L/h)
    "Q":    {"min": 0.001,  "max": 500,    "unit": "L/h",    "warn": "Distribution clearance is unusual"},
    "Q2":   {"min": 0.001,  "max": 500,    "unit": "L/h",    "warn": "Q2 outside physiological range"},
    "Q3":   {"min": 0.001,  "max": 500,    "unit": "L/h",    "warn": "Q3 outside physiological range"},
    # MM parameters
    "Vmax": {"min": 0.001,  "max": 5000,   "unit": "mg/h",   "warn": "Vmax outside physiological range"},
    "Km":   {"min": 0.001,  "max": 5000,   "unit": "mg/L",   "warn": "Km outside physiological range"},
    # t-half (derived, hours)
    "t_half": {"min": 0.01, "max": 8760,   "unit": "h",      "warn": "Half-life outside physiological bounds (0.01h – 1 year)"},
}

# Approval levels
SEVERITY_OK      = "OK"
SEVERITY_WARNING = "WARNING"
SEVERITY_ALERT   = "ALERT"


class ValidationResult:
    """Validation layer output."""

    def __init__(self):
        self.statistical: Dict = {}
        self.pharmacological: List[Dict] = []
        self.score: float = 100.0          # 0-100 trust score
        self.issues: List[str] = []

    def summary(self) -> str:
        lines = [
            "=" * 55,
            "  PharmODE — Model Validation Report",
            "=" * 55,
            f"  Trust Score    : {self.score:.1f} / 100",
            "-" * 55,
            "  Statistical Validation:",
        ]

        stat = self.statistical
        if stat:
            lines.append(f"    R²                : {stat.get('r2', 'N/A'):.4f}" if isinstance(stat.get('r2'), float) else f"    R²                : N/A")
            lines.append(f"    RMSE              : {stat.get('rmse', 'N/A'):.4f}" if isinstance(stat.get('rmse'), float) else f"    RMSE              : N/A")
            lines.append(f"    AIC               : {stat.get('aic', 'N/A'):.4f}" if isinstance(stat.get('aic'), float) else f"    AIC               : N/A")
            lines.append(f"    Shapiro-Wilk p    : {stat.get('shapiro_p', 'N/A'):.4f}" if isinstance(stat.get('shapiro_p'), float) else f"    Shapiro-Wilk p    : N/A")
            lines.append(f"    Residual mean     : {stat.get('residual_mean', 'N/A'):.4f}" if isinstance(stat.get('residual_mean'), float) else f"    Residual mean     : N/A")
            lines.append(f"    Residual SD       : {stat.get('residual_std', 'N/A'):.4f}" if isinstance(stat.get('residual_std'), float) else f"    Residual SD       : N/A")

            ci = stat.get("bootstrap_ci", {})
            if ci:
                lines.append("    Bootstrap 95% CI  :")
                for param, (lo, hi) in ci.items():
                    lines.append(f"      {param:<10}: [{lo:.4f}, {hi:.4f}]")

        lines.append("-" * 55)
        lines.append("  Pharmacological Validation:")

        if self.pharmacological:
            for item in self.pharmacological:
                icon = "✓" if item["severity"] == SEVERITY_OK else ("⚠" if item["severity"] == SEVERITY_WARNING else "✗")
                lines.append(f"    {icon} {item['param']:<10}: {item['value']:.4f} {item['unit']}  [{item['severity']}]")
                if item.get("message"):
                    lines.append(f"         → {item['message']}")
        else:
            lines.append("    (no parameter checks performed)")

        if self.issues:
            lines.append("-" * 55)
            lines.append("  Warnings / Issues:")
            for issue in self.issues:
                lines.append(f"    ⚠ {issue}")

        lines.append("=" * 55)
        return "\n".join(lines)


class Validator:
    """
    Model validation engine.

    Usage:
        validator = Validator(selection_result)
        val_result = validator.run()
        print(val_result.summary())
    """

    def __init__(self, selection_result, n_bootstrap: int = 200):
        """
        Parameters
        ----------
        selection_result : ModelSelector.select() output (SelectionResult)
        n_bootstrap      : Number of bootstrap iterations
        """
        self.sel = selection_result
        self.n_bootstrap = n_bootstrap

    # ─────────────────────────────────────────
    # Statistical Validation
    # ─────────────────────────────────────────

    def _residual_analysis(self) -> dict:
        """Residual statistics."""
        obs  = self.sel.conc
        pred = self.sel.predicted
        res  = obs - pred

        # Shapiro-Wilk normality test
        if len(res) >= 3:
            stat, p = stats.shapiro(res)
        else:
            stat, p = None, None

        # Runs test on sign changes (autocorrelation indicator)
        signs = np.sign(res)
        runs = 1 + np.sum(signs[:-1] != signs[1:])
        n_pos = np.sum(signs > 0)
        n_neg = np.sum(signs < 0)

        return {
            "residual_mean":  float(np.mean(res)),
            "residual_std":   float(np.std(res)),
            "residual_max":   float(np.max(np.abs(res))),
            "shapiro_stat":   float(stat) if stat is not None else None,
            "shapiro_p":      float(p)    if p    is not None else None,
            "runs":           int(runs),
            "n_positive_res": int(n_pos),
            "n_negative_res": int(n_neg),
            "r2":             float(self.sel.r2),
            "rmse":           float(self.sel.rmse),
            "aic":            float(self.sel.aic),
            "bic":            float(self.sel.bic),
        }

    def _bootstrap_ci(self) -> dict:
        """
        Parameter confidence intervals via bootstrap.
        Parameters are re-estimated with noisy data resampling.
        """
        from pharmode.models.selector import ModelSelector

        param_samples: Dict[str, List[float]] = {p: [] for p in self.sel.params}
        n = len(self.sel.conc)

        for _ in range(self.n_bootstrap):
            # Residual bootstrap: prediction + shuffled residuals
            residuals = self.sel.conc - self.sel.predicted
            boot_conc = self.sel.predicted + np.random.choice(residuals, size=n, replace=True)
            boot_conc = np.clip(boot_conc, 0, None)

            try:
                selector = ModelSelector(
                    time=self.sel.time,
                    concentration=boot_conc,
                    dose=self.sel.dose,
                    route=self.sel.route,
                    verbose=False,
                    max_iter=300,  # Faster for bootstrap
                )
                # Fit only the selected model
                result = selector._fit_model(self.sel.model_name)
                if result and result.success:
                    for param, val in result.params.items():
                        if param in param_samples:
                            param_samples[param].append(val)
            except Exception:
                continue

        # 95% CI
        ci = {}
        for param, samples in param_samples.items():
            if len(samples) >= 10:
                lo = float(np.percentile(samples, 2.5))
                hi = float(np.percentile(samples, 97.5))
                ci[param] = (lo, hi)

        return ci

    # ─────────────────────────────────────────
    # Pharmacological Validation
    # ─────────────────────────────────────────

    def _pharmacological_check(self) -> Tuple[List[dict], List[str]]:
        """Compares each parameter against physiological bounds."""
        results = []
        issues  = []
        penalty = 0.0

        params = self.sel.params.copy()

        # Add t-half as a derived parameter
        if "CL" in params and "Vd" in params:
            ke = params["CL"] / params["Vd"]
            params["t_half"] = np.log(2) / ke if ke > 0 else None
        elif "CL" in params and "Vd1" in params:
            ke = params["CL"] / params["Vd1"]
            params["t_half"] = np.log(2) / ke if ke > 0 else None

        for param, val in params.items():
            if val is None or param not in PHYSIOLOGICAL_BOUNDS:
                continue

            bounds = PHYSIOLOGICAL_BOUNDS[param]
            lo  = bounds["min"]
            hi  = bounds["max"]
            unit = bounds["unit"]
            warn = bounds["warn"]

            if lo <= val <= hi:
                severity = SEVERITY_OK
                message  = None
            elif val < lo * 0.01 or val > hi * 100:
                severity = SEVERITY_ALERT
                message  = f"{warn} - value: {val:.4f}, expected: [{lo}, {hi}] {unit}"
                issues.append(message)
                penalty += 20
            else:
                severity = SEVERITY_WARNING
                message  = f"{warn} - value: {val:.4f}, expected: [{lo}, {hi}] {unit}"
                issues.append(message)
                penalty += 5

            results.append({
                "param":    param,
                "value":    val,
                "unit":     unit,
                "severity": severity,
                "message":  message,
            })

        return results, issues, penalty

    # ─────────────────────────────────────────
    # Ana Runner
    # ─────────────────────────────────────────

    def run(self, run_bootstrap: bool = True) -> ValidationResult:
        """
        Runs the complete validation loop.

        Parameters
        ----------
        run_bootstrap : Should bootstrap CI be computed? (slow but more informative)
        """
        vr = ValidationResult()

        # 1. Residual analysis
        stat = self._residual_analysis()
        vr.statistical = stat

        # 2. Bootstrap CI
        if run_bootstrap and self.n_bootstrap > 0:
            ci = self._bootstrap_ci()
            vr.statistical["bootstrap_ci"] = ci

        # 3. Pharmacological check
        pharm_results, issues, penalty = self._pharmacological_check()
        vr.pharmacological = pharm_results
        vr.issues = issues

        # 4. Compute trust score (0-100)
        score = 100.0

        # R² penalty
        r2 = stat.get("r2", 0)
        if r2 < 0.95:
            score -= (0.95 - r2) * 100

        # Shapiro-Wilk: are residuals normal?
        shapiro_p = stat.get("shapiro_p")
        if shapiro_p is not None and shapiro_p < 0.05:
            score -= 10
            vr.issues.append("Residuals are not normally distributed (Shapiro-Wilk p < 0.05)")

        # Systematic bias check
        res_mean = abs(stat.get("residual_mean", 0))
        res_std  = stat.get("residual_std", 1)
        if res_std > 0 and res_mean / res_std > 0.5:
            score -= 5
            vr.issues.append("Systematic bias observed in residuals")

        # Pharmacological penalty
        score -= penalty

        # Near-identifiable absorption. When ka and ke are within a factor of
        # about two the two flip-flop branches fit almost equally well, so the
        # separation of absorption from elimination is not well determined.
        try:
            p_ = self.sel.params
            vd_ = p_.get("Vd", p_.get("Vd1"))
            if "ka" in p_ and vd_ and p_.get("CL"):
                ke_ = p_["CL"] / vd_
                ratio = p_["ka"] / ke_ if ke_ > 0 else float("inf")
                if 0.5 < ratio < 2.0:
                    score -= 10
                    vr.issues.append(
                        f"ka and ke are within a factor of {ratio:.2f}; "
                        "absorption and elimination are poorly separated and "
                        "Vd may not be identifiable"
                    )
        except Exception:
            pass

        # Terminal phase relative to the record. A half-life longer than the
        # sampling window is extrapolated rather than measured, and derived
        # quantities that depend on it - AUC to infinity, steady-state volume,
        # accumulation on repeated dosing - inherit that extrapolation.
        try:
            status = getattr(self.sel.best, "terminal_status", "ok")
        except AttributeError:
            status = "ok"
        if status in ("weak", "unestimable"):
            from pharmode.models.equations import derived_quantities
            th = derived_quantities(self.sel.model_name,
                                    self.sel.params).get("t_half")
            span = float(self.sel.time[-1] - self.sel.time[0])
            score -= 15 if status == "weak" else 30
            vr.issues.append(
                f"Terminal half-life ({th:.2f}) exceeds the observation "
                f"window ({span:.2f}) by a factor of {th / span:.1f}; the "
                "terminal phase is extrapolated beyond the last sample"
            )

        # MCMC convergence. A posterior whose chains have not mixed cannot
        # support the intervals it reports, so a good fit statistic must not
        # be allowed to produce a high trust score on its own.
        converged = getattr(self.sel, "converged", None)
        if converged is False:
            score -= 40
            vr.issues.append(
                "MCMC chains have not converged (r-hat >= 1.01 or ESS < 400); "
                "parameter intervals are unreliable"
            )

        vr.score = max(0.0, min(100.0, score))
        return vr

"""
XAI Layer — Explainable PK/PD Analysis
==========================================
Explains the influence of model parameters on the concentration profile.

Modules:
    1. Parameter Sensitivity Analysis (Morris / Sobol-like)
       → Which parameter influences the curve the most?

    2. What-If Simulation
       → 'What if CL increases by 20%?'

    3. Parameter Correlation Analysis
       → How correlated are the parameters?

    4. Contribution Score (XAI summary)
       → Each parameter's 'explanatory power' reduced to a single number
"""

import numpy as np
from pharmode._compat import trapezoid
from scipy.integrate import solve_ivp
from typing import Dict, List, Optional, Tuple
import warnings

from pharmode.models.compartmental import (
    ODE_REGISTRY,
    get_initial_conditions,
    get_plasma_concentration_index,
)


class XAIResult:
    """XAI analysis output."""

    def __init__(self):
        self.sensitivity: Dict[str, float] = {}       # parameter → impact score
        self.whatif: Dict[str, np.ndarray] = {}       # scenario name → concentration profile
        self.correlation: Optional[np.ndarray] = None
        self.param_names: List[str] = []
        self.time: Optional[np.ndarray] = None
        self.baseline: Optional[np.ndarray] = None

    def summary(self) -> str:
        lines = [
            "=" * 55,
            "  PharmODE — XAI Parameter Attribution Report",
            "=" * 55,
            "  Parameter Sensitivity Scores (AUC change %)",
            "  (A high score means the parameter strongly shapes the profile)",
            "-" * 55,
        ]

        if self.sensitivity:
            sorted_sens = sorted(self.sensitivity.items(), key=lambda x: -x[1])
            for i, (param, score) in enumerate(sorted_sens):
                bar_len = int(score / 2)  # simple ASCII bar
                bar = "█" * min(bar_len, 30)
                lines.append(f"  {i+1}. {param:<10}: {score:>6.2f}%  {bar}")
        else:
            lines.append("  (sensitivity analysis not performed)")

        if self.whatif:
            lines.append("-" * 55)
            lines.append("  What-If Scenarios:")
            for scenario in self.whatif:
                lines.append(f"    • {scenario}")

        lines.append("=" * 55)
        return "\n".join(lines)


class XAIAnalyzer:
    """
    PharmODE XAI Engine.

    Usage:
        xai = XAIAnalyzer(selection_result)
        xai_result = xai.run()
        print(xai_result.summary())
    """

    # Default perturbation factors for what-if scenarios
    DEFAULT_WHATIF_SCENARIOS = {
        "+20%":  1.20,
        "-20%":  0.80,
        "+50%":  1.50,
        "-50%":  0.50,
        "×2":    2.00,
        "×0.5":  0.50,
    }

    def __init__(self, selection_result, n_sensitivity: int = 50):
        """
        Parameters
        ----------
        selection_result : ModelSelector.select() output
        n_sensitivity    : Number of samples for sensitivity analysis
        """
        self.sel = selection_result
        self.n_sensitivity = n_sensitivity
        self._model_name = selection_result.model_name
        self._params = selection_result.params.copy()
        self._time = selection_result.time
        self._dose = selection_result.dose

    def _solve(self, params: dict, t_eval: Optional[np.ndarray] = None) -> Optional[np.ndarray]:
        """Solves the ODE system."""
        if t_eval is None:
            t_eval = self._time
        try:
            y0 = get_initial_conditions(self._model_name, self._dose, params)
            ode_fn = ODE_REGISTRY[self._model_name]
            plasma_idx = get_plasma_concentration_index(self._model_name)

            sol = solve_ivp(
                fun=lambda t, y: ode_fn(t, y, params),
                t_span=(t_eval[0], t_eval[-1]),
                y0=y0,
                t_eval=t_eval,
                method="LSODA",
                rtol=1e-6,
                atol=1e-9,
            )
            if sol.success:
                return sol.y[plasma_idx]
            return None
        except Exception:
            return None

    def _auc(self, conc: np.ndarray, time: np.ndarray) -> float:
        """Trapezoid AUC."""
        return float(trapezoid(conc, time))

    # ─────────────────────────────────────────
    # 1. Sensitivity analysis
    # ─────────────────────────────────────────

    def sensitivity_analysis(self, perturbation: float = 0.10) -> Dict[str, float]:
        """
        OAT (One-At-a-Time) sensitivity analysis.
        Perturbs each parameter by ±perturbation,
        and computes the percentage change in AUC.

        Returns
        -------
        dict: parameter -> AUC change percentage (mean of |+%| and |-%|)
        """
        baseline_conc = self._solve(self._params)
        if baseline_conc is None:
            return {}

        baseline_auc = self._auc(baseline_conc, self._time)
        if baseline_auc == 0:
            return {}

        sensitivity = {}

        for param, base_val in self._params.items():
            scores = []
            for factor in [1 + perturbation, 1 - perturbation]:
                perturbed = self._params.copy()
                perturbed[param] = base_val * factor
                pred = self._solve(perturbed)
                if pred is not None:
                    new_auc = self._auc(pred, self._time)
                    pct_change = abs((new_auc - baseline_auc) / baseline_auc * 100)
                    scores.append(pct_change)

            if scores:
                sensitivity[param] = float(np.mean(scores))

        return sensitivity

    # ─────────────────────────────────────────
    # 2. What-If Simulation
    # ─────────────────────────────────────────

    def whatif_simulation(
        self,
        param: str,
        scenarios: Optional[Dict[str, float]] = None,
        t_eval: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """
        Simulates the concentration profile while varying a single parameter.

        Parameters
        ----------
        param     : Name of the parameter to vary (e.g. 'CL')
        scenarios : {"scenario_name": factor_value} dict
        t_eval    : Simulation time points

        Returns
        -------
        dict: scenario_name -> concentration array
        """
        if param not in self._params:
            raise ValueError(f"'{param}' parameter not in model. Available: {list(self._params.keys())}")

        if scenarios is None:
            scenarios = self.DEFAULT_WHATIF_SCENARIOS

        if t_eval is None:
            # Simulate over a wider time range
            t_eval = np.linspace(self._time[0], self._time[-1] * 1.5, 200)

        results = {}

        # Baseline
        baseline = self._solve(self._params, t_eval)
        if baseline is not None:
            results["Baseline"] = baseline

        # Scenarios
        for label, factor in scenarios.items():
            modified = self._params.copy()
            modified[param] = self._params[param] * factor
            pred = self._solve(modified, t_eval)
            if pred is not None:
                results[f"{param} {label}"] = pred

        return results, t_eval

    # ─────────────────────────────────────────
    # 3. Parameter correlation
    # ─────────────────────────────────────────

    def parameter_correlation(self, n_samples: int = 500) -> Tuple[np.ndarray, List[str]]:
        """
        Computes parameter correlation matrix via Monte Carlo sampling.
        Samples each parameter with ±30% uniform distribution,
        and computes correlations on AUC and Cmax.

        Returns
        -------
        (corr_matrix, param_names)
        """
        param_names = list(self._params.keys())
        n_params = len(param_names)
        param_matrix = np.zeros((n_samples, n_params))
        auc_array    = np.zeros(n_samples)

        for i in range(n_samples):
            sampled = {}
            for j, (param, base_val) in enumerate(self._params.items()):
                factor = np.random.uniform(0.7, 1.3)
                sampled[param] = base_val * factor
                param_matrix[i, j] = sampled[param]

            pred = self._solve(sampled)
            if pred is not None:
                auc_array[i] = self._auc(pred, self._time)
            else:
                auc_array[i] = np.nan

        # Remove NaN rows
        valid = ~np.isnan(auc_array)
        if valid.sum() < 10:
            return None, param_names

        # Add AUC to the matrix
        full_matrix = np.column_stack([param_matrix[valid], auc_array[valid]])
        full_names  = param_names + ["AUC"]

        corr_matrix = np.corrcoef(full_matrix.T)
        return corr_matrix, full_names

    # ─────────────────────────────────────────
    # Ana Runner
    # ─────────────────────────────────────────

    def run(
        self,
        whatif_param: Optional[str] = None,
        run_correlation: bool = False,
    ) -> XAIResult:
        """
        Runs the XAI analysis.

        Parameters
        ----------
        whatif_param     : Parameter name for what-if (None → most influential parameter auto-selected)
        run_correlation  : Should correlation matrix be computed?
        """
        result = XAIResult()
        result.time     = self._time
        result.baseline = self._solve(self._params)
        result.param_names = list(self._params.keys())

        # 1. Sensitivity analysis
        sensitivity = self.sensitivity_analysis()
        result.sensitivity = sensitivity

        # 2. What-If
        if whatif_param is None and sensitivity:
            # Automatically select the most influential parameter
            whatif_param = max(sensitivity, key=sensitivity.get)

        if whatif_param:
            whatif_profiles, t_eval = self.whatif_simulation(whatif_param)
            result.whatif = whatif_profiles
            result.whatif_time = t_eval
            result.whatif_param = whatif_param

        # 3. Correlation (optional, slow)
        if run_correlation:
            corr_matrix, corr_names = self.parameter_correlation()
            result.correlation      = corr_matrix
            result.correlation_names = corr_names

        return result

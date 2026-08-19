"""
FitOrchestrator — Coordinator of the Three Engines
==========================================
method='classical' -> classical ODE fit only
method='bayesian'  -> Bayesian only (PyMC)
method='neural'    -> Neural ODE only (PyTorch)
method='all'       -> all three, with a comparison report

Usage:
    from pharmode.models.orchestrator import FitOrchestrator

    orch = FitOrchestrator(time, conc, dose, route='oral', method='all')
    result = orch.run()
    print(result.summary())
"""

import numpy as np
from typing import Optional, List
import warnings


# ─────────────────────────────────────────────
# Comparison Result
# ─────────────────────────────────────────────

class ComparisonResult:
    """
    Holds results from multiple engines together.
    Returned when method='all'.
    """

    def __init__(self):
        self.classical = None   # SelectionResult
        self.bayesian  = None   # BayesResult
        self.neural    = None   # NeuralResult
        self.best      = None   # Best engine result (by R-squared)
        self.best_engine = ""   # "classical" / "bayesian" / "neural"

    @property
    def model_name(self) -> str:
        if self.best:
            return self.best.model_name
        return "N/A"

    @property
    def params(self) -> dict:
        if self.best:
            return self.best.params
        return {}

    @property
    def predicted(self) -> np.ndarray:
        if self.best:
            return self.best.predicted
        return np.array([])

    @property
    def r2(self) -> float:
        if self.best:
            return self.best.r2
        return 0.0

    @property
    def rmse(self) -> float:
        if self.best:
            return self.best.rmse
        return float('inf')

    def _engine_row(self, name: str, result) -> str:
        if result is None:
            return f"  {'❌ ' + name:<20} {'N/A':>8} {'N/A':>8} {'N/A':>8}"
        marker = " ← EN BEST" if name == self.best_engine else ""
        return (
            f"  {'✓ ' + name:<20} "
            f"{result.r2:>8.4f} "
            f"{result.rmse:>8.4f} "
            f"{result.model_name:>20}"
            f"{marker}"
        )

    def summary(self) -> str:
        lines = [
            "=" * 65,
            "  PharmODE — Multi-Engine Comparison Report",
            "=" * 65,
            f"  {'Engine':<20} {'R²':>8} {'RMSE':>8} {'Model':>20}",
            "-" * 65,
            self._engine_row("classical", self.classical),
            self._engine_row("bayesian",  self.bayesian),
            self._engine_row("neural",    self.neural),
            "=" * 65,
            f"  Recommended Engine : {self.best_engine.upper()}",
        ]

        if self.best_engine == "bayesian" and self.bayesian:
            lines.append("\n  Bayesian Parameter Distributions:")
            for param in self.bayesian.params_mean:
                mean = self.bayesian.params_mean[param]
                sd   = self.bayesian.params_sd.get(param, float('nan'))
                ci   = self.bayesian.params_ci.get(param, (float('nan'), float('nan')))
                lines.append(
                    f"    {param:<10}: {mean:.4f} ± {sd:.4f}  "
                    f"[{ci[0]:.4f}, {ci[1]:.4f}]"
                )
        elif self.best_engine == "classical" and self.classical:
            lines.append("\n  Classical parameters:")
            for param, val in self.classical.params.items():
                lines.append(f"    {param:<10}: {val:.4f}")

        lines.append("=" * 65)
        return "\n".join(lines)

    def export(self) -> dict:
        out = {"best_engine": self.best_engine}
        if self.classical:
            out["classical"] = self.classical.export()
        if self.bayesian:
            out["bayesian"]  = self.bayesian.to_dict()
        if self.neural:
            out["neural"]    = self.neural.to_dict()
        return out


# ─────────────────────────────────────────────
# Orchestrator
# ─────────────────────────────────────────────

class FitOrchestrator:
    """
    Coordinator managing the three engines.

    method options:
        'classical' — Classical ODE + Differential Evolution
        'bayesian'  — PyMC Bayesian MCMC
        'neural'    — PyTorch Neural ODE
        'all'       — All three, with comparison

    Example:
        orch = FitOrchestrator(time, conc, dose=100, route='oral', method='all')
        result = orch.run()
        print(result.summary())
    """

    VALID_METHODS = {"classical", "bayesian", "neural", "all"}

    def __init__(
        self,
        time: np.ndarray,
        concentration: np.ndarray,
        dose: float,
        route: str = "oral",
        method: str = "classical",
        model_name: Optional[str] = None,
        include_nonlinear: bool = False,
        # Bayesian settings
        max_iter: int = 1000,
        allow_flip_flop: bool = False,
        terminal_window_factor: float = 2.0,
        terminal_reject_factor: float = 5.0,
        n_draws: int = 1000,
        n_tune: int = 1000,
        n_chains: int = 4,
        # Neural ODE settings
        n_epochs: int = 1500,
        hidden_dim: int = 32,
        state_dim: int = 4,
        verbose: bool = False,
    ):
        if method not in self.VALID_METHODS:
            raise ValueError(
                f"Invalid method: '{method}'. "
                f"Options: {self.VALID_METHODS}"
            )

        self.time             = np.asarray(time, dtype=float)
        self.conc             = np.asarray(concentration, dtype=float)
        self.dose             = float(dose)
        self.route            = route.lower()
        self.method           = method
        self.model_name       = model_name
        self.include_nonlinear = include_nonlinear
        self.max_iter         = max_iter
        self.allow_flip_flop  = allow_flip_flop
        self.terminal_window_factor = terminal_window_factor
        self.terminal_reject_factor = terminal_reject_factor
        self.n_draws          = n_draws
        self.n_tune           = n_tune
        self.n_chains         = n_chains
        self.n_epochs         = n_epochs
        self.hidden_dim       = hidden_dim
        self.state_dim        = state_dim
        self.verbose          = verbose

    def _run_classical(self):
        from pharmode.models.selector import ModelSelector
        selector = ModelSelector(
            time=self.time,
            concentration=self.conc,
            dose=self.dose,
            route=self.route,
            include_nonlinear=self.include_nonlinear,
            max_iter=self.max_iter,
            allow_flip_flop=self.allow_flip_flop,
            terminal_window_factor=self.terminal_window_factor,
            terminal_reject_factor=self.terminal_reject_factor,
            verbose=self.verbose,
        )
        return selector.select()

    def _run_bayesian(self, model_name: Optional[str] = None):
        from pharmode.models.bayesian_engine import BayesianEngine
        engine = BayesianEngine(
            time=self.time,
            concentration=self.conc,
            dose=self.dose,
            route=self.route,
            model_name=model_name,
            n_draws=self.n_draws,
            n_tune=self.n_tune,
            n_chains=self.n_chains,
            verbose=self.verbose,
        )
        return engine.run()

    def _run_neural(self):
        from pharmode.models.neural_engine import NeuralODEEngine
        engine = NeuralODEEngine(
            time=self.time,
            concentration=self.conc,
            dose=self.dose,
            route=self.route,
            hidden_dim=self.hidden_dim,
            state_dim=self.state_dim,
            n_epochs=self.n_epochs,
            verbose=self.verbose,
        )
        return engine.run()

    def _select_best(self, results: dict):
        """Best-engine selection based on R²."""
        best_name   = None
        best_r2     = -float('inf')
        for name, result in results.items():
            if result is not None and result.r2 > best_r2:
                best_r2   = result.r2
                best_name = name
        return best_name

    def run(self):
        """
        Runs engines according to the selected method.

        Returns
        -------
        method='classical' → SelectionResult
        method='bayesian'  → BayesResult
        method='neural'    → NeuralResult
        method='all'       → ComparisonResult
        """

        if self.method == "classical":
            if self.verbose:
                print("→ Classical engine running...")
            return self._run_classical()

        elif self.method == "bayesian":
            if self.verbose:
                print("→ Bayesian engine running...")
            return self._run_bayesian(self.model_name)

        elif self.method == "neural":
            if self.verbose:
                print("→ Neural ODE engine running...")
            return self._run_neural()

        elif self.method == "all":
            cr = ComparisonResult()

            # 1. Classical
            if self.verbose:
                print("\n[1/3] Classical engine...")
            try:
                cr.classical = self._run_classical()
                classical_model = cr.classical.model_name
            except Exception as e:
                warnings.warn(f"Classical engine error: {e}")
                classical_model = None

            # 2. Bayesian (using classical model — faster convergence)
            if self.verbose:
                print("\n[2/3] Bayesian engine...")
            try:
                cr.bayesian = self._run_bayesian(classical_model)
            except Exception as e:
                warnings.warn(f"Bayesian engine error: {e}")

            # 3. Neural ODE
            if self.verbose:
                print("\n[3/3] Neural ODE engine...")
            try:
                cr.neural = self._run_neural()
            except Exception as e:
                warnings.warn(f"Neural ODE engine error: {e}")

            # Select best
            results = {
                "classical": cr.classical,
                "bayesian":  cr.bayesian,
                "neural":    cr.neural,
            }
            cr.best_engine = self._select_best(results)
            cr.best = results.get(cr.best_engine)

            return cr

"""
Automatic Model Selection
======================
Selects the most appropriate PK compartmental model automatically
based on data patterns and information criteria (AIC, BIC).

Process:
    1. NCA pre-analysis → t½ and absorption detection
    2. Candidate models are identified (by route)
    3. Each model is fitted with ODEs
    4. Compared using AIC/BIC
    5. Best model and parameters are returned
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import differential_evolution, minimize
from typing import Dict, List, Optional, Tuple
import warnings

from pharmode.models.compartmental import (
    ODE_REGISTRY,
    MODEL_PARAMS,
    MODEL_PARAM_BOUNDS,
    get_initial_conditions,
    get_plasma_concentration_index,
)


class FitResult:
    """Fit result for a single model."""

    def __init__(
        self,
        model_name: str,
        params: dict,
        aic: float,
        bic: float,
        rmse: float,
        r2: float,
        predicted: np.ndarray,
        success: bool,
        aicc: Optional[float] = None,
    ):
        self.model_name = model_name
        self.params = params
        self.aic = aic
        self.aicc = aic if aicc is None else aicc
        self.bic = bic
        self.rmse = rmse
        self.r2 = r2
        self.predicted = predicted
        self.terminal_status = "ok"
        self.success = success

    def __repr__(self):
        return (
            f"FitResult(model={self.model_name}, "
            f"AIC={self.aic:.2f}, BIC={self.bic:.2f}, "
            f"RMSE={self.rmse:.4f}, R²={self.r2:.4f})"
        )


class ModelSelector:
    """
    Automatic PK Model Selector.

    Usage:
        selector = ModelSelector(time, conc, dose, route='oral')
        best = selector.select()
        print(best.summary())
    """

    # Models to be tried (by route)
    CANDIDATE_MODELS = {
        "iv":   ["1cmt_iv", "2cmt_iv", "3cmt_iv"],
        "oral": ["1cmt_oral", "2cmt_oral", "3cmt_oral"],
        "sc":   ["1cmt_oral", "2cmt_oral"],   # SC is modelled like oral
        "im":   ["1cmt_oral", "2cmt_oral"],
    }

    # Non-linear models — optional, activated by user
    NONLINEAR_MODELS = {
        "iv":   ["1cmt_mm", "2cmt_mm", "tmdd"],
        "oral": ["1cmt_mm"],
    }

    def __init__(
        self,
        time: np.ndarray,
        concentration: np.ndarray,
        dose: float,
        route: str = "oral",
        include_nonlinear: bool = False,
        max_iter: int = 1000,
        allow_flip_flop: bool = False,
        terminal_window_factor: float = 2.0,
        terminal_reject_factor: float = 5.0,
        regimen=None,
        verbose: bool = False,
    ):
        self.time = np.asarray(time, dtype=float)
        self.conc = np.asarray(concentration, dtype=float)
        self.dose = float(dose)
        self.route = route.lower()
        self.include_nonlinear = include_nonlinear
        self.max_iter = max_iter
        self.allow_flip_flop = allow_flip_flop
        self.terminal_window_factor = float(terminal_window_factor)
        self.terminal_reject_factor = float(terminal_reject_factor)
        self.regimen = regimen
        self.verbose = verbose

        self.fit_results: List[FitResult] = []
        self.unestimable: List[FitResult] = []
        self.best_result: Optional[FitResult] = None

    def _get_candidates(self) -> List[str]:
        route_key = self.route if self.route in self.CANDIDATE_MODELS else "oral"
        candidates = self.CANDIDATE_MODELS[route_key].copy()
        if self.include_nonlinear:
            candidates += self.NONLINEAR_MODELS.get(route_key, [])
        return candidates

    def _solve_ode(self, model_name: str, params: dict, t_eval: np.ndarray) -> Optional[np.ndarray]:
        """
        Solves the ODE system and returns the plasma concentration profile.

        With a dosing regimen attached the multi-dose integrator is used
        instead, so that repeated doses, infusions and cycles are applied at
        their scheduled times rather than collapsed into a single input.
        """
        if self.regimen is not None:
            try:
                from pharmode.intake.multidose_solver import simulate_multidose
                out = simulate_multidose(model_name, params, self.regimen,
                                         t_eval=np.asarray(t_eval, dtype=float))
                conc = np.asarray(out["concentration"], dtype=float)
                if conc.shape != np.shape(t_eval):
                    # The integrator may return its own grid; align by time.
                    conc = np.interp(t_eval, out["time"], conc)
                return conc
            except Exception:
                return None

        try:
            y0 = get_initial_conditions(model_name, self.dose, params)
            ode_fn = ODE_REGISTRY[model_name]
            plasma_idx = get_plasma_concentration_index(model_name)

            sol = solve_ivp(
                fun=lambda t, y: ode_fn(t, y, params),
                t_span=(t_eval[0], t_eval[-1]),
                y0=y0,
                t_eval=t_eval,
                method="LSODA",      # Stiff + non-stiff adaptive solver
                rtol=1e-6,
                atol=1e-9,
                max_step=0.5,
            )

            if not sol.success:
                return None

            return sol.y[plasma_idx]

        except Exception:
            return None

    @staticmethod
    def _is_flip_flop(model_name: str, params: dict) -> bool:
        """
        True when an oral fit has landed on the flip-flop branch.

        For first-order absorption the concentration curve is unchanged if ka
        and ke are exchanged and the volume is rescaled, so the likelihood has
        two equivalent optima. The branch with ka < ke implies absorption
        slower than elimination, which is the rarer case and, when the
        optimiser reaches it by accident, produces a volume and half-life that
        are physiologically meaningless even though the fit looks excellent.

        Absorption-rate-limited drugs do exist, so this is treated as a
        constraint on the default fit rather than as an impossibility: it is
        reported, and can be allowed with `allow_flip_flop=True`.
        """
        if "ka" not in params:
            return False
        vd = params.get("Vd", params.get("Vd1"))
        cl = params.get("CL")
        if not vd or not cl:
            return False
        ke = cl / vd
        return params["ka"] < ke

    def _terminal_status(self, result: "FitResult") -> str:
        """
        How far the terminal phase of a candidate extends beyond the data.

        A half-life is estimated from a decline that was observed. When a
        candidate returns a terminal phase much longer than the sampling
        window, that phase was not measured: the optimiser has placed a slow
        compartment past the last observation, where nothing constrains it.
        Goodness of fit does not object, because the shape inside the window
        is unchanged, so the check has to be structural rather than
        statistical.

        Returns
        -------
        'ok'          within `terminal_window_factor` spans (default 2), the
                      same requirement that non-compartmental practice places
                      on a terminal slope, read in reverse
        'weak'        beyond that but within `terminal_reject_factor` spans
                      (default 5); the estimate stands and the validation
                      layer records the extrapolation
        'unestimable' beyond `terminal_reject_factor` spans; the candidate is
                      removed from the ranking, since the parameter that
                      distinguishes it from the simpler structure is set
                      entirely outside the observation window
        """
        from pharmode.models.equations import derived_quantities

        span = float(self.time[-1] - self.time[0])
        if span <= 0:
            return "ok"
        t_half = derived_quantities(result.model_name, result.params).get("t_half")
        if t_half is None or not np.isfinite(t_half):
            return "ok"
        if t_half <= self.terminal_window_factor * span:
            return "ok"
        if t_half <= self.terminal_reject_factor * span:
            return "weak"
        return "unestimable"

    def _objective(self, param_values: np.ndarray, model_name: str, param_names: List[str]) -> float:
        """
        Optimisation objective function.
        Parameters in log-space — prevents negative values.
        """
        params = {name: np.exp(val) for name, val in zip(param_names, param_values)}

        # Keep the search on the conventional branch unless asked otherwise.
        if not self.allow_flip_flop and self._is_flip_flop(model_name, params):
            return 1e10

        predicted = self._solve_ode(model_name, params, self.time)

        if predicted is None or np.any(np.isnan(predicted)) or np.any(predicted < 0):
            return 1e10

        # Log-space RMSE — equal weight to large and small values
        log_obs = np.log(np.clip(self.conc, 1e-10, None))
        log_pred = np.log(np.clip(predicted, 1e-10, None))
        return float(np.mean((log_obs - log_pred) ** 2))

    def _fit_model(self, model_name: str) -> Optional[FitResult]:
        """Fits a single model to the data."""
        if model_name not in MODEL_PARAMS:
            return None

        param_names = MODEL_PARAMS[model_name]
        bounds_dict = MODEL_PARAM_BOUNDS.get(model_name, {})

        # bounds in log space
        log_bounds = []
        for name in param_names:
            lo, hi = bounds_dict.get(name, (1e-4, 1e4))
            log_bounds.append((np.log(lo), np.log(hi)))

        if self.verbose:
            print(f"  fitting {model_name}...")

        try:
            # Global optimisation: Differential Evolution
            de_result = differential_evolution(
                func=self._objective,
                bounds=log_bounds,
                args=(model_name, param_names),
                maxiter=self.max_iter,
                tol=1e-8,
                seed=42,
                workers=1,
                polish=True,        # Polish with L-BFGS-B at the end
            )

            if not de_result.success and de_result.fun > 1e9:
                return None

            # Back-transform parameters
            best_params = {
                name: np.exp(val)
                for name, val in zip(param_names, de_result.x)
            }

            # Final prediction
            predicted = self._solve_ode(model_name, best_params, self.time)
            if predicted is None:
                return None

            # Statistics
            n = len(self.conc)
            k = len(param_names)
            residuals = self.conc - predicted
            ss_res = np.sum(residuals ** 2)
            ss_tot = np.sum((self.conc - np.mean(self.conc)) ** 2)
            r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0.0
            rmse = np.sqrt(np.mean(residuals ** 2))

            # AIC / BIC (log-likelihood based, Gaussian error assumption).
            # The residual variance is estimated from the data, so it counts
            # towards the parameter total alongside the structural parameters.
            sigma2 = ss_res / n
            log_lik = -n / 2 * np.log(2 * np.pi * sigma2) - ss_res / (2 * sigma2)
            k_total = k + 1
            aic = 2 * k_total - 2 * log_lik
            bic = k_total * np.log(n) - 2 * log_lik

            # A candidate cannot be estimated once its parameter count
            # reaches the number of observations, so it is dropped rather
            # than ranked.
            denom = n - k_total - 1
            if denom <= 0:
                return None

            # The small-sample correction (Hurvich & Tsai 1989) is reported
            # alongside AIC but is not used for ranking. At the ten to fifteen
            # observations an individual profile carries, its penalty term is
            # comparable to the criterion itself - for a two-compartment oral
            # model at n = 10 it adds 28 - and it removes correct structures
            # as readily as over-parameterised ones. Section "Terminal-phase
            # identifiability" in the README documents the comparison.
            aicc = aic + 2 * k_total * (k_total + 1) / denom

            return FitResult(
                model_name=model_name,
                params=best_params,
                aic=aic,
                aicc=aicc,
                bic=bic,
                rmse=rmse,
                r2=r2,
                predicted=predicted,
                success=True,
            )

        except Exception as e:
            if self.verbose:
                print(f"    ERROR: {e}")
            return None

    def select(self) -> "SelectionResult":
        """
        Fits all candidate models and selects the best one.
        Returns a SelectionResult.
        """
        candidates = self._get_candidates()

        if self.verbose:
            print(f"\nPharmODE Model Selection — {self.route.upper()} | {len(candidates)} candidate models")
            print("-" * 50)

        self.fit_results = []
        for model_name in candidates:
            result = self._fit_model(model_name)
            if result is not None:
                self.fit_results.append(result)

        if not self.fit_results:
            raise RuntimeError("No model could be fitted successfully. Check data and parameter bounds.")

        # Rank by AIC, then remove the candidates whose terminal phase lies
        # so far beyond the record that it cannot be estimated from it.
        self.fit_results.sort(key=lambda r: r.aic)
        for r in self.fit_results:
            r.terminal_status = self._terminal_status(r)

        estimable = [r for r in self.fit_results
                     if r.terminal_status != "unestimable"]
        self.unestimable = [r for r in self.fit_results
                            if r.terminal_status == "unestimable"]

        # Everything ruled out means the record is too short for any of the
        # candidates; the best available is reported and the validation layer
        # records why the estimate is weak.
        self.best_result = (estimable or self.fit_results)[0]

        if self.verbose:
            print(f"\n  Best model: {self.best_result.model_name}")
            print(f"  AIC={self.best_result.aic:.2f}, BIC={self.best_result.bic:.2f}, R²={self.best_result.r2:.4f}")

        return SelectionResult(
            best=self.best_result,
            all_results=self.fit_results,
            time=self.time,
            conc=self.conc,
            dose=self.dose,
            route=self.route,
        )


class SelectionResult:
    """Carries and reports model selection results."""

    def __init__(
        self,
        best: FitResult,
        all_results: List[FitResult],
        time: np.ndarray,
        conc: np.ndarray,
        dose: float,
        route: str,
    ):
        self.best = best
        self.all_results = all_results
        self.time = time
        self.conc = conc
        self.dose = dose
        self.route = route

    @property
    def model_name(self) -> str:
        return self.best.model_name

    @property
    def params(self) -> dict:
        return self.best.params

    @property
    def aic(self) -> float:
        return self.best.aic

    @property
    def bic(self) -> float:
        return self.best.bic

    @property
    def r2(self) -> float:
        return self.best.r2

    @property
    def rmse(self) -> float:
        return self.best.rmse

    @property
    def predicted(self) -> np.ndarray:
        return self.best.predicted

    @property
    def equation(self) -> str:
        """The identified model written out, with fitted values substituted."""
        from pharmode.models.equations import fitted_equation
        return fitted_equation(self.best.model_name, self.best.params, self.dose)

    def summary(self) -> str:
        lines = [
            "=" * 55,
            "  PharmODE — Automatic Model Selection Result",
            "=" * 55,
            f"  Selected Model : {self.best.model_name}",
            f"  Route          : {self.route.upper()}",
            f"  Dose          : {self.dose}",
            "-" * 55,
            "  Parameters:",
        ]
        for name, val in self.best.params.items():
            lines.append(f"    {name:<10}: {val:>12.6f}")
        lines += ["-" * 55, self.equation]
        lines += [
            "-" * 55,
            "  Goodness-of-Fit Statistics:",
            f"    AIC   : {self.best.aic:>10.4f}",
            f"    AICc  : {self.best.aicc:>10.4f}   (reported, not used for ranking)",
            f"    BIC   : {self.best.bic:>10.4f}",
            f"    RMSE  : {self.best.rmse:>10.4f}",
            f"    R²    : {self.best.r2:>10.4f}",
            "-" * 55,
            "  Comparison Table (ranked by AIC):",
            f"    {'Model':<20} {'AIC':>8} {'AICc':>8} {'BIC':>8} {'R²':>8}  note",
        ]
        for r in self.all_results:
            if r.model_name == self.best.model_name:
                note = "selected"
            elif getattr(r, "terminal_status", "ok") == "unestimable":
                note = "terminal phase outside record"
            elif getattr(r, "terminal_status", "ok") == "weak":
                note = "terminal phase extrapolated"
            else:
                note = ""
            lines.append(
                f"    {r.model_name:<20} {r.aic:>8.2f} {r.aicc:>8.2f} "
                f"{r.bic:>8.2f} {r.r2:>8.4f}  {note}"
            )
        lines.append("=" * 55)
        return "\n".join(lines)

    def export(self) -> dict:
        """Returns results as JSON/dict — for downstream integration."""
        return {
            "model_name":  self.best.model_name,
            "route":       self.route,
            "dose":        self.dose,
            "params":      self.best.params,
            "goodness_of_fit": {
                "aicc": self.best.aicc,
                "aic":  self.best.aic,
                "bic":  self.best.bic,
                "rmse": self.best.rmse,
                "r2":   self.best.r2,
            },
            "time":      self.time.tolist(),
            "observed":  self.conc.tolist(),
            "predicted": self.best.predicted.tolist(),
            "all_models": [
                {
                    "model_name": r.model_name,
                    "aicc": r.aicc,
                    "aic": r.aic,
                    "terminal_status": getattr(r, "terminal_status", "ok"),
                    "bic": r.bic,
                    "r2": r.r2,
                    "rmse": r.rmse,
                    "params": r.params,
                }
                for r in self.all_results
            ],
        }

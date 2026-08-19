"""
Metabolite Parameter Estimator
================================
Automatically estimates parameters from
parent drug + metabolite concentration data.

Usage:
    from pharmode.metabolite.fitter import MetaboliteFitter

    fitter = MetaboliteFitter(
        time=time,
        parent_conc=parent_conc,
        metabolite_conc=metabolite_conc,
        dose=100,
        model_name='linear_chain_oral',
    )
    result = fitter.fit()
    print(result.summary())
"""

import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import differential_evolution
from typing import Dict, List, Optional, Tuple
import warnings

from pharmode.metabolite.models import (
    METABOLITE_ODE_REGISTRY,
    METABOLITE_PARAMS,
    METABOLITE_PARAM_BOUNDS,
    MODEL_INDICES,
    get_metabolite_initial_conditions,
)


class MetaboliteResult:
    """Metabolite fit result."""

    def __init__(
        self,
        model_name: str,
        params: dict,
        time: np.ndarray,
        parent_obs: np.ndarray,
        metabolite_obs: list,           # separate array for each metabolite
        parent_pred: np.ndarray,
        metabolite_pred: list,
        r2_parent: float,
        r2_metabolites: list,
        rmse_parent: float,
        rmse_metabolites: list,
        aic: float,
    ):
        self.model_name       = model_name
        self.params           = params
        self.time             = time
        self.parent_obs       = parent_obs
        self.metabolite_obs   = metabolite_obs
        self.parent_pred      = parent_pred
        self.metabolite_pred  = metabolite_pred
        self.r2_parent        = r2_parent
        self.r2_metabolites   = r2_metabolites
        self.rmse_parent      = rmse_parent
        self.rmse_metabolites = rmse_metabolites
        self.aic              = aic

    def summary(self) -> str:
        lines = [
            "=" * 58,
            "  PharmODE — Metabolite Model Result",
            "=" * 58,
            f"  Model       : {self.model_name}",
            f"  R² (anne)   : {self.r2_parent:.4f}",
            f"  RMSE (anne) : {self.rmse_parent:.4f}",
            f"  AIC         : {self.aic:.2f}",
        ]
        for i, (r2, rmse) in enumerate(zip(self.r2_metabolites, self.rmse_metabolites)):
            lines.append(f"  R² (met {i+1}) : {r2:.4f}  RMSE: {rmse:.4f}")
        lines.append("-" * 58)
        lines.append("  Parameters:")
        for name, val in self.params.items():
            lines.append(f"    {name:<12}: {val:.6f}")
        lines.append("=" * 58)
        return "\n".join(lines)

    def export(self) -> dict:
        return {
            "model_name":      self.model_name,
            "params":          self.params,
            "r2_parent":       self.r2_parent,
            "r2_metabolites":  self.r2_metabolites,
            "rmse_parent":     self.rmse_parent,
            "rmse_metabolites": self.rmse_metabolites,
            "aic":             self.aic,
            "time":            self.time.tolist(),
            "parent_pred":     self.parent_pred.tolist(),
            "metabolite_pred": [m.tolist() for m in self.metabolite_pred],
        }


class MetaboliteFitter:
    """
    Simultaneous parent + metabolite parameter estimator.

    Usage:
        fitter = MetaboliteFitter(
            time=time,
            parent_conc=parent_conc,
            metabolite_conc=met_conc,     # single metabolite
            dose=100,
            model_name='linear_chain_oral',
        )
        result = fitter.fit()

    Multiple metabolite:
        fitter = MetaboliteFitter(
            time=time,
            parent_conc=parent_conc,
            metabolite_conc=[met1_conc, met2_conc],  # list
            dose=100,
            model_name='sequential_chain_oral',
        )
    """

    def __init__(
        self,
        time: np.ndarray,
        parent_conc: np.ndarray,
        metabolite_conc,               # ndarray or list of ndarrays
        dose: float,
        model_name: str = "linear_chain_oral",
        max_iter: int = 800,
        weight_metabolite: float = 1.0,  # metabolite data weight
        verbose: bool = False,
    ):
        self.time      = np.asarray(time, dtype=float)
        self.parent    = np.asarray(parent_conc, dtype=float)
        self.dose      = float(dose)
        self.model_name = model_name
        self.max_iter  = max_iter
        self.weight_met = weight_metabolite
        self.verbose    = verbose

        # Metabolite data — normalise to a list
        if isinstance(metabolite_conc, np.ndarray) and metabolite_conc.ndim == 1:
            self.metabolites = [metabolite_conc]
        elif isinstance(metabolite_conc, list):
            self.metabolites = [np.asarray(m, dtype=float) for m in metabolite_conc]
        else:
            self.metabolites = [np.asarray(metabolite_conc, dtype=float)]

        if model_name not in METABOLITE_ODE_REGISTRY:
            raise ValueError(
                f"Unknown metabolite model: '{model_name}'.\n"
                f"Available: {list(METABOLITE_ODE_REGISTRY.keys())}"
            )

        self._indices = MODEL_INDICES[model_name]
        self._param_names = METABOLITE_PARAMS[model_name]

    def _solve(self, params: dict) -> Optional[np.ndarray]:
        """Solve the ODE, return the full state vector."""
        try:
            y0     = get_metabolite_initial_conditions(self.model_name, self.dose, params)
            ode_fn = METABOLITE_ODE_REGISTRY[self.model_name]
            sol    = solve_ivp(
                fun=lambda t, y: ode_fn(t, y, params),
                t_span=(self.time[0], self.time[-1]),
                y0=y0,
                t_eval=self.time,
                method="LSODA",
                rtol=1e-5,
                atol=1e-8,
            )
            if sol.success:
                return sol.y   # shape: [n_states, n_time]
            return None
        except Exception:
            return None

    def _objective(self, log_param_values: np.ndarray) -> float:
        """
        Combined objective function.
        Log-space RMSE for parent drug + all metabolites.
        """
        params = {
            name: np.exp(val)
            for name, val in zip(self._param_names, log_param_values)
        }
        sol = self._solve(params)
        if sol is None:
            return 1e10

        # Parent drug contribution
        p_idx  = self._indices["parent"]
        parent_pred = np.clip(sol[p_idx], 1e-10, None)
        log_p_obs   = np.log(np.clip(self.parent, 1e-10, None))
        log_p_pred  = np.log(parent_pred)
        loss = float(np.mean((log_p_obs - log_p_pred) ** 2))

        # Metabolite contributions
        for i, (m_idx, m_obs) in enumerate(
            zip(self._indices["metabolites"], self.metabolites)
        ):
            if m_idx < sol.shape[0]:
                met_pred    = np.clip(sol[m_idx], 1e-10, None)
                log_m_obs   = np.log(np.clip(m_obs, 1e-10, None))
                log_m_pred  = np.log(met_pred)
                loss += self.weight_met * float(np.mean((log_m_obs - log_m_pred) ** 2))

        return loss

    def fit(self) -> MetaboliteResult:
        """Parameter estimation with Differential Evolution."""

        # log-space bounds
        log_bounds = []
        for name in self._param_names:
            lo, hi = METABOLITE_PARAM_BOUNDS.get(name, (1e-4, 1e4))
            log_bounds.append((np.log(lo), np.log(hi)))

        if self.verbose:
            print(f"  Metabolite fit: {self.model_name}, {len(self._param_names)} parameters")

        result = differential_evolution(
            func=self._objective,
            bounds=log_bounds,
            maxiter=self.max_iter,
            tol=1e-8,
            seed=42,
            polish=True,
            workers=1,
        )

        best_params = {
            name: np.exp(val)
            for name, val in zip(self._param_names, result.x)
        }

        # Final solution
        sol = self._solve(best_params)
        if sol is None:
            raise RuntimeError("Metabolite ODE solution failed.")

        p_idx       = self._indices["parent"]
        parent_pred = np.clip(sol[p_idx], 0, None)

        met_preds = []
        for m_idx in self._indices["metabolites"]:
            if m_idx < sol.shape[0]:
                met_preds.append(np.clip(sol[m_idx], 0, None))
            else:
                met_preds.append(np.zeros_like(self.time))

        # Statistics
        def _r2(obs, pred):
            ss_res = np.sum((obs - pred) ** 2)
            ss_tot = np.sum((obs - np.mean(obs)) ** 2)
            return float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0

        def _rmse(obs, pred):
            return float(np.sqrt(np.mean((obs - pred) ** 2)))

        r2_parent   = _r2(self.parent, parent_pred)
        rmse_parent = _rmse(self.parent, parent_pred)

        r2_mets   = [_r2(obs, pred) for obs, pred in zip(self.metabolites, met_preds)]
        rmse_mets = [_rmse(obs, pred) for obs, pred in zip(self.metabolites, met_preds)]

        # AIC
        n    = len(self.time) * (1 + len(self.metabolites))
        k    = len(self._param_names)
        ss   = sum((self.parent - parent_pred) ** 2)
        for obs, pred in zip(self.metabolites, met_preds):
            ss += sum((obs - pred) ** 2)
        sigma2  = ss / n
        log_lik = -n / 2 * np.log(2 * np.pi * sigma2 + 1e-10) - ss / (2 * sigma2 + 1e-10)
        aic     = float(2 * k - 2 * log_lik)

        return MetaboliteResult(
            model_name=self.model_name,
            params=best_params,
            time=self.time,
            parent_obs=self.parent,
            metabolite_obs=self.metabolites,
            parent_pred=parent_pred,
            metabolite_pred=met_preds,
            r2_parent=r2_parent,
            r2_metabolites=r2_mets,
            rmse_parent=rmse_parent,
            rmse_metabolites=rmse_mets,
            aic=aic,
        )


def auto_select_metabolite_model(
    time: np.ndarray,
    parent_conc: np.ndarray,
    metabolite_conc,
    dose: float,
    route: str = "oral",
    n_metabolites: int = 1,
    verbose: bool = False,
) -> MetaboliteResult:
    """
    Automatic metabolite model selection.
    Selects and fits the most appropriate model based on
    metabolite count and route of administration.

    Parameters
    ----------
    n_metabolites : 1 = single, 2 = dual (sequential or parallel)
    """
    if n_metabolites == 1:
        candidates = [
            f"linear_chain_{route}" if route in ("oral", "iv") else "linear_chain_oral",
            "linear_chain_2cmt_oral" if route == "oral" else "linear_chain_iv",
        ]
    else:
        candidates = ["sequential_chain_oral", "parallel_chain_oral"]

    best_result = None
    best_aic    = float("inf")

    for model_name in candidates:
        if model_name not in METABOLITE_ODE_REGISTRY:
            continue
        try:
            fitter = MetaboliteFitter(
                time=time,
                parent_conc=parent_conc,
                metabolite_conc=metabolite_conc,
                dose=dose,
                model_name=model_name,
                max_iter=500,
                verbose=verbose,
            )
            result = fitter.fit()
            if verbose:
                print(f"  {model_name}: AIC={result.aic:.2f}, R²(parent)={result.r2_parent:.4f}")
            if result.aic < best_aic:
                best_aic    = result.aic
                best_result = result
        except Exception as e:
            if verbose:
                print(f"  {model_name} skipped: {e}")

    if best_result is None:
        raise RuntimeError("No metabolite model could be fitted.")

    return best_result

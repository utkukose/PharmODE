"""
Bayesian Engine — Parameter Estimation with PyMC
============================================
Learns parameters as distributions rather than point estimates.

Classical:  CL = 2.3
Bayesian: CL ~ Normal(μ=2.3, σ=0.4)  →  95% CI: [1.6, 3.1]

Advantages:
- Quantifies uncertainty numerically
- Produces meaningful results even with sparse data
- More robust confidence intervals than bootstrap
- Validation via posterior predictive checks
"""

import numpy as np
import warnings
from typing import Dict, List, Optional, Tuple

# PyMC is imported lazily so the library still works without it
try:
    import pymc as pm
    import pytensor.tensor as pt
    from pytensor.graph.op import Op
    PYMC_AVAILABLE = True
except ImportError:  # pragma: no cover
    PYMC_AVAILABLE = False
    pm = None
    pt = None

    class Op:  # placeholder so the module still imports
        pass

from scipy.integrate import solve_ivp
from pharmode.models.compartmental import (
    ODE_REGISTRY,
    MODEL_PARAMS,
    MODEL_PARAM_BOUNDS,
    get_initial_conditions,
    get_plasma_concentration_index,
)
from pharmode.models.selector import ModelSelector


class BayesResult:
    """Bayesian engine output."""

    def __init__(
        self,
        model_name: str,
        params_mean: dict,
        params_sd: dict,
        params_ci: dict,          # 95% HDI
        predicted_mean: np.ndarray,
        predicted_ci: Tuple[np.ndarray, np.ndarray],
        trace=None,               # ArviZ InferenceData
        r2: float = 0.0,
        rmse: float = 0.0,
        time: Optional[np.ndarray] = None,
        conc: Optional[np.ndarray] = None,
        dose: float = 0.0,
        route: str = "oral",
        r_hat: Optional[dict] = None,
        ess: Optional[dict] = None,
    ):
        self.model_name      = model_name
        self.params_mean     = params_mean
        self.params_sd       = params_sd
        self.params_ci       = params_ci
        self.predicted_mean  = predicted_mean
        self.predicted_ci    = predicted_ci
        self.trace           = trace
        self.r2              = r2
        self.rmse            = rmse

        # The observed data is carried on the result so that the validation
        # and interpretability layers can consume a Bayesian fit exactly as
        # they consume a classical one.
        self.time  = np.asarray(time) if time is not None else None
        self.conc  = np.asarray(conc) if conc is not None else None
        self.dose  = dose
        self.route = route

        # Convergence diagnostics per parameter
        self.r_hat = r_hat or {}
        self.ess   = ess or {}

        # SelectionResult-compatible surface
        self.params    = params_mean
        self.predicted = predicted_mean
        self.aic       = np.nan
        self.bic       = np.nan

    @property
    def converged(self) -> bool:
        """
        True when every parameter has r-hat below 1.01 and a bulk effective
        sample size of at least 400, the thresholds recommended by
        Vehtari et al. (2021). Unknown diagnostics count as not converged.
        """
        if not self.r_hat:
            return False
        vals = list(self.r_hat.values()) + list(self.ess.values())
        if any(np.isnan(v) for v in vals):
            return False
        return (max(self.r_hat.values()) < 1.01
                and min(self.ess.values()) >= 400)

    def convergence_report(self) -> str:
        """Per-parameter r-hat and effective sample size."""
        if not self.r_hat:
            return "  Convergence diagnostics unavailable (ArviZ not installed)."
        lines = [f"  {'Parameter':<10} {'r-hat':>8} {'ESS bulk':>10}  status"]
        for p_ in self.r_hat:
            rh = self.r_hat[p_]
            es = self.ess.get(p_, float("nan"))
            ok = (not np.isnan(rh) and rh < 1.01
                  and not np.isnan(es) and es >= 400)
            lines.append(
                f"  {p_:<10} {rh:>8.4f} {es:>10.0f}  {'ok' if ok else 'not converged'}"
            )
        return "\n".join(lines)

    @property
    def equation(self) -> str:
        """The identified model written out, at posterior mean parameters."""
        from pharmode.models.equations import fitted_equation
        return fitted_equation(self.model_name, self.params, self.dose or None)

    def summary(self) -> str:
        lines = [
            "=" * 58,
            "  PharmODE — Bayesian Parameter Estimation (PyMC)",
            "=" * 58,
            f"  Model  : {self.model_name}",
            f"  R²     : {self.r2:.4f}",
            f"  RMSE   : {self.rmse:.4f}",
            "-" * 58,
            f"  {'Parameter':<10} {'Mean':>10} {'SD':>8} {'95% CI low':>12} {'95% CI high':>12}",
            "-" * 58,
        ]
        for param in self.params_mean:
            mean = self.params_mean[param]
            sd   = self.params_sd.get(param, np.nan)
            ci   = self.params_ci.get(param, (np.nan, np.nan))
            lines.append(
                f"  {param:<10} {mean:>10.4f} {sd:>8.4f} {ci[0]:>12.4f} {ci[1]:>12.4f}"
            )
        lines.append("-" * 58)
        lines.append(self.equation)
        if self.r_hat:
            lines.append("-" * 58)
            lines.append("  Convergence:")
            lines.append(self.convergence_report())
            if not self.converged:
                lines.append("")
                lines.append("  The chains have not converged. Treat these")
                lines.append("  intervals as unreliable and re-run with more")
                lines.append("  draws, e.g. n_draws=4000, n_tune=4000.")
        lines.append("=" * 58)
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "model_name":    self.model_name,
            "params_mean":   self.params_mean,
            "params_sd":     self.params_sd,
            "params_ci":     {k: list(v) for k, v in self.params_ci.items()},
            "r2":            self.r2,
            "rmse":          self.rmse,
            "predicted":     self.predicted_mean.tolist(),
        }


class _ODELogLikeOp(Op):
    """
    Wraps the numpy ODE solve and its Gaussian log-likelihood as a
    PyTensor Op so that PyMC can evaluate it inside a model graph.

    Inputs
    ------
    theta : dvector — parameters in log space
    sigma : dscalar — observation noise standard deviation

    Output
    ------
    dscalar — total log-likelihood
    """

    def __init__(self, engine, param_names):
        # Declared on the instance rather than the class body so that the
        # module still imports when PyTensor is unavailable.
        self.itypes = [pt.dvector, pt.dscalar]
        self.otypes = [pt.dscalar]
        self._engine = engine
        self._names  = list(param_names)

    def perform(self, node, inputs, outputs):
        log_theta, sigma = inputs
        params = {
            name: float(np.exp(v))
            for name, v in zip(self._names, np.asarray(log_theta).ravel())
        }
        pred = self._engine._ode_predict(params)

        if pred is None or np.any(~np.isfinite(pred)):
            outputs[0][0] = np.array(-1e10)
            return

        s = float(sigma) + 1e-12
        resid = self._engine.conc - pred
        ll = -0.5 * np.sum((resid / s) ** 2 + np.log(2.0 * np.pi * s ** 2))
        if not np.isfinite(ll):
            ll = -1e10
        outputs[0][0] = np.array(float(ll))


class BayesianEngine:
    """
    PyMC-based Bayesian PK parameter estimation.

    Usage:
        engine = BayesianEngine(time, conc, dose, route='oral')
        result = engine.run()
        print(result.summary())
    """

    def __init__(
        self,
        time: np.ndarray,
        concentration: np.ndarray,
        dose: float,
        route: str = "oral",
        model_name: Optional[str] = None,   # None → determined by classical selector first
        n_draws: int = 1000,
        n_tune: int = 1000,
        n_chains: int = 4,
        cores: int = 1,
        verbose: bool = False,
    ):
        if not PYMC_AVAILABLE:
            raise ImportError(
                "The Bayesian engine requires PyMC.\n"
                "Install it with:  pip install pharmode[bayesian]"
            )

        self.time    = np.asarray(time, dtype=float)
        self.conc    = np.asarray(concentration, dtype=float)
        self.dose    = float(dose)
        self.route   = route.lower()
        self.n_draws  = n_draws
        self.n_tune   = n_tune
        self.n_chains = n_chains
        self.cores    = max(1, int(cores))
        self.verbose  = verbose

        # If no model name given, determine via classical selector
        if model_name is None:
            selector = ModelSelector(
                time=self.time,
                concentration=self.conc,
                dose=self.dose,
                route=self.route,
                verbose=False,
            )
            sel = selector.select()
            self.model_name = sel.model_name
            self._classical_params = sel.params  # used as prior centre
        else:
            self.model_name = model_name
            self._classical_params = None

    def _ode_predict(self, params: dict) -> np.ndarray:
        """ODE solution — numpy-based."""
        try:
            y0      = get_initial_conditions(self.model_name, self.dose, params)
            ode_fn  = ODE_REGISTRY[self.model_name]
            p_idx   = get_plasma_concentration_index(self.model_name)
            sol = solve_ivp(
                fun=lambda t, y: ode_fn(t, y, params),
                t_span=(self.time[0], self.time[-1]),
                y0=y0,
                t_eval=self.time,
                method="LSODA",
                rtol=1e-5,
                atol=1e-8,
            )
            if sol.success:
                return np.clip(sol.y[p_idx], 0, None)
            return np.full_like(self.time, np.nan)
        except Exception:
            return np.full_like(self.time, np.nan)

    def _build_prior_centers(self) -> dict:
        """
        Determine prior centres.
        Use classical estimate if available, otherwise use defaults.
        """
        bounds = MODEL_PARAM_BOUNDS.get(self.model_name, {})
        centers = {}

        for param in MODEL_PARAMS[self.model_name]:
            if self._classical_params and param in self._classical_params:
                centers[param] = self._classical_params[param]
            else:
                lo, hi = bounds.get(param, (0.01, 100))
                centers[param] = np.sqrt(lo * hi)  # geometric mean

        return centers

    def run(self) -> BayesResult:
        """
        Runs MCMC sampling.

        The ODE solve is a black box with no analytical gradient, so it is
        wrapped in a custom PyTensor Op and sampled with a gradient-free
        step method (DEMetropolisZ). Priors are log-normal, which keeps all
        rate and volume parameters strictly positive.
        """
        param_names = MODEL_PARAMS[self.model_name]
        centers     = self._build_prior_centers()

        if self.verbose:
            print(f"  Bayesian engine: {self.model_name}, "
                  f"{self.n_draws} draws x {self.n_chains} chains")

        log_like_op = _ODELogLikeOp(self, param_names)
        sigma_guess = float(np.std(self.conc)) + 1e-6

        with pm.Model():
            # Log-normal priors — parameters are strictly positive
            log_params = [
                pm.Normal(f"log_{p}", mu=float(np.log(centers[p])), sigma=1.0)
                for p in param_names
            ]
            theta = pt.stack(log_params)

            # Observation noise
            sigma = pm.HalfNormal("sigma", sigma=sigma_guess)

            # Gaussian likelihood evaluated through the numpy ODE solver
            pm.Potential("likelihood", log_like_op(theta, sigma))

            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                sample_kwargs = dict(
                    draws=self.n_draws,
                    tune=self.n_tune,
                    chains=self.n_chains,
                    cores=self.cores,
                    step=pm.DEMetropolisZ(),
                    return_inferencedata=True,
                )
                try:
                    trace = pm.sample(progressbar=self.verbose, **sample_kwargs)
                except ModuleNotFoundError:
                    # PyMC's rich progress bar pulls in matplotlib for its
                    # colour handling. Sampling itself does not need it, so
                    # fall back to a plain run rather than failing outright.
                    trace = pm.sample(progressbar=False, **sample_kwargs)


        # Extract posterior statistics
        params_mean = {}
        params_sd   = {}
        params_ci   = {}

        for param in param_names:
            samples = np.exp(
                trace.posterior[f"log_{param}"].values.flatten()
            )
            params_mean[param] = float(np.mean(samples))
            params_sd[param]   = float(np.std(samples))
            params_ci[param]   = (
                float(np.percentile(samples, 2.5)),
                float(np.percentile(samples, 97.5)),
            )

        # Convergence diagnostics. A gradient-free sampler mixes slowly, so
        # these are reported on the result rather than left to scroll past in
        # the sampler's own log — a posterior that has not converged should
        # not be presented as a parameter estimate.
        r_hat, ess = {}, {}
        try:
            import arviz as az
            summ = az.summary(
                trace,
                var_names=[f"log_{p_}" for p_ in param_names],
                kind="diagnostics",
            )
            for p_ in param_names:
                row = summ.loc[f"log_{p_}"]
                r_hat[p_] = float(row.get("r_hat", np.nan))
                ess[p_]   = float(row.get("ess_bulk", np.nan))
        except Exception:
            r_hat = {p_: float("nan") for p_ in param_names}
            ess   = {p_: float("nan") for p_ in param_names}

        # Final prediction (at posterior mean parameters)
        predicted_mean = self._ode_predict(params_mean)

        # Posterior predictive band (drawn from multiple posterior samples)
        n_post_samples = min(200, self.n_draws)
        post_preds = []
        for i in range(n_post_samples):
            idx = np.random.randint(0, self.n_draws * self.n_chains)
            sample_params = {}
            for param in param_names:
                all_samples = np.exp(
                    trace.posterior[f"log_{param}"].values.flatten()
                )
                sample_params[param] = float(all_samples[idx % len(all_samples)])
            pred = self._ode_predict(sample_params)
            if not np.any(np.isnan(pred)):
                post_preds.append(pred)

        if post_preds:
            post_preds = np.array(post_preds)
            pred_lo = np.percentile(post_preds, 2.5, axis=0)
            pred_hi = np.percentile(post_preds, 97.5, axis=0)
        else:
            pred_lo = predicted_mean
            pred_hi = predicted_mean

        # Goodness-of-fit statistics
        residuals = self.conc - predicted_mean
        ss_res = np.sum(residuals ** 2)
        ss_tot = np.sum((self.conc - np.mean(self.conc)) ** 2)
        r2   = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0
        rmse = float(np.sqrt(np.mean(residuals ** 2)))

        return BayesResult(
            model_name=self.model_name,
            params_mean=params_mean,
            params_sd=params_sd,
            params_ci=params_ci,
            predicted_mean=predicted_mean,
            predicted_ci=(pred_lo, pred_hi),
            trace=trace,
            r2=r2,
            rmse=rmse,
            time=self.time,
            conc=self.conc,
            dose=self.dose,
            route=self.route,
            r_hat=r_hat,
            ess=ess,
        )

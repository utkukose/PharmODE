"""
PharmODE Core API
============================
Universal PK/PD modelling library — main entry point.

pm.fit()          — Automatic PK model identification
pm.simulate()     — Single-dose simulation
pm.simulate_md()  — Multi-dose simulation
pm.pkpd()         — PK + PD tam pipeline
"""

import numpy as np
from typing import Optional, Dict, List

from pharmode.pk.nca import NCA
from pharmode.models.orchestrator import FitOrchestrator
from pharmode.models.selector import ModelSelector
from pharmode.validation.validator import Validator
from pharmode.xai.explainer import XAIAnalyzer
from pharmode.intake.dosing_regimen import DosingRegimen
from pharmode.intake.multidose_solver import simulate_multidose, compute_steady_state_metrics
from pharmode.intake.drug_profile import DrugProfile
from pharmode.pd.models import PDModel
from pharmode.population.covariates import PopulationScaler


class PharmODEResult:
    """Complete result returned by pm.fit()."""

    def __init__(self, nca, model, validation, interpretability,
                 drug_profile=None, regimen=None):
        self.nca              = nca
        self.model            = model
        self.validation       = validation
        self.interpretability = interpretability
        self.drug_profile     = drug_profile
        self.regimen          = regimen

    @property
    def model_name(self) -> str:
        return self.model.model_name

    @property
    def params(self) -> dict:
        return self.model.params

    @property
    def score(self) -> float:
        return self.validation.score if self.validation else 0.0

    def summary(self) -> str:
        lines = ["\n" + "█" * 58,
                 "  PharmODE — Full Analysis Summary",
                 "█" * 58]
        if self.drug_profile:
            lines.append("\n[0] Drug Profile\n" + self.drug_profile.summary())
        if self.regimen:
            lines.append("\n[+] Dosing Regimen\n" + self.regimen.summary())
        lines.append("\n[1/4] NCA\n" + self.nca.summary())
        lines.append("\n[2/4] Model\n" + self.model.summary())
        if self.validation:
            lines.append("\n[3/4] Validation\n" + self.validation.summary())
        if self.interpretability:
            lines.append("\n[4/4] Interpretability\n" + self.interpretability.summary())
        return "\n".join(lines)

    def export(self) -> dict:
        out = {
            "nca":   self.nca.to_dict(),
            "model": self.model.export() if hasattr(self.model, 'export') else self.model.to_dict(),
        }
        if self.validation:
            out["validation"] = {
                "score":           self.validation.score,
                "statistical":     self.validation.statistical,
                "pharmacological": self.validation.pharmacological,
                "issues":          self.validation.issues,
            }
        if self.interpretability:
            out["interpretability"] = {"sensitivity": self.interpretability.sensitivity}
        if self.drug_profile:
            out["drug_profile"] = {
                "drug_type": self.drug_profile.drug_type,
                "route":     self.drug_profile.route,
                "population": self.drug_profile.population,
            }
        return out


def fit(
    time,
    concentration,
    dose: float,
    route: str = "oral",
    method: str = "classical",
    drug_type: Optional[str] = None,
    population: Optional[str] = None,
    include_nonlinear: bool = False,
    run_bootstrap: bool = False,
    run_interpretability: bool = True,
    max_iter: int = 1000,
    allow_flip_flop: bool = False,
    terminal_window_factor: float = 2.0,
    terminal_reject_factor: float = 5.0,
    n_draws: int = 1000,
    n_tune: int = 1000,
    n_chains: int = 4,
    n_epochs: int = 1500,
    hidden_dim: int = 32,
    verbose: bool = False,
) -> PharmODEResult:
    """
    PharmODE main fitting function.

    Parameters
    ----------
    time         : Time points
    concentration: Plasma concentration
    dose         : Administered dose
    route        : 'iv', 'oral', 'sc', 'im', 'inhaled', 'topical'
    method       : 'classical' | 'bayesian' | 'neural' | 'all'
    max_iter     : Differential Evolution iterations for the classical
                   engine. Lower values fit faster and are usually enough
                   for exploratory work; raise it for a final fit.
    terminal_window_factor : Multiple of the observation span within which a
                      terminal half-life is treated as measured rather than
                      extrapolated. Beyond it the fit is flagged.
    terminal_reject_factor : Multiple of the observation span beyond which a
                      candidate structure is removed from the ranking, its
                      slowest phase being unconstrained by the data.
    allow_flip_flop : Permit oral fits where ka < ke. Off by default,
                   because that branch fits the data equally well while
                   returning a volume and half-life that are not
                   interpretable. Enable it only for drugs known to be
                   absorption-rate-limited.
    drug_type    : 'small_molecule' | 'biologic' | 'chemotherapy' | ...
                   (None → automatic, based on route)
    population   : 'adult' | 'pediatric' | 'elderly' | 'renal' | 'hepatic'

    Example
    -----
    >>> result = pm.fit(time, conc, dose=100, route='oral',
    ...                 drug_type='small_molecule')
    >>> result = pm.fit(time, conc, dose=500, route='iv',
    ...                 drug_type='biologic', method='bayesian')
    """
    time          = np.asarray(time, dtype=float)
    concentration = np.asarray(concentration, dtype=float)

    # Build drug profile
    drug_profile = None
    if drug_type:
        drug_profile = DrugProfile(
            drug_type=drug_type,
            route=route,
            population=population or "adult",
        )
        # Automatically enable non-linear models by drug type
        if drug_profile.include_nonlinear:
            include_nonlinear = True
        if verbose:
            print(drug_profile.summary())
            for w in drug_profile.warnings():
                print(f"  ⚠ {w}")

    # NCA
    if verbose:
        print("→ Step 1/4: Running NCA...")
    nca_result = NCA(time, concentration, dose=dose, route=route).run()

    # Model fitting
    if verbose:
        print(f"\n→ Step 2/4: Model fitting (method='{method}')...")
    orchestrator = FitOrchestrator(
        time=time, concentration=concentration,
        dose=dose, route=route, method=method,
        include_nonlinear=include_nonlinear,
        max_iter=max_iter, allow_flip_flop=allow_flip_flop,
        terminal_window_factor=terminal_window_factor,
        terminal_reject_factor=terminal_reject_factor,
        n_draws=n_draws, n_tune=n_tune, n_chains=n_chains,
        n_epochs=n_epochs, hidden_dim=hidden_dim,
        verbose=verbose,
    )
    model_result = orchestrator.run()

    # Validation
    validation_result = None
    if method in ("classical", "bayesian", "all"):
        sel = model_result if method != "all" else model_result.best
        if sel is not None:
            try:
                validator = Validator(sel, n_bootstrap=100 if run_bootstrap else 0)
                validation_result = validator.run(run_bootstrap=run_bootstrap)
            except Exception as e:
                if verbose: print(f"  Validation skipped: {e}")

    # Interpretability
    interp_result = None
    if run_interpretability:
        sel = model_result if method != "all" else model_result.best
        if sel is not None and hasattr(sel, 'params') and sel.params:
            try:
                if method != "neural":
                    xai = XAIAnalyzer(sel)
                    interp_result = xai.run()
            except Exception as e:
                if verbose: print(f"  Interpretability skipped: {e}")

    return PharmODEResult(
        nca=nca_result,
        model=model_result,
        validation=validation_result,
        interpretability=interp_result,
        drug_profile=drug_profile,
        regimen=None,
    )


def fit_md(
    time,
    concentration,
    regimen: DosingRegimen,
    route: Optional[str] = None,
    drug_type: Optional[str] = None,
    include_nonlinear: bool = False,
    max_iter: int = 1000,
    allow_flip_flop: bool = False,
    run_bootstrap: bool = False,
    run_interpretability: bool = True,
    verbose: bool = False,
) -> PharmODEResult:
    """
    Identifies a model from data collected under repeated dosing.

    `fit` assumes the whole profile follows one administration. When a course
    of treatment runs over days, that assumption is wrong: concentrations
    accumulate, and fitting a single-dose model to them biases every
    parameter. This function applies the doses at their scheduled times
    instead, so the accumulation is part of the model rather than absorbed
    into the estimates.

    Parameters
    ----------
    time          : Time points, measured from the first dose
    concentration : Plasma concentration at those times
    regimen       : DosingRegimen describing the full course
    route         : Overrides the regimen's route if given
    max_iter      : Optimiser budget; repeated dosing costs more per
                    evaluation than a single dose, so start low

    Returns
    -------
    PharmODEResult, with the regimen attached

    Example
    -------
    >>> from pharmode import DosingRegimen
    >>> reg = DosingRegimen.multiple(dose=100, interval=12, n_doses=10)
    >>> result = fit_md(time, conc, regimen=reg)
    >>> print(result.model.equation)

    Notes
    -----
    Sampling has to be informative about both accumulation and the terminal
    phase. Trough concentrations alone will identify clearance but leave the
    volume and the absorption rate poorly determined; at least one dosing
    interval should be sampled densely.
    """
    time = np.asarray(time, dtype=float)
    concentration = np.asarray(concentration, dtype=float)

    if len(time) != len(concentration):
        raise ValueError("time and concentration must have the same length.")
    if regimen is None or regimen.n_doses == 0:
        raise ValueError("A DosingRegimen with at least one dose is required.")

    route = (route or regimen.route or "oral").lower()

    profile = None
    if drug_type:
        profile = DrugProfile(drug_type=drug_type, route=route)
        include_nonlinear = include_nonlinear or profile.include_nonlinear

    if verbose:
        print("-> Step 1/3: NCA on the first dosing interval...")

    # NCA is only meaningful on a single interval, so it is run on the first
    # one and reported as context rather than as a whole-course summary.
    nca = None
    try:
        first_interval_end = (regimen.dose_times[1]
                              if regimen.n_doses > 1 else time[-1])
        m = time <= first_interval_end
        if m.sum() >= 3:
            nca = NCA(time[m], concentration[m],
                      dose=regimen.events[0].amount, route=route).run()
    except Exception as e:
        if verbose:
            print(f"   NCA skipped: {e}")

    if verbose:
        print(f"-> Step 2/3: Model fitting across {regimen.n_doses} doses...")

    selector = ModelSelector(
        time=time,
        concentration=concentration,
        dose=regimen.events[0].amount,
        route=route,
        include_nonlinear=include_nonlinear,
        max_iter=max_iter,
        allow_flip_flop=allow_flip_flop,
        regimen=regimen,
        verbose=verbose,
    )
    model_result = selector.select()

    if verbose:
        print("-> Step 3/3: Validation and interpretability...")

    validation = None
    try:
        validation = Validator(
            model_result, n_bootstrap=100 if run_bootstrap else 0
        ).run(run_bootstrap=run_bootstrap)
    except Exception as e:
        if verbose:
            print(f"   Validation skipped: {e}")

    interpretability = None
    if run_interpretability:
        try:
            interpretability = XAIAnalyzer(model_result).run()
        except Exception as e:
            if verbose:
                print(f"   Interpretability skipped: {e}")

    return PharmODEResult(
        nca=nca,
        model=model_result,
        validation=validation,
        interpretability=interpretability,
        drug_profile=profile,
        regimen=regimen,
    )


def simulate(
    model_name: str,
    params: dict,
    dose: float,
    time=None,
    route: str = "iv",
    n_points: int = 200,
) -> Dict[str, np.ndarray]:
    """Single-dose simulation."""
    from scipy.integrate import solve_ivp
    from pharmode.models.compartmental import (
        ODE_REGISTRY, get_initial_conditions, get_plasma_concentration_index
    )
    if time is None:
        time = np.linspace(0, 24, n_points)
    time = np.asarray(time, dtype=float)
    if model_name not in ODE_REGISTRY:
        raise ValueError(f"Unknown model: '{model_name}'. Available: {list(ODE_REGISTRY.keys())}")
    y0        = get_initial_conditions(model_name, dose, params)
    plasma_idx = get_plasma_concentration_index(model_name)
    sol = solve_ivp(
        fun=lambda t, y: ODE_REGISTRY[model_name](t, y, params),
        t_span=(time[0], time[-1]), y0=y0, t_eval=time,
        method="LSODA", rtol=1e-6, atol=1e-9,
    )
    if not sol.success:
        raise RuntimeError(f"ODE solution failed: {sol.message}")
    return {"time": time, "concentration": sol.y[plasma_idx]}


def simulate_md(
    model_name: str,
    params: dict,
    regimen: DosingRegimen,
    t_eval=None,
    patient: Optional[PopulationScaler] = None,
) -> Dict[str, np.ndarray]:
    """
    Multi-dose simulation.

    Parameters
    ----------
    model_name : ODE model name
    params     : Standard parameter dictionary
    regimen    : DosingRegimen instance
    t_eval     : Simulation time points
    patient    : PopulationScaler — individual parameter adjustment

    Returns
    -------
    {'time': array, 'concentration': array,
     'steady_state': dict}  ← SS metrics for repeated dosing

    Example
    -----
    >>> reg = pm.DosingRegimen.multiple(dose=100, interval=12, n_doses=14)
    >>> result = pm.simulate_md('1cmt_oral',
    ...     params={'CL': 2.0, 'Vd': 10.0, 'ka': 1.5},
    ...     regimen=reg)
    """
    # Patient-based parameter adjustment
    if patient is not None:
        params = patient.scale(params)

    result = simulate_multidose(model_name, params, regimen, t_eval)

    # Steady-state metrics
    ss = {}
    if not regimen.is_single:
        ss = compute_steady_state_metrics(
            result["time"], result["concentration"], regimen
        )
    result["steady_state"] = ss
    return result


def pkpd(
    time,
    concentration,
    dose: float,
    pd_model: str,
    pd_params: dict,
    route: str = "oral",
    pk_method: str = "classical",
    drug_type: Optional[str] = None,
    verbose: bool = False,
) -> dict:
    """
    Full PK/PD pipeline.

    Automatically finds the PK model, then applies the PD model.

    Parameters
    ----------
    pd_model  : 'emax_pd' | 'indirect_inhibit_kin' | 'transit_pd' | 'cell_cycle_pd' | ...
    pd_params : PD model parameters

    Returns
    -------
    {
        'pk_result'   : PharmODEResult,
        'pd_model'    : PDModel,
        'time'        : array,
        'pk_profile'  : array,   # concentration
        'pd_profile'  : array,   # effect
    }

    Example
    -----
    >>> result = pm.pkpd(
    ...     time, conc, dose=100,
    ...     pd_model='emax_pd',
    ...     pd_params={'Emax': 95, 'EC50': 5, 'n': 1.5, 'E0': 0},
    ... )
    >>> effect = result['pd_profile']
    """
    # PK fit
    pk_result = fit(
        time, concentration, dose,
        route=route, method=pk_method,
        drug_type=drug_type,
        run_interpretability=False,
        verbose=verbose,
    )

    # PK predicted profile
    model    = pk_result.model
    if hasattr(model, 'best') and model.best:
        t_eval  = pk_result.nca.time
        pk_conc = model.best.predicted
    else:
        t_eval  = pk_result.nca.time
        pk_conc = model.predicted

    # Compute PD effect
    pd = PDModel(pd_model, pd_params)
    pd_profile = pd.compute(t_eval, pk_conc)

    if verbose:
        print(pd.summary())

    return {
        "pk_result":  pk_result,
        "pd_model":   pd,
        "time":       t_eval,
        "pk_profile": pk_conc,
        "pd_profile": pd_profile,
    }

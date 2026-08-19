"""
PharmODE — Automated PK/PD ODE Model Identification Library
============================================================
Provide data, obtain the mathematical model.

Quick start
-----------
    import pharmode as pm

    result = pm.fit(time, concentration, dose=100, route='oral')
    print(result.summary())

Engines
-------
    method='classical'  Differential Evolution + LSODA (deterministic)
    method='bayesian'   PyMC MCMC — posterior distributions
    method='neural'     PyTorch Neural ODE — data-driven dynamics
    method='all'        Runs all three and compares

Optional dependencies
---------------------
    pymc, torch, torchdiffeq, matplotlib, plotly
    These are imported lazily; the classical engine needs only numpy + scipy.
"""

__version__ = "1.0.0"
__author__ = "Utku Kose"
__license__ = "MIT"

# ── Core API ─────────────────────────────────────────────────────────────
from pharmode.core import (
    fit,
    fit_md,
    simulate,
    simulate_md,
    pkpd,
    PharmODEResult,
)

# ── Non-compartmental analysis ───────────────────────────────────────────
from pharmode.pk.nca import NCA, NCAResult

# ── Model selection & engines ────────────────────────────────────────────
from pharmode.models.selector import ModelSelector, SelectionResult
from pharmode.models.orchestrator import FitOrchestrator, ComparisonResult
from pharmode.models.compartmental import ODE_REGISTRY, MODEL_PARAMS
from pharmode.models.equations import fitted_equation, closed_form

# ── Dosing & drug characterisation ───────────────────────────────────────
from pharmode.intake.dosing_regimen import DosingRegimen, DoseEvent
from pharmode.intake.drug_profile import DrugProfile, DRUG_TYPES
from pharmode.intake.multidose_solver import (
    MultiDoseSolver,
    simulate_multidose,
    compute_steady_state_metrics,
)

# ── Pharmacodynamics ─────────────────────────────────────────────────────
from pharmode.pd.models import PDModel, PD_REGISTRY, PD_DESCRIPTIONS

# ── Population scaling ───────────────────────────────────────────────────
from pharmode.population.covariates import PopulationScaler

# ── Metabolite modelling ─────────────────────────────────────────────────
from pharmode.metabolite.fitter import (
    MetaboliteFitter,
    MetaboliteResult,
    auto_select_metabolite_model,
)

# ── Validation & interpretability ────────────────────────────────────────
from pharmode.validation.validator import Validator, ValidationResult
from pharmode.xai.explainer import XAIAnalyzer, XAIResult

# ── Advanced ─────────────────────────────────────────────────────────────
from pharmode.advanced.sindy import SINDyDiscovery, SINDyResult
from pharmode.advanced.tolerance import ToleranceModel, ToleranceResult
from pharmode.advanced.benchmark import (
    BenchmarkSuite,
    BenchmarkResult,
    run_benchmark,
    REFERENCE_DRUGS,
)

# ── Drug-drug interaction ────────────────────────────────────────────────
from pharmode.interaction.ddi import DDIModel, DDIScenario


__all__ = [
    "__version__",
    # core
    "fit", "fit_md", "simulate", "simulate_md", "pkpd", "PharmODEResult",
    # NCA
    "NCA", "NCAResult",
    # models
    "ModelSelector", "SelectionResult",
    "FitOrchestrator", "ComparisonResult",
    "ODE_REGISTRY", "MODEL_PARAMS",
    "fitted_equation", "closed_form",
    # dosing
    "DosingRegimen", "DoseEvent",
    "DrugProfile", "DRUG_TYPES",
    "MultiDoseSolver", "simulate_multidose", "compute_steady_state_metrics",
    # PD
    "PDModel", "PD_REGISTRY", "PD_DESCRIPTIONS",
    # population
    "PopulationScaler",
    # metabolite
    "MetaboliteFitter", "MetaboliteResult", "auto_select_metabolite_model",
    # validation / interpretability
    "Validator", "ValidationResult",
    "XAIAnalyzer", "XAIResult",
    # advanced
    "SINDyDiscovery", "SINDyResult",
    "ToleranceModel", "ToleranceResult",
    "BenchmarkSuite", "BenchmarkResult", "run_benchmark", "REFERENCE_DRUGS",
    # DDI
    "DDIModel", "DDIScenario",
]

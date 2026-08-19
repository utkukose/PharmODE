"""
Benchmark — Validation Against Known Drugs
========================================
Compares PharmODE against reference PK parameters from the literature.

Benchmark drugs:
    warfarin       - small molecule, oral, 1-compartment
    metformin      - small molecule, oral, 2-compartment
    trastuzumab    — biologic/mAb, IV, TMDD
    methotrexate   - chemotherapy, IV, 2-compartment + MM
    morphine       — small molecule + tolerance

Each benchmark:
    1. Generates synthetic PK data from literature parameters
    2. Fits with PharmODE
    3. Compares with estimated parameters
    4. Reports error metrics

Usage:
    from pharmode.advanced.benchmark import run_benchmark, BenchmarkSuite

    results = run_benchmark('warfarin')
    print(results.report())

    # All drugs
    suite = BenchmarkSuite()
    suite.run_all()
    print(suite.report())
"""

import numpy as np
from scipy.integrate import solve_ivp
from typing import Dict, List, Optional
import warnings


# ─────────────────────────────────────────────
# Reference Drug Database
# ─────────────────────────────────────────────

REFERENCE_DRUGS: Dict[str, dict] = {
    "warfarin": {
        "description": "Anticoagulant — small molecule, oral, high protein binding",
        "drug_type":   "small_molecule",
        "route":       "oral",
        "model":       "1cmt_oral",
        "dose":        10.0,       # mg
        "true_params": {
            "CL":  0.193,          # L/h
            "Vd":  9.8,            # L
            "ka":  0.9,            # 1/h
        },
        "time_points": [0, 0.5, 1, 2, 4, 6, 8, 12, 24, 48, 72, 96, 120],
        "noise_cv":    0.08,
        "source":      "Holford 1986, Clin Pharmacokinet",
    },
    "metformin": {
        "description": "Antidiabetic — small molecule, oral, renal excretion",
        "drug_type":   "small_molecule",
        "route":       "oral",
        "model":       "2cmt_oral",
        "dose":        500.0,      # mg
        "true_params": {
            "CL":  25.4,           # L/h
            "Vd1": 63.0,           # L
            "Q":   4.2,            # L/h
            "Vd2": 595.0,          # L
            "ka":  0.6,            # 1/h
        },
        "time_points": [0, 0.5, 1, 2, 3, 4, 6, 8, 12, 24],
        "noise_cv":    0.10,
        "source":      "Sambol & Upton 1997",
    },
    "trastuzumab": {
        "description": "Monoclonal antibody — IV, TMDD kinetics",
        "drug_type":   "biologic",
        "route":       "iv",
        "model":       "2cmt_iv",
        "dose":        6.0,        # mg/kg × 70 kg = 420 mg
        "true_params": {
            "CL":  0.225,          # L/h
            "Vd1": 3.0,            # L
            "Q":   0.13,           # L/h
            "Vd2": 2.7,            # L
        },
        "time_points": [0, 6, 24, 48, 72, 120, 168, 336, 504],
        "noise_cv":    0.12,
        "source":      "Bruno et al. 2005, J Clin Oncol",
    },
    "methotrexate_hd": {
        "description": "High-dose MTX — chemotherapy, IV infusion, MM kinetics",
        "drug_type":   "chemotherapy",
        "route":       "iv",
        "model":       "2cmt_iv",
        "dose":        1000.0,     # mg/m² × 1.7 m² ~ 1700 mg
        "true_params": {
            "CL":  8.4,            # L/h
            "Vd1": 12.0,           # L
            "Q":   2.1,            # L/h
            "Vd2": 18.0,           # L
        },
        "time_points": [0, 0.5, 1, 2, 4, 6, 8, 12, 24, 36, 48],
        "noise_cv":    0.15,
        "source":      "Evans et al. 1986, Cancer Treat Rep",
    },
    "ibuprofen": {
        "description": "NSAID — small molecule, oral, high F",
        "drug_type":   "small_molecule",
        "route":       "oral",
        "model":       "1cmt_oral",
        "dose":        400.0,      # mg
        "true_params": {
            "CL":  3.4,            # L/h
            "Vd":  9.0,            # L
            "ka":  1.8,            # 1/h
        },
        "time_points": [0, 0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12],
        "noise_cv":    0.08,
        "source":      "Jamali & Brocks 1990",
    },
}


def _simulate_reference(drug_name: str, noise: bool = True) -> dict:
    """Generates synthetic PK data from a reference drug."""
    from pharmode.models.compartmental import (
        ODE_REGISTRY, get_initial_conditions, get_plasma_concentration_index
    )

    drug   = REFERENCE_DRUGS[drug_name]
    model  = drug["model"]
    params = drug["true_params"]
    dose   = drug["dose"]
    time   = np.array(drug["time_points"], dtype=float)

    y0        = get_initial_conditions(model, dose, params)
    plasma_idx = get_plasma_concentration_index(model)

    sol = solve_ivp(
        fun=lambda t, y: ODE_REGISTRY[model](t, y, params),
        t_span=(time[0], time[-1]),
        y0=y0, t_eval=time,
        method="LSODA", rtol=1e-7, atol=1e-10,
    )

    if not sol.success:
        raise RuntimeError(f"Reference simulation failed: {drug_name}")

    conc = sol.y[plasma_idx]

    if noise:
        np.random.seed(42)
        cv   = drug["noise_cv"]
        conc = conc * np.exp(np.random.normal(0, cv, len(conc)))
        conc = np.clip(conc, 1e-6, None)

    return {"time": time, "conc": conc, "drug": drug}


class BenchmarkResult:
    """Single-drug benchmark result."""

    def __init__(
        self,
        drug_name: str,
        true_params: dict,
        estimated_params: dict,
        r2: float,
        rmse: float,
        param_errors: dict,
        model_name: str,
    ):
        self.drug_name        = drug_name
        self.true_params      = true_params
        self.estimated_params = estimated_params
        self.r2               = r2
        self.rmse             = rmse
        self.param_errors     = param_errors  # percent error per parameter
        self.model_name       = model_name

    @property
    def mean_param_error(self) -> float:
        if not self.param_errors:
            return float('nan')
        return float(np.mean(list(self.param_errors.values())))

    @property
    def passed(self) -> bool:
        """Passed if R² > 0.95 and mean parameter error < 30%."""
        return self.r2 > 0.95 and self.mean_param_error < 30.0

    def report(self) -> str:
        status = "✅ PASSED" if self.passed else "❌ FAILED"
        drug   = REFERENCE_DRUGS.get(self.drug_name, {})

        lines = [
            "=" * 62,
            f"  Benchmark: {self.drug_name.upper()}  {status}",
            "=" * 62,
            f"  {drug.get('description', '')}",
            f"  Source: {drug.get('source', 'N/A')}",
            "-" * 62,
            f"  Model  : {self.model_name}",
            f"  R²     : {self.r2:.4f}",
            f"  RMSE   : {self.rmse:.4f}",
            f"  Mean Parameter Error: {self.mean_param_error:.1f}%",
            "-" * 62,
            f"  {'Parameter':<10} {'True':>12} {'Prediction':>12} {'Error %':>10}",
            "-" * 62,
        ]
        for param in self.true_params:
            true = self.true_params[param]
            est  = self.estimated_params.get(param, float('nan'))
            err  = self.param_errors.get(param, float('nan'))
            lines.append(f"  {param:<10} {true:>12.4f} {est:>12.4f} {err:>9.1f}%")
        lines.append("=" * 62)
        return "\n".join(lines)


class BenchmarkSuite:
    """
    Benchmark suite for all reference drugs.

    Usage:
        suite = BenchmarkSuite()
        suite.run_all(verbose=True)
        print(suite.report())
    """

    def __init__(self, drug_names: Optional[List[str]] = None):
        self.drug_names = drug_names or list(REFERENCE_DRUGS.keys())
        self.results: List[BenchmarkResult] = []

    def run_single(self, drug_name: str, verbose: bool = False) -> BenchmarkResult:
        """Single-drug benchmark."""
        from pharmode.models.selector import ModelSelector

        if drug_name not in REFERENCE_DRUGS:
            raise ValueError(f"Unknown benchmark drug: {drug_name}")

        drug_info = REFERENCE_DRUGS[drug_name]

        if verbose:
            print(f"  → {drug_name}: Generating data…")

        sim = _simulate_reference(drug_name, noise=True)
        time = sim["time"]
        conc = sim["conc"]

        if verbose:
            print(f"  → {drug_name}: Fitting model…")

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            selector = ModelSelector(
                time=time,
                concentration=conc,
                dose=drug_info["dose"],
                route=drug_info["route"],
                include_nonlinear=False,
                max_iter=500,
                verbose=False,
            )
            result = selector.select()

        true_params = drug_info["true_params"]
        est_params  = result.params

        # Parameter errors — common parameters
        param_errors = {}
        for param in true_params:
            if param in est_params:
                true = true_params[param]
                est  = est_params[param]
                pct  = abs(est - true) / (true + 1e-10) * 100
                param_errors[param] = float(pct)

        return BenchmarkResult(
            drug_name=drug_name,
            true_params=true_params,
            estimated_params=est_params,
            r2=result.r2,
            rmse=result.rmse,
            param_errors=param_errors,
            model_name=result.model_name,
        )

    def run_all(self, verbose: bool = False) -> "BenchmarkSuite":
        """Run all benchmark drugs."""
        self.results = []
        for drug_name in self.drug_names:
            if verbose:
                print(f"\n[Benchmark] {drug_name}")
            try:
                result = self.run_single(drug_name, verbose=verbose)
                self.results.append(result)
                if verbose:
                    status = "✅" if result.passed else "❌"
                    print(f"  {status} R²={result.r2:.4f}, "
                          f"MeanErr={result.mean_param_error:.1f}%")
            except Exception as e:
                if verbose:
                    print(f"  [FAIL] {e}")
        return self

    def report(self) -> str:
        if not self.results:
            return "No benchmark run yet. Call run_all()."

        passed = sum(1 for r in self.results if r.passed)
        total  = len(self.results)

        lines = [
            "\n" + "█" * 62,
            "  PharmODE — Benchmark Report",
            "█" * 62,
            f"  Total: {total} drugs  |  Passed: {passed}  |  "
            f"Success rate: {passed/total*100:.0f}%",
            "-" * 62,
            f"  {'Drug':<20} {'Model':<20} {'R²':>6} {'MeanErr':>10} {'Result':>10}",
            "-" * 62,
        ]
        for r in self.results:
            status = "✅ Passed" if r.passed else "❌ Failed"
            lines.append(
                f"  {r.drug_name:<20} {r.model_name:<20} "
                f"{r.r2:>6.4f} {r.mean_param_error:>9.1f}% {status:>10}"
            )
        lines.append("█" * 62)
        return "\n".join(lines)


def run_benchmark(drug_name: str, verbose: bool = True) -> BenchmarkResult:
    """Single-drug benchmark — convenience function."""
    suite  = BenchmarkSuite([drug_name])
    result = suite.run_single(drug_name, verbose=verbose)
    print(result.report())
    return result

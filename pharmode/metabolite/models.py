"""
Metabolite ODE Models
========================
ODE systems modelling parent drug → metabolite conversion chains.

Supported Structures:
    linear_chain      — A → M1 (single metabolite)
    sequential_chain  — A → M1 → M2 (sequential metabolites)
    parallel_chain    - A -> M1 and A -> M2 (parallel pathways)
    active_metabolite — A → M (active metabolite for PD)

Her model:
    - Includes the parent drug compartment (1 or 2 cmt)
    - Adds a metabolite compartment
    - Takes the metabolisation rate constant (kmet) as parameter

Usage:
    from pharmode.metabolite.models import MetaboliteModel

    model = MetaboliteModel('linear_chain', route='oral')
    result = model.fit(time, parent_conc, metabolite_conc, dose)
"""

import numpy as np
from scipy.integrate import solve_ivp
from typing import Dict, List, Optional, Tuple


# ─────────────────────────────────────────────
# Parameter definitions
# ─────────────────────────────────────────────

METABOLITE_PARAMS: Dict[str, List[str]] = {
    # Parent drug: 1-cmt oral + single metabolite
    "linear_chain_oral":      ["CL", "Vd", "ka", "kmet", "CLm", "Vdm", "fm"],
    # Parent drug: 1-cmt IV + single metabolite
    "linear_chain_iv":        ["CL", "Vd", "kmet", "CLm", "Vdm", "fm"],
    # Parent drug: 2-cmt oral + single metabolite
    "linear_chain_2cmt_oral": ["CL", "Vd1", "Q", "Vd2", "ka", "kmet", "CLm", "Vdm", "fm"],
    # Sequential: A → M1 → M2
    "sequential_chain_oral":  ["CL", "Vd", "ka", "kmet1", "CLm1", "Vdm1", "kmet2", "CLm2", "Vdm2"],
    # Parallel: A → M1 and A → M2
    "parallel_chain_oral":    ["CL", "Vd", "ka", "kmet1", "CLm1", "Vdm1", "fm1",
                                "kmet2", "CLm2", "Vdm2", "fm2"],
}

METABOLITE_PARAM_BOUNDS: Dict[str, Dict[str, Tuple[float, float]]] = {
    "CL":    (0.001, 500),
    "Vd":    (0.01, 10000),
    "Vd1":   (0.01, 5000),
    "Vd2":   (0.01, 5000),
    "Q":     (0.001, 200),
    "ka":    (0.01, 50),
    "kmet":  (0.001, 10),    # Metabolisation rate constant
    "kmet1": (0.001, 10),
    "kmet2": (0.001, 10),
    "CLm":   (0.001, 500),   # Metabolite clearance
    "CLm1":  (0.001, 500),
    "CLm2":  (0.001, 500),
    "Vdm":   (0.01, 10000),  # Metabolite volume of distribution
    "Vdm1":  (0.01, 10000),
    "Vdm2":  (0.01, 10000),
    "fm":    (0.01, 1.0),    # Fraction metabolised
    "fm1":   (0.01, 1.0),
    "fm2":   (0.01, 1.0),
}


# ─────────────────────────────────────────────
# ODE systems
# ─────────────────────────────────────────────

def ode_linear_chain_oral(t, y, params):
    """
    1-Compartment Oral + Single Metabolite

    State: [A, Cp, Cm]
      A  : Absorption compartment (parent drug)
      Cp : Parent drug plasma concentration
      Cm : Metabolite plasma concentration

    dA/dt  = -ka × A
    dCp/dt = (ka/Vd) × A - (CL/Vd + kmet) × Cp
    dCm/dt = fm × kmet × Cp × (Vd/Vdm) - (CLm/Vdm) × Cm

    fm    : Fraction metabolised (0–1)
    kmet  : Metabolisation rate constant (1/h)
    """
    A, Cp, Cm = y
    ka   = params["ka"]
    CL   = params["CL"]
    Vd   = params["Vd"]
    kmet = params["kmet"]
    CLm  = params["CLm"]
    Vdm  = params["Vdm"]
    fm   = params.get("fm", 1.0)

    dA  = -ka * A
    dCp = (ka / Vd) * A - (CL / Vd + kmet) * Cp
    dCm = fm * kmet * Cp * (Vd / Vdm) - (CLm / Vdm) * Cm
    return [dA, dCp, dCm]


def ode_linear_chain_iv(t, y, params):
    """
    1-Compartment IV + Single Metabolite

    State: [Cp, Cm]
    dCp/dt = -(CL/Vd + kmet) × Cp
    dCm/dt = fm × kmet × Cp × (Vd/Vdm) - (CLm/Vdm) × Cm
    """
    Cp, Cm = y
    CL   = params["CL"]
    Vd   = params["Vd"]
    kmet = params["kmet"]
    CLm  = params["CLm"]
    Vdm  = params["Vdm"]
    fm   = params.get("fm", 1.0)

    dCp = -(CL / Vd + kmet) * Cp
    dCm = fm * kmet * Cp * (Vd / Vdm) - (CLm / Vdm) * Cm
    return [dCp, dCm]


def ode_linear_chain_2cmt_oral(t, y, params):
    """
    2-Compartment Oral + Single Metabolite

    State: [A, Cp, Ct, Cm]
      Ct : Peripheral compartment
    """
    A, Cp, Ct, Cm = y
    ka   = params["ka"]
    CL   = params["CL"]
    Vd1  = params["Vd1"]
    Q    = params["Q"]
    Vd2  = params["Vd2"]
    kmet = params["kmet"]
    CLm  = params["CLm"]
    Vdm  = params["Vdm"]
    fm   = params.get("fm", 1.0)

    dA  = -ka * A
    dCp = (ka / Vd1) * A - (CL + Q + kmet * Vd1) / Vd1 * Cp + Q / Vd2 * Ct
    dCt = Q / Vd1 * Cp - Q / Vd2 * Ct
    dCm = fm * kmet * Cp * (Vd1 / Vdm) - (CLm / Vdm) * Cm
    return [dA, dCp, dCt, dCm]


def ode_sequential_chain_oral(t, y, params):
    """
    Sequential Metabolite Chain: A → M1 → M2

    State: [A, Cp, Cm1, Cm2]
    dA/dt   = -ka × A
    dCp/dt  = (ka/Vd) × A - (CL/Vd + kmet1) × Cp
    dCm1/dt = kmet1 × Cp × (Vd/Vdm1) - (CLm1/Vdm1 + kmet2) × Cm1
    dCm2/dt = kmet2 × Cm1 × (Vdm1/Vdm2) - (CLm2/Vdm2) × Cm2
    """
    A, Cp, Cm1, Cm2 = y
    ka    = params["ka"]
    CL    = params["CL"]
    Vd    = params["Vd"]
    kmet1 = params["kmet1"]
    CLm1  = params["CLm1"]
    Vdm1  = params["Vdm1"]
    kmet2 = params["kmet2"]
    CLm2  = params["CLm2"]
    Vdm2  = params["Vdm2"]

    dA   = -ka * A
    dCp  = (ka / Vd) * A - (CL / Vd + kmet1) * Cp
    dCm1 = kmet1 * Cp * (Vd / Vdm1) - (CLm1 / Vdm1 + kmet2) * Cm1
    dCm2 = kmet2 * Cm1 * (Vdm1 / Vdm2) - (CLm2 / Vdm2) * Cm2
    return [dA, dCp, dCm1, dCm2]


def ode_parallel_chain_oral(t, y, params):
    """
    Parallel Metabolite Pathways: A → M1 and A → M2

    State: [A, Cp, Cm1, Cm2]
    dCp/dt  = (ka/Vd) × A - (CL/Vd + kmet1×fm1 + kmet2×fm2) × Cp
    dCm1/dt = fm1 × kmet1 × Cp × (Vd/Vdm1) - (CLm1/Vdm1) × Cm1
    dCm2/dt = fm2 × kmet2 × Cp × (Vd/Vdm2) - (CLm2/Vdm2) × Cm2
    """
    A, Cp, Cm1, Cm2 = y
    ka    = params["ka"]
    CL    = params["CL"]
    Vd    = params["Vd"]
    kmet1 = params["kmet1"]
    CLm1  = params["CLm1"]
    Vdm1  = params["Vdm1"]
    fm1   = params.get("fm1", 0.5)
    kmet2 = params["kmet2"]
    CLm2  = params["CLm2"]
    Vdm2  = params["Vdm2"]
    fm2   = params.get("fm2", 0.5)

    dA   = -ka * A
    dCp  = (ka / Vd) * A - (CL / Vd + kmet1 * fm1 + kmet2 * fm2) * Cp
    dCm1 = fm1 * kmet1 * Cp * (Vd / Vdm1) - (CLm1 / Vdm1) * Cm1
    dCm2 = fm2 * kmet2 * Cp * (Vd / Vdm2) - (CLm2 / Vdm2) * Cm2
    return [dA, dCp, dCm1, dCm2]


# ─────────────────────────────────────────────
# Model Registry
# ─────────────────────────────────────────────

METABOLITE_ODE_REGISTRY: Dict = {
    "linear_chain_oral":      ode_linear_chain_oral,
    "linear_chain_iv":        ode_linear_chain_iv,
    "linear_chain_2cmt_oral": ode_linear_chain_2cmt_oral,
    "sequential_chain_oral":  ode_sequential_chain_oral,
    "parallel_chain_oral":    ode_parallel_chain_oral,
}

# Parent and metabolite state indices for each model
MODEL_INDICES: Dict[str, Dict] = {
    "linear_chain_oral":      {"parent": 1, "metabolites": [2]},
    "linear_chain_iv":        {"parent": 0, "metabolites": [1]},
    "linear_chain_2cmt_oral": {"parent": 1, "metabolites": [3]},
    "sequential_chain_oral":  {"parent": 1, "metabolites": [2, 3]},
    "parallel_chain_oral":    {"parent": 1, "metabolites": [2, 3]},
}


def get_metabolite_initial_conditions(model_name: str, dose: float, params: dict) -> list:
    """Initial conditions for the metabolite model."""
    if model_name == "linear_chain_oral":
        return [dose, 0.0, 0.0]           # [A, Cp, Cm]
    elif model_name == "linear_chain_iv":
        C0 = dose / params["Vd"]
        return [C0, 0.0]                   # [Cp, Cm]
    elif model_name == "linear_chain_2cmt_oral":
        return [dose, 0.0, 0.0, 0.0]      # [A, Cp, Ct, Cm]
    elif model_name == "sequential_chain_oral":
        return [dose, 0.0, 0.0, 0.0]      # [A, Cp, Cm1, Cm2]
    elif model_name == "parallel_chain_oral":
        return [dose, 0.0, 0.0, 0.0]      # [A, Cp, Cm1, Cm2]
    else:
        raise ValueError(f"Unknown metabolite model: {model_name}")

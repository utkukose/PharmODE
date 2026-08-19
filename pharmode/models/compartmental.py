"""
Compartmental Models — ODE Systems
======================================
ODE definitions for linear and non-linear compartmental models.

Supported models:
    Linear:
        - 1-compartment IV bolus
        - 1-compartment oral (First-order absorption)
        - 2-compartment IV bolus
        - 2-compartment oral
        - 3-compartment IV bolus
        - 3-compartment oral

    Nonlinear:
        - Michaelis-Menten elimination (1-compartment)
        - Michaelis-Menten elimination (2-compartment)
        - TMDD (target-mediated drug disposition) - basic form

Every model function is compatible with scipy.integrate.solve_ivp.
"""

import numpy as np
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple


# ─────────────────────────────────────────────
# Parameter definitions (her model for)
# ─────────────────────────────────────────────

MODEL_PARAMS: Dict[str, List[str]] = {
    "1cmt_iv":      ["CL", "Vd"],
    "1cmt_oral":    ["CL", "Vd", "ka"],
    "2cmt_iv":      ["CL", "Vd1", "Q", "Vd2"],
    "2cmt_oral":    ["CL", "Vd1", "Q", "Vd2", "ka"],
    "3cmt_iv":      ["CL", "Vd1", "Q2", "Vd2", "Q3", "Vd3"],
    "3cmt_oral":    ["CL", "Vd1", "Q2", "Vd2", "Q3", "Vd3", "ka"],
    "1cmt_mm":      ["Vmax", "Km", "Vd"],          # Michaelis-Menten
    "2cmt_mm":      ["Vmax", "Km", "Vd1", "Q", "Vd2"],
    "tmdd":         ["CL", "Vd", "kon", "koff", "ksyn", "kdeg", "kint"],
}

MODEL_PARAM_BOUNDS: Dict[str, Dict[str, Tuple[float, float]]] = {
    "1cmt_iv":   {"CL": (0.001, 500), "Vd": (0.01, 10000)},
    "1cmt_oral": {"CL": (0.001, 500), "Vd": (0.01, 10000), "ka": (0.01, 50)},
    "2cmt_iv":   {"CL": (0.001, 500), "Vd1": (0.01, 5000), "Q": (0.001, 200), "Vd2": (0.01, 5000)},
    "2cmt_oral": {"CL": (0.001, 500), "Vd1": (0.01, 5000), "Q": (0.001, 200), "Vd2": (0.01, 5000), "ka": (0.01, 50)},
    "3cmt_iv":   {"CL": (0.001, 500), "Vd1": (0.01, 5000), "Q2": (0.001, 200), "Vd2": (0.01, 5000), "Q3": (0.001, 200), "Vd3": (0.01, 5000)},
    "3cmt_oral": {"CL": (0.001, 500), "Vd1": (0.01, 5000), "Q2": (0.001, 200), "Vd2": (0.01, 5000), "Q3": (0.001, 200), "Vd3": (0.01, 5000), "ka": (0.01, 50)},
    "1cmt_mm":   {"Vmax": (0.001, 1000), "Km": (0.001, 1000), "Vd": (0.01, 10000)},
    "2cmt_mm":   {"Vmax": (0.001, 1000), "Km": (0.001, 1000), "Vd1": (0.01, 5000), "Q": (0.001, 200), "Vd2": (0.01, 5000)},
    "tmdd":      {"CL": (0.001, 500), "Vd": (0.01, 10000), "kon": (1e-6, 100), "koff": (1e-6, 100), "ksyn": (1e-6, 100), "kdeg": (1e-6, 100), "kint": (1e-6, 100)},
}


# ─────────────────────────────────────────────
# LINEAR MODELS
# ─────────────────────────────────────────────

def ode_1cmt_iv(t: float, y: list, params: dict) -> list:
    """
    1-Compartment IV Bolus Model
    dC/dt = -(CL/Vd) * C
    
    State: [C] - plasma concentration
    """
    C = y[0]
    ke = params["CL"] / params["Vd"]
    dC = -ke * C
    return [dC]


def ode_1cmt_oral(t: float, y: list, params: dict) -> list:
    """
    1-Compartment Oral Absorption Model
    dA/dt = -ka * A
    dC/dt = (ka/Vd) * A - (CL/Vd) * C
    
    State: [A, C] - A: absorption compartment (dose units), C: plasma
    """
    A, C = y
    ka = params["ka"]
    ke = params["CL"] / params["Vd"]
    Vd = params["Vd"]

    dA = -ka * A
    dC = (ka / Vd) * A - ke * C
    return [dA, dC]


def ode_2cmt_iv(t: float, y: list, params: dict) -> list:
    """
    2-Compartment IV Bolus Model
    dC1/dt = -(CL+Q)/Vd1 * C1 + Q/Vd2 * C2
    dC2/dt =  Q/Vd1 * C1 - Q/Vd2 * C2
    
    State: [C1, C2] — central and peripheral compartment
    """
    C1, C2 = y
    CL  = params["CL"]
    Vd1 = params["Vd1"]
    Q   = params["Q"]
    Vd2 = params["Vd2"]

    dC1 = -(CL + Q) / Vd1 * C1 + Q / Vd2 * C2
    dC2 =  Q / Vd1 * C1 - Q / Vd2 * C2
    return [dC1, dC2]


def ode_2cmt_oral(t: float, y: list, params: dict) -> list:
    """
    2-Compartment Oral Absorption Model
    State: [A, C1, C2]
    """
    A, C1, C2 = y
    ka  = params["ka"]
    CL  = params["CL"]
    Vd1 = params["Vd1"]
    Q   = params["Q"]
    Vd2 = params["Vd2"]

    dA  = -ka * A
    dC1 = (ka / Vd1) * A - (CL + Q) / Vd1 * C1 + Q / Vd2 * C2
    dC2 = Q / Vd1 * C1 - Q / Vd2 * C2
    return [dA, dC1, dC2]


def ode_3cmt_iv(t: float, y: list, params: dict) -> list:
    """
    3-Compartment IV Bolus Model
    State: [C1, C2, C3]
    """
    C1, C2, C3 = y
    CL  = params["CL"]
    Vd1 = params["Vd1"]
    Q2  = params["Q2"]
    Vd2 = params["Vd2"]
    Q3  = params["Q3"]
    Vd3 = params["Vd3"]

    dC1 = -(CL + Q2 + Q3) / Vd1 * C1 + Q2 / Vd2 * C2 + Q3 / Vd3 * C3
    dC2 =  Q2 / Vd1 * C1 - Q2 / Vd2 * C2
    dC3 =  Q3 / Vd1 * C1 - Q3 / Vd3 * C3
    return [dC1, dC2, dC3]


def ode_3cmt_oral(t: float, y: list, params: dict) -> list:
    """
    3-Compartment Oral Absorption Model
    State: [A, C1, C2, C3]
    """
    A, C1, C2, C3 = y
    ka  = params["ka"]
    CL  = params["CL"]
    Vd1 = params["Vd1"]
    Q2  = params["Q2"]
    Vd2 = params["Vd2"]
    Q3  = params["Q3"]
    Vd3 = params["Vd3"]

    dA  = -ka * A
    dC1 = (ka / Vd1) * A - (CL + Q2 + Q3) / Vd1 * C1 + Q2 / Vd2 * C2 + Q3 / Vd3 * C3
    dC2 = Q2 / Vd1 * C1 - Q2 / Vd2 * C2
    dC3 = Q3 / Vd1 * C1 - Q3 / Vd3 * C3
    return [dA, dC1, dC2, dC3]


# ─────────────────────────────────────────────
# NON-LINEAR MODELS
# ─────────────────────────────────────────────

def ode_1cmt_mm(t: float, y: list, params: dict) -> list:
    """
    1-Compartment Michaelis-Menten (Saturation) Kinetics
    dC/dt = -(Vmax * C) / (Km + C) / Vd
    
    For drugs such as phenytoin and ethanol.
    State: [C]
    """
    C = y[0]
    Vmax = params["Vmax"]
    Km   = params["Km"]
    Vd   = params["Vd"]

    dC = -(Vmax * C) / ((Km + C) * Vd)
    return [dC]


def ode_2cmt_mm(t: float, y: list, params: dict) -> list:
    """
    2-Compartment Michaelis-Menten Elimination
    State: [C1, C2]
    """
    C1, C2 = y
    Vmax = params["Vmax"]
    Km   = params["Km"]
    Vd1  = params["Vd1"]
    Q    = params["Q"]
    Vd2  = params["Vd2"]

    mm_elim = (Vmax * C1) / (Km + C1)
    dC1 = -(mm_elim + Q * C1) / Vd1 + Q * C2 / Vd2
    dC2 =  Q * C1 / Vd1 - Q * C2 / Vd2
    return [dC1, dC2]


def ode_tmdd(t: float, y: list, params: dict) -> list:
    """
    TMDD - Target-Mediated Drug Disposition (basic form)
    For monoclonal antibodies and other biologics.
    
    State: [C, R, RC]
      C  : Free drug concentration
      R  : Free receptor concentration
      RC : Drug-receptor complex
    
    dC/dt  = -CL/Vd * C - kon*C*R + koff*RC
    dR/dt  = ksyn - kdeg*R - kon*C*R + koff*RC
    dRC/dt = kon*C*R - koff*RC - kint*RC
    """
    C, R, RC = y
    CL   = params["CL"]
    Vd   = params["Vd"]
    kon  = params["kon"]
    koff = params["koff"]
    ksyn = params["ksyn"]
    kdeg = params["kdeg"]
    kint = params["kint"]

    dC  = -CL / Vd * C - kon * C * R + koff * RC
    dR  = ksyn - kdeg * R - kon * C * R + koff * RC
    dRC = kon * C * R - koff * RC - kint * RC
    return [dC, dR, dRC]


# ─────────────────────────────────────────────
# Model Registry
# ─────────────────────────────────────────────

ODE_REGISTRY: Dict[str, Callable] = {
    "1cmt_iv":   ode_1cmt_iv,
    "1cmt_oral": ode_1cmt_oral,
    "2cmt_iv":   ode_2cmt_iv,
    "2cmt_oral": ode_2cmt_oral,
    "3cmt_iv":   ode_3cmt_iv,
    "3cmt_oral": ode_3cmt_oral,
    "1cmt_mm":   ode_1cmt_mm,
    "2cmt_mm":   ode_2cmt_mm,
    "tmdd":      ode_tmdd,
}

# Functions that generate the initial condition for each model
# Returns: the y0 list
def get_initial_conditions(model_name: str, dose: float, params: dict) -> list:
    """
    Returns the initial condition according to model name.
    For IV models the dose is loaded directly into the central compartment.
    For oral models the dose is loaded into the absorption compartment.
    """
    if model_name == "1cmt_iv":
        C0 = dose / params["Vd"]
        return [C0]

    elif model_name == "1cmt_oral":
        return [dose, 0.0]  # [A=dose, C=0]

    elif model_name == "2cmt_iv":
        C0 = dose / params["Vd1"]
        return [C0, 0.0]

    elif model_name == "2cmt_oral":
        return [dose, 0.0, 0.0]  # [A, C1, C2]

    elif model_name == "3cmt_iv":
        C0 = dose / params["Vd1"]
        return [C0, 0.0, 0.0]

    elif model_name == "3cmt_oral":
        return [dose, 0.0, 0.0, 0.0]

    elif model_name == "1cmt_mm":
        C0 = dose / params["Vd"]
        return [C0]

    elif model_name == "2cmt_mm":
        C0 = dose / params["Vd1"]
        return [C0, 0.0]

    elif model_name == "tmdd":
        C0 = dose / params["Vd"]
        R0 = params["ksyn"] / params["kdeg"]  # Steady-state receptor
        return [C0, R0, 0.0]

    else:
        raise ValueError(f"Unknown model: {model_name}")


def get_plasma_concentration_index(model_name: str) -> int:
    """
    Returns the index of plasma concentration in the solution vector.
    (Position of C1 in the state vector)
    """
    plasma_index = {
        "1cmt_iv":   0,
        "1cmt_oral": 1,
        "2cmt_iv":   0,
        "2cmt_oral": 1,
        "3cmt_iv":   0,
        "3cmt_oral": 1,
        "1cmt_mm":   0,
        "2cmt_mm":   0,
        "tmdd":      0,
    }
    return plasma_index.get(model_name, 0)

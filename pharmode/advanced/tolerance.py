"""
Tolerance and Rebound Models
==============================
Models the decrease in effect during repeated drug exposure (tolerance)
and the exaggerated response upon drug withdrawal (rebound).

Models:
    counter_regulation  — Counter-regulation (most common)
    precursor_pool      — Precursor pool depletion
    receptor_down       — Receptor down-regulation
    homeostatic         — Homeostatic balance model

Usage:
    from pharmode.advanced.tolerance import ToleranceModel

    model = ToleranceModel('counter_regulation')
    time, effect, tolerance = model.simulate(
        conc_profile, time_array,
        params={'kin': 1.0, 'kout': 0.1, 'Emax': 100, 'EC50': 5}
    )
"""

import numpy as np
from scipy.integrate import solve_ivp
from typing import Dict, List, Optional, Tuple


# ─────────────────────────────────────────────
# Tolerance ODE systems
# ─────────────────────────────────────────────

def ode_counter_regulation(t, y, conc_fn, params):
    """
    Counter-Regulation Tolerance Model (Peletier & Gabrielsson, 2009)

    State: [E, M]
      E : Effect (pharmacological response)
      M : Counter regulation (moderator)

    dE/dt = kin × (1 + Emax×C/(EC50+C)) - kout × M × E
    dM/dt = km_in - km_out × M + kmod × E

    Tolerance mechanism:
      Drug → E increases → M increases → M suppresses E → tolerance
    Rebound:
      Drug withdrawn → E falls → M still high → E is over-suppressed
    """
    E, M = y
    c = float(conc_fn(t))

    kin    = params["kin"]
    kout   = params["kout"]
    Emax   = params["Emax"]
    EC50   = params["EC50"]
    km_in  = params.get("km_in", kin)
    km_out = params.get("km_out", kout)
    kmod   = params.get("kmod", 0.1)

    stim  = Emax * c / (EC50 + c + 1e-10)
    dE    = kin * (1 + stim) - kout * M * E
    dM    = km_in - km_out * M + kmod * E
    return [dE, dM]


def ode_precursor_pool(t, y, conc_fn, params):
    """
    Precursor Pool Tolerance Model

    State: [P, R]
      P : Precursor pool
      R : Response

    dP/dt = ksynP - kdegP × P - kform × Drug × P
    dR/dt = kform × Drug × P - kelim × R

    Tolerance mechanism: response decreases as precursor pool is depleted.
    """
    P, R = y
    c = float(conc_fn(t))

    ksynP = params.get("ksynP", 1.0)
    kdegP = params.get("kdegP", 0.1)
    kform = params.get("kform", 0.05)
    kelim = params.get("kelim", 0.2)

    dP = ksynP - kdegP * P - kform * c * P
    dR = kform * c * P - kelim * R
    return [dP, dR]


def ode_receptor_downregulation(t, y, conc_fn, params):
    """
    Receptor Down-regulation Model

    State: [Rfree, Rbound, E]
      Rfree : Serbest receptor
      Rbound: Drug-receptor complex
      E     : Etki

    dRfree/dt  = ksyn - kdeg×Rfree - kon×C×Rfree + koff×Rbound
    dRbound/dt = kon×C×Rfree - koff×Rbound - kint×Rbound
    E(t)       = Emax × Rbound / (Rtotal)
    """
    Rfree, Rbound = y[:2]
    c = float(conc_fn(t))

    ksyn  = params.get("ksyn", 1.0)
    kdeg  = params.get("kdeg", 0.05)
    kon   = params.get("kon", 0.1)
    koff  = params.get("koff", 0.02)
    kint  = params.get("kint", 0.01)    # Internalisation (down-regulation)

    dRfree  = ksyn - kdeg * Rfree - kon * c * Rfree + koff * Rbound
    dRbound = kon * c * Rfree - koff * Rbound - kint * Rbound
    return [dRfree, dRbound]


def ode_homeostatic(t, y, conc_fn, params):
    """
    Homeostatic Balance Model

    The body adapts against the drug effect to maintain homeostasis.

    State: [R, H]
      R : Response
      H : Homeostatic variable (adaptation)

    dR/dt = alpha × (C - H) - beta × R
    dH/dt = gamma × (R - R0)

    Tolerance: H approaches C → net stimulus decreases
    Rebound:  C falls → H still high → negative R
    """
    R, H = y
    c = float(conc_fn(t))

    alpha = params.get("alpha", 1.0)
    beta  = params.get("beta",  0.5)
    gamma = params.get("gamma", 0.1)
    R0    = params.get("R0",    0.0)    # Baseline response

    dR = alpha * (c - H) - beta * R
    dH = gamma * (R - R0)
    return [dR, dH]


# ─────────────────────────────────────────────
# Tolerance Model Interface
# ─────────────────────────────────────────────

ODE_TOLERANCE_REGISTRY = {
    "counter_regulation":   ode_counter_regulation,
    "precursor_pool":       ode_precursor_pool,
    "receptor_downregulation": ode_receptor_downregulation,
    "homeostatic":          ode_homeostatic,
}

TOLERANCE_DESCRIPTIONS = {
    "counter_regulation":      "Counter-regulation (typical for opioids, benzodiazepines)",
    "precursor_pool":          "Precursor pool depletion",
    "receptor_downregulation": "Receptor down-regulation (beta-blockers etc.)",
    "homeostatic":             "Homeostatic imbalance + rebound",
}

DEFAULT_PARAMS = {
    "counter_regulation":      {"kin": 1.0, "kout": 0.1, "Emax": 5.0, "EC50": 2.0,
                                "km_in": 1.0, "km_out": 0.05, "kmod": 0.2},
    "precursor_pool":          {"ksynP": 2.0, "kdegP": 0.1, "kform": 0.1, "kelim": 0.2},
    "receptor_downregulation": {"ksyn": 1.0, "kdeg": 0.05, "kon": 0.1, "koff": 0.02, "kint": 0.01},
    "homeostatic":             {"alpha": 1.0, "beta": 0.5, "gamma": 0.1, "R0": 0.0},
}


class ToleranceResult:
    """Tolerance simulation result."""

    def __init__(self, model_name, time, conc, state_traj, effect, params):
        self.model_name  = model_name
        self.time        = time
        self.conc        = conc
        self.state_traj  = state_traj   # full state vector
        self.effect      = effect       # main response profile
        self.params      = params

    def summary(self) -> str:
        peak_effect = self.effect.max()
        final_effect = self.effect[-1]
        tolerance_pct = (peak_effect - final_effect) / (peak_effect + 1e-10) * 100

        lines = [
            "=" * 55,
            "  PharmODE — Tolerance / Rebound Simulation",
            "=" * 55,
            f"  Model        : {self.model_name}",
            f"  Description    : {TOLERANCE_DESCRIPTIONS.get(self.model_name, '')}",
            "-" * 55,
            f"  Peak effect    : {peak_effect:.4f}",
            f"  Final effect   : {final_effect:.4f}",
            f"  Tolerance      : {tolerance_pct:.1f}%",
        ]
        if self.effect.min() < 0:
            lines.append(f"  Rebound min    : {self.effect.min():.4f}")
        lines.append("=" * 55)
        return "\n".join(lines)


class ToleranceModel:
    """
    Tolerance and rebound simulator.

    Usage:
        model = ToleranceModel('counter_regulation')
        result = model.simulate(
            time=time_array,
            conc=conc_array,
            params={'kin': 1.0, 'kout': 0.1, 'Emax': 5.0, 'EC50': 2.0}
        )
        print(result.summary())
    """

    def __init__(self, model_name: str = "counter_regulation"):
        if model_name not in ODE_TOLERANCE_REGISTRY:
            raise ValueError(
                f"Unknown tolerance model: '{model_name}'.\n"
                f"Available: {list(ODE_TOLERANCE_REGISTRY.keys())}"
            )
        self.model_name = model_name

    def simulate(
        self,
        time: np.ndarray,
        conc: np.ndarray,
        params: Optional[dict] = None,
    ) -> ToleranceResult:
        """
        Simulates tolerance / rebound dynamics.

        Parameters
        ----------
        time   : Time points
        conc   : Concentration profile (from PK model)
        params : Model parameters (None → defaults)
        """
        time = np.asarray(time, dtype=float)
        conc = np.asarray(conc, dtype=float)

        if params is None:
            params = DEFAULT_PARAMS[self.model_name].copy()

        # Convert concentration to interpolation function
        conc_fn = lambda t: float(np.interp(t, time, conc))

        ode_fn  = ODE_TOLERANCE_REGISTRY[self.model_name]

        # Initial conditions — according to model
        if self.model_name == "counter_regulation":
            kin    = params.get("kin", 1.0)
            kout   = params.get("kout", 0.1)
            km_in  = params.get("km_in", kin)
            km_out = params.get("km_out", kout)
            E0     = kin / kout      # Steady-state initialisation
            M0     = km_in / km_out
            y0     = [E0, M0]
        elif self.model_name == "precursor_pool":
            ksynP = params.get("ksynP", 2.0)
            kdegP = params.get("kdegP", 0.1)
            y0    = [ksynP / kdegP, 0.0]
        elif self.model_name == "receptor_downregulation":
            ksyn = params.get("ksyn", 1.0)
            kdeg = params.get("kdeg", 0.05)
            y0   = [ksyn / kdeg, 0.0]
        elif self.model_name == "homeostatic":
            y0 = [0.0, 0.0]

        sol = solve_ivp(
            fun=lambda t, y: ode_fn(t, y, conc_fn, params),
            t_span=(time[0], time[-1]),
            y0=y0,
            t_eval=time,
            method="LSODA",
            rtol=1e-5,
            atol=1e-8,
        )

        if not sol.success:
            raise RuntimeError(f"Tolerance ODE solution failed: {sol.message}")

        # Main response variable (first state for each model)
        effect = sol.y[0]

        return ToleranceResult(
            model_name=self.model_name,
            time=time,
            conc=conc,
            state_traj=sol.y,
            effect=effect,
            params=params,
        )

"""
PD Models — Pharmacodynamic ODE Systems
=============================================
Converts the concentration profile from the PK model into an effect.

Models:
    Direct:
        linear_pd       — E = slope × C
        emax_pd         — E = Emax × C^n / (EC50^n + C^n)

    Indirect Response:
        indirect_inhibit_kin  — Inhibition: dR/dt = kin×(1-Imax×C/(IC50+C)) - kout×R
        indirect_inhibit_kout — Inhibition: dR/dt = kin - kout×(1+Emax×C/(EC50+C))×R
        indirect_stim_kin     — Stimulation: dR/dt = kin×(1+Emax×C/(EC50+C)) - kout×R
        indirect_stim_kout    — Stimulation: dR/dt = kin - kout×(1-Imax×C/(IC50+C))×R

    Transit Compartment (delayed effect):
        transit_pd      — N transit compartment chain

    Cell Cycle (chemotherapy):
        cell_cycle_pd   - G1/S/G2M/M phases + apoptosis

Usage:
    from pharmode.pd.models import PDModel

    pd = PDModel('emax_pd', params={'Emax': 100, 'EC50': 5, 'n': 1.5, 'E0': 0})
    effect = pd.compute(concentration_array)
"""

import numpy as np
from scipy.integrate import solve_ivp
from typing import Dict, List, Optional, Tuple


# ─────────────────────────────────────────────
# PD Model Parameter Definitions
# ─────────────────────────────────────────────

PD_PARAMS: Dict[str, List[str]] = {
    "linear_pd":             ["slope", "E0"],
    "emax_pd":               ["Emax", "EC50", "n", "E0"],
    "indirect_inhibit_kin":  ["kin", "kout", "Imax", "IC50"],
    "indirect_inhibit_kout": ["kin", "kout", "Emax", "EC50"],
    "indirect_stim_kin":     ["kin", "kout", "Emax", "EC50"],
    "indirect_stim_kout":    ["kin", "kout", "Imax", "IC50"],
    "transit_pd":            ["ktr", "kout", "Emax", "EC50", "n_transit"],
    "cell_cycle_pd":         ["kg", "ks", "kg2m", "km", "kapop", "EC50_kill", "Emax_kill"],
}

PD_DESCRIPTIONS = {
    "linear_pd":             "Linear PD: E = E0 + slope × C",
    "emax_pd":               "Sigmoid Emax: E = E0 + Emax×Cⁿ/(EC50ⁿ+Cⁿ)",
    "indirect_inhibit_kin":  "Indirect response — inhibits production",
    "indirect_inhibit_kout": "Indirect response — inhibits elimination",
    "indirect_stim_kin":     "Indirect response — stimulates production",
    "indirect_stim_kout":    "Indirect response — stimulates elimination",
    "transit_pd":            "Transit compartment — delayed effect",
    "cell_cycle_pd":         "Cell-cycle model (G1/S/G2M/M) — chemotherapy",
}


# ─────────────────────────────────────────────
# 1. Direct PD Models
# ─────────────────────────────────────────────

def linear_pd(conc: np.ndarray, params: dict) -> np.ndarray:
    """
    Linear PD model.
    E(t) = E0 + slope × C(t)
    """
    return params["E0"] + params["slope"] * conc


def emax_pd(conc: np.ndarray, params: dict) -> np.ndarray:
    """
    Sigmoid Emax (Hill) model.
    E(t) = E0 + Emax × C(t)^n / (EC50^n + C(t)^n)

    n=1  : Emax model (hyperbolic)
    n>1  : Sigmoid (S-shape)
    """
    E0   = params.get("E0", 0.0)
    Emax = params["Emax"]
    EC50 = params["EC50"]
    n    = params.get("n", 1.0)
    c    = np.clip(conc, 0, None)
    return E0 + Emax * c**n / (EC50**n + c**n + 1e-10)


# ─────────────────────────────────────────────
# 2. Indirect Response Models
# ─────────────────────────────────────────────

def _sigmoid(c, emax, ec50, n=1):
    c = np.clip(c, 0, None)
    return emax * c**n / (ec50**n + c**n + 1e-10)


def _solve_indirect(
    conc_fn,        # callable that returns concentration as a function of time
    t_eval: np.ndarray,
    params: dict,
    ode_fn,
    R0: float,
) -> np.ndarray:
    """Solves the indirect-response ODEs."""
    sol = solve_ivp(
        fun=lambda t, y: ode_fn(t, y, np.interp(t, t_eval, conc_fn), params),
        t_span=(t_eval[0], t_eval[-1]),
        y0=[R0],
        t_eval=t_eval,
        method="LSODA",
        rtol=1e-5,
        atol=1e-8,
    )
    if sol.success:
        return sol.y[0]
    return np.full_like(t_eval, R0)


def indirect_inhibit_kin(time, conc, params):
    """
    Model I - inhibition of production (kin).
    dR/dt = kin × (1 - Imax×C/(IC50+C)) - kout × R
    Steady state R0 = kin/kout
    """
    kin  = params["kin"]
    kout = params["kout"]
    Imax = params.get("Imax", 1.0)
    IC50 = params["IC50"]
    R0   = kin / kout

    def ode(t, y, c, p):
        R  = y[0]
        ih = Imax * c / (IC50 + c + 1e-10)
        return [kin * (1 - ih) - kout * R]

    return _solve_indirect(conc, time, params, ode, R0)


def indirect_inhibit_kout(time, conc, params):
    """
    Model II - inhibition of elimination (kout).
    dR/dt = kin - kout × (1 - Imax×C/(IC50+C)) × R
    """
    kin  = params["kin"]
    kout = params["kout"]
    Imax = params.get("Imax", 1.0)
    IC50 = params["IC50"]
    R0   = kin / kout

    def ode(t, y, c, p):
        R  = y[0]
        ih = Imax * c / (IC50 + c + 1e-10)
        return [kin - kout * (1 - ih) * R]

    return _solve_indirect(conc, time, params, ode, R0)


def indirect_stim_kin(time, conc, params):
    """
    Model III - stimulation of production (kin).
    dR/dt = kin × (1 + Emax×C/(EC50+C)) - kout × R
    """
    kin  = params["kin"]
    kout = params["kout"]
    Emax = params["Emax"]
    EC50 = params["EC50"]
    R0   = kin / kout

    def ode(t, y, c, p):
        R  = y[0]
        st = Emax * c / (EC50 + c + 1e-10)
        return [kin * (1 + st) - kout * R]

    return _solve_indirect(conc, time, params, ode, R0)


def indirect_stim_kout(time, conc, params):
    """
    Model IV - stimulation of elimination (kout).
    dR/dt = kin - kout × (1 + Emax×C/(EC50+C)) × R
    """
    kin  = params["kin"]
    kout = params["kout"]
    Emax = params["Emax"]
    EC50 = params["EC50"]
    R0   = kin / kout

    def ode(t, y, c, p):
        R  = y[0]
        st = Emax * c / (EC50 + c + 1e-10)
        return [kin - kout * (1 + st) * R]

    return _solve_indirect(conc, time, params, ode, R0)


# ─────────────────────────────────────────────
# 3. Transit Compartment (Delayed Effect)
# ─────────────────────────────────────────────

def transit_pd(time, conc, params):
    """
    Transit compartment chain.
    N transit compartments + a final effect compartment.

    dT1/dt = ktr × (Drive - T1)
    dT2/dt = ktr × (T1 - T2)
    ...
    dTN/dt = ktr × (T(N-1) - TN)
    E(t) = TN (or a function of the final compartment)

    Drive = Emax × C^n / (EC50^n + C^n)
    """
    ktr      = params["ktr"]
    Emax     = params["Emax"]
    EC50     = params["EC50"]
    n        = params.get("n", 1.0)
    N        = int(params.get("n_transit", 3))
    E0       = params.get("E0", 0.0)

    def ode(t, y, p):
        c     = np.interp(t, time, conc)
        drive = Emax * c**n / (EC50**n + c**n + 1e-10)
        dydt  = [ktr * (drive - y[0])]
        for i in range(1, N):
            dydt.append(ktr * (y[i-1] - y[i]))
        return dydt

    sol = solve_ivp(
        fun=lambda t, y: ode(t, y, params),
        t_span=(time[0], time[-1]),
        y0=[0.0] * N,
        t_eval=time,
        method="LSODA",
        rtol=1e-5, atol=1e-8,
    )
    if sol.success:
        return E0 + sol.y[-1]  # final transit compartment
    return np.full_like(time, E0)


# ─────────────────────────────────────────────
# 4. Cell-cycle model (chemotherapy)
# ─────────────────────────────────────────────

def cell_cycle_pd(time, conc, params):
    """
    Simplified cell-cycle model.
    G1 -> S -> G2M -> M -> (apoptosis or return to G1)

    State: [G1, S, G2M, M, A]  (A = apoptotic cells)

    dG1/dt  = 2×km×M - kg×G1  - kill(C)×G1
    dS/dt   = kg×G1  - ks×S   - kill(C)×S
    dG2M/dt = ks×S   - kg2m×G2M - kill(C)×G2M
    dM/dt   = kg2m×G2M - km×M  - kill(C)×M
    dA/dt   = kill(C)×(G1+S+G2M+M) - kapop×A

    kill(C) = Emax_kill × C / (EC50_kill + C)
    """
    kg       = params.get("kg",        0.04)    # G1 transition rate
    ks       = params.get("ks",        0.06)    # S-phase transition rate
    kg2m     = params.get("kg2m",      0.05)    # G2M transition rate
    km       = params.get("km",        0.08)    # M-phase transition rate
    kapop    = params.get("kapop",     0.1)     # Apoptosis rate
    EC50_kill = params.get("EC50_kill", 1.0)   # Drug EC50
    Emax_kill = params.get("Emax_kill", 0.5)   # Maximum kill rate
    n_kill   = params.get("n_kill",    1.0)

    # Initial condition: steady-state cell distribution
    total0 = 1000.0
    G1_0   = total0 * 0.50
    S_0    = total0 * 0.25
    G2M_0  = total0 * 0.15
    M_0    = total0 * 0.10
    A_0    = 0.0

    def kill_rate(c):
        c = max(c, 0)
        return Emax_kill * c**n_kill / (EC50_kill**n_kill + c**n_kill + 1e-10)

    def ode(t, y):
        G1, S, G2M, M, A = y
        c  = float(np.interp(t, time, conc))
        kr = kill_rate(c)

        dG1  = 2*km*M  - kg*G1   - kr*G1
        dS   = kg*G1   - ks*S    - kr*S
        dG2M = ks*S    - kg2m*G2M - kr*G2M
        dM   = kg2m*G2M - km*M   - kr*M
        dA   = kr*(G1 + S + G2M + M) - kapop*A

        return [dG1, dS, dG2M, dM, dA]

    sol = solve_ivp(
        fun=ode,
        t_span=(time[0], time[-1]),
        y0=[G1_0, S_0, G2M_0, M_0, A_0],
        t_eval=time,
        method="LSODA",
        rtol=1e-4, atol=1e-6,
    )

    if sol.success:
        total_cells = sol.y[:4].sum(axis=0)  # Viable cells
        return sol.y, total_cells
    return None, np.full_like(time, total0)


# ─────────────────────────────────────────────
# PDModel — Combined Interface
# ─────────────────────────────────────────────

PD_REGISTRY = {
    "linear_pd":             lambda t, c, p: linear_pd(c, p),
    "emax_pd":               lambda t, c, p: emax_pd(c, p),
    "indirect_inhibit_kin":  indirect_inhibit_kin,
    "indirect_inhibit_kout": indirect_inhibit_kout,
    "indirect_stim_kin":     indirect_stim_kin,
    "indirect_stim_kout":    indirect_stim_kout,
    "transit_pd":            transit_pd,
    "cell_cycle_pd":         lambda t, c, p: cell_cycle_pd(t, c, p)[1],  # total viable cells
}


class PDModel:
    """
    PD model wrapper.

    Usage:
        pd = PDModel('emax_pd', params={'Emax': 95, 'EC50': 5, 'n': 2, 'E0': 0})
        effect = pd.compute(time, concentration)

    Or directly from a PK result:
        pd = PDModel.from_pk_result(result, pd_model='emax_pd', pd_params={...})
    """

    def __init__(self, pd_model: str, params: dict):
        if pd_model not in PD_REGISTRY:
            raise ValueError(
                f"Unknown PD model: '{pd_model}'.\n"
                f"Valid models: {list(PD_REGISTRY.keys())}"
            )
        self.pd_model = pd_model
        self.params   = params

    def compute(self, time: np.ndarray, concentration: np.ndarray) -> np.ndarray:
        """
        Computes the PD effect.

        Returns
        -------
        effect : np.ndarray — effect profile (over time)
        """
        fn = PD_REGISTRY[self.pd_model]
        return fn(time, concentration, self.params)

    @classmethod
    def from_pk_result(cls, pk_result, pd_model: str, pd_params: dict) -> "PDModel":
        """Create a PD model from a PK result."""
        return cls(pd_model, pd_params)

    def summary(self) -> str:
        lines = [
            "=" * 50,
            "  PharmODE — PD Model",
            "=" * 50,
            f"  Model : {self.pd_model}",
            f"  Description : {PD_DESCRIPTIONS.get(self.pd_model, '')}",
            "-" * 50,
            "  Parameters:",
        ]
        for k, v in self.params.items():
            lines.append(f"    {k:<15}: {v}")
        lines.append("=" * 50)
        return "\n".join(lines)

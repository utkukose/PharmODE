"""
Multi-Dose ODE Solver
========================
Integrates the DosingRegimen into the ODE system.
Updates the initial condition at each dose event,
and adds a continuous rate term for infusions.

Technical approach:
    The ODE system is solved separately between dose events.
    At each bolus dose, the absorption (or central) compartment
    receives an instantaneous addition.
    A time-dependent input term is added to the ODE for infusions.
"""

import numpy as np
from pharmode._compat import trapezoid
from scipy.integrate import solve_ivp
from typing import Dict, List, Optional, Tuple
import warnings

from pharmode.models.compartmental import (
    ODE_REGISTRY,
    MODEL_PARAMS,
    get_initial_conditions,
    get_plasma_concentration_index,
)
from pharmode.intake.dosing_regimen import DosingRegimen, DoseEvent


def _ode_with_infusion(t, y, model_name, params, regimen):
    """
    ODE function with infusion rate term added.
    Used only for regimens containing infusions.
    """
    ode_fn = ODE_REGISTRY[model_name]
    dydt   = list(ode_fn(t, y, params))

    # Active infusion rate
    rate = regimen.get_infusion_rate(t)
    if rate > 0:
        # Add to central compartment for IV models
        oral_models = ["1cmt_oral", "2cmt_oral", "3cmt_oral"]
        if model_name in oral_models:
            dydt[1] += rate / params.get("Vd1", params.get("Vd", 1.0))
        else:
            dydt[0] += rate / params.get("Vd1", params.get("Vd", 1.0))

    return dydt


class MultiDoseSolver:
    """
    Multi-dose ODE solver.

    Usage:
        solver = MultiDoseSolver(model_name, params, regimen)
        time, conc = solver.solve()
    """

    def __init__(
        self,
        model_name: str,
        params: dict,
        regimen: DosingRegimen,
        t_eval: Optional[np.ndarray] = None,
        rtol: float = 1e-5,
        atol: float = 1e-8,
    ):
        self.model_name = model_name
        self.params     = params
        self.regimen    = regimen
        self.rtol       = rtol
        self.atol       = atol

        # Simulation time vector
        if t_eval is not None:
            self.t_eval = np.asarray(t_eval)
        else:
            self.t_eval = regimen.simulation_time()

        self.plasma_idx = get_plasma_concentration_index(model_name)
        self.oral_models = ["1cmt_oral", "2cmt_oral", "3cmt_oral"]

    def _apply_bolus(self, y: np.ndarray, event: DoseEvent) -> np.ndarray:
        """
        Applies a bolus dose to the state vector.
        Oral: add to absorption compartment (y[0])
        IV: add to central compartment (y[0], as concentration)
        """
        y_new = y.copy()
        if self.model_name in self.oral_models:
            # y[0] = A (absorption compartment, in dose units)
            y_new[0] += event.amount
        else:
            # y[0] = C (concentration) - add dose/Vd
            vd = self.params.get("Vd1", self.params.get("Vd", 1.0))
            y_new[0] += event.amount / vd
        return y_new

    def solve(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Solves the complete multi-dose simulation.

        Returns
        -------
        (time_array, concentration_array)
        """
        events    = self.regimen.events
        t_eval    = self.t_eval
        t_start   = t_eval[0]
        t_end     = t_eval[-1]

        # Integration has to begin when dosing begins, not when sampling
        # begins. Clinical records routinely take the first sample after the
        # first dose, and an infusion may already be running at that point;
        # starting the solve at the first observation would silently discard
        # everything administered before it and leave the state at zero.
        dose_start = min((e.time for e in events), default=t_start)
        t_begin = min(t_start, dose_start)

        # Initial condition - zero unless there is a dose at t0
        # First event separate will process
        n_states = len(get_initial_conditions(self.model_name, 1.0, self.params))
        y_current = np.zeros(n_states)

        # Use all dose event times as segment boundaries
        event_times = sorted(set(
            [t_begin] +
            [e.time for e in events] +
            [e.end_time for e in events if e.is_infusion] +
            [t_end]
        ))
        event_times = [t for t in event_times if t_begin <= t <= t_end]

        # Accumulate results
        all_times = []
        all_concs = []

        # Any infusion present?
        use_infusion_ode = self.regimen.has_infusion

        for i in range(len(event_times) - 1):
            t0 = event_times[i]
            t1 = event_times[i + 1]

            if t1 <= t0:
                continue

            # Apply bolus doses occurring in this interval
            bolus_events = self.regimen.get_active_bolus_doses(t0, t1)

            # Apply the bolus at the first time point
            for ev in bolus_events:
                if abs(ev.time - t0) < 1e-9:
                    y_current = self._apply_bolus(y_current, ev)

            # Select points from t_eval within this range
            mask    = (t_eval >= t0) & (t_eval <= t1)
            t_chunk = t_eval[mask]

            # Integrate across the whole segment. Using the span of the
            # observations that happen to fall inside it would skip the
            # interval between a dose and the first sample taken after it,
            # and would carry a state forward that was never integrated.
            grid = np.unique(np.concatenate(([t0], t_chunk, [t1])))

            # ODE solve
            if use_infusion_ode:
                ode_fn = lambda t, y: _ode_with_infusion(
                    t, y, self.model_name, self.params, self.regimen
                )
            else:
                ode_fn = lambda t, y: ODE_REGISTRY[self.model_name](t, y, self.params)

            try:
                sol = solve_ivp(
                    fun=ode_fn,
                    t_span=(t0, t1),
                    y0=y_current,
                    t_eval=grid,
                    method="LSODA",
                    rtol=self.rtol,
                    atol=self.atol,
                    max_step=min(1.0, (t1 - t0) / 5),
                )

                if sol.success:
                    # Update the final state
                    y_current = sol.y[:, -1]

                    # Append results (prevent duplicate t points)
                    if all_times and len(sol.t) > 0 and abs(sol.t[0] - all_times[-1]) < 1e-9:
                        all_times.extend(sol.t[1:].tolist())
                        all_concs.extend(sol.y[self.plasma_idx, 1:].tolist())
                    else:
                        all_times.extend(sol.t.tolist())
                        all_concs.extend(sol.y[self.plasma_idx].tolist())
                else:
                    warnings.warn(f"ODE solution failed t=[{t0:.2f},{t1:.2f}]: {sol.message}")
                    # Leave the state unchanged and continue
                    all_times.extend(grid.tolist())
                    all_concs.extend([np.nan] * len(grid))

            except Exception as e:
                warnings.warn(f"ODE error t=[{t0:.2f},{t1:.2f}]: {e}")
                all_times.extend(grid.tolist())
                all_concs.extend([np.nan] * len(grid))

        time_arr = np.array(all_times)
        conc_arr = np.clip(np.array(all_concs), 0, None)

        # Remove duplicate time points
        _, unique_idx = np.unique(time_arr, return_index=True)
        return time_arr[unique_idx], conc_arr[unique_idx]


def simulate_multidose(
    model_name: str,
    params: dict,
    regimen: DosingRegimen,
    t_eval: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """
    Multi-dose simulation — single-call interface.

    Parameters
    ----------
    model_name : ODE model name
    params     : Model parameters
    regimen    : DosingRegimen instance
    t_eval     : Simulation time points (None -> automatic)

    Returns
    -------
    {'time': array, 'concentration': array}

    Example
    -----
    >>> from pharmode.intake.dosing_regimen import DosingRegimen
    >>> reg = DosingRegimen.multiple(dose=100, interval=12, n_doses=14)
    >>> result = simulate_multidose('1cmt_oral',
    ...     params={'CL': 2.0, 'Vd': 10.0, 'ka': 1.5},
    ...     regimen=reg)
    """
    solver = MultiDoseSolver(model_name, params, regimen, t_eval)
    time, conc = solver.solve()

    # The integrator adds break points at each dose so that the discontinuity
    # is resolved. When the caller asked for specific times, give those back:
    # a returned grid of a different length is a trap for anyone comparing the
    # output with their own observations.
    if t_eval is not None:
        t_req = np.asarray(t_eval, dtype=float)
        if t_req.shape != time.shape or not np.allclose(t_req, time):
            conc = np.interp(t_req, time, conc)
            time = t_req

    return {"time": time, "concentration": conc}


def compute_steady_state_metrics(
    time: np.ndarray,
    conc: np.ndarray,
    regimen: DosingRegimen,
    last_n_cycles: int = 3,
) -> dict:
    """
    Computes steady-state PK parameters.

    Computes Cmax_ss, Cmin_ss, AUC_ss over the last few dosing intervals.

    Parameters
    ----------
    time          : Simulation time array
    conc          : Concentration array
    regimen       : Dosing regimen
    last_n_cycles : How many trailing intervals to use for the steady state
    """
    if regimen.is_single or len(regimen.events) < 3:
        return {}

    # Find the last dosing interval
    dose_times = regimen.dose_times
    if len(dose_times) < last_n_cycles + 1:
        last_n_cycles = len(dose_times) - 1

    t_ss_start = dose_times[-last_n_cycles]
    t_ss_end   = regimen.duration + 24  # 24h after the last dose

    mask = (time >= t_ss_start) & (time <= min(t_ss_end, time[-1]))
    t_ss = time[mask]
    c_ss = conc[mask]

    if len(c_ss) < 3:
        return {}

    # AUC_ss: son interval
    last_interval_start = dose_times[-1]
    mask_last = (time >= last_interval_start)
    if mask_last.sum() > 2:
        auc_ss = float(trapezoid(conc[mask_last], time[mask_last]))
    else:
        auc_ss = float(trapezoid(c_ss, t_ss))

    return {
        "Cmax_ss":         float(c_ss.max()),
        "Cmin_ss":         float(c_ss.min()),
        "Cavg_ss":         float(c_ss.mean()),
        "AUC_ss":          auc_ss,
        "fluctuation":     float((c_ss.max() - c_ss.min()) / (c_ss.mean() + 1e-10)),
        "accumulation_R":  float(c_ss.max() / (conc[:10].max() + 1e-10)) if len(conc) > 10 else None,
        "t_ss_start":      float(t_ss_start),
    }

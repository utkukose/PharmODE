"""
Dosing Regimen Engine
==================
Defines any clinical dosing protocol and injects it into the ODE system as
a dosing event.

Supported Regimens:
    single      — Single dose (current behaviour)
    multiple    — Multiple dose (once, twice, three-times daily …)
    infusion    — IV infusion (constant rate, fixed duration)
    cycle       — Cycle-based (ON/OFF period — chemotherapy)
    loading     — Loading dose + maintenance dose
    custom      — User-defined list of dose events

Usage:
    from pharmode.intake.dosing_regimen import DosingRegimen

    # Per day 2× oral, 7 day
    reg = DosingRegimen.multiple(dose=100, interval=12, n_doses=14, route='oral')

    # 30-min IV infusion, every 72 h, 4 doses
    reg = DosingRegimen.infusion(dose=500, duration=0.5, interval=72, n_doses=4)

    # chemotherapy cycle: 5 day ON, 16 day OFF, 3 cycle
    reg = DosingRegimen.cycle(dose=200, on_days=5, off_days=16, n_cycles=3)
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import warnings


@dataclass
class DoseEvent:
    """
    A single dose event.

    time     : Time of dose administration (hours)
    amount   : Dose amount
    duration : Infusion duration (hours) — 0 means bolus
    route    : Route of administration
    """
    time:     float
    amount:   float
    duration: float = 0.0    # 0 → bolus/oral, >0 → infusion
    route:    str   = "oral"

    @property
    def is_infusion(self) -> bool:
        return self.duration > 0

    @property
    def end_time(self) -> float:
        return self.time + self.duration

    @property
    def rate(self) -> float:
        """Infusion rate (amount/hour)."""
        if self.duration > 0:
            return self.amount / self.duration
        return 0.0


class DosingRegimen:
    """
    Dosing regimen descriptor.

    Attributes
    ----------
    events      : List of DoseEvent, sorted by time
    route       : Dominant route of administration
    total_dose  : Total administered dose
    duration    : Total duration of the regimen (hours)
    """

    def __init__(self, events: List[DoseEvent], label: str = ""):
        if not events:
            raise ValueError("At least one dose event is required.")
        self.events = sorted(events, key=lambda e: e.time)
        self.label  = label

    # ─────────────────────────────────────────
    # Factory methods
    # ─────────────────────────────────────────

    @classmethod
    def single(cls, dose: float, time: float = 0.0, route: str = "oral") -> "DosingRegimen":
        """Single dose."""
        return cls(
            events=[DoseEvent(time=time, amount=dose, route=route)],
            label=f"Single dose {dose} ({route})"
        )

    @classmethod
    def multiple(
        cls,
        dose: float,
        interval: float,
        n_doses: int,
        start_time: float = 0.0,
        route: str = "oral",
    ) -> "DosingRegimen":
        """
        Multiple dose.

        Parameters
        ----------
        dose       : Amount per dose
        interval   : Interval between doses (hours) — twice daily → interval=12
        n_doses    : Total number of doses
        start_time : Start time of first dose
        route      : Route of administration
        """
        events = [
            DoseEvent(
                time=start_time + i * interval,
                amount=dose,
                route=route,
            )
            for i in range(n_doses)
        ]
        return cls(
            events=events,
            label=f"Repeated: {dose} × {n_doses}, her {interval}h ({route})"
        )

    @classmethod
    def infusion(
        cls,
        dose: float,
        duration: float,
        interval: Optional[float] = None,
        n_doses: int = 1,
        start_time: float = 0.0,
        route: str = "iv",
    ) -> "DosingRegimen":
        """
        IV infusion.

        Parameters
        ----------
        dose     : Total infused dose
        duration : Infusion duration (hours) — 0.5 = 30 minutes
        interval : Time between repeated infusions (hours)
        n_doses  : Number of infusions
        """
        if n_doses > 1 and interval is None:
            raise ValueError("interval is required for repeated infusions.")

        events = []
        for i in range(n_doses):
            t = start_time + i * (interval or 0)
            events.append(DoseEvent(
                time=t,
                amount=dose,
                duration=duration,
                route=route,
            ))
        return cls(
            events=events,
            label=f"Infusion: {dose} / {duration}h × {n_doses}"
        )

    @classmethod
    def cycle(
        cls,
        dose: float,
        on_days: int,
        off_days: int,
        n_cycles: int,
        doses_per_day: int = 1,
        route: str = "oral",
        start_time: float = 0.0,
    ) -> "DosingRegimen":
        """
        Cycle-based dosing regimen (chemotherapy).

        Parameters
        ----------
        dose          : Amount per dose
        on_days       : Number of active treatment days
        off_days      : Number of off days
        n_cycles      : Number of cycles
        doses_per_day : Number of doses per day
        """
        cycle_duration = (on_days + off_days) * 24  # convert to hours
        interval_h     = 24 / doses_per_day

        events = []
        for c in range(n_cycles):
            cycle_start = start_time + c * cycle_duration
            for d in range(on_days):
                for j in range(doses_per_day):
                    t = cycle_start + d * 24 + j * interval_h
                    events.append(DoseEvent(
                        time=t,
                        amount=dose,
                        route=route,
                    ))

        return cls(
            events=events,
            label=(
                f"Cycle: {dose} × {doses_per_day}/day, "
                f"{on_days}g ON / {off_days}g OFF, {n_cycles} cycle"
            )
        )

    @classmethod
    def loading_maintenance(
        cls,
        loading_dose: float,
        maintenance_dose: float,
        interval: float,
        n_maintenance: int,
        route: str = "oral",
        start_time: float = 0.0,
    ) -> "DosingRegimen":
        """
        Loading dose + maintenance dose.

        Parameters
        ----------
        loading_dose     : Initial high loading dose
        maintenance_dose : Subsequent maintenance doses
        interval         : Interval between maintenance doses (hours)
        n_maintenance    : Number of maintenance doses
        """
        events = [DoseEvent(time=start_time, amount=loading_dose, route=route)]
        for i in range(1, n_maintenance + 1):
            events.append(DoseEvent(
                time=start_time + i * interval,
                amount=maintenance_dose,
                route=route,
            ))
        return cls(
            events=events,
            label=f"Loading {loading_dose} + Maintenance {maintenance_dose} × {n_maintenance}"
        )

    @classmethod
    def custom(cls, events: List[dict], route: str = "oral") -> "DosingRegimen":
        """
        User-defined dose events.

        events: [{"time": 0, "amount": 100}, {"time": 12, "amount": 50}, ...]
        """
        dose_events = [
            DoseEvent(
                time=float(e["time"]),
                amount=float(e["amount"]),
                duration=float(e.get("duration", 0)),
                route=e.get("route", route),
            )
            for e in events
        ]
        return cls(events=dose_events, label="Custom regimen")

    # ─────────────────────────────────────────
    # Helper properties
    # ─────────────────────────────────────────

    @property
    def route(self) -> str:
        return self.events[0].route

    @property
    def total_dose(self) -> float:
        return sum(e.amount for e in self.events)

    @property
    def n_doses(self) -> int:
        return len(self.events)

    @property
    def duration(self) -> float:
        """Total duration of the regimen (hours)."""
        last = self.events[-1]
        return last.end_time if last.is_infusion else last.time

    @property
    def dose_times(self) -> np.ndarray:
        return np.array([e.time for e in self.events])

    @property
    def is_single(self) -> bool:
        return len(self.events) == 1

    @property
    def has_infusion(self) -> bool:
        return any(e.is_infusion for e in self.events)

    def get_infusion_rate(self, t: float) -> float:
        """
        Returns the total infusion rate at time t.
        Summed if multiple infusions are active simultaneously.
        """
        rate = 0.0
        for e in self.events:
            if e.is_infusion and e.time <= t < e.end_time:
                rate += e.rate
        return rate

    def get_active_bolus_doses(self, t_prev: float, t_curr: float) -> List[DoseEvent]:
        """
        Returns bolus doses occurring in [t_prev, t_curr).
        Used to detect doses applied between ODE solver steps.
        """
        return [
            e for e in self.events
            if not e.is_infusion and t_prev <= e.time < t_curr
        ]

    def simulation_time(self, extra_hours: float = 24.0) -> np.ndarray:
        """
        Recommended simulation time vector for the regimen.
        Adds dense points around each dose time (for absorption/peak capture).
        """
        # Base grid
        t_end = self.duration + extra_hours
        base  = np.linspace(0, t_end, max(200, int(t_end * 5)))

        # Extra points around each dose time
        extra = []
        for e in self.events:
            t = e.time
            extra.extend(np.linspace(max(0, t - 0.1), t + 4, 30))
            if e.is_infusion:
                extra.extend(np.linspace(e.end_time - 0.1, e.end_time + 1, 10))

        all_times = np.unique(np.concatenate([base, extra]))
        return all_times[all_times <= t_end + 0.01]

    def summary(self) -> str:
        lines = [
            "=" * 50,
            "  PharmODE - Dosing Regimen",
            "=" * 50,
            f"  Label          : {self.label}",
            f"  No. doses      : {self.n_doses}",
            f"  Total dose     : {self.total_dose:.2f}",
            f"  Duration       : {self.duration:.1f} h",
            f"  Infusion       : {'Yes' if self.has_infusion else 'No'}",
            "-" * 50,
            "  Dose Events (first 10):",
        ]
        for e in self.events[:10]:
            inf_str = f" [infusion {e.duration}h]" if e.is_infusion else ""
            lines.append(f"    t={e.time:>7.2f}h  →  {e.amount:.2f}{inf_str}")
        if len(self.events) > 10:
            lines.append(f"    ... and {len(self.events)-10} more doses")
        lines.append("=" * 50)
        return "\n".join(lines)

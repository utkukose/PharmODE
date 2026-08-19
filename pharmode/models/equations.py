"""
Fitted Equation Rendering
=========================
Turns a fitted model into the differential equations it actually represents,
with the estimated values substituted in.

The point of the library is to return a mathematical model, so the model
should be legible as mathematics and not only as a parameter table. This
module renders that text with no plotting dependency, which is why it lives
in `models` rather than `viz`.

    from pharmode.models.equations import fitted_equation
    print(fitted_equation("1cmt_oral", {"CL": 1.53, "Vd": 29.6, "ka": 1.49},
                          dose=320))
"""

import math

import numpy as np
from typing import Dict, List, Optional


def _f(x: float) -> str:
    """Format a coefficient compactly without losing precision."""
    if x == 0:
        return "0"
    a = abs(x)
    if a >= 1e4 or a < 1e-4:
        return f"{x:.4g}"
    return f"{x:.6g}"


def _ode_lines(model: str, p: Dict[str, float]) -> List[tuple]:
    """
    Returns [(lhs, symbolic_rhs, numeric_rhs), ...] for the given model.
    Missing parameters raise KeyError, which the caller converts into a
    graceful message rather than a crash.
    """
    g = p.get

    if model == "1cmt_iv":
        ke = g("CL") / g("Vd")
        return [("dC/dt", "-(CL/Vd)·C", f"-{_f(ke)}·C")]

    if model == "1cmt_oral":
        ka, ke = g("ka"), g("CL") / g("Vd")
        kaVd = g("ka") / g("Vd")
        return [
            ("dA/dt", "-ka·A", f"-{_f(ka)}·A"),
            ("dC/dt", "(ka/Vd)·A - (CL/Vd)·C", f"{_f(kaVd)}·A - {_f(ke)}·C"),
        ]

    if model == "2cmt_iv":
        a = (g("CL") + g("Q")) / g("Vd1")
        b = g("Q") / g("Vd2")
        c = g("Q") / g("Vd1")
        return [
            ("dC1/dt", "-((CL+Q)/Vd1)·C1 + (Q/Vd2)·C2",
             f"-{_f(a)}·C1 + {_f(b)}·C2"),
            ("dC2/dt", "(Q/Vd1)·C1 - (Q/Vd2)·C2",
             f"{_f(c)}·C1 - {_f(b)}·C2"),
        ]

    if model == "2cmt_oral":
        ka = g("ka")
        kaVd1 = g("ka") / g("Vd1")
        a = (g("CL") + g("Q")) / g("Vd1")
        b = g("Q") / g("Vd2")
        c = g("Q") / g("Vd1")
        return [
            ("dA/dt", "-ka·A", f"-{_f(ka)}·A"),
            ("dC1/dt", "(ka/Vd1)·A - ((CL+Q)/Vd1)·C1 + (Q/Vd2)·C2",
             f"{_f(kaVd1)}·A - {_f(a)}·C1 + {_f(b)}·C2"),
            ("dC2/dt", "(Q/Vd1)·C1 - (Q/Vd2)·C2",
             f"{_f(c)}·C1 - {_f(b)}·C2"),
        ]

    if model in ("3cmt_iv", "3cmt_oral"):
        a = (g("CL") + g("Q2") + g("Q3")) / g("Vd1")
        b2, b3 = g("Q2") / g("Vd2"), g("Q3") / g("Vd3")
        c2, c3 = g("Q2") / g("Vd1"), g("Q3") / g("Vd1")
        rows = []
        if model == "3cmt_oral":
            rows.append(("dA/dt", "-ka·A", f"-{_f(g('ka'))}·A"))
            lead = f"{_f(g('ka') / g('Vd1'))}·A "
            sym_lead = "(ka/Vd1)·A "
        else:
            lead, sym_lead = "", ""
        rows += [
            ("dC1/dt",
             f"{sym_lead}- ((CL+Q2+Q3)/Vd1)·C1 + (Q2/Vd2)·C2 + (Q3/Vd3)·C3",
             f"{lead}- {_f(a)}·C1 + {_f(b2)}·C2 + {_f(b3)}·C3"),
            ("dC2/dt", "(Q2/Vd1)·C1 - (Q2/Vd2)·C2", f"{_f(c2)}·C1 - {_f(b2)}·C2"),
            ("dC3/dt", "(Q3/Vd1)·C1 - (Q3/Vd3)·C3", f"{_f(c3)}·C1 - {_f(b3)}·C3"),
        ]
        return rows

    if model == "1cmt_mm":
        return [("dC/dt", "-(Vmax·C) / ((Km + C)·Vd)",
                 f"-({_f(g('Vmax'))}·C) / (({_f(g('Km'))} + C)·{_f(g('Vd'))})")]

    if model == "2cmt_mm":
        b = g("Q") / g("Vd2")
        c = g("Q") / g("Vd1")
        return [
            ("dC1/dt", "-(Vmax·C1)/((Km+C1)·Vd1) - (Q/Vd1)·C1 + (Q/Vd2)·C2",
             f"-({_f(g('Vmax'))}·C1)/(({_f(g('Km'))}+C1)·{_f(g('Vd1'))}) "
             f"- {_f(c)}·C1 + {_f(b)}·C2"),
            ("dC2/dt", "(Q/Vd1)·C1 - (Q/Vd2)·C2", f"{_f(c)}·C1 - {_f(b)}·C2"),
        ]

    if model == "tmdd":
        ke = g("CL") / g("Vd")
        return [
            ("dC/dt",  "-(CL/Vd)·C - kon·C·R + koff·RC",
             f"-{_f(ke)}·C - {_f(g('kon'))}·C·R + {_f(g('koff'))}·RC"),
            ("dR/dt",  "ksyn - kdeg·R - kon·C·R + koff·RC",
             f"{_f(g('ksyn'))} - {_f(g('kdeg'))}·R "
             f"- {_f(g('kon'))}·C·R + {_f(g('koff'))}·RC"),
            ("dRC/dt", "kon·C·R - koff·RC - kint·RC",
             f"{_f(g('kon'))}·C·R - {_f(g('koff'))}·RC - {_f(g('kint'))}·RC"),
        ]

    return []


def _initial_conditions(model: str, p: Dict[str, float],
                        dose: Optional[float]) -> str:
    if dose is None:
        return ""
    g = p.get
    if model in ("1cmt_oral", "2cmt_oral", "3cmt_oral"):
        return f"A(0) = {_f(dose)},  all concentrations = 0"
    if model == "1cmt_iv":
        return f"C(0) = Dose/Vd = {_f(dose / g('Vd'))}"
    if model in ("2cmt_iv", "2cmt_mm"):
        return f"C1(0) = Dose/Vd1 = {_f(dose / g('Vd1'))},  C2(0) = 0"
    if model == "3cmt_iv":
        return f"C1(0) = Dose/Vd1 = {_f(dose / g('Vd1'))},  C2(0) = C3(0) = 0"
    if model == "1cmt_mm":
        return f"C(0) = Dose/Vd = {_f(dose / g('Vd'))}"
    if model == "tmdd":
        return (f"C(0) = Dose/Vd = {_f(dose / g('Vd'))},  "
                f"R(0) = ksyn/kdeg = {_f(g('ksyn') / g('kdeg'))},  RC(0) = 0")
    return ""


def closed_form(model: str, p: Dict[str, float],
                dose: Optional[float]) -> Optional[str]:
    """
    Explicit solution C(t), where one exists.

    Only the one-compartment linear models have a closed form; everything
    else is solved numerically and returns None.
    """
    if dose is None:
        return None
    g = p.get
    try:
        if model == "1cmt_iv":
            ke = g("CL") / g("Vd")
            return (f"C(t) = {_f(dose / g('Vd'))} · exp(-{_f(ke)}·t)")
        if model == "1cmt_oral":
            ka, ke = g("ka"), g("CL") / g("Vd")
            if abs(ka - ke) < 1e-9:
                return None
            amp = dose * ka / (g("Vd") * (ka - ke))
            return (f"C(t) = {_f(amp)} · "
                    f"(exp(-{_f(ke)}·t) - exp(-{_f(ka)}·t))")
    except (KeyError, TypeError, ZeroDivisionError):
        return None
    return None


def _disposition_rates(model: str, p: Dict[str, float]):
    """
    Micro-constants of the linear disposition system, or None when the model
    has no constant rates (Michaelis-Menten and TMDD elimination).
    """
    g = p.get
    if "CL" not in p:
        return None
    v1 = g("Vd") if "Vd" in p else g("Vd1")
    if not v1:
        return None
    k10 = g("CL") / v1

    if "Q" in p and "Vd2" in p:                       # two compartments
        return [k10, g("Q") / v1, g("Q") / g("Vd2")]
    if "Q2" in p and "Q3" in p:                       # three compartments
        return [k10, g("Q2") / v1, g("Q2") / g("Vd2"),
                g("Q3") / v1, g("Q3") / g("Vd3")]
    return [k10]                                      # one compartment


def _exponents(rates) -> list:
    """
    Eigenvalues of the disposition system, as positive rate constants in
    descending order. For one compartment this is simply [k10]; for two and
    three it is the alpha/beta and alpha/beta/gamma set obtained from the
    characteristic polynomial.
    """
    if len(rates) == 1:
        return [rates[0]]

    if len(rates) == 3:
        k10, k12, k21 = rates
        s = k10 + k12 + k21
        disc = s * s - 4 * k10 * k21
        if disc < 0:
            return []
        r = math.sqrt(disc)
        return sorted([(s + r) / 2, (s - r) / 2], reverse=True)

    k10, k12, k21, k13, k31 = rates
    # lambda^3 + a2 lambda^2 + a1 lambda + a0 = 0, signs as for -A
    a2 = k10 + k12 + k21 + k13 + k31
    a1 = (k10 * k21 + k10 * k31 + k12 * k31
          + k13 * k21 + k21 * k31)
    a0 = k10 * k21 * k31
    roots = np.roots([1.0, a2, a1, a0]) * -1.0
    real = [float(x.real) for x in roots
            if abs(x.imag) < 1e-9 and x.real > 0]
    return sorted(real, reverse=True)


def derived_quantities(model: str, p: Dict[str, float]) -> Dict[str, float]:
    """
    Secondary parameters implied by the fit.

    For one compartment the elimination rate constant and its half-life are
    the same quantity. For two and three compartments they are not: CL/V1 is
    the elimination micro-constant k10, while the half-life that governs the
    observable terminal decline is set by the smallest eigenvalue of the
    disposition system. Both are reported, along with the distribution phase,
    so that a terminal half-life taken from this output can be compared with
    a published one.
    """
    out: Dict[str, float] = {}
    g = p.get
    try:
        rates = _disposition_rates(model, p)
        if rates:
            out["ke"] = rates[0]
            lam = _exponents(rates)
            if lam:
                if len(lam) == 1:
                    out["t_half"] = math.log(2) / lam[0]
                else:
                    out["t_half_alpha"] = math.log(2) / lam[0]
                    out["t_half"] = math.log(2) / lam[-1]
                    if len(lam) == 3:
                        out["t_half_beta"] = math.log(2) / lam[1]

        if "ka" in p and "ke" in out and abs(p["ka"] - out["ke"]) > 1e-9:
            ka, ke = p["ka"], out["ke"]
            if ka > 0 and ke > 0 and ka != ke:
                out["Tmax"] = math.log(ka / ke) / (ka - ke)

        # Steady-state volume, additive across compartments for linear models
        if "Vd1" in p:
            vss = g("Vd1") + g("Vd2", 0.0) + g("Vd3", 0.0)
            if vss:
                out["Vss"] = vss
    except (KeyError, TypeError, ZeroDivisionError, ValueError):
        pass
    return out


def fitted_equation(
    model_name: str,
    params: Dict[str, float],
    dose: Optional[float] = None,
    width: int = 58,
) -> str:
    """
    Renders the identified model as text, with fitted values substituted.

    Parameters
    ----------
    model_name : e.g. '1cmt_oral'
    params     : fitted parameter dictionary
    dose       : administered dose, used for initial conditions and the
                 closed-form solution; omit to show the structure only

    Returns
    -------
    A multi-line string. Unknown models return a short notice rather than
    raising, so this can be called unconditionally from a summary.
    """
    try:
        rows = _ode_lines(model_name, params)
    except (KeyError, TypeError, ZeroDivisionError):
        rows = []

    if not rows:
        return (f"  Equation rendering is not available for "
                f"'{model_name}'.")

    lines = ["  Differential equations (fitted values substituted):", ""]
    w = max(len(r[0]) for r in rows)
    for lhs, sym, num in rows:
        lines.append(f"    {lhs:<{w}} = {num}")
    lines.append("")
    lines.append("  Structure:")
    for lhs, sym, num in rows:
        lines.append(f"    {lhs:<{w}} = {sym}")

    ic = _initial_conditions(model_name, params, dose)
    if ic:
        lines += ["", "  Initial conditions:", f"    {ic}"]

    cf = closed_form(model_name, params, dose)
    if cf:
        lines += ["", "  Explicit solution:", f"    {cf}"]

    der = derived_quantities(model_name, params)
    if der:
        lines += ["", "  Derived:"]
        labels = {"ke": "ke      (1/time)",
                  "t_half": "t½ terminal (time)",
                  "t_half_alpha": "t½ alpha    (time)",
                  "t_half_beta": "t½ beta     (time)",
                  "Tmax": "Tmax    (time)",
                  "Vss": "Vss     (volume)"}
        for k, v in der.items():
            lines.append(f"    {labels.get(k, k):<18}: {v:.6g}")

    return "\n".join(lines)

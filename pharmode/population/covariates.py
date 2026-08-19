"""
Population PK — Allometric Scaling and Covariate Adjustment
============================================================
Scales standard (70 kg adult) parameters to individual patient
characteristics.

Modules:
    allometry()     — Paediatric / body severity scaling
    renal_adjust()  — Renal impairment CL adjustment
    hepatic_adjust()— Hepatic impairment adjustment
    age_adjust()    — Age-related parameter change
    covariate()     — General covariate engine

Usage:
    from pharmode.population.covariates import PopulationScaler

    scaler = PopulationScaler(
        weight=25,          # kg — paediatric
        age=8,              # year
        gfr=45,             # mL/min - mild renal impairment
        population='pediatric'
    )
    adj_params = scaler.scale(base_params)
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Dict, Optional
import warnings


# ─────────────────────────────────────────────
# Reference values (standard adult)
# ─────────────────────────────────────────────

REFERENCE = {
    "weight":  70.0,    # kg
    "age":     30.0,    # year
    "gfr":     100.0,   # mL/min (normal renal)
    "height":  170.0,   # cm
}

# Allometric exponents (literature-based)
ALLOMETRIC_EXPONENTS = {
    "CL":  0.75,   # clearance — 3/4 power rule
    "Q":   0.75,   # distribution clearance
    "Vd":  1.00,   # volume — linear
    "Vd1": 1.00,
    "Vd2": 1.00,
    "Vd3": 1.00,
}


@dataclass
class PopulationScaler:
    """
    Individual parameter scaler.

    Parameters
    ----------
    weight     : Body weight (kg)
    age        : Age (years)
    gfr        : Glomerular filtration rate (mL/min) — kidney function
    height     : Height (cm) — optional
    sex        : 'male' or 'female'
    population : 'adult', 'pediatric', 'elderly', 'renal', 'hepatic'
    child_pugh : Liver score (A/B/C) — for hepatic impairment
    cyp_status : CYP enzyme status ('normal', 'poor', 'rapid', 'ultrarapid')
    renal_fraction : Fraction of drug excreted renally (0–1)
    hepatic_fraction : Fraction of drug metabolised hepatically (0–1)
    """
    weight:             float           = 70.0
    age:                float           = 30.0
    gfr:                float           = 100.0
    height:             Optional[float] = None
    sex:                str             = "male"
    population:         str             = "adult"
    child_pugh:         str             = "A"       # A / B / C
    cyp_status:         str             = "normal"  # normal / poor / rapid / ultrarapid
    renal_fraction:     float           = 0.5       # 0–1
    hepatic_fraction:   float           = 0.5       # 0–1

    def __post_init__(self):
        self.population = self.population.lower()
        if self.weight <= 0:
            raise ValueError("Weight must be positive.")
        if self.gfr < 0:
            raise ValueError("GFR cannot be negative.")

    # ─────────────────────────────────────────
    # Allometric scaling
    # ─────────────────────────────────────────

    def _allometric_factor(self, param: str) -> float:
        """
        Allometric scaling factor.
        factor = (weight / ref_weight) ^ exponent
        """
        exp = ALLOMETRIC_EXPONENTS.get(param, 1.0)
        return (self.weight / REFERENCE["weight"]) ** exp

    def allometry_scale(self, params: dict) -> dict:
        """
        Scales all CL and Vd parameters by weight.
        The most important adjustment for paediatric patients.
        """
        scaled = params.copy()
        for param, base_val in params.items():
            if param in ALLOMETRIC_EXPONENTS:
                factor = self._allometric_factor(param)
                scaled[param] = base_val * factor
        return scaled

    # ─────────────────────────────────────────
    # Maturation (Paediatric)
    # ─────────────────────────────────────────

    def _maturation_factor(self) -> float:
        """
        CYP3A4 maturation factor (Rhodin model).
        Enzyme activity is reduced in neonates and young children.
        Sigmoid function based on PMA (post-menstrual age).
        """
        if self.age >= 2:
            return 1.0  # 2 age above tam maturation

        pma_weeks = (self.age * 52) + 40  # estimated PMA (weeks)
        pma50     = 45.0   # half-maturation PMA
        hill      = 3.4    # Hill coefficient

        fm = pma_weeks**hill / (pma50**hill + pma_weeks**hill)
        return float(fm)

    # ─────────────────────────────────────────
    # Renal adjustment
    # ─────────────────────────────────────────

    def renal_adjustment(self, params: dict) -> dict:
        """
        GFR-based renal impairment CL adjustment.
        Only the renal fraction of CL is affected.

        CL_adj = CL × [(1 - fe) + fe × (GFR/GFR_ref)]
        fe = renal_fraction
        """
        if self.gfr >= REFERENCE["gfr"] * 0.9:
            return params  # Normal kidney — no adjustment needed

        fe     = self.renal_fraction
        factor = (1 - fe) + fe * (self.gfr / REFERENCE["gfr"])
        factor = max(0.05, factor)  # minimum 5% CL

        adjusted = params.copy()
        for param in ["CL", "Q", "Q2", "Q3"]:
            if param in adjusted:
                adjusted[param] = adjusted[param] * factor

        return adjusted

    def gfr_stage(self) -> str:
        """CKD stage."""
        if self.gfr >= 90:   return "Normal (≥90)"
        elif self.gfr >= 60: return "Mild (60-89)"
        elif self.gfr >= 30: return "Moderate (30-59)"
        elif self.gfr >= 15: return "Severe (15-29)"
        else:                return "End stage (<15)"

    # ─────────────────────────────────────────
    # Hepatic adjustment
    # ─────────────────────────────────────────

    def hepatic_adjustment(self, params: dict) -> dict:
        """
        Child-Pugh score-based hepatic impairment adjustment.
        Only the hepatic fraction of CL is affected.
        """
        hepatic_factors = {
            "A": 0.75,  # Mild — 25% reduction
            "B": 0.50,  # Moderate — 50% reduction
            "C": 0.25,  # Severe — 75% reduction
        }
        fh = hepatic_factors.get(self.child_pugh.upper(), 1.0)
        if fh >= 0.75:
            return params

        fe_hep = self.hepatic_fraction
        factor = (1 - fe_hep) + fe_hep * fh
        factor = max(0.05, factor)

        adjusted = params.copy()
        for param in ["CL", "Q", "Q2", "Q3"]:
            if param in adjusted:
                adjusted[param] = adjusted[param] * factor
        return adjusted

    # ─────────────────────────────────────────
    # CYP polymorphism
    # ─────────────────────────────────────────

    def cyp_adjustment(self, params: dict) -> dict:
        """
        CYP enzyme polymorphism adjustment.
        Poor metaboliser → CL decreases, rapid → CL increases.
        """
        cyp_factors = {
            "poor":       0.30,  # Poor metaboliser
            "normal":     1.00,
            "rapid":      1.50,  # Rapid metaboliser
            "ultrarapid": 2.50,  # Ultra-rapid
        }
        factor = cyp_factors.get(self.cyp_status.lower(), 1.0)
        if factor == 1.0:
            return params

        adjusted = params.copy()
        fe_hep = self.hepatic_fraction
        for param in ["CL"]:
            if param in adjusted:
                adj = (1 - fe_hep) + fe_hep * factor
                adjusted[param] = adjusted[param] * adj
        return adjusted

    # ─────────────────────────────────────────
    # Age adjustment (elderly)
    # ─────────────────────────────────────────

    def age_adjustment(self, params: dict) -> dict:
        """
        Age-related CL decrease in elderly patients.
        Approximately 10% decrease per decade (>65 years).
        """
        if self.age < 65:
            return params

        decades_over_65 = (self.age - 65) / 10
        factor = max(0.4, 1.0 - 0.10 * decades_over_65)

        adjusted = params.copy()
        for param in ["CL", "Q", "Q2", "Q3"]:
            if param in adjusted:
                adjusted[param] = adjusted[param] * factor
        return adjusted

    # ─────────────────────────────────────────
    # Main Scaling Function
    # ─────────────────────────────────────────

    def scale(self, base_params: dict) -> dict:
        """
        Applies all adjustments sequentially.

        Order:
        1. Allometric scaling (weight)
        2. Maturation (paediatric)
        3. Renal adjustment
        4. Hepatic adjustment
        5. CYP polymorphism
        6. Age adjustment

        Parameters
        ----------
        base_params : Standard 70 kg adult parameters

        Returns
        -------
        Individualised parameters
        """
        params = base_params.copy()

        # 1. Allometry
        params = self.allometry_scale(params)

        # 2. Maturation (paediatric CL adjustment)
        if self.population == "pediatric" or self.age < 18:
            mat = self._maturation_factor()
            if "CL" in params:
                params["CL"] = params["CL"] * mat

        # 3. Renal
        if self.gfr < REFERENCE["gfr"] * 0.9:
            params = self.renal_adjustment(params)

        # 4. Hepatic
        if self.child_pugh.upper() in ("B", "C"):
            params = self.hepatic_adjustment(params)

        # 5. CYP
        if self.cyp_status != "normal":
            params = self.cyp_adjustment(params)

        # 6. Age
        if self.age >= 65:
            params = self.age_adjustment(params)

        return params

    def scaling_report(self, base_params: dict) -> str:
        """Before/after scaling comparison report."""
        scaled = self.scale(base_params)

        lines = [
            "=" * 58,
            "  PharmODE — Population PK Scaling Report",
            "=" * 58,
            f"  Weight         : {self.weight:.1f} kg",
            f"  Age            : {self.age:.1f} year",
            f"  GFR            : {self.gfr:.1f} mL/min  ({self.gfr_stage()})",
            f"  CYP            : {self.cyp_status}",
            f"  Child-Pugh     : {self.child_pugh}",
            f"  Population : {self.population}",
            "-" * 58,
            f"  {'Parameter':<10} {'Base (70 kg)':>14} {'Individual':>14} {'Change':>10}",
            "-" * 58,
        ]
        for param in base_params:
            base = base_params[param]
            adj  = scaled.get(param, base)
            pct  = (adj - base) / (base + 1e-10) * 100
            lines.append(
                f"  {param:<10} {base:>14.4f} {adj:>14.4f} {pct:>+9.1f}%"
            )
        lines.append("=" * 58)
        return "\n".join(lines)

"""
Drug-Drug Interaction (DDI) Models
=======================================
Models the simultaneous PK/PD interaction of two or more drugs.

Mechanisms:
    competitive_inhibition  — Competitive CYP enzyme inhibition
    mechanism_based         — Mechanism-based irreversible inhibition (MBI)
    induction               — Enzyme induction (CYP up-regulation)
    pgp_inhibition          — P-glycoprotein efflux pump inhibition
    protein_binding         — Plasma protein binding competition

Usage:
    from pharmode.interaction.ddi import DDIModel

    # Drug A inhibits the CYP3A4 clearance of Drug B
    ddi = DDIModel('competitive_inhibition')
    cl_adjusted = ddi.adjust_clearance(
        cl_base=10.0,
        inhibitor_conc=2.5,
        ki=0.8
    )
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass


# ─────────────────────────────────────────────
# DDI mechanism models
# ─────────────────────────────────────────────

class DDIModel:
    """
    Drug-Drug Interaction calculation engine.

    For each mechanism, adjusts the CL (or Vd) of the
    affected drug (substrate).
    """

    MECHANISMS = [
        "competitive_inhibition",
        "mechanism_based",
        "induction",
        "pgp_inhibition",
        "protein_binding_displacement",
    ]

    def __init__(self, mechanism: str):
        if mechanism not in self.MECHANISMS:
            raise ValueError(
                f"Unknown DDI mechanism: '{mechanism}'.\n"
                f"Available: {self.MECHANISMS}"
            )
        self.mechanism = mechanism

    # ─── 1. Competitive Inhibition ─────────────
    def competitive_inhibition(
        self,
        cl_base: float,
        inhibitor_conc: float,
        ki: float,
    ) -> Tuple[float, float]:
        """
        Competitive CYP inhibition.

        CL_adj = CL_base / (1 + [I]/Ki)

        Parameters
        ----------
        cl_base        : Baseline substrate clearance
        inhibitor_conc : Inhibitor plasma concentration ([I])
        ki             : Inhibition constant

        Returns
        -------
        (cl_adjusted, fold_change)
        """
        fold = 1 + inhibitor_conc / ki
        return cl_base / fold, fold

    # ─── 2. Mechanism-Based Inhibition ───────
    def mechanism_based_inhibition(
        self,
        cl_base: float,
        inhibitor_conc: float,
        ki: float,
        kinact: float,
        kdeg: float,
        fu: float = 1.0,
    ) -> Tuple[float, float]:
        """
        Mechanism-based (irreversible) inhibition.

        Fm_inh = kinact × [I] / (ki + [I]) / (kinact × [I] / (ki + [I]) + kdeg)
        CL_adj = CL_base × (1 - Fm_inh)

        Parameters
        ----------
        kinact : Maximum inactivation rate (1/h)
        kdeg   : Enzyme regeneration rate (1/h)
        fu     : Unbound fraction
        """
        i_eff  = inhibitor_conc * fu
        rate   = kinact * i_eff / (ki + i_eff)
        fm_inh = rate / (rate + kdeg)
        cl_adj = cl_base * (1 - fm_inh)
        fold   = 1 / (1 - fm_inh + 1e-10)
        return max(cl_adj, cl_base * 0.01), fold

    # --- 3. Enzyme induction ---
    def enzyme_induction(
        self,
        cl_base: float,
        inducer_conc: float,
        emax_ind: float,
        ec50_ind: float,
        n: float = 1.0,
    ) -> Tuple[float, float]:
        """
        CYP enzyme induction.

        Fold_ind = 1 + Emax_ind × [I]^n / (EC50_ind^n + [I]^n)
        CL_adj   = CL_base × Fold_ind

        Parameters
        ----------
        emax_ind : Maximum induction fold (e.g. 5 → 5-fold increase)
        ec50_ind : Half-maximum induction concentration
        """
        c    = np.clip(inducer_conc, 0, None)
        fold = 1 + emax_ind * c**n / (ec50_ind**n + c**n + 1e-10)
        return cl_base * fold, fold

    # --- 4. P-gp inhibition ---
    def pgp_inhibition(
        self,
        f_bioavail_base: float,
        inhibitor_conc: float,
        ki_pgp: float,
        pgp_fraction: float = 0.3,
    ) -> Tuple[float, float]:
        """
        P-glycoprotein efflux pump inhibition.
        Increases bioavailability (less efflux).

        F_adj = F_base × (1 + pgp_fraction × [I]/(Ki_pgp + [I]))

        Parameters
        ----------
        pgp_fraction    : Fraction of bioavailability attributed to P-gp
        """
        fold_pgp = 1 + pgp_fraction * inhibitor_conc / (ki_pgp + inhibitor_conc)
        f_adj    = min(f_bioavail_base * fold_pgp, 1.0)
        return f_adj, fold_pgp

    # --- 5. Protein binding displacement ---
    def protein_binding_displacement(
        self,
        cl_base: float,
        fu_base: float,
        fu_displaced: float,
        extraction_ratio: float = 0.3,
    ) -> Tuple[float, float]:
        """
        Plasma protein binding displacement.

        For high extraction ratio drugs:
            CL_adj = CL_base × (fu_displaced / fu_base)
        For low extraction, CL does not change but effect may change.

        Parameters
        ----------
        fu_base       : Baseline unbound fraction
        fu_displaced  : Free fraction after displacement
        """
        if extraction_ratio > 0.7:
            # High extraction — CL unchanged (not liver-limited)
            fold   = 1.0
            cl_adj = cl_base
        else:
            # Low extraction — CL changes with free fraction
            fold   = fu_displaced / (fu_base + 1e-10)
            cl_adj = cl_base * fold

        return cl_adj, fold

    # ─── Main Adjustment Function ───────────────
    def adjust_clearance(
        self,
        cl_base: float,
        **kwargs,
    ) -> dict:
        """
        Adjusts clearance according to the selected mechanism.

        Returns
        -------
        {'cl_adjusted': float, 'fold_change': float,
         'mechanism': str, 'ddi_ratio': float}
        """
        if self.mechanism == "competitive_inhibition":
            cl_adj, fold = self.competitive_inhibition(cl_base, **kwargs)
        elif self.mechanism == "mechanism_based":
            cl_adj, fold = self.mechanism_based_inhibition(cl_base, **kwargs)
        elif self.mechanism == "induction":
            cl_adj, fold = self.enzyme_induction(cl_base, **kwargs)
        elif self.mechanism == "pgp_inhibition":
            f_adj, fold = self.pgp_inhibition(cl_base, **kwargs)
            return {
                "bioavailability_adjusted": f_adj,
                "fold_change": fold,
                "mechanism":  self.mechanism,
                "ddi_ratio":  fold,
            }
        elif self.mechanism == "protein_binding_displacement":
            cl_adj, fold = self.protein_binding_displacement(cl_base, **kwargs)
        else:
            cl_adj, fold = cl_base, 1.0

        return {
            "cl_adjusted": cl_adj,
            "cl_base":     cl_base,
            "fold_change": fold,
            "mechanism":   self.mechanism,
            "ddi_ratio":   cl_base / cl_adj if cl_adj > 0 else float('inf'),
            "auc_ratio":   cl_adj / cl_base,  # AUC = Dose/CL → inverse relationship
        }


@dataclass
class DDIScenario:
    """
    Full DDI scenario — combined PK simulation for two drugs.

    drug_a : Substrate (affected by the interaction)
    drug_b : Perpetrator (causing the interaction — inhibitor/inducer)
    """
    drug_a_name:      str
    drug_b_name:      str
    mechanism:        str
    drug_a_cl_base:   float
    drug_b_conc:      float          # Perpetrator trough concentration
    ddi_params:       dict           # Ki, Kinact vb.

    def evaluate(self) -> dict:
        """Evaluates the DDI scenario."""
        model  = DDIModel(self.mechanism)
        result = model.adjust_clearance(
            cl_base=self.drug_a_cl_base,
            inhibitor_conc=self.drug_b_conc,
            **self.ddi_params,
        )

        severity = self._classify_severity(result.get("ddi_ratio", 1.0))
        result["drug_a"]   = self.drug_a_name
        result["drug_b"]   = self.drug_b_name
        result["severity"] = severity

        return result

    @staticmethod
    def _classify_severity(ddi_ratio: float) -> str:
        """
        FDA DDI classification (based on AUC ratio).
        Strong inhibition: AUC_ratio > 5
        Moderate: 2–5, Weak: 1.25–2
        """
        if ddi_ratio >= 5:
            return "Strong (may be contraindicated)"
        elif ddi_ratio >= 2:
            return "Moderate (dose adjustment may be required)"
        elif ddi_ratio >= 1.25:
            return "Weak (caution)"
        else:
            return "Clinically insignificant"

    def summary(self) -> str:
        result = self.evaluate()
        lines = [
            "=" * 58,
            "  PharmODE — DDI Scenario Report",
            "=" * 58,
            f"  Substrate      : {self.drug_a_name}",
            f"  Perpetrator    : {self.drug_b_name}",
            f"  Mechanism      : {self.mechanism}",
            "-" * 58,
            f"  CL (base)      : {self.drug_a_cl_base:.4f}",
            f"  CL (adjusted)  : {result.get('cl_adjusted', 'N/A')}",
            f"  Fold change    : {result.get('fold_change', 1.0):.2f}×",
            f"  DDI Ratio      : {result.get('ddi_ratio', 1.0):.2f}",
            f"  Severity       : {result.get('severity', 'N/A')}",
            "=" * 58,
        ]
        return "\n".join(lines)

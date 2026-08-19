"""
Drug Profile - Type Classification and Automatic Model Family Selection
===================================================================
The user provides the drug type → the library automatically selects
the appropriate model family, PK characteristics, and PD structure.

Drug Types:
    small_molecule    — Classic small-molecule drugs (aspirin, metformin …)
    biologic          — Monoclonal antibodies, fusion proteins
    prodrug           — Prodrug that converts to active metabolite (codeine → morphine)
    nanoparticle      — Liposomal, polymeric nanoparticles
    sustained_release — Extended / controlled-release formulations
    inhaled           — Inhaled drugs (lung compartment)
    topical           — Dermal absorption
    peptide           - Peptides and small proteins
    gene_therapy      — Gene therapy / siRNA
    chemotherapy      — Chemotherapeutic agents (STING context)

Usage:
    from pharmode.intake.drug_profile import DrugProfile

    profile = DrugProfile(
        drug_type='biologic',
        route='iv',
        mw=148000,           # Dalton — mAb
        protein_binding=0.99
    )
    print(profile.recommended_models)
    print(profile.pd_model_family)
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict, Tuple
import warnings


# ─────────────────────────────────────────────
# Drug type constants
# ─────────────────────────────────────────────

DRUG_TYPES = {
    "small_molecule":    "Small molecule drugs (MW < 900 Da)",
    "biologic":          "Biologic / monoclonal antibody",
    "prodrug":           "Prodrug (converted to an active metabolite)",
    "nanoparticle":      "Nanoparticles (liposomal, polymeric)",
    "sustained_release": "Extended release formulation",
    "inhaled":           "Inhaled drugs",
    "topical":           "Topical / dermal",
    "peptide":           "Peptide / small protein",
    "gene_therapy":      "Gene therapy / siRNA / mRNA",
    "chemotherapy":      "Chemotherapeutic agent",
}

# Recommended PK model family for each type
MODEL_FAMILIES: Dict[str, Dict] = {
    "small_molecule": {
        "pk_models":       ["1cmt_oral", "2cmt_oral", "1cmt_iv", "2cmt_iv"],
        "nonlinear":       ["1cmt_mm"],      # Michaelis-Menten kinetics likely at high dose
        "absorption":      "first_order",    # First-order absorption
        "elimination":     "linear",         # predominantly linear
        "typical_t_half":  (0.5, 24),        # hours
        "vd_range":        (5, 500),         # L
        "cl_range":        (1, 100),         # L/h
        "pd_family":       "direct",         # Emax or linear PD
        "notes":           "Classical compartmental models are appropriate.",
    },
    "biologic": {
        "pk_models":       ["2cmt_iv", "3cmt_iv", "tmdd"],
        "nonlinear":       ["tmdd"],         # TMDD commonly observed
        "absorption":      "first_order_sc", # For SC administration
        "elimination":     "tmdd_or_linear",
        "typical_t_half":  (100, 500),       # hours - mAbs have a long t-half
        "vd_range":        (3, 10),          # L — low Vd (plasma-confined)
        "cl_range":        (0.01, 0.5),      # L/h — many slow
        "pd_family":       "indirect",       # Mostly indirect response
        "notes":           "TMDD model preferred. Low CL and long t-half are expected.",
    },
    "prodrug": {
        "pk_models":       ["2cmt_oral", "3cmt_oral"],
        "nonlinear":       [],
        "absorption":      "first_order",
        "elimination":     "linear",
        "typical_t_half":  (1, 48),
        "vd_range":        (10, 1000),
        "cl_range":        (1, 200),
        "pd_family":       "metabolite_pd",  # Effect driven by the metabolite
        "notes":           "Requires a metabolite model. PD is driven by the metabolite, not the parent drug.",
        "requires_metabolite": True,
    },
    "nanoparticle": {
        "pk_models":       ["2cmt_iv", "3cmt_iv"],
        "nonlinear":       ["2cmt_mm"],
        "absorption":      "biphasic",       # Two phase release
        "elimination":     "linear_or_mm",
        "typical_t_half":  (10, 100),
        "vd_range":        (3, 50),
        "cl_range":        (0.1, 10),
        "pd_family":       "delayed",        # Delayed effect
        "notes":           "Biphasic release — fast early, slow late. 2–3 compartments.",
    },
    "sustained_release": {
        "pk_models":       ["1cmt_oral", "2cmt_oral"],
        "nonlinear":       [],
        "absorption":      "zero_order",     # Zero-order (constant rate)
        "elimination":     "linear",
        "typical_t_half":  (4, 48),
        "vd_range":        (5, 500),
        "cl_range":        (1, 100),
        "pd_family":       "direct",
        "notes":           "Zero-order absorption — use k0 instead of ka.",
    },
    "inhaled": {
        "pk_models":       ["2cmt_iv", "2cmt_oral"],  # Lung compartment
        "nonlinear":       [],
        "absorption":      "lung_deposition", # Lung deposition
        "elimination":     "linear",
        "typical_t_half":  (0.1, 10),
        "vd_range":        (10, 500),
        "cl_range":        (5, 200),
        "pd_family":       "direct",
        "notes":           "Lung compartment can be added. Bioavailability is low.",
    },
    "topical": {
        "pk_models":       ["1cmt_oral", "2cmt_oral"],  # Skin-absorption-like
        "nonlinear":       [],
        "absorption":      "skin_absorption",
        "elimination":     "linear",
        "typical_t_half":  (1, 72),
        "vd_range":        (10, 200),
        "cl_range":        (1, 50),
        "pd_family":       "local",
        "notes":           "Very slow absorption. ka is very small.",
    },
    "peptide": {
        "pk_models":       ["2cmt_iv", "2cmt_oral", "tmdd"],
        "nonlinear":       ["1cmt_mm"],
        "absorption":      "first_order",
        "elimination":     "proteolysis",    # Proteolytic degradation
        "typical_t_half":  (0.1, 24),
        "vd_range":        (5, 50),
        "cl_range":        (1, 50),
        "pd_family":       "direct_or_indirect",
        "notes":           "Short t½ expected. SC bioavailability is variable.",
    },
    "gene_therapy": {
        "pk_models":       ["2cmt_iv", "3cmt_iv"],
        "nonlinear":       ["tmdd"],
        "absorption":      "direct_iv",
        "elimination":     "complex",
        "typical_t_half":  (100, 10000),     # Much longer
        "vd_range":        (1, 20),
        "cl_range":        (0.001, 0.1),
        "pd_family":       "indirect",
        "notes":           "Very long t½. Cellular uptake compartment may be needed.",
    },
    "chemotherapy": {
        "pk_models":       ["2cmt_iv", "3cmt_iv", "2cmt_mm"],
        "nonlinear":       ["1cmt_mm", "2cmt_mm"],  # Saturation frequent
        "absorption":      "iv_bolus_or_infusion",
        "elimination":     "linear_or_mm",
        "typical_t_half":  (0.5, 72),
        "vd_range":        (10, 5000),       # Multiple wide range
        "cl_range":        (1, 500),
        "pd_family":       "cell_cycle",     # Cell-cycle based
        "notes":           (
            "Cycle-based dosing. "
            "Non-linear kinetics are common. "
            "A cell-cycle PD model is recommended."
        ),
    },
}

# Model constraints by route of administration
ROUTE_CONSTRAINTS: Dict[str, Dict] = {
    "iv":   {"models": ["1cmt_iv", "2cmt_iv", "3cmt_iv", "1cmt_mm", "2cmt_mm", "tmdd"],
             "has_absorption": False},
    "oral": {"models": ["1cmt_oral", "2cmt_oral", "3cmt_oral", "1cmt_mm"],
             "has_absorption": True},
    "sc":   {"models": ["1cmt_oral", "2cmt_oral", "tmdd"],
             "has_absorption": True,
             "bioavailability_note": "F is typically 0.5-0.9"},
    "im":   {"models": ["1cmt_oral", "2cmt_oral"],
             "has_absorption": True},
    "inhaled": {"models": ["2cmt_oral", "2cmt_iv"],
                "has_absorption": True,
                "bioavailability_note": "Low F; a lung compartment may be added"},
    "topical": {"models": ["1cmt_oral", "2cmt_oral"],
                "has_absorption": True,
                "bioavailability_note": "Multiple slow absorption"},
}


@dataclass
class DrugProfile:
    """
    Drug profile — defines drug properties for PK/PD modelling.

    Parameters
    ----------
    drug_type        : Drug type (one of the DRUG_TYPES keys)
    route            : Route of administration
    mw               : Molecular weight (Dalton) — optional
    protein_binding  : Protein binding fraction (0–1) — optional
    is_prodrug       : Is this a prodrug?
    has_active_met   : Does it have an active metabolite?
    bioavailability  : Known bioavailability (0–1) — optional
    renal_fraction   : Fraction excreted renally — optional
    population       : Target population ('adult', 'pediatric', 'elderly', 'renal')
    notes            : Additional notes
    """
    drug_type:        str
    route:            str              = "oral"
    mw:               Optional[float]  = None     # Dalton
    protein_binding:  Optional[float]  = None     # 0–1
    is_prodrug:       bool             = False
    has_active_met:   bool             = False
    bioavailability:  Optional[float]  = None     # 0–1
    renal_fraction:   Optional[float]  = None     # 0–1
    population:       str              = "adult"
    user_notes:       str              = ""

    def __post_init__(self):
        self.drug_type = self.drug_type.lower()
        self.route     = self.route.lower()

        if self.drug_type not in DRUG_TYPES:
            raise ValueError(
                f"Unknown drug type: '{self.drug_type}'.\n"
                f"Valid types: {list(DRUG_TYPES.keys())}"
            )
        if self.route not in ROUTE_CONSTRAINTS:
            warnings.warn(
                f"'{self.route}' route is not fully supported. "
                f"'oral' will be assumed."
            )
            self.route = "oral"

        if self.protein_binding is not None:
            if not 0 <= self.protein_binding <= 1:
                raise ValueError("protein_binding must be between 0 and 1.")

        if self.bioavailability is not None:
            if not 0 < self.bioavailability <= 1:
                raise ValueError("bioavailability must be between 0 and 1.")

    @property
    def family(self) -> dict:
        return MODEL_FAMILIES[self.drug_type]

    @property
    def recommended_models(self) -> List[str]:
        """
        Recommended PK models based on drug type and route.
        Intersection set is computed.
        """
        type_models  = set(self.family["pk_models"] + self.family["nonlinear"])
        route_models = set(ROUTE_CONSTRAINTS.get(self.route, {}).get("models", []))

        if route_models:
            intersection = list(type_models & route_models)
            if intersection:
                return intersection

        # If intersection is empty, return by drug type
        return self.family["pk_models"]

    @property
    def primary_model(self) -> str:
        """Single most recommended model."""
        models = self.recommended_models
        # Prefer starting from 2 compartments (sufficient for most drugs)
        for preferred in ["2cmt_oral", "2cmt_iv", "tmdd", "1cmt_oral", "1cmt_iv"]:
            if preferred in models:
                return preferred
        return models[0] if models else "2cmt_oral"

    @property
    def include_nonlinear(self) -> bool:
        """Should nonlinear models be tried for this drug type?"""
        return len(self.family["nonlinear"]) > 0

    @property
    def pd_model_family(self) -> str:
        """Recommended PD model family."""
        return self.family["pd_family"]

    @property
    def absorption_type(self) -> str:
        return self.family["absorption"]

    @property
    def typical_half_life(self) -> Tuple[float, float]:
        return self.family["typical_t_half"]

    @property
    def requires_metabolite_model(self) -> bool:
        return self.family.get("requires_metabolite", False) or self.has_active_met

    @property
    def physiological_bounds_hint(self) -> dict:
        """Drug-type-specific physiological parameter ranges."""
        return {
            "CL": self.family["cl_range"],
            "Vd": self.family["vd_range"],
            "t_half": self.family["typical_t_half"],
        }

    def warnings(self) -> List[str]:
        """Warnings to display to the user."""
        warns = []

        if self.drug_type == "prodrug" and not self.has_active_met:
            warns.append(
                "Prodrug selected but has_active_met=False. "
                "Set has_active_met=True to enable metabolite modelling."
            )

        if self.drug_type == "biologic" and self.route == "oral":
            warns.append(
                "Biologics are not bioavailable via the oral route. "
                "Typically administered IV or SC."
            )

        if self.drug_type == "chemotherapy" and self.population == "pediatric":
            warns.append(
                "Pediatric chemotherapy: allometric dose scaling may be required. "
                "population='pediatric' Use the population module."
            )

        if self.protein_binding is not None and self.protein_binding > 0.99:
            warns.append(
                "Protein binding >99 % — free fraction is very low. "
                "Free concentration should be used for pharmacological effect."
            )

        return warns

    def summary(self) -> str:
        lines = [
            "=" * 55,
            "  PharmODE — Drug Profile",
            "=" * 55,
            f"  Type           : {self.drug_type}  ({DRUG_TYPES[self.drug_type]})",
            f"  Route          : {self.route.upper()}",
            f"  Population     : {self.population}",
        ]
        if self.mw:
            lines.append(f"  MW          : {self.mw:.0f} Da")
        if self.protein_binding is not None:
            lines.append(f"  Protein binding: {self.protein_binding*100:.1f}%")
        if self.bioavailability is not None:
            lines.append(f"  F              : {self.bioavailability*100:.1f}%")

        lines += [
            "-" * 55,
            f"  Recommended Models: {', '.join(self.recommended_models)}",
            f"  Primary Model    : {self.primary_model}",
            f"  PD Family        : {self.pd_model_family}",
            f"  Non-linear?      : {'Yes' if self.include_nonlinear else 'No'}",
            f"  Note             : {self.family['notes']}",
        ]

        warns = self.warnings()
        if warns:
            lines.append("-" * 55)
            lines.append("  Warnings:")
            for w in warns:
                lines.append(f"    ⚠ {w}")

        lines.append("=" * 55)
        return "\n".join(lines)

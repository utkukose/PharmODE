"""
PharmODE - structure identification across four public datasets
===============================================================
The single-dataset validations answer whether PharmODE recovers parameters
that other estimators also reach. This script asks a different question:
given only concentrations and a dose, does it arrive at the compartmental
structure the source literature describes?

That question needs datasets whose structure was settled independently, so
the panel is restricted to studies with a documented reference analysis:

    Theophylline    oral        first-order absorption into one compartment
                                (SSfol; Davidian & Giltinan 1995, Pinheiro &
                                Bates 2000)
    Indomethacin    IV bolus    two compartments (Kwan et al. 1976; fitted as
                                a two-compartment IV bolus model in Phoenix
                                NLME by Colby & Bair, arXiv:1304.2828)
    Cefamandole     IV bolus    two compartments (SSbiexp; the reference
                                analysis in the nlme documentation, after
                                Davidian & Giltinan 1995)
    Tetracycline    oral        two formulations of the same drug, from
                                Wagner (1967); the source describes an oral
                                absorption profile without committing to a
                                compartment count

A note on terminology. Davidian & Giltinan call the Theophylline model
two-compartment because they count the absorption depot. In the convention
used here, and by most PK software, a depot plus a central compartment is
`1cmt_oral`. The structures agree; only the naming differs.

Doses are taken from the data where the data carry them, from the study
description where it is unambiguous, and are otherwise nominal. A nominal
dose rescales clearance and volume but leaves the structure, the rate
constants and the half-lives untouched, so those are the quantities compared
against the literature for the datasets concerned.

Run:
    python validate_panel.py
"""

import csv
import io
import urllib.request
import warnings

import numpy as np

warnings.filterwarnings("ignore")

import pharmode as pm
from pharmode.models.equations import derived_quantities

BASE = ("https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/"
        "master/csv/")

MAX_ITER = 70


# ---------------------------------------------------------------------
# Dataset definitions
# ---------------------------------------------------------------------

def _fetch(path):
    raw = urllib.request.urlopen(BASE + path, timeout=60).read().decode()
    return list(csv.DictReader(io.StringIO(raw)))


def load_theoph():
    rows = _fetch("datasets/Theoph.csv")
    out = {}
    for r in rows:
        s = int(float(r["Subject"]))
        d = out.setdefault(s, {"t": [], "c": [],
                               "dose": float(r["Dose"]) * float(r["Wt"])})
        d["t"].append(float(r["Time"]))
        d["c"].append(float(r["conc"]))
    return out


def load_indometh():
    rows = _fetch("datasets/Indometh.csv")
    out = {}
    for r in rows:
        s = int(float(r["Subject"]))
        d = out.setdefault(s, {"t": [], "c": [], "dose": 25.0})
        d["t"].append(float(r["time"]))
        d["c"].append(float(r["conc"]))
    return out


def load_cefamandole():
    rows = _fetch("nlme/Cefamandole.csv")
    out = {}
    for r in rows:
        s = int(float(r["Subject"]))
        # 15 mg/kg; the dataset records no weights, so a 70 kg reference is
        # assumed and clearance and volume scale with it.
        d = out.setdefault(s, {"t": [], "c": [], "dose": 15.0 * 70.0})
        d["t"].append(float(r["Time"]) / 60.0)      # minutes -> hours
        d["c"].append(float(r["conc"]))
    return out


def load_remifentanil(max_subjects=3):
    """
    Constant-rate infusion followed by washout. The dataset records the rate
    per row; it takes one non-zero value per subject, so the infusion is
    reconstructed as a single constant-rate administration ending when the
    recorded rate returns to zero.
    """
    rows = _fetch("nlme/Remifentanil.csv")
    grouped = {}
    for r in rows:
        grouped.setdefault(int(float(r["ID"])), []).append(r)

    out = {}
    for sid in sorted(grouped)[:max_subjects]:
        recs = sorted(grouped[sid], key=lambda r: float(r["Time"]))
        rates = {float(r["Rate"]) for r in recs} - {0.0}
        if len(rates) != 1:
            continue                      # not a single constant rate
        rate = rates.pop()                # per minute
        on = [float(r["Time"]) for r in recs if float(r["Rate"]) > 0]
        duration = max(on) if on else 0.0
        if duration <= 0:
            continue

        t, c = [], []
        for r in recs:
            if r["conc"] in ("", "NA"):
                continue
            t.append(float(r["Time"]) / 60.0)     # minutes -> hours
            c.append(float(r["conc"]))
        if len(t) < 8:
            continue
        out[sid] = {"t": t, "c": c,
                    "dose": rate * duration,          # total infused amount
                    "infusion_duration": duration / 60.0}
    return out


DATASETS = [
    {
        "name": "Theophylline",
        "loader": load_theoph,
        "route": "oral",
        "expected": "1cmt_oral",
        "expected_note": "SSfol - first-order absorption, one compartment",
        "dose_source": "in data (mg/kg x weight)",
        "published": {"t_half": (6.0, 12.0),
                      "source": "Boeckmann et al. 1994; adult range"},
    },
    {
        "name": "Indomethacin",
        "loader": load_indometh,
        "route": "iv",
        "expected": "2cmt_iv",
        "expected_note": "two-compartment IV bolus",
        "dose_source": "25 mg, from the study description",
        "published": {"t_half": (5.0, 10.0),
                      "source": "Helleberg, Clin Pharmacokinet 1981"},
    },
    {
        "name": "Cefamandole",
        "loader": load_cefamandole,
        "route": "iv",
        "expected": "2cmt_iv",
        "expected_note": "SSbiexp - two compartments",
        "dose_source": "15 mg/kg, 70 kg assumed",
        "published": {"t_half": (0.7, 1.0),
                      "source": "Wise et al., J Antimicrob Chemother 1981"},
    },
    {
        "name": "Remifentanil",
        "loader": load_remifentanil,
        "route": "iv",
        "expected": "3cmt_iv",
        "expected_note": "three compartments (Minto et al., Anesthesiology 1997)",
        "dose_source": "rate x duration, from the data",
        "published": None,
        "infusion": True,
    },
]

# Datasets examined and set aside, with the reason. Individual compartmental
# identification needs a profile that determines the parameters on its own,
# which these designs do not provide.
EXCLUDED = [
    ("nlme::Tetracycline1/2", "crossover design giving four observations per "
     "profile, fewer than the parameter count of any oral candidate"),
    ("nlme::Phenobarb", "neonatal population study; two of 59 subjects carry "
     "five or more concentrations"),
    ("nlme::Quinidine", "sparse routine clinical sampling designed for "
     "population analysis"),
]


# ---------------------------------------------------------------------

def run_dataset(spec):
    data = spec["loader"]()
    rows = []
    for s in sorted(data):
        d = data[s]
        t = np.array(d["t"], dtype=float)
        c = np.array(d["c"], dtype=float)
        keep = np.isfinite(t) & np.isfinite(c)
        t, c = t[keep], c[keep]
        if len(t) < 5:
            continue
        try:
            if spec.get("infusion"):
                from pharmode import DosingRegimen
                reg = DosingRegimen.infusion(
                    dose=d["dose"], duration=d["infusion_duration"],
                    interval=1e6, n_doses=1, route="iv")
                res = pm.fit_md(t, c, regimen=reg, route="iv",
                                max_iter=MAX_ITER,
                                run_interpretability=False, verbose=False)
            else:
                res = pm.fit(t, c, dose=d["dose"], route=spec["route"],
                             method="classical", max_iter=MAX_ITER,
                             run_interpretability=False, verbose=False)
        except Exception:
            continue
        der = derived_quantities(res.model_name, res.params)
        rows.append({
            "subject": s,
            "model": res.model_name,
            "CL": res.params.get("CL", np.nan),
            "t_half": der.get("t_half", np.nan),
            "r2": res.model.r2,
            "score": res.score,
            "terminal": res.model.best.terminal_status,
        })
    return rows


def main():
    print()
    print("=" * 78)
    print("  Structure identification across four public datasets")
    print("=" * 78)

    summary = []
    for spec in DATASETS:
        print(f"\n{spec['name']}  ({spec['route'].upper()}, "
              f"dose: {spec['dose_source']})")
        print(f"  reference structure: {spec['expected_note']}")
        rows = run_dataset(spec)
        if not rows:
            print("  no subjects fitted")
            continue

        counts = {}
        for r in rows:
            counts[r["model"]] = counts.get(r["model"], 0) + 1
        order = sorted(counts.items(), key=lambda kv: -kv[1])
        sel = ", ".join(f"{m} {k}/{len(rows)}" for m, k in order)

        r2 = np.array([r["r2"] for r in rows], dtype=float)
        th = np.array([r["t_half"] for r in rows], dtype=float)
        sc = np.array([r["score"] for r in rows], dtype=float)
        flagged = sum(1 for r in rows if r["terminal"] != "ok")

        print(f"  selected           : {sel}")
        print(f"  median R2          : {np.nanmedian(r2):.4f}")
        print(f"  median t1/2        : {np.nanmedian(th):.2f} h "
              f"(range {np.nanmin(th):.2f}-{np.nanmax(th):.2f})")
        print(f"  median trust score : {np.nanmedian(sc):.0f}")
        if flagged:
            print(f"  terminal phase flagged in {flagged}/{len(rows)} subjects")

        if spec["published"]:
            lo, hi = spec["published"]["t_half"]
            inside = int(np.sum((th >= lo) & (th <= hi)))
            print(f"  published t1/2     : {lo}-{hi} h "
                  f"({spec['published']['source']}); "
                  f"{inside}/{len(rows)} subjects inside")

        agree = None
        if spec["expected"]:
            agree = sum(1 for r in rows if r["model"] == spec["expected"])
            print(f"  structure agreement: {agree}/{len(rows)} match "
                  f"{spec['expected']}")

        summary.append({"name": spec["name"], "n": len(rows),
                        "expected": spec["expected"], "agree": agree,
                        "top": order[0][0], "r2": np.nanmedian(r2)})

    # -- Panel summary -----------------------------------------------
    print("\n" + "=" * 78)
    print("  Panel summary")
    print("=" * 78)
    print(f"  {'dataset':<26} {'n':>3} {'reference':<10} "
          f"{'most selected':<12} {'agree':>7} {'med R2':>8}")
    print("  " + "-" * 74)
    tot_n = tot_agree = 0
    for s in summary:
        exp = s["expected"] or "-"
        ag = f"{s['agree']}/{s['n']}" if s["agree"] is not None else "-"
        if s["agree"] is not None:
            tot_n += s["n"]
            tot_agree += s["agree"]
        print(f"  {s['name']:<26} {s['n']:>3} {exp:<10} "
              f"{s['top']:<12} {ag:>7} {s['r2']:>8.4f}")
    if tot_n:
        print("  " + "-" * 74)
        print(f"  Structure recovered in {tot_agree}/{tot_n} subject profiles "
              f"where the source states one ({100*tot_agree/tot_n:.0f}%).")

    print("""
  What this measures. Each profile was fitted from concentrations and a dose
  alone: no structure was supplied, no starting values were given, and the
  candidate set was identical for every dataset within a route. The agreement
  column therefore reports how often automatic identification reproduced a
  structure that was arrived at independently, by analysts who chose it and
  supplied initial estimates for it.

  Datasets set aside, and why:
""" + "\n".join(f"    {n:<24} {why}" for n, why in EXCLUDED) + """

  Disagreement is not always error. A single profile need not support the
  structure that a population analysis of the whole study supports, and where
  the terminal phase is short relative to the sampling window an extra
  compartment may be genuinely indistinguishable. Subjects whose terminal
  phase was flagged are the cases to read with that in mind.
""")


if __name__ == "__main__":
    main()

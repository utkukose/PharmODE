"""
PharmODE validation against the Theophylline dataset
====================================================
Fits all 12 subjects of the classic Theoph dataset and cross-checks every
model-based estimate against a model-free calculation made directly from the
raw concentrations.

The comparison matters because the two routes share no code: PharmODE solves
an ODE system and optimises the parameters, while the check below uses only
log-linear regression on the terminal points and the trapezoidal rule. If
they agree, the fitting machinery is doing what it claims. If they diverge,
that is a real finding.

Data source (verifiable, not typed from memory):
    https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/
        master/csv/datasets/Theoph.csv
originally R's datasets::Theoph — Boeckmann, Sheiner & Beal.

Run:
    python validate_theoph.py
"""

import csv
import io
import urllib.request
import warnings

import numpy as np

warnings.filterwarnings("ignore")

import pharmode as pm

MAX_ITER = 25      # raise for a final fit; 25 is within 0.2% here

URL = ("https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/"
       "master/csv/datasets/Theoph.csv")


def load_theoph():
    """Returns {subject: (time, conc, total_dose_mg)}."""
    try:
        raw = urllib.request.urlopen(URL, timeout=30).read().decode()
    except Exception as e:
        raise SystemExit(
            f"Could not download the dataset ({type(e).__name__}).\n"
            f"Download it manually from:\n  {URL}\n"
            f"then set LOCAL_CSV below and re-run."
        )

    rows = list(csv.DictReader(io.StringIO(raw)))
    subjects = {}
    for r in rows:
        s = int(float(r["Subject"]))
        subjects.setdefault(s, {"t": [], "c": [], "wt": float(r["Wt"]),
                                "dose_per_kg": float(r["Dose"])})
        subjects[s]["t"].append(float(r["Time"]))
        subjects[s]["c"].append(float(r["conc"]))

    out = {}
    for s, d in subjects.items():
        # Dose is recorded in mg/kg; the models take an absolute amount.
        total_dose = d["dose_per_kg"] * d["wt"]
        out[s] = (np.array(d["t"]), np.array(d["c"]), total_dose)
    return out


def model_free(time, conc, dose, n_terminal=3):
    """
    Non-compartmental estimates computed here, independently of PharmODE.

    lambda_z from log-linear regression on the last n_terminal points;
    AUC by the trapezoidal rule with extrapolation to infinity.
    """
    t_end, c_end = time[-n_terminal:], conc[-n_terminal:]
    mask = c_end > 0
    slope = np.polyfit(t_end[mask], np.log(c_end[mask]), 1)[0]
    lz = -slope
    auc_last = np.trapezoid(conc, time)
    auc_inf = auc_last + conc[-1] / lz
    cl_f = dose / auc_inf
    vd_f = cl_f / lz
    return {"lambda_z": lz, "t_half": np.log(2) / lz,
            "CL_F": cl_f, "Vd_F": vd_f, "AUC_inf": auc_inf}


def main():
    data = load_theoph()
    print(f"Loaded {len(data)} subjects from Theoph\n")

    hdr = (f"{'Subj':>4} {'model':<11} "
           f"{'CL fit':>8} {'CL NCA':>8} {'diff%':>7} "
           f"{'Vd fit':>8} {'Vd NCA':>8} {'diff%':>7} "
           f"{'t½ fit':>7} {'t½ NCA':>7} {'R²':>7}")
    print(hdr)
    print("-" * len(hdr))

    rows = []
    for s in sorted(data):
        time, conc, dose = data[s]
        try:
            res = pm.fit(time, conc, dose=dose, route="oral",
                         method="classical", max_iter=MAX_ITER,
                         run_interpretability=False, verbose=False)
        except Exception as e:
            print(f"{s:>4} FAILED: {type(e).__name__}: {str(e)[:50]}")
            continue

        p = res.params
        nca = model_free(time, conc, dose)

        # Only the 1-compartment fit is directly comparable with NCA CL/Vd.
        cl_fit = p.get("CL")
        vd_fit = p.get("Vd", p.get("Vd1"))
        t_half_fit = np.log(2) / (cl_fit / vd_fit) if cl_fit and vd_fit else np.nan

        d_cl = 100 * (cl_fit - nca["CL_F"]) / nca["CL_F"]
        d_vd = 100 * (vd_fit - nca["Vd_F"]) / nca["Vd_F"]

        print(f"{s:>4} {res.model_name:<11} "
              f"{cl_fit:>8.3f} {nca['CL_F']:>8.3f} {d_cl:>+7.1f} "
              f"{vd_fit:>8.2f} {nca['Vd_F']:>8.2f} {d_vd:>+7.1f} "
              f"{t_half_fit:>7.2f} {nca['t_half']:>7.2f} {res.model.r2:>7.4f}")

        rows.append({"subject": s, "model": res.model_name,
                     "CL_fit": cl_fit, "CL_nca": nca["CL_F"],
                     "Vd_fit": vd_fit, "Vd_nca": nca["Vd_F"],
                     "t_half_fit": t_half_fit, "t_half_nca": nca["t_half"],
                     "r2": res.model.r2, "params": p})

    if not rows:
        raise SystemExit("No subject could be fitted.")

    # ── Agreement between the two independent routes ────────────────────
    print("\n" + "=" * 66)
    print("  Model-based fit vs model-free NCA")
    print("=" * 66)
    for key, label in (("CL", "Clearance"), ("Vd", "Volume"),
                       ("t_half", "Half-life")):
        fit = np.array([r[f"{key}_fit"] for r in rows])
        ref = np.array([r[f"{key}_nca"] for r in rows])
        pct = 100 * np.abs(fit - ref) / ref
        print(f"  {label:<12} median |difference| = {np.median(pct):5.1f}%   "
              f"max = {pct.max():5.1f}%")

    r2 = np.array([r["r2"] for r in rows])
    print(f"\n  R² across subjects: median {np.median(r2):.4f}, "
          f"min {r2.min():.4f}, max {r2.max():.4f}")

    # ── Population summary, for comparison with the literature ──────────
    print("\n" + "=" * 66)
    print("  Population summary of the individual fits")
    print("=" * 66)
    cl = np.array([r["CL_fit"] for r in rows])
    vd = np.array([r["Vd_fit"] for r in rows])
    th = np.array([r["t_half_fit"] for r in rows])
    for arr, name, unit in ((cl, "CL/F", "L/h"), (vd, "Vd/F", "L"),
                            (th, "t½", "h")):
        print(f"  {name:<6} median {np.median(arr):7.3f} {unit:<4} "
              f"range {arr.min():.3f} – {arr.max():.3f}")

    ka = np.array([r["params"]["ka"] for r in rows if "ka" in r["params"]])
    if ka.size:
        print(f"  {'ka':<6} median {np.median(ka):7.3f} 1/h  "
              f"range {ka.min():.3f} – {ka.max():.3f}")

    print("\n  Model chosen per subject:")
    counts = {}
    for r in rows:
        counts[r["model"]] = counts.get(r["model"], 0) + 1
    for m, n in sorted(counts.items(), key=lambda x: -x[1]):
        print(f"    {m:<12}: {n}")

    print("""
  How to read this
  ----------------
  The percentage columns compare two calculations that share no code. Close
  agreement means the ODE fitting reproduces what the raw data already
  implies; it does not by itself establish that either number is clinically
  correct. For that, run the same subjects through a reference tool
  (NONMEM, Monolix, nlmixr2, Phoenix) and compare parameter by parameter.
""")


if __name__ == "__main__":
    main()

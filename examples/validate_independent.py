"""
PharmODE — independent cross-validation on the Theophylline dataset
===================================================================
Estimates the same parameters three ways and compares them.

    Route A   PharmODE          numerical ODE + differential evolution,
                                objective in log space
    Route B   closed form       analytical solution + Levenberg–Marquardt
                                (scipy.curve_fit), objective in linear space
    Route C   non-compartmental log-linear regression on the terminal points
                                and the trapezoidal rule — no model at all

The three share no code and disagree in model representation, optimiser and
error model, so agreement is informative in a way that re-running the same
estimator on synthetic data is not.

A fourth check compares weight-normalised clearance against the published
adult median for theophylline, 0.053 L/h/kg (Wang et al., J Clin Pharm Ther
2016, a review of 16 population analyses).

Data: R's datasets::Theoph, via the Rdatasets mirror.
      Boeckmann, Sheiner & Beal (1994), NONMEM Users Guide Part V.

Run:
    python validate_independent.py
"""

import csv
import io
import urllib.request
import warnings

import numpy as np
from scipy.optimize import curve_fit

warnings.filterwarnings("ignore")

import pharmode as pm

URL = ("https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/"
       "master/csv/datasets/Theoph.csv")

MAX_ITER = 40                    # PharmODE optimiser budget
PUBLISHED_ADULT_CL_PER_KG = 0.053    # L/h/kg, median across 16 studies


# ─────────────────────────────────────────────────────────────────────
# Data
# ─────────────────────────────────────────────────────────────────────

def load_theoph():
    raw = urllib.request.urlopen(URL, timeout=30).read().decode()
    rows = list(csv.DictReader(io.StringIO(raw)))
    subj = {}
    for r in rows:
        s = int(float(r["Subject"]))
        subj.setdefault(s, {"t": [], "c": [], "wt": float(r["Wt"]),
                            "dpk": float(r["Dose"])})
        subj[s]["t"].append(float(r["Time"]))
        subj[s]["c"].append(float(r["conc"]))
    return {s: (np.array(d["t"]), np.array(d["c"]),
                d["dpk"] * d["wt"], d["wt"])
            for s, d in subj.items()}


# ─────────────────────────────────────────────────────────────────────
# Route B — analytical solution, different optimiser, different objective
# ─────────────────────────────────────────────────────────────────────

def _oral_1cmt_analytic(t, cl, vd, ka):
    ke = cl / vd
    if abs(ka - ke) < 1e-9:
        ka = ke * 1.001
    return (cl / vd * 0 +                      # keeps signature explicit
            (ka / (vd * (ka - ke))) * (np.exp(-ke * t) - np.exp(-ka * t)))


def fit_closed_form(time, conc, dose):
    """
    Levenberg–Marquardt on the explicit solution, in linear concentration
    space. Starting values come from the data, not from PharmODE, so the two
    routes do not share an initial guess.
    """
    def model(t, cl, vd, ka):
        return dose * _oral_1cmt_analytic(t, cl, vd, ka)

    cmax_idx = int(np.argmax(conc))
    tmax = max(time[cmax_idx], 0.5)
    p0 = [2.5, 30.0, 1.0 / tmax]
    bounds = ([1e-3, 1.0, 1e-3], [50.0, 500.0, 50.0])

    popt, _ = curve_fit(model, time, conc, p0=p0, bounds=bounds, maxfev=20000)
    cl, vd, ka = popt
    ke = cl / vd
    # Resolve the flip-flop branch the same way PharmODE does, so the two are
    # compared on the same convention rather than on which optimum was hit.
    if ka < ke:
        ka, ke = ke, ka
        vd = cl / ke
    pred = model(time, cl, vd, ka)
    ss_res = np.sum((conc - pred) ** 2)
    ss_tot = np.sum((conc - conc.mean()) ** 2)
    return {"CL": cl, "Vd": vd, "ka": ka,
            "t_half": np.log(2) / (cl / vd),
            "r2": 1 - ss_res / ss_tot}


# ─────────────────────────────────────────────────────────────────────
# Route C — non-compartmental
# ─────────────────────────────────────────────────────────────────────

def nca_route(time, conc, dose, n_terminal=3):
    t_end, c_end = time[-n_terminal:], conc[-n_terminal:]
    m = c_end > 0
    lz = -np.polyfit(t_end[m], np.log(c_end[m]), 1)[0]
    auc = np.trapezoid(conc, time) + conc[-1] / lz
    cl = dose / auc
    return {"CL": cl, "Vd": cl / lz, "t_half": np.log(2) / lz}


# ─────────────────────────────────────────────────────────────────────

def main():
    data = load_theoph()
    print(f"Theophylline: {len(data)} subjects, "
          f"{sum(len(v[0]) for v in data.values())} observations\n")

    hdr = (f"{'Subj':>4} │ {'CL  A':>7} {'B':>7} {'C':>7} │ "
           f"{'Vd  A':>7} {'B':>7} {'C':>7} │ "
           f"{'ka  A':>6} {'B':>6} │ {'R² A':>6} {'B':>6}")
    print(hdr)
    print("─" * len(hdr))

    rows = []
    for s in sorted(data):
        t, c, dose, wt = data[s]
        A = pm.fit(t, c, dose=dose, route="oral", method="classical",
                   max_iter=MAX_ITER, run_interpretability=False,
                   verbose=False)
        a = {"CL": A.params["CL"],
             "Vd": A.params.get("Vd", A.params.get("Vd1")),
             "ka": A.params.get("ka", np.nan), "r2": A.model.r2}
        b = fit_closed_form(t, c, dose)
        cc = nca_route(t, c, dose)

        print(f"{s:>4} │ {a['CL']:>7.3f} {b['CL']:>7.3f} {cc['CL']:>7.3f} │ "
              f"{a['Vd']:>7.2f} {b['Vd']:>7.2f} {cc['Vd']:>7.2f} │ "
              f"{a['ka']:>6.3f} {b['ka']:>6.3f} │ "
              f"{a['r2']:>6.4f} {b['r2']:>6.4f}")

        rows.append({"s": s, "wt": wt, "A": a, "B": b, "C": cc,
                     "model": A.model_name})

    # ── Pairwise agreement ───────────────────────────────────────────
    print("\n" + "═" * 62)
    print("  Agreement between independent routes (median |difference|)")
    print("═" * 62)
    print(f"  {'':<12} {'A vs B':>10} {'A vs C':>10} {'B vs C':>10}")
    for key in ("CL", "Vd", "t_half"):
        def med(x, y):
            u = np.array([r[x].get(key, np.nan) for r in rows])
            v = np.array([r[y].get(key, np.nan) for r in rows])
            if key == "t_half":
                u = np.array([np.log(2) / (r[x]["CL"] / r[x]["Vd"])
                              if key not in r[x] else r[x][key] for r in rows])
                v = np.array([np.log(2) / (r[y]["CL"] / r[y]["Vd"])
                              if key not in r[y] else r[y][key] for r in rows])
            return np.median(100 * np.abs(u - v) / v)
        print(f"  {key:<12} {med('A','B'):>9.1f}% {med('A','C'):>9.1f}% "
              f"{med('B','C'):>9.1f}%")

    # ── Comparison with the published adult value ────────────────────
    print("\n" + "═" * 62)
    print("  Weight-normalised clearance vs published adult median")
    print("═" * 62)
    cl_kg = np.array([r["A"]["CL"] / r["wt"] for r in rows])
    print(f"  PharmODE  median {np.median(cl_kg):.4f} L/h/kg   "
          f"range {cl_kg.min():.4f} – {cl_kg.max():.4f}")
    print(f"  Published median {PUBLISHED_ADULT_CL_PER_KG:.4f} L/h/kg   "
          f"(Wang et al. 2016, 16 population analyses)")
    dev = 100 * (np.median(cl_kg) - PUBLISHED_ADULT_CL_PER_KG) / PUBLISHED_ADULT_CL_PER_KG
    print(f"  Deviation of the median: {dev:+.1f}%")

    r2a = np.array([r["A"]["r2"] for r in rows])
    print(f"\n  R² median {np.median(r2a):.4f} "
          f"(PKPy reports 0.933 on the same dataset)")

    print("""
  Interpretation
  --------------
  Routes A and B fit the same one-compartment structure but disagree in
  everything else: numerical integration against an explicit solution,
  a global stochastic optimiser against a local gradient method, and a
  log-space objective against a linear-space one. Route C fits no model.
  Agreement across all three constrains the answer far more tightly than
  any single route can on its own.

  What this does not establish: that the parameterisation is the one a
  regulatory submission would use, or that the library behaves on data
  unlike this — dense single-dose oral profiles in healthy adults.
""")


if __name__ == "__main__":
    main()

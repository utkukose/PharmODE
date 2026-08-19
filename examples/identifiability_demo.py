"""
Why automatic identification needs an identifiability guard
===========================================================
Reproduces, on real data, the failure that motivated the `ka > ke` constraint
in PharmODE's model selector.

Theophylline subject 9 has two parameter sets that fit the observations
equally well — the coefficient of determination agrees to four decimal places
— but only one of them is physiologically meaningful:

    CL = 2.824   Vd = 32.60   ka = 8.866     plausible
    CL = 2.824   Vd =  0.32   ka = 0.087     volume below plasma volume

The second is the flip-flop branch: exchanging absorption and elimination
leaves the curve unchanged. Which branch an optimiser returns depends on
where it starts, and no goodness-of-fit statistic can separate them.

The consequence is specific rather than general. A local optimiser given a
sensible starting volume stays on the plausible branch, so a tool that asks
the user for starting values pushes the problem onto the user. A tool that
claims to be automatic cannot ask, has to search globally, and will land on
the wrong branch a substantial fraction of the time — here, two of four
random seeds. Automation therefore requires a structural constraint, not a
better optimiser.

Run:
    python identifiability_demo.py
"""

import csv
import io
import urllib.request
import warnings

import numpy as np
from scipy.optimize import curve_fit, differential_evolution

warnings.filterwarnings("ignore")

URL = ("https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/"
       "master/csv/datasets/Theoph.csv")
SUBJECT = 9
PLASMA_VOLUME_L = 3.0        # a volume below this is impossible in an adult


def load_subject(n=SUBJECT):
    raw = urllib.request.urlopen(URL, timeout=30).read().decode()
    rows = [r for r in csv.DictReader(io.StringIO(raw))
            if int(float(r["Subject"])) == n]
    t = np.array([float(r["Time"]) for r in rows])
    c = np.array([float(r["conc"]) for r in rows])
    dose = float(rows[0]["Dose"]) * float(rows[0]["Wt"])
    return t, c, dose


def main():
    t, c, dose = load_subject()

    def curve(t_, cl, vd, ka):
        ke = cl / vd
        if abs(ka - ke) < 1e-9:
            ka = ke * 1.001
        return dose * (ka / (vd * (ka - ke))) * (np.exp(-ke * t_) - np.exp(-ka * t_))

    def r2(cl, vd, ka):
        pred = curve(t, cl, vd, ka)
        return 1 - np.sum((c - pred) ** 2) / np.sum((c - c.mean()) ** 2)

    def line(label, cl, vd, ka):
        flag = "  <-- below plasma volume" if vd < PLASMA_VOLUME_L else ""
        print(f"  {label:<22} CL={cl:6.3f}  Vd={vd:8.2f}  ka={ka:7.3f}  "
              f"R2={r2(cl, vd, ka):.4f}{flag}")

    bounds = ([1e-3, 1e-2, 1e-3], [50, 1000, 50])

    print(f"Theophylline subject {SUBJECT}, {len(t)} observations, "
          f"dose {dose:.0f} mg oral\n")

    print("Local optimiser (scipy curve_fit), started near a plausible volume")
    for ka0 in (0.05, 1.0, 10.0):
        p, _ = curve_fit(curve, t, c, p0=[2.7, 33.0, ka0],
                         bounds=bounds, maxfev=40000)
        line(f"start ka={ka0}", *p)

    print("\nLocal optimiser, started inside the flip-flop basin")
    for vd0 in (0.3, 1.0, 5.0):
        p, _ = curve_fit(curve, t, c, p0=[2.7, vd0, 0.08],
                         bounds=bounds, maxfev=40000)
        line(f"start Vd={vd0}", *p)

    print("\nGlobal optimiser, no starting value — what 'automatic' requires")
    log_bounds = [(np.log(1e-3), np.log(50)),
                  (np.log(1e-2), np.log(1e3)),
                  (np.log(1e-3), np.log(50))]
    for seed in range(4):
        res = differential_evolution(lambda lp: -r2(*np.exp(lp)),
                                     bounds=log_bounds, seed=seed,
                                     maxiter=200, tol=1e-10, polish=True)
        line(f"seed={seed}", *np.exp(res.x))

    print("\nPharmODE, which constrains the branch")
    try:
        import pharmode as pm
        r = pm.fit(t, c, dose=dose, route="oral", max_iter=60,
                   run_interpretability=False)
        p = r.params
        line("default", p["CL"], p.get("Vd", p.get("Vd1")), p.get("ka", np.nan))
        r2f = pm.fit(t, c, dose=dose, route="oral", max_iter=60,
                     allow_flip_flop=True, run_interpretability=False)
        p2 = r2f.params
        line("allow_flip_flop=True", p2["CL"],
             p2.get("Vd", p2.get("Vd1")), p2.get("ka", np.nan))
    except ImportError:
        print("  (pharmode not installed)")

    lz = -np.polyfit(t[-3:], np.log(c[-3:]), 1)[0]
    auc = np.trapezoid(c, t) + c[-1] / lz
    print(f"\nNon-compartmental reference (no model, no optimiser)")
    print(f"  CL/F = {dose / auc:.3f} L/h    Vd/F = {dose / auc / lz:.2f} L")

    print("""
Reading
-------
Every row above has the same R2 to four decimal places. Goodness of fit
cannot choose between them; only a constraint drawn from pharmacology can.
The rows that land below plasma volume are not a numerical failure — the
optimiser converged, and reported a converged result.
""")


if __name__ == "__main__":
    main()

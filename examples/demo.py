"""
PharmODE — Example Usage
==========================
Automatic PK model identification from oral drug concentration data.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np

# ─── Data (simulated 2-compartment oral drug) ───────────────────────────
# True parameters: CL=3.0, Vd1=20, Q=1.5, Vd2=40, ka=1.2
# PharmODE should recover these from the data

time = np.array([0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0,
                 6.0, 8.0, 12.0, 16.0, 24.0])

# Realistic concentration + 10% noise
true_conc = np.array([0.0, 18.3, 42.1, 68.5, 73.2, 71.0, 63.4, 54.8,
                       38.2, 26.1, 13.4, 7.1, 2.1])
np.random.seed(42)
observed_conc = true_conc + np.random.normal(0, true_conc * 0.08 + 0.5)
observed_conc = np.clip(observed_conc, 0, None)

dose = 200.0  # mg

# ─── PharmODE ────────────────────────────────────────────────────────────────
print("PharmODE Demo — 2-Compartment Oral Model Identification")
print("=" * 55)

# NCA only
from pharmode.pk.nca import NCA

print("\n[NCA]")
nca = NCA(time, observed_conc, dose=dose, route='oral')
nca_result = nca.run()
print(nca_result.summary())

# Full analysis
import pharmode as pm

print("\n[FULL ANALYSIS]")
result = pm.fit(
    time=time,
    concentration=observed_conc,
    dose=dose,
    route='oral',
    include_nonlinear=False,
    run_bootstrap=False,   # Disabled for speed
    run_xai=True,
    verbose=True,
)

print("\n" + "=" * 55)
print("SUMMARY:")
print(f"  Model    : {result.model_name}")
print(f"  Trust    : {result.score:.1f}/100")
print(f"  Params   : {result.params}")

# Export
import json
exported = result.export()
print(f"\nExport ready: {len(json.dumps(exported))} characters of JSON")

# --- Simulation only ───────────────────────────────────────────────────────
print("\n[SIMULATION — Manual parameters]")
sim = pm.simulate(
    model_name='2cmt_oral',
    params={'CL': 3.0, 'Vd1': 20.0, 'Q': 1.5, 'Vd2': 40.0, 'ka': 1.2},
    dose=200.0,
    time=np.linspace(0, 24, 100),
)
print(f"  Time points   : {len(sim['time'])}")
print(f"  Cmax (sim)     : {sim['concentration'].max():.2f}")
print(f"  Tmax (sim)     : {sim['time'][sim['concentration'].argmax()]:.2f} h")

print("\n✓ Demo complete.")

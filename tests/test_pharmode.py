"""
PharmODE Test Suite
=====================
Run with: pytest tests/ -v

Coverage:
    - NCA accuracy (compared against analytical solutions)
    - Numerical accuracy of every ODE model
    - Correct classification of known data by the model selector
    - Consistency of the validation score
    - Interpretability module
    - Visualization (must not raise)
    - Core API (fit/simulate)
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pytest
from scipy.integrate import solve_ivp


# ─────────────────────────────────────────────
# Test data - scenarios with analytical solutions
# ─────────────────────────────────────────────

def make_1cmt_iv_data(CL=2.0, Vd=10.0, dose=100.0, noise=0.0):
    """1-cmt IV: C(t) = (D/Vd) * exp(-CL/Vd * t)"""
    ke   = CL / Vd
    time = np.array([0.0, 0.5, 1, 2, 4, 6, 8, 12, 24])
    conc = (dose / Vd) * np.exp(-ke * time)
    if noise > 0:
        np.random.seed(42)
        conc += np.random.normal(0, noise, len(time))
        conc = np.clip(conc, 0.01, None)
    return time, conc, dose


def make_1cmt_oral_data(CL=2.0, Vd=10.0, ka=1.5, dose=100.0, noise=0.0):
    """1-cmt oral: analytical solution."""
    ke   = CL / Vd
    time = np.array([0.0, 0.25, 0.5, 1, 2, 4, 6, 8, 12, 24])
    conc = (dose * ka / (Vd * (ka - ke))) * (np.exp(-ke * time) - np.exp(-ka * time))
    conc = np.clip(conc, 0, None)
    if noise > 0:
        np.random.seed(42)
        conc += np.random.normal(0, noise, len(time))
        conc = np.clip(conc, 0.01, None)
    return time, conc, dose


# ═══════════════════════════════════════════════════════════════
# NCA TESTS
# ═══════════════════════════════════════════════════════════════

class TestNCA:

    def test_cmax_tmax_iv(self):
        """IV bolus: Cmax t=0'da, Tmax=0."""
        from pharmode.pk.nca import NCA
        time, conc, dose = make_1cmt_iv_data()
        result = NCA(time, conc, dose=dose, route='iv').run()
        assert result.Cmax == pytest.approx(conc[0], rel=0.01)
        assert result.Tmax == pytest.approx(0.0, abs=0.1)

    def test_cmax_oral(self):
        """Oral: Cmax > 0 ve Tmax > 0."""
        from pharmode.pk.nca import NCA
        time, conc, dose = make_1cmt_oral_data()
        result = NCA(time, conc, dose=dose, route='oral').run()
        assert result.Cmax > 0
        assert result.Tmax > 0

    def test_auc_monotone(self):
        """AUC_inf >= AUC_last her zaman."""
        from pharmode.pk.nca import NCA
        time, conc, dose = make_1cmt_iv_data()
        result = NCA(time, conc, dose=dose, route='iv').run()
        assert result.AUCinf >= result.AUClast - 1e-6

    def test_half_life_iv(self):
        """1-cmt IV: t-half = ln2/ke = ln2*Vd/CL."""
        from pharmode.pk.nca import NCA
        CL, Vd = 2.0, 10.0
        expected_t_half = np.log(2) * Vd / CL
        time, conc, dose = make_1cmt_iv_data(CL=CL, Vd=Vd)
        result = NCA(time, conc, dose=dose, route='iv').run()
        assert result.t_half == pytest.approx(expected_t_half, rel=0.10)

    def test_clearance_iv(self):
        """For IV: CL = Dose / AUC_inf."""
        from pharmode.pk.nca import NCA
        CL, Vd, dose = 2.0, 10.0, 100.0
        time, conc, _ = make_1cmt_iv_data(CL=CL, Vd=Vd, dose=dose)
        result = NCA(time, conc, dose=dose, route='iv').run()
        assert result.CL == pytest.approx(CL, rel=0.10)

    def test_negative_conc_clipped(self):
        """Negative concentration warns but does not crash."""
        from pharmode.pk.nca import NCA
        time = np.array([0, 1, 2, 4, 8])
        conc = np.array([10, 8, -1, 3, 1])  # negative value
        with pytest.warns(UserWarning):
            result = NCA(time, conc, dose=50, route='oral').run()
        assert result.Cmax >= 0

    def test_insufficient_data(self):
        """Two points must raise ValueError."""
        from pharmode.pk.nca import NCA
        with pytest.raises(ValueError):
            NCA([0, 1], [10, 5], dose=50).run()


# ═══════════════════════════════════════════════════════════════
# ODE MODEL TESTS
# ═══════════════════════════════════════════════════════════════

class TestCompartmentalModels:

    def test_1cmt_iv_analytic(self):
        """1-cmt IV ODE solution must match the analytical form."""
        from pharmode.models.compartmental import ode_1cmt_iv, get_initial_conditions
        CL, Vd, dose = 3.0, 15.0, 100.0
        ke   = CL / Vd
        time = np.linspace(0, 24, 100)
        analytic = (dose / Vd) * np.exp(-ke * time)

        params = {"CL": CL, "Vd": Vd}
        y0 = get_initial_conditions("1cmt_iv", dose, params)
        sol = solve_ivp(
            lambda t, y: ode_1cmt_iv(t, y, params),
            t_span=(0, 24), y0=y0, t_eval=time,
            method="LSODA", rtol=1e-8, atol=1e-10,
        )
        assert sol.success
        np.testing.assert_allclose(sol.y[0], analytic, rtol=0.005)

    def test_1cmt_oral_positive(self):
        """1-cmt oral solution must always be positive."""
        from pharmode.models.compartmental import ode_1cmt_oral, get_initial_conditions
        params = {"CL": 2.0, "Vd": 10.0, "ka": 1.5}
        y0 = get_initial_conditions("1cmt_oral", 100.0, params)
        time = np.linspace(0, 24, 50)
        sol = solve_ivp(
            lambda t, y: ode_1cmt_oral(t, y, params),
            t_span=(0, 24), y0=y0, t_eval=time, method="LSODA",
        )
        assert sol.success
        assert np.all(sol.y[1] >= -1e-6)

    def test_2cmt_mass_conservation(self):
        """2-cmt IV: total mass must decrease monotonically."""
        from pharmode.models.compartmental import ode_2cmt_iv, get_initial_conditions
        params = {"CL": 2.0, "Vd1": 10.0, "Q": 1.0, "Vd2": 30.0}
        dose = 100.0
        y0   = get_initial_conditions("2cmt_iv", dose, params)
        time = np.linspace(0, 48, 200)
        sol = solve_ivp(
            lambda t, y: ode_2cmt_iv(t, y, params),
            t_span=(0, 48), y0=y0, t_eval=time, method="LSODA",
        )
        assert sol.success
        # Total drug amount (C*V) must decrease monotonically
        total = sol.y[0]*params["Vd1"] + sol.y[1]*params["Vd2"]
        assert np.all(np.diff(total) <= 1.0)  # small numerical tolerance

    def test_mm_saturation(self):
        """MM kinetics: slower elimination at high dose."""
        from pharmode.models.compartmental import ode_1cmt_mm, get_initial_conditions
        params = {"Vmax": 10.0, "Km": 5.0, "Vd": 10.0}
        time = np.linspace(0, 12, 50)

        # Low dose
        y0_lo = get_initial_conditions("1cmt_mm", 10.0, params)
        sol_lo = solve_ivp(lambda t, y: ode_1cmt_mm(t, y, params),
                           t_span=(0, 12), y0=y0_lo, t_eval=time, method="LSODA")

        # High dose
        y0_hi = get_initial_conditions("1cmt_mm", 200.0, params)
        sol_hi = solve_ivp(lambda t, y: ode_1cmt_mm(t, y, params),
                           t_span=(0, 12), y0=y0_hi, t_eval=time, method="LSODA")

        assert sol_lo.success and sol_hi.success
        # At high dose the relative concentration at t=6 is higher (saturation)
        c_lo_6 = sol_lo.y[0][-1] / y0_lo[0]
        c_hi_6 = sol_hi.y[0][-1] / y0_hi[0]
        assert c_hi_6 > c_lo_6 - 0.01  # high dose declines more slowly

    def test_all_models_run(self):
        """All models must run without crashing."""
        from pharmode.models.compartmental import ODE_REGISTRY, MODEL_PARAMS, get_initial_conditions
        default_params = {
            "CL": 2.0, "Vd": 10.0, "Vd1": 10.0, "Vd2": 30.0, "Vd3": 50.0,
            "Q": 1.0, "Q2": 1.0, "Q3": 0.5, "ka": 1.0,
            "Vmax": 10.0, "Km": 5.0,
            "kon": 0.1, "koff": 0.05, "ksyn": 1.0, "kdeg": 0.1, "kint": 0.02,
        }
        for model_name in ODE_REGISTRY:
            needed = {k: default_params[k] for k in MODEL_PARAMS[model_name]}
            y0 = get_initial_conditions(model_name, 100.0, needed)
            ode_fn = ODE_REGISTRY[model_name]
            sol = solve_ivp(
                lambda t, y: ode_fn(t, y, needed),
                t_span=(0, 24), y0=y0,
                t_eval=np.linspace(0, 24, 20),
                method="LSODA",
            )
            assert sol.success, f"{model_name} model failed"


# ═══════════════════════════════════════════════════════════════
# MODEL SELECTOR TESTS
# ═══════════════════════════════════════════════════════════════

@pytest.mark.slow
class TestModelSelector:

    def test_selects_correct_1cmt_iv(self):
        """Pure 1-cmt IV data must select 1cmt_iv."""
        from pharmode.models.selector import ModelSelector
        time, conc, dose = make_1cmt_iv_data(noise=0.5)
        selector = ModelSelector(time, conc, dose=dose, route='iv')
        result = selector.select()
        assert result.model_name == "1cmt_iv"

    def test_r2_above_threshold(self):
        """Noise-free 1-cmt oral: R-squared must exceed 0.99."""
        from pharmode.models.selector import ModelSelector
        time, conc, dose = make_1cmt_oral_data(noise=0.0)
        result = ModelSelector(time, conc, dose=dose, route='oral').select()
        assert result.r2 > 0.99

    def test_aic_ordering(self):
        """AIC must be sorted ascending in the comparison table."""
        from pharmode.models.selector import ModelSelector
        time, conc, dose = make_1cmt_iv_data(noise=1.0)
        result = ModelSelector(time, conc, dose=dose, route='iv').select()
        aics = [r.aic for r in result.all_results]
        assert aics == sorted(aics)

    def test_params_positive(self):
        """All fitted parameters must be positive."""
        from pharmode.models.selector import ModelSelector
        time, conc, dose = make_1cmt_oral_data(noise=1.0)
        result = ModelSelector(time, conc, dose=dose, route='oral').select()
        for name, val in result.params.items():
            assert val > 0, f"{name} is negative: {val}"

    def test_export_structure(self):
        """export() must return the expected keys."""
        from pharmode.models.selector import ModelSelector
        time, conc, dose = make_1cmt_iv_data()
        result = ModelSelector(time, conc, dose=dose, route='iv').select()
        exported = result.export()
        for key in ["model_name", "params", "goodness_of_fit", "time", "observed", "predicted"]:
            assert key in exported


# ═══════════════════════════════════════════════════════════════
# VALIDATION TESTS
# ═══════════════════════════════════════════════════════════════

@pytest.mark.slow
class TestValidator:

    def test_high_score_clean_data(self):
        """Noise-free data must yield a high trust score (>80)."""
        from pharmode.models.selector import ModelSelector
        from pharmode.validation.validator import Validator
        time, conc, dose = make_1cmt_iv_data(noise=0.1)
        sel = ModelSelector(time, conc, dose=dose, route='iv').select()
        val = Validator(sel, n_bootstrap=0).run(run_bootstrap=False)
        assert val.score > 80

    def test_physiological_ok_for_normal_params(self):
        """Normal parameters must not raise a pharmacological ALERT."""
        from pharmode.models.selector import ModelSelector
        from pharmode.validation.validator import Validator
        time, conc, dose = make_1cmt_oral_data(CL=2.0, Vd=10.0, ka=1.5)
        sel = ModelSelector(time, conc, dose=dose, route='oral').select()
        val = Validator(sel, n_bootstrap=0).run(run_bootstrap=False)
        alerts = [p for p in val.pharmacological if p["severity"] == "ALERT"]
        assert len(alerts) == 0

    def test_summary_returns_string(self):
        """summary() must return a string."""
        from pharmode.models.selector import ModelSelector
        from pharmode.validation.validator import Validator
        time, conc, dose = make_1cmt_iv_data()
        sel = ModelSelector(time, conc, dose=dose, route='iv').select()
        val = Validator(sel, n_bootstrap=0).run(run_bootstrap=False)
        assert isinstance(val.summary(), str)
        assert len(val.summary()) > 50


# ═══════════════════════════════════════════════════════════════
# INTERPRETABILITY TESTS
# ═══════════════════════════════════════════════════════════════

@pytest.mark.slow
class TestInterpretability:

    def test_sensitivity_sums_positive(self):
        """All sensitivity scores must be non-negative."""
        from pharmode.models.selector import ModelSelector
        from pharmode.xai.explainer import XAIAnalyzer
        time, conc, dose = make_1cmt_oral_data(noise=0.5)
        sel  = ModelSelector(time, conc, dose=dose, route='oral').select()
        xai  = XAIAnalyzer(sel)
        sens = xai.sensitivity_analysis()
        for param, score in sens.items():
            assert score >= 0, f"{param} has negative sensitivity: {score}"

    def test_whatif_baseline_present(self):
        """What-if results must always contain a Baseline entry."""
        from pharmode.models.selector import ModelSelector
        from pharmode.xai.explainer import XAIAnalyzer
        time, conc, dose = make_1cmt_oral_data()
        sel  = ModelSelector(time, conc, dose=dose, route='oral').select()
        xai  = XAIAnalyzer(sel)
        profiles, _ = xai.whatif_simulation("CL")
        assert "Baseline" in profiles

    def test_tornado_no_error(self):
        """Tornado chart must not raise."""
        from pharmode.models.selector import ModelSelector
        from pharmode.xai.explainer import XAIAnalyzer
        from pharmode.interpretability.analysis import tornado_chart
        time, conc, dose = make_1cmt_oral_data()
        sel  = ModelSelector(time, conc, dose=dose, route='oral').select()
        xai  = XAIAnalyzer(sel)
        res  = xai.run()
        fig  = tornado_chart(res, backend='matplotlib')
        assert fig is not None

    def test_sobol_range(self):
        """Sobol S1 and ST indices must lie within [0, 1]."""
        from pharmode.models.selector import ModelSelector
        from pharmode.interpretability.analysis import sobol_indices
        time, conc, dose = make_1cmt_oral_data()
        sel  = ModelSelector(time, conc, dose=dose, route='oral').select()
        _, vals = sobol_indices(sel, n_samples=64, backend='matplotlib')
        for param, s1 in vals["S1"].items():
            assert 0 <= s1 <= 1.01, f"S1[{param}]={s1} out of range"
        for param, st in vals["ST"].items():
            assert 0 <= st <= 1.01, f"ST[{param}]={st} out of range"


# ═══════════════════════════════════════════════════════════════
# SIMULATION TESTS
# ═══════════════════════════════════════════════════════════════

class TestSimulate:

    def test_simulate_returns_arrays(self):
        """simulate() must return time and concentration arrays."""
        import pharmode as pm
        result = pm.simulate(
            '1cmt_oral',
            params={"CL": 2.0, "Vd": 10.0, "ka": 1.5},
            dose=100.0,
        )
        assert "time" in result and "concentration" in result
        assert len(result["time"]) == len(result["concentration"])

    def test_simulate_unknown_model(self):
        """An unknown model must raise ValueError."""
        import pharmode as pm
        with pytest.raises(ValueError):
            pm.simulate("xyz_model", {}, dose=100)

    def test_simulate_positive_concentration(self):
        """Simulated concentration must not be negative."""
        import pharmode as pm
        result = pm.simulate(
            '2cmt_oral',
            params={"CL": 3.0, "Vd1": 15.0, "Q": 1.5, "Vd2": 40.0, "ka": 1.2},
            dose=200.0,
        )
        assert np.all(result["concentration"] >= -1e-6)


# ═══════════════════════════════════════════════════════════════
# CORE FIT TESTS
# ═══════════════════════════════════════════════════════════════

@pytest.mark.slow
class TestCoreFit:

    def test_fit_classical_returns_result(self):
        """pm.fit() must return a PharmODEResult."""
        import pharmode as pm
        from pharmode.core import PharmODEResult
        time, conc, dose = make_1cmt_oral_data(noise=1.0)
        result = pm.fit(time, conc, dose=dose, route='oral',
                        method='classical', run_interpretability=False)
        assert isinstance(result, PharmODEResult)

    def test_fit_model_name_valid(self):
        """model_name must be a known model."""
        import pharmode as pm
        from pharmode.models.compartmental import ODE_REGISTRY
        time, conc, dose = make_1cmt_iv_data(noise=0.5)
        result = pm.fit(time, conc, dose=dose, route='iv',
                        method='classical', run_interpretability=False)
        assert result.model_name in ODE_REGISTRY

    def test_fit_export_json_serializable(self):
        """export() must be JSON-serialisable."""
        import pharmode as pm
        import json
        time, conc, dose = make_1cmt_iv_data()
        result = pm.fit(time, conc, dose=dose, route='iv',
                        method='classical', run_interpretability=False)

        def convert(obj):
            if isinstance(obj, np.floating): return float(obj)
            if isinstance(obj, np.integer):  return int(obj)
            if isinstance(obj, np.ndarray):  return obj.tolist()
            raise TypeError(f"Not serializable: {type(obj)}")

        exported = result.export()
        json_str = json.dumps(exported, default=convert)
        assert len(json_str) > 100


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])

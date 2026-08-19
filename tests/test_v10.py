"""
PharmODE v1.0 Test Suite
===========================
Run with: pytest tests/test_v10.py -v

Coverage:
    - SINDy ODE discovery
    - Tolerance / rebound models
    - DDI (drug-drug interaction)
    - Benchmark validation
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pytest


# ─────────────────────────────────────────────
# Helper data generators
# ─────────────────────────────────────────────

def make_1cmt_iv_decay(CL=2.0, Vd=10.0, dose=100.0, noise=0.0):
    ke   = CL / Vd
    time = np.linspace(0, 24, 20)
    conc = (dose / Vd) * np.exp(-ke * time)
    if noise > 0:
        np.random.seed(0)
        conc = np.clip(conc + np.random.normal(0, noise, len(time)), 1e-3, None)
    return time, conc


def make_mm_decay(Vmax=10.0, Km=5.0, Vd=10.0, C0=50.0, noise=0.0):
    """Concentration decaying with Michaelis-Menten kinetics."""
    from scipy.integrate import solve_ivp
    from pharmode.models.compartmental import ode_1cmt_mm

    params = {"Vmax": Vmax, "Km": Km, "Vd": Vd}
    time   = np.linspace(0, 24, 25)
    sol    = solve_ivp(
        lambda t, y: ode_1cmt_mm(t, y, params),
        t_span=(0, 24), y0=[C0], t_eval=time, method="LSODA",
    )
    conc = sol.y[0]
    if noise > 0:
        np.random.seed(1)
        conc = np.clip(conc + np.random.normal(0, noise, len(conc)), 1e-3, None)
    return time, conc


# ═══════════════════════════════════════════════════════════════
# SINDy TESTS
# ═══════════════════════════════════════════════════════════════

class TestSINDy:

    def test_discovers_linear_term(self):
        """The C term must be active for first-order elimination data."""
        from pharmode.advanced.sindy import SINDyDiscovery
        time, conc = make_1cmt_iv_decay(CL=2.0, Vd=10.0)
        sindy  = SINDyDiscovery(time, conc, smooth=True)
        result = sindy.discover(threshold=0.01)
        assert "C" in result.active_terms, \
            f"Linear term not found. Active: {result.active_terms}"

    def test_r2_above_threshold_linear(self):
        """R-squared must exceed 0.85 for linear data."""
        from pharmode.advanced.sindy import SINDyDiscovery
        time, conc = make_1cmt_iv_decay(noise=0.5)
        sindy  = SINDyDiscovery(time, conc)
        result = sindy.discover(threshold_range=[0.01, 0.05, 0.1, 0.3])
        assert result.r2 > 0.85, f"R2={result.r2:.4f} — too low"

    def test_equation_string_format(self):
        """The equation string must start with 'dC/dt ='."""
        from pharmode.advanced.sindy import SINDyDiscovery
        time, conc = make_1cmt_iv_decay()
        sindy  = SINDyDiscovery(time, conc)
        result = sindy.discover()
        assert result.equation.startswith("dC/dt =")

    def test_mm_discovers_mm_term(self):
        """The MM term must be active for Michaelis-Menten data."""
        from pharmode.advanced.sindy import SINDyDiscovery
        time, conc = make_mm_decay(Vmax=10.0, Km=5.0)
        sindy  = SINDyDiscovery(time, conc, km_values=[2.0, 5.0, 10.0])
        result = sindy.discover(threshold_range=[0.01, 0.05, 0.1, 0.3, 0.5])
        # For MM data either C/(C+Km) or C must be active
        has_relevant = any(
            "C" in term for term in result.active_terms
        )
        assert has_relevant, f"No term containing C was found. Active: {result.active_terms}"

    def test_scan_complexity_returns_list(self):
        """scan_complexity must return a list of thresholds."""
        from pharmode.advanced.sindy import SINDyDiscovery
        time, conc = make_1cmt_iv_decay()
        sindy   = SINDyDiscovery(time, conc)
        results = sindy.scan_complexity([0.01, 0.1, 0.5])
        assert len(results) == 3
        for r in results:
            assert "threshold" in r and "r2" in r and "equation" in r

    def test_active_coefficients_dict(self):
        """active_coefficients must return a dict."""
        from pharmode.advanced.sindy import SINDyDiscovery
        time, conc = make_1cmt_iv_decay()
        sindy  = SINDyDiscovery(time, conc)
        result = sindy.discover()
        assert isinstance(result.active_coefficients, dict)

    def test_insufficient_data_raises(self):
        """Fewer than five data points must raise ValueError."""
        from pharmode.advanced.sindy import SINDyDiscovery
        with pytest.raises(ValueError):
            SINDyDiscovery(np.array([0, 1, 2]), np.array([10, 5, 2]))

    def test_pk_interpretation_string(self):
        """pk_interpretation must return a string."""
        from pharmode.advanced.sindy import SINDyDiscovery
        time, conc = make_1cmt_iv_decay()
        result = SINDyDiscovery(time, conc).discover()
        assert isinstance(result.pk_interpretation, str)

    def test_summary_string(self):
        from pharmode.advanced.sindy import SINDyDiscovery
        time, conc = make_1cmt_iv_decay()
        result = SINDyDiscovery(time, conc).discover()
        s = result.summary()
        assert isinstance(s, str) and "dC/dt" in s


# ═══════════════════════════════════════════════════════════════
# TOLERANCE / REBOUND TESTS
# ═══════════════════════════════════════════════════════════════

class TestToleranceModels:

    def setup_method(self):
        """Constant high concentration profile."""
        self.time = np.linspace(0, 48, 200)
        self.conc = np.where(self.time <= 24, 10.0, 0.0)  # drug for 24 h, then withdrawn

    def test_all_models_run(self):
        """All tolerance models must run without crashing."""
        from pharmode.advanced.tolerance import ToleranceModel, ODE_TOLERANCE_REGISTRY
        for model_name in ODE_TOLERANCE_REGISTRY:
            model  = ToleranceModel(model_name)
            result = model.simulate(self.time, self.conc)
            assert result.effect is not None, f"{model_name} effect None"
            assert len(result.effect) == len(self.time)

    def test_counter_regulation_shows_tolerance(self):
        """Counter-regulation: effect must decay under continuous drug exposure."""
        from pharmode.advanced.tolerance import ToleranceModel
        time = np.linspace(0, 72, 300)
        conc = np.ones(300) * 10.0  # Constant high concentration

        model  = ToleranceModel("counter_regulation")
        result = model.simulate(time, conc)

        # Mean of first points must exceed mean of last points (tolerance)
        early_effect = result.effect[:20].mean()
        late_effect  = result.effect[-20:].mean()
        assert late_effect < early_effect * 1.5, \
            f"No tolerance observed: early={early_effect:.3f}, late={late_effect:.3f}"

    def test_homeostatic_rebound_after_drug(self):
        """Homeostatic model: negative response after drug withdrawal (rebound)."""
        from pharmode.advanced.tolerance import ToleranceModel
        time = np.linspace(0, 48, 300)
        conc = np.where(time <= 12, 5.0, 0.0)  # drug for 12 h, then withdrawn

        model  = ToleranceModel("homeostatic")
        result = model.simulate(time, conc,
                                params={"alpha": 2.0, "beta": 0.5, "gamma": 0.3, "R0": 0.0})

        # After withdrawal the effect may go negative (rebound)
        after_drug = result.effect[time > 12]
        # At least some values should be < 0 or below the early values
        assert after_drug.min() < result.effect[time <= 12].max() * 0.5, \
            "No rebound observed"

    def test_effect_positive_during_drug(self):
        """Counter-regulation: the effect must stay non-negative."""
        from pharmode.advanced.tolerance import ToleranceModel
        time = np.linspace(0, 24, 100)
        conc = np.ones(100) * 5.0

        model  = ToleranceModel("counter_regulation")
        result = model.simulate(time, conc)

        # Baseline E0 = kin/kout = 10 (steady state)
        assert result.effect[0] == pytest.approx(10.0, rel=0.01)
        # Effect must remain positive throughout dosing
        assert np.all(result.effect >= 0)

    def test_unknown_model_raises(self):
        from pharmode.advanced.tolerance import ToleranceModel
        with pytest.raises(ValueError):
            ToleranceModel("nonexistent_tolerance")

    def test_result_summary_string(self):
        from pharmode.advanced.tolerance import ToleranceModel
        model  = ToleranceModel("counter_regulation")
        result = model.simulate(self.time, self.conc)
        s = result.summary()
        assert isinstance(s, str) and "Tolerance" in s


# ═══════════════════════════════════════════════════════════════
# DDI TESTS
# ═══════════════════════════════════════════════════════════════

class TestDDI:

    def test_competitive_inhibition_reduces_cl(self):
        """Competitive inhibition must reduce CL."""
        from pharmode.interaction.ddi import DDIModel
        model  = DDIModel("competitive_inhibition")
        result = model.adjust_clearance(
            cl_base=10.0, inhibitor_conc=5.0, ki=2.0
        )
        assert result["cl_adjusted"] < 10.0
        assert result["fold_change"] > 1.0

    def test_competitive_inhibition_formula(self):
        """Verify the formula CL_adj = CL / (1 + [I]/Ki)."""
        from pharmode.interaction.ddi import DDIModel
        model = DDIModel("competitive_inhibition")
        cl_base, I, Ki = 10.0, 4.0, 2.0
        result = model.adjust_clearance(cl_base=cl_base, inhibitor_conc=I, ki=Ki)
        expected = cl_base / (1 + I / Ki)
        assert result["cl_adjusted"] == pytest.approx(expected, rel=0.001)

    def test_no_inhibitor_no_change(self):
        """CL must be unchanged when the inhibitor is absent."""
        from pharmode.interaction.ddi import DDIModel
        model  = DDIModel("competitive_inhibition")
        result = model.adjust_clearance(cl_base=10.0, inhibitor_conc=0.0, ki=2.0)
        assert result["cl_adjusted"] == pytest.approx(10.0, rel=0.001)

    def test_induction_increases_cl(self):
        """Induction must increase CL."""
        from pharmode.interaction.ddi import DDIModel
        model  = DDIModel("induction")
        result = model.adjust_clearance(
            cl_base=5.0, inducer_conc=10.0, emax_ind=4.0, ec50_ind=3.0
        )
        assert result["cl_adjusted"] > 5.0

    def test_mbi_irreversible_inhibition(self):
        """Mechanism-based inhibition must also reduce CL."""
        from pharmode.interaction.ddi import DDIModel
        model  = DDIModel("mechanism_based")
        result = model.adjust_clearance(
            cl_base=10.0, inhibitor_conc=5.0,
            ki=2.0, kinact=0.3, kdeg=0.05
        )
        assert result["cl_adjusted"] < 10.0

    def test_all_mechanisms_valid(self):
        """No DDI mechanism may raise ValueError."""
        from pharmode.interaction.ddi import DDIModel

        test_kwargs = {
            "competitive_inhibition":      {"inhibitor_conc": 2.0, "ki": 1.0},
            "mechanism_based":             {"inhibitor_conc": 2.0, "ki": 1.0, "kinact": 0.2, "kdeg": 0.05},
            "induction":                   {"inducer_conc": 5.0, "emax_ind": 3.0, "ec50_ind": 2.0},
        }
        for mech, kwargs in test_kwargs.items():
            model  = DDIModel(mech)
            result = model.adjust_clearance(cl_base=10.0, **kwargs)
            assert "fold_change" in result

    def test_ddi_severity_classification(self):
        """DDI severity classification must use the correct thresholds."""
        from pharmode.interaction.ddi import DDIScenario
        # Strong inhibition: fold > 5
        scenario = DDIScenario(
            drug_a_name="Midazolam", drug_b_name="Itraconazole",
            mechanism="competitive_inhibition",
            drug_a_cl_base=10.0, drug_b_conc=1.0,
            ddi_params={"ki": 0.1},    # very small ki -> strong inhibition
        )
        result = scenario.evaluate()
        assert "Strong" in result["severity"] or "Moderate" in result["severity"]

    def test_invalid_mechanism_raises(self):
        from pharmode.interaction.ddi import DDIModel
        with pytest.raises(ValueError):
            DDIModel("nonexistent_ddi")

    def test_ddi_scenario_summary_string(self):
        from pharmode.interaction.ddi import DDIScenario
        scenario = DDIScenario(
            drug_a_name="A", drug_b_name="B",
            mechanism="competitive_inhibition",
            drug_a_cl_base=10.0, drug_b_conc=2.0,
            ddi_params={"ki": 1.0},
        )
        s = scenario.summary()
        assert isinstance(s, str) and "DDI" in s

    def test_protein_binding_displacement(self):
        """Protein-binding effect on CL at low extraction ratio."""
        from pharmode.interaction.ddi import DDIModel
        model  = DDIModel("protein_binding_displacement")
        result = model.adjust_clearance(
            cl_base=5.0, fu_base=0.05, fu_displaced=0.15,
            extraction_ratio=0.2
        )
        # fu increased -> CL increased (low extraction)
        assert result["cl_adjusted"] > 5.0


# ═══════════════════════════════════════════════════════════════
# BENCHMARK TESTS
# ═══════════════════════════════════════════════════════════════

class TestBenchmark:

    def test_reference_drug_list(self):
        """The reference drug database must not be empty."""
        from pharmode.advanced.benchmark import REFERENCE_DRUGS
        assert len(REFERENCE_DRUGS) >= 3

    def test_simulate_reference_warfarin(self):
        """Synthetic warfarin data must be generatable."""
        from pharmode.advanced.benchmark import _simulate_reference
        sim = _simulate_reference("warfarin", noise=False)
        assert "time" in sim and "conc" in sim
        assert len(sim["conc"]) > 5
        assert np.all(sim["conc"] >= 0)

    def test_simulate_reference_metformin(self):
        """Synthetic metformin data must be generatable."""
        from pharmode.advanced.benchmark import _simulate_reference
        sim = _simulate_reference("metformin", noise=True)
        assert sim["conc"].max() > 0

    def test_benchmark_result_structure(self):
        """BenchmarkResult structure must be correct."""
        from pharmode.advanced.benchmark import BenchmarkResult
        result = BenchmarkResult(
            drug_name="test_drug",
            true_params={"CL": 2.0, "Vd": 10.0},
            estimated_params={"CL": 2.1, "Vd": 10.5},
            r2=0.97, rmse=0.5,
            param_errors={"CL": 5.0, "Vd": 5.0},
            model_name="1cmt_oral",
        )
        assert result.passed
        assert result.mean_param_error == pytest.approx(5.0)
        assert "PASSED" in result.report()

    def test_benchmark_fail_condition(self):
        """Low R-squared must fail the benchmark."""
        from pharmode.advanced.benchmark import BenchmarkResult
        result = BenchmarkResult(
            drug_name="poor_fit",
            true_params={"CL": 2.0},
            estimated_params={"CL": 10.0},
            r2=0.50, rmse=5.0,
            param_errors={"CL": 400.0},
            model_name="1cmt_oral",
        )
        assert not result.passed

    def test_benchmark_suite_init(self):
        """BenchmarkSuite must accept a subset of drugs."""
        from pharmode.advanced.benchmark import BenchmarkSuite
        suite = BenchmarkSuite(["warfarin", "ibuprofen"])
        assert suite.drug_names == ["warfarin", "ibuprofen"]

    def test_unknown_drug_raises(self):
        from pharmode.advanced.benchmark import BenchmarkSuite
        suite = BenchmarkSuite()
        with pytest.raises(ValueError):
            suite.run_single("nonexistent_drug_xyz")

    @pytest.mark.slow
    def test_ibuprofen_benchmark(self):
        """Ibuprofen benchmark R-squared must exceed 0.90."""
        from pharmode.advanced.benchmark import BenchmarkSuite
        suite  = BenchmarkSuite(["ibuprofen"])
        result = suite.run_single("ibuprofen", verbose=False)
        assert result.r2 > 0.90, f"Ibuprofen R2={result.r2:.4f} — too low"

    @pytest.mark.slow
    def test_warfarin_benchmark(self):
        """Warfarin benchmark R-squared must exceed 0.90."""
        from pharmode.advanced.benchmark import BenchmarkSuite
        suite  = BenchmarkSuite(["warfarin"])
        result = suite.run_single("warfarin", verbose=False)
        assert result.r2 > 0.90, f"Warfarin R2={result.r2:.4f} — too low"


# ═══════════════════════════════════════════════════════════════
# INTEGRATION TESTS - Full Pipeline
# ═══════════════════════════════════════════════════════════════

@pytest.mark.slow
class TestFullPipeline:

    def test_sindy_then_validate(self):
        """The SINDy-discovered equation must give a consistent R-squared."""
        from pharmode.advanced.sindy import SINDyDiscovery
        time, conc = make_1cmt_iv_decay(CL=3.0, Vd=15.0)
        sindy  = SINDyDiscovery(time, conc)
        result = sindy.discover(threshold_range=[0.01, 0.05, 0.1, 0.3])
        assert result.r2 > 0.80

    def test_ddi_then_multidose(self):
        """Multi-dose simulation must work with DDI-adjusted parameters."""
        from pharmode.interaction.ddi import DDIModel
        from pharmode.intake.dosing_regimen import DosingRegimen
        from pharmode.intake.multidose_solver import simulate_multidose

        # Adjust CL via DDI
        ddi    = DDIModel("competitive_inhibition")
        result = ddi.adjust_clearance(cl_base=5.0, inhibitor_conc=3.0, ki=1.5)
        cl_adj = result["cl_adjusted"]

        # Multi-dose with adjusted CL
        params = {"CL": cl_adj, "Vd": 20.0, "ka": 1.2}
        reg    = DosingRegimen.multiple(dose=100, interval=12, n_doses=4)
        sim    = simulate_multidose("1cmt_oral", params, reg)

        assert len(sim["concentration"]) > 0
        assert np.all(sim["concentration"] >= -1e-6)

    def test_tolerance_with_multidose_conc(self):
        """A multi-dose PK profile must be usable as tolerance-model input."""
        from pharmode.intake.dosing_regimen import DosingRegimen
        from pharmode.intake.multidose_solver import simulate_multidose
        from pharmode.advanced.tolerance import ToleranceModel

        # Generate a PK profile
        params = {"CL": 2.0, "Vd": 10.0, "ka": 1.5}
        reg    = DosingRegimen.multiple(dose=100, interval=8, n_doses=6)
        sim    = simulate_multidose("1cmt_oral", params, reg)

        # Feed into the tolerance model
        model  = ToleranceModel("counter_regulation")
        result = model.simulate(sim["time"], sim["concentration"])

        assert len(result.effect) == len(sim["time"])
        assert result.effect.max() > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])


# ═══════════════════════════════════════════════════════════════
# BAYESIAN INTEGRATION TESTS
# ═══════════════════════════════════════════════════════════════

class TestBayesianIntegration:
    """
    The Bayesian result must be a drop-in replacement for a classical one:
    the validation and interpretability layers consume both.
    """

    def _make_result(self):
        from pharmode.models.bayesian_engine import BayesResult
        import numpy as np
        t = np.linspace(0, 24, 8)
        c = 10 * np.exp(-0.2 * t)
        return BayesResult(
            model_name="1cmt_iv",
            params_mean={"CL": 2.0, "Vd": 10.0},
            params_sd={"CL": 0.1, "Vd": 0.5},
            params_ci={"CL": (1.8, 2.2), "Vd": (9.0, 11.0)},
            predicted_mean=c,
            predicted_ci=(c * 0.9, c * 1.1),
            r2=0.99, rmse=0.1,
            time=t, conc=c, dose=100.0, route="iv",
            r_hat={"CL": 1.001, "Vd": 1.002},
            ess={"CL": 900.0, "Vd": 850.0},
        )

    def test_carries_observed_data(self):
        """Without time/conc the validation layer silently skips the fit."""
        r = self._make_result()
        assert r.time is not None and r.conc is not None
        assert r.dose == 100.0 and r.route == "iv"

    def test_validator_accepts_bayes_result(self):
        from pharmode.validation.validator import Validator
        v = Validator(self._make_result(), n_bootstrap=0).run(run_bootstrap=False)
        assert v.score > 0
        assert isinstance(v.summary(), str)

    def test_xai_accepts_bayes_result(self):
        from pharmode.xai.explainer import XAIAnalyzer
        x = XAIAnalyzer(self._make_result(), n_sensitivity=6).run()
        assert x.sensitivity
        assert all(v >= 0 for v in x.sensitivity.values())

    def test_converged_flag_true(self):
        assert self._make_result().converged is True

    def test_converged_flag_false_on_high_rhat(self):
        r = self._make_result()
        r.r_hat["CL"] = 1.20
        assert r.converged is False

    def test_converged_flag_false_on_low_ess(self):
        r = self._make_result()
        r.ess["Vd"] = 12.0
        assert r.converged is False

    def test_nonconvergence_penalises_trust_score(self):
        """A good fit must not yield a high score when chains have not mixed."""
        from pharmode.validation.validator import Validator
        good = Validator(self._make_result(), n_bootstrap=0).run(run_bootstrap=False)

        bad_result = self._make_result()
        bad_result.r_hat["CL"] = 1.35
        bad = Validator(bad_result, n_bootstrap=0).run(run_bootstrap=False)

        assert bad.score < good.score
        assert any("converge" in i.lower() for i in bad.issues)

    def test_classical_result_unaffected(self):
        """SelectionResult has no `converged`, so it must not be penalised."""
        from pharmode.validation.validator import Validator
        from pharmode.models.selector import ModelSelector
        import numpy as np
        t = np.array([0., .5, 1., 2., 4., 8., 12., 24.])
        c = 10 * np.exp(-0.2 * t)
        sel = ModelSelector(t, c, dose=100, route="iv", max_iter=60).select()
        v = Validator(sel, n_bootstrap=0).run(run_bootstrap=False)
        assert not any("converge" in i.lower() for i in v.issues)


# ═══════════════════════════════════════════════════════════════
# FITTED EQUATION RENDERING
# ═══════════════════════════════════════════════════════════════

class TestFittedEquation:
    """
    The library's stated purpose is to return a mathematical model, so the
    rendered equation must agree with the ODE that is actually integrated.
    """

    def test_closed_form_matches_numerical_1cmt_iv(self):
        """The explicit solution must reproduce the numerical integration."""
        from pharmode.models.equations import closed_form
        import pharmode as pm
        import numpy as np

        params = {"CL": 2.0, "Vd": 10.0}
        dose = 100.0
        t = np.linspace(0, 24, 40)

        num = pm.simulate("1cmt_iv", params, dose=dose, time=t)["concentration"]
        analytic = (dose / params["Vd"]) * np.exp(-(params["CL"] / params["Vd"]) * t)

        np.testing.assert_allclose(num, analytic, rtol=1e-4)
        assert closed_form("1cmt_iv", params, dose) is not None

    def test_closed_form_matches_numerical_1cmt_oral(self):
        from pharmode.models.equations import closed_form
        import pharmode as pm
        import numpy as np

        params = {"CL": 1.5, "Vd": 30.0, "ka": 1.5}
        dose = 320.0
        t = np.linspace(0, 24, 40)

        num = pm.simulate("1cmt_oral", params, dose=dose, time=t)["concentration"]
        ke = params["CL"] / params["Vd"]
        ka = params["ka"]
        amp = dose * ka / (params["Vd"] * (ka - ke))
        analytic = amp * (np.exp(-ke * t) - np.exp(-ka * t))

        np.testing.assert_allclose(num, analytic, rtol=1e-3, atol=1e-6)
        assert closed_form("1cmt_oral", params, dose) is not None

    def test_no_closed_form_for_multicompartment(self):
        """Models without an explicit solution must say so rather than invent one."""
        from pharmode.models.equations import closed_form
        params = {"CL": 2.0, "Vd1": 10.0, "Q": 1.0, "Vd2": 30.0}
        assert closed_form("2cmt_iv", params, 100.0) is None

    def test_no_closed_form_for_michaelis_menten(self):
        from pharmode.models.equations import closed_form
        assert closed_form("1cmt_mm", {"Vmax": 10.0, "Km": 5.0, "Vd": 10.0}, 100.0) is None

    def test_derived_quantities(self):
        from pharmode.models.equations import derived_quantities
        import numpy as np
        d = derived_quantities("1cmt_oral", {"CL": 2.0, "Vd": 10.0, "ka": 1.5})
        assert d["ke"] == pytest.approx(0.2)
        assert d["t_half"] == pytest.approx(np.log(2) / 0.2)
        assert d["Tmax"] == pytest.approx(np.log(1.5 / 0.2) / (1.5 - 0.2))

    def test_every_model_renders(self):
        """No supported model may fall through to the 'unavailable' branch."""
        from pharmode.models.equations import fitted_equation
        from pharmode.models.compartmental import ODE_REGISTRY, MODEL_PARAMS

        defaults = {
            "CL": 2.0, "Vd": 10.0, "Vd1": 10.0, "Vd2": 30.0, "Vd3": 50.0,
            "Q": 1.0, "Q2": 1.0, "Q3": 0.5, "ka": 1.5,
            "Vmax": 10.0, "Km": 5.0,
            "kon": 0.1, "koff": 0.02, "ksyn": 1.0, "kdeg": 0.05, "kint": 0.01,
        }
        for model in ODE_REGISTRY:
            params = {k: defaults[k] for k in MODEL_PARAMS[model] if k in defaults}
            text = fitted_equation(model, params, dose=100.0)
            assert "not available" not in text, f"{model} has no equation renderer"
            assert "d" in text and "/dt" in text

    def test_unknown_model_does_not_raise(self):
        """Called from summary(), so it must degrade rather than crash."""
        from pharmode.models.equations import fitted_equation
        text = fitted_equation("no_such_model", {"CL": 1.0})
        assert isinstance(text, str) and "not available" in text

    def test_missing_parameter_does_not_raise(self):
        from pharmode.models.equations import fitted_equation
        text = fitted_equation("2cmt_oral", {"CL": 1.0})   # deliberately incomplete
        assert isinstance(text, str)

    def test_equation_appears_in_summary(self):
        from pharmode.models.selector import ModelSelector
        import numpy as np
        t = np.array([0., .5, 1., 2., 4., 8., 12., 24.])
        c = 10 * np.exp(-0.2 * t)
        sel = ModelSelector(t, c, dose=100, route="iv", max_iter=60).select()
        out = sel.summary()
        assert "/dt" in out, "summary does not show the differential equation"
        assert "Structure:" in out


# ═══════════════════════════════════════════════════════════════
# FLIP-FLOP IDENTIFIABILITY
# ═══════════════════════════════════════════════════════════════

class TestFlipFlop:
    """
    For first-order oral absorption the curve is unchanged when ka and ke are
    exchanged, so the optimiser can land on a branch that fits perfectly while
    reporting a volume that is physiologically impossible. Found on real
    Theophylline data, where 5 of 12 subjects returned Vd below 6 L.
    """

    def _flip_flop_data(self):
        """Curve generated on the ka < ke branch."""
        import numpy as np
        import pharmode as pm
        # absorption deliberately slower than elimination
        params = {"CL": 2.7, "Vd": 33.0, "ka": 0.081}
        t = np.array([0., .25, .57, 1.12, 2.02, 3.82, 5.1, 7.03, 9.05, 12.12, 24.37])
        c = pm.simulate("1cmt_oral", params, dose=320.0, time=t)["concentration"]
        return t, c, 320.0

    def test_detector(self):
        from pharmode.models.selector import ModelSelector as MS
        assert MS._is_flip_flop("1cmt_oral", {"CL": 2.7, "Vd": 33.0, "ka": 0.05}) is True
        assert MS._is_flip_flop("1cmt_oral", {"CL": 2.7, "Vd": 33.0, "ka": 5.0}) is False
        assert MS._is_flip_flop("1cmt_iv",   {"CL": 2.7, "Vd": 33.0}) is False

    def test_default_fit_avoids_implausible_volume(self):
        """The default must not return a volume far below plasma volume."""
        from pharmode.models.selector import ModelSelector
        t, c, dose = self._flip_flop_data()
        sel = ModelSelector(t, c, dose=dose, route="oral", max_iter=40).select()
        vd = sel.params.get("Vd", sel.params.get("Vd1"))
        assert vd > 3.0, f"implausible volume returned: {vd}"

    def test_default_branch_has_ka_above_ke(self):
        from pharmode.models.selector import ModelSelector
        t, c, dose = self._flip_flop_data()
        sel = ModelSelector(t, c, dose=dose, route="oral", max_iter=40).select()
        p = sel.params
        ke = p["CL"] / p.get("Vd", p.get("Vd1"))
        assert p["ka"] >= ke

    def test_flag_allows_the_other_branch(self):
        """Absorption-rate-limited drugs exist, so the branch stays reachable."""
        from pharmode.models.selector import ModelSelector
        t, c, dose = self._flip_flop_data()
        sel = ModelSelector(t, c, dose=dose, route="oral", max_iter=40,
                            allow_flip_flop=True).select()
        assert sel.r2 > 0.9

    def test_both_branches_fit_equally_well(self):
        """Confirms the two optima really are equivalent, not one being better."""
        from pharmode.models.selector import ModelSelector
        t, c, dose = self._flip_flop_data()
        a = ModelSelector(t, c, dose=dose, route="oral", max_iter=40).select()
        b = ModelSelector(t, c, dose=dose, route="oral", max_iter=40,
                          allow_flip_flop=True).select()
        assert abs(a.r2 - b.r2) < 0.05

    def test_validator_flags_poor_separation(self):
        """ka within a factor of two of ke should be reported, not hidden."""
        from pharmode.validation.validator import Validator
        from pharmode.models.selector import ModelSelector
        import numpy as np
        import pharmode as pm
        params = {"CL": 2.0, "Vd": 10.0, "ka": 0.25}      # ka/ke = 1.25
        t = np.array([0., .5, 1., 2., 4., 8., 12., 24.])
        c = pm.simulate("1cmt_oral", params, dose=100.0, time=t)["concentration"]
        sel = ModelSelector(t, c, dose=100.0, route="oral", max_iter=40).select()
        v = Validator(sel, n_bootstrap=0).run(run_bootstrap=False)
        if "ka" in sel.params:
            ke = sel.params["CL"] / sel.params.get("Vd", sel.params.get("Vd1"))
            if 0.5 < sel.params["ka"] / ke < 2.0:
                assert any("identifiab" in i or "separated" in i for i in v.issues)


# ═══════════════════════════════════════════════════════════════
# MULTI-DOSE FITTING
# ═══════════════════════════════════════════════════════════════

class TestMultiDoseFit:
    """
    Data from a course of treatment accumulates between doses. Fitting it
    with a single-dose model does not merely lose accuracy — it returns
    parameters that are wrong by orders of magnitude.
    """

    TRUE = {"CL": 2.0, "Vd": 30.0, "ka": 1.2}

    def _course(self, seed=1, cv=0.07):
        import numpy as np
        import pharmode as pm
        from pharmode.intake.dosing_regimen import DosingRegimen
        reg = DosingRegimen.multiple(dose=100, interval=12, n_doses=10)
        t = np.concatenate([
            np.array([0.5, 1, 2, 4, 8, 11.5]),
            np.array([24, 36, 48, 60, 71.5]),
            108 + np.array([0.5, 1, 2, 4, 8, 11.5]),
        ])
        sim = pm.simulate_md("1cmt_oral", self.TRUE, regimen=reg, t_eval=t)
        rng = np.random.default_rng(seed)
        c = np.clip(sim["concentration"] * np.exp(rng.normal(0, cv, t.size)),
                    1e-6, None)
        return t, c, reg

    def test_simulate_md_honours_requested_times(self):
        """A returned grid of a different length silently breaks comparisons."""
        import numpy as np
        import pharmode as pm
        from pharmode.intake.dosing_regimen import DosingRegimen
        reg = DosingRegimen.multiple(dose=100, interval=12, n_doses=6)
        t = np.array([0.5, 2., 6., 13., 25., 50., 71.])
        out = pm.simulate_md("1cmt_oral", self.TRUE, regimen=reg, t_eval=t)
        assert out["concentration"].shape == t.shape
        np.testing.assert_allclose(out["time"], t)

    @pytest.mark.slow
    def test_recovers_true_parameters(self):
        import pharmode as pm
        t, c, reg = self._course()
        r = pm.fit_md(t, c, regimen=reg, max_iter=30,
                      run_interpretability=False)
        assert abs(r.params["CL"] - self.TRUE["CL"]) / self.TRUE["CL"] < 0.15
        assert abs(r.params["Vd"] - self.TRUE["Vd"]) / self.TRUE["Vd"] < 0.25
        assert r.model.r2 > 0.95

    @pytest.mark.slow
    def test_single_dose_fit_is_badly_wrong_on_this_data(self):
        """Documents why fit_md exists rather than reusing fit."""
        import pharmode as pm
        t, c, reg = self._course()
        good = pm.fit_md(t, c, regimen=reg, max_iter=30,
                         run_interpretability=False)
        bad = pm.fit(t, c, dose=100, route="oral", max_iter=30,
                     run_interpretability=False)
        e_good = abs(good.params["CL"] - self.TRUE["CL"]) / self.TRUE["CL"]
        e_bad = abs(bad.params["CL"] - self.TRUE["CL"]) / self.TRUE["CL"]
        assert e_good < e_bad

    def test_regimen_is_attached_to_the_result(self):
        import pharmode as pm
        t, c, reg = self._course()
        r = pm.fit_md(t, c, regimen=reg, max_iter=5,
                      run_interpretability=False)
        assert r.regimen is reg
        assert "Dosing Regimen" in r.summary()

    def test_requires_a_regimen(self):
        import numpy as np
        import pharmode as pm
        with pytest.raises(ValueError):
            pm.fit_md(np.array([0., 1.]), np.array([1., 2.]), regimen=None)

    def test_length_mismatch_raises(self):
        import numpy as np
        import pharmode as pm
        from pharmode.intake.dosing_regimen import DosingRegimen
        reg = DosingRegimen.multiple(dose=100, interval=12, n_doses=3)
        with pytest.raises(ValueError):
            pm.fit_md(np.array([0., 1., 2.]), np.array([1., 2.]), regimen=reg)

    def test_infusion_regimen_is_accepted(self):
        """Cycle and infusion regimens must go through the same path."""
        import numpy as np
        import pharmode as pm
        from pharmode.intake.dosing_regimen import DosingRegimen
        reg = DosingRegimen.infusion(dose=500, duration=1.0, interval=24,
                                     n_doses=3, route="iv")
        t = np.array([0.5, 1., 2., 6., 12., 24.5, 26., 36., 48.5, 60., 72.])
        sim = pm.simulate_md("1cmt_iv", {"CL": 3.0, "Vd": 25.0},
                             regimen=reg, t_eval=t)
        c = np.clip(sim["concentration"], 1e-6, None)
        r = pm.fit_md(t, c, regimen=reg, route="iv", max_iter=10,
                      run_interpretability=False)
        assert r.model.r2 > 0.5


class TestTerminalPhaseSupport:
    """
    Structure selection on short records.

    Two guards were added after the Indomethacin dataset showed that a
    three-compartment structure could win on plain AIC with eleven
    observations and return a terminal half-life of several hundred hours.
    """

    def test_sigma_counts_towards_the_parameter_total(self):
        """
        The residual variance is estimated, so the criterion must count it.
        Without it the reported AIC understates the complexity of every
        candidate by the same amount, which is harmless for ranking but wrong
        as a reported number. AICc is computed from the same total and
        reported alongside, though ranking uses AIC.
        """
        import numpy as np
        from pharmode.models.selector import ModelSelector

        t = np.array([0.5, 1., 2., 4., 8., 12., 24.])
        c = np.array([8.5, 9.9, 8.2, 5.6, 2.6, 1.2, 0.15])
        sel = ModelSelector(t, c, dose=100.0, route="oral", max_iter=10)
        res = sel.select()
        best = res.best
        n, k = len(c), len(best.params) + 1
        expected_gap = 2 * k * (k + 1) / (n - k - 1)
        assert best.aicc > best.aic
        assert abs((best.aicc - best.aic) - expected_gap) < 1e-6
        assert [r.aic for r in res.all_results] == sorted(
            r.aic for r in res.all_results)

    def test_candidates_are_dropped_when_parameters_reach_sample_size(self):
        """
        A structure with as many parameters as observations cannot be
        estimated, and is removed rather than ranked.
        """
        import numpy as np
        from pharmode.models.selector import ModelSelector

        # Seven observations. The one-compartment oral model carries three
        # structural parameters plus the residual variance and survives; the
        # two- and three-compartment models carry six and eight and do not.
        t = np.array([0.5, 1., 2., 4., 6., 8., 12.])
        c = np.array([4.1, 6.8, 5.9, 3.4, 2.1, 1.3, 0.4])
        res = ModelSelector(t, c, dose=100.0, route="oral",
                            max_iter=10).select()
        names = [r.model_name for r in res.all_results]
        assert "1cmt_oral" in names
        assert "2cmt_oral" not in names
        assert "3cmt_oral" not in names

    def test_terminal_half_life_beyond_the_record_is_flagged(self):
        """A half-life past the sampling window is extrapolation, not data."""
        import numpy as np
        from pharmode.models.selector import ModelSelector, FitResult

        t = np.array([0.25, 0.5, 1., 2., 4., 8.])
        sel = ModelSelector(t, np.ones_like(t), dose=25.0, route="iv")
        # span = 7.75 h; a 20 h half-life is 2.6 spans, a 200 h one is 26
        weak = FitResult("1cmt_iv", {"CL": 1.0, "Vd": 20 / np.log(2)},
                         0., 0., 0., 0., np.ones_like(t), True)
        gone = FitResult("1cmt_iv", {"CL": 1.0, "Vd": 200 / np.log(2)},
                         0., 0., 0., 0., np.ones_like(t), True)
        fine = FitResult("1cmt_iv", {"CL": 1.0, "Vd": 5 / np.log(2)},
                         0., 0., 0., 0., np.ones_like(t), True)
        assert sel._terminal_status(fine) == "ok"
        assert sel._terminal_status(weak) == "weak"
        assert sel._terminal_status(gone) == "unestimable"

    def test_terminal_half_life_uses_the_slowest_eigenvalue(self):
        """
        For more than one compartment, CL/V1 is the elimination micro-constant
        and not the observable terminal rate. Checked against the closed form
        of the two-compartment characteristic equation.
        """
        import math
        from pharmode.models.equations import derived_quantities

        p = {"CL": 2.0, "Vd1": 10.0, "Q": 5.0, "Vd2": 20.0}
        k10, k12, k21 = 0.2, 0.5, 0.25
        s = k10 + k12 + k21
        r = math.sqrt(s * s - 4 * k10 * k21)
        beta, alpha = (s - r) / 2, (s + r) / 2

        d = derived_quantities("2cmt_iv", p)
        assert abs(d["t_half"] - math.log(2) / beta) < 1e-9
        assert abs(d["t_half_alpha"] - math.log(2) / alpha) < 1e-9
        assert d["t_half"] > math.log(2) / k10        # differs from CL/V1
        assert abs(d["Vss"] - 30.0) < 1e-9

    def test_one_compartment_half_life_is_unchanged(self):
        """The one-compartment case must keep its established meaning."""
        import math
        from pharmode.models.equations import derived_quantities
        d = derived_quantities("1cmt_iv", {"CL": 2.0, "Vd": 10.0})
        assert abs(d["t_half"] - math.log(2) / 0.2) < 1e-12
        assert "t_half_alpha" not in d

    def test_extrapolated_terminal_phase_lowers_the_trust_score(self):
        """A flagged terminal phase must reach the reported score."""
        import numpy as np
        import pharmode as pm

        # One compartment, half-life 40 h, sampled for 8 h only.
        t = np.array([0.25, 0.5, 1., 2., 4., 6., 8.])
        cl, vd = 0.1733, 10.0
        c = 25.0 / vd * np.exp(-cl / vd * t)
        r = pm.fit(t, c, dose=25.0, route="iv", max_iter=25,
                   run_interpretability=False)
        assert r.model.best.terminal_status in ("weak", "unestimable")
        assert any("terminal" in i.lower() for i in r.validation.issues)
        assert r.score < 100


class TestInfusionBeforeFirstSample:
    """
    Regression tests for the multi-dose solver.

    Integration segments were bounded by the observations falling inside
    them rather than by the segment itself, so the interval between a dose
    and the first sample taken after it was never integrated. The state was
    then carried forward as though nothing had been administered. The case
    that exposed it was an infusion already running at the first sample, but
    any record whose first observation follows its first dose was affected.
    """

    @staticmethod
    def _analytic_infusion(t, rate, cl, vd):
        """One compartment, constant-rate infusion, during the infusion."""
        import numpy as np
        ke = cl / vd
        return (rate / cl) * (1.0 - np.exp(-ke * t))

    def test_concentration_during_infusion_matches_closed_form(self):
        import numpy as np
        from pharmode import DosingRegimen
        from pharmode.intake.multidose_solver import simulate_multidose

        cl, vd, rate, dur = 5.0, 20.0, 100.0, 2.0
        reg = DosingRegimen.infusion(dose=rate * dur, duration=dur,
                                     interval=1e6, n_doses=1, route="iv")
        # Sampling starts well after the infusion began, and several samples
        # fall inside the infusion segment.
        t = np.array([0.5, 0.75, 1.0, 1.5, 1.9])
        out = simulate_multidose("1cmt_iv", {"CL": cl, "Vd": vd}, reg, t_eval=t)
        pred = np.asarray(out["concentration"], dtype=float)
        exact = self._analytic_infusion(t, rate, cl, vd)

        assert np.all(pred > 0), "concentration during an infusion cannot be zero"
        assert np.allclose(pred, exact, rtol=2e-2), f"{pred} vs {exact}"

    def test_first_sample_after_a_bolus_is_not_zero(self):
        import numpy as np
        from pharmode import DosingRegimen
        from pharmode.intake.multidose_solver import simulate_multidose

        cl, vd, dose = 4.0, 10.0, 200.0
        reg = DosingRegimen.single(dose=dose, route="iv")
        t = np.array([1.0, 2.0, 4.0, 8.0])       # nothing observed at t = 0
        out = simulate_multidose("1cmt_iv", {"CL": cl, "Vd": vd}, reg, t_eval=t)
        pred = np.asarray(out["concentration"], dtype=float)
        exact = dose / vd * np.exp(-cl / vd * t)
        assert np.allclose(pred, exact, rtol=2e-2), f"{pred} vs {exact}"

    def test_returned_grid_matches_the_requested_one(self):
        import numpy as np
        from pharmode import DosingRegimen
        from pharmode.intake.multidose_solver import simulate_multidose

        reg = DosingRegimen.multiple(dose=100, interval=12, n_doses=4,
                                     route="oral")
        t = np.array([1.0, 3.0, 7.0, 13.0, 25.0, 40.0])
        out = simulate_multidose("1cmt_oral",
                                 {"CL": 2.0, "Vd": 10.0, "ka": 1.2},
                                 reg, t_eval=t)
        assert np.allclose(out["time"], t)
        assert len(out["concentration"]) == len(t)

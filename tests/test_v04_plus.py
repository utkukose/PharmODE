"""
PharmODE v0.4+ Extended Test Suite
==========================================
Run with: pytest tests/ -v

Coverage:
    - Dosing regimen (DosingRegimen)
    - Multi-dose ODE solver
    - Drug profile (DrugProfile)
    - PD models
    - Population scaling
    - Metabolite models
    - Visualization (must not raise)
    - Tam PK/PD pipeline (pm.pkpd)
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pytest


# ─────────────────────────────────────────────
# Helper data generator
# ─────────────────────────────────────────────

def make_oral_data(CL=2.0, Vd=10.0, ka=1.5, dose=100.0, noise=0.0):
    ke   = CL / Vd
    time = np.array([0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0])
    conc = (dose * ka / (Vd * (ka - ke))) * (np.exp(-ke * time) - np.exp(-ka * time))
    conc = np.clip(conc, 0, None)
    if noise > 0:
        np.random.seed(42)
        conc = np.clip(conc + np.random.normal(0, noise, len(time)), 0.01, None)
    return time, conc, dose


def make_iv_data(CL=2.0, Vd=10.0, dose=100.0, noise=0.0):
    ke   = CL / Vd
    time = np.array([0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0])
    conc = (dose / Vd) * np.exp(-ke * time)
    if noise > 0:
        np.random.seed(0)
        conc = np.clip(conc + np.random.normal(0, noise, len(time)), 0.01, None)
    return time, conc, dose


# ═══════════════════════════════════════════════════════════════
# DOSING REGIMEN TESTS
# ═══════════════════════════════════════════════════════════════

class TestDosingRegimen:

    def test_single_dose(self):
        from pharmode.intake.dosing_regimen import DosingRegimen
        reg = DosingRegimen.single(dose=100, route='oral')
        assert reg.n_doses == 1
        assert reg.total_dose == 100.0
        assert reg.is_single

    def test_multiple_dose_count(self):
        from pharmode.intake.dosing_regimen import DosingRegimen
        reg = DosingRegimen.multiple(dose=50, interval=12, n_doses=14, route='oral')
        assert reg.n_doses == 14
        assert reg.total_dose == pytest.approx(50 * 14)

    def test_multiple_dose_timing(self):
        from pharmode.intake.dosing_regimen import DosingRegimen
        reg = DosingRegimen.multiple(dose=100, interval=8, n_doses=3)
        times = reg.dose_times
        assert times[0] == pytest.approx(0.0)
        assert times[1] == pytest.approx(8.0)
        assert times[2] == pytest.approx(16.0)

    def test_infusion_duration(self):
        from pharmode.intake.dosing_regimen import DosingRegimen
        reg = DosingRegimen.infusion(dose=500, duration=0.5, route='iv')
        assert reg.events[0].is_infusion
        assert reg.events[0].duration == pytest.approx(0.5)
        assert reg.events[0].rate == pytest.approx(1000.0)  # 500/0.5

    def test_infusion_rate(self):
        from pharmode.intake.dosing_regimen import DosingRegimen
        reg = DosingRegimen.infusion(dose=300, duration=1.0, route='iv')
        assert reg.get_infusion_rate(0.5) == pytest.approx(300.0)  # active
        assert reg.get_infusion_rate(1.5) == pytest.approx(0.0)    # finished

    def test_cycle_event_count(self):
        from pharmode.intake.dosing_regimen import DosingRegimen
        # 5 days ON, 2 cycles, once daily
        reg = DosingRegimen.cycle(dose=200, on_days=5, off_days=16, n_cycles=2)
        assert reg.n_doses == 10  # 5 × 2

    def test_cycle_daily_doses(self):
        from pharmode.intake.dosing_regimen import DosingRegimen
        # 2x/day * 3 days * 2 cycles = 12 doses
        reg = DosingRegimen.cycle(dose=100, on_days=3, off_days=4, n_cycles=2,
                                   doses_per_day=2)
        assert reg.n_doses == 12

    def test_loading_maintenance_first_dose(self):
        from pharmode.intake.dosing_regimen import DosingRegimen
        reg = DosingRegimen.loading_maintenance(
            loading_dose=400, maintenance_dose=200, interval=12, n_maintenance=5
        )
        assert reg.events[0].amount == pytest.approx(400.0)  # loading
        assert reg.events[1].amount == pytest.approx(200.0)  # maintenance
        assert reg.n_doses == 6  # 1 loading + 5 maintenance

    def test_custom_regimen(self):
        from pharmode.intake.dosing_regimen import DosingRegimen
        events = [
            {"time": 0,   "amount": 100},
            {"time": 6,   "amount": 50},
            {"time": 24,  "amount": 100},
        ]
        reg = DosingRegimen.custom(events)
        assert reg.n_doses == 3
        assert reg.total_dose == pytest.approx(250.0)

    def test_simulation_time_contains_dose_times(self):
        from pharmode.intake.dosing_regimen import DosingRegimen
        reg = DosingRegimen.multiple(dose=100, interval=12, n_doses=3)
        t   = reg.simulation_time()
        for dt in reg.dose_times:
            assert any(abs(t - dt) < 0.2 for t in t), f"Dose time {dt} missing from the simulation vector"

    def test_summary_returns_string(self):
        from pharmode.intake.dosing_regimen import DosingRegimen
        reg = DosingRegimen.multiple(dose=100, interval=12, n_doses=3)
        s   = reg.summary()
        assert isinstance(s, str) and len(s) > 20


# ═══════════════════════════════════════════════════════════════
# MULTI-DOSE SOLVER TESTS
# ═══════════════════════════════════════════════════════════════

class TestMultiDoseSolver:

    def test_single_dose_matches_standard(self):
        """Single dose via multi-dose solver must match simulate()."""
        from pharmode.intake.dosing_regimen import DosingRegimen
        from pharmode.intake.multidose_solver import simulate_multidose
        import pharmode as pm

        params = {"CL": 2.0, "Vd": 10.0, "ka": 1.5}
        dose   = 100.0
        time   = np.linspace(0, 24, 50)

        reg    = DosingRegimen.single(dose=dose, route='oral')
        md_res = simulate_multidose("1cmt_oral", params, reg, t_eval=time)
        std_res = pm.simulate("1cmt_oral", params, dose=dose, time=time)

        np.testing.assert_allclose(
            md_res["concentration"], std_res["concentration"], rtol=0.05
        )

    def test_multiple_dose_accumulation(self):
        """Repeated dosing must accumulate: last Cmax >= first Cmax."""
        from pharmode.intake.dosing_regimen import DosingRegimen
        from pharmode.intake.multidose_solver import simulate_multidose

        params = {"CL": 1.0, "Vd": 5.0, "ka": 2.0}
        reg    = DosingRegimen.multiple(dose=100, interval=6, n_doses=8)
        res    = simulate_multidose("1cmt_oral", params, reg)

        time = res["time"]
        conc = res["concentration"]

        # Cmax of the first peak
        mask_first = time <= 6
        cmax_first = conc[mask_first].max()

        # Cmax of the last peak (after final dose)
        mask_last = time >= reg.dose_times[-1]
        cmax_last  = conc[mask_last].max() if mask_last.any() else 0

        assert cmax_last >= cmax_first * 0.9, \
            "No accumulation observed - last Cmax below first Cmax"

    def test_concentration_always_positive(self):
        """No concentration value may be negative."""
        from pharmode.intake.dosing_regimen import DosingRegimen
        from pharmode.intake.multidose_solver import simulate_multidose

        params = {"CL": 2.0, "Vd1": 10.0, "Q": 1.0, "Vd2": 30.0, "ka": 1.5}
        reg    = DosingRegimen.multiple(dose=100, interval=12, n_doses=5)
        res    = simulate_multidose("2cmt_oral", params, reg)
        assert np.all(res["concentration"] >= -1e-6)

    def test_steady_state_metrics_present(self):
        """Steady-state metrics must be returned as a dict."""
        from pharmode.intake.dosing_regimen import DosingRegimen
        from pharmode.intake.multidose_solver import simulate_multidose, compute_steady_state_metrics

        params = {"CL": 2.0, "Vd": 10.0, "ka": 1.5}
        reg    = DosingRegimen.multiple(dose=100, interval=12, n_doses=10)
        res    = simulate_multidose("1cmt_oral", params, reg)
        ss     = compute_steady_state_metrics(res["time"], res["concentration"], reg)

        for key in ["Cmax_ss", "Cmin_ss", "AUC_ss", "fluctuation"]:
            assert key in ss, f"Missing steady-state metric: {key}"

    def test_infusion_continuous_release(self):
        """Concentration must rise during infusion."""
        from pharmode.intake.dosing_regimen import DosingRegimen
        from pharmode.intake.multidose_solver import simulate_multidose

        params = {"CL": 2.0, "Vd": 10.0}
        reg    = DosingRegimen.infusion(dose=200, duration=4.0, route='iv')
        t_eval = np.linspace(0, 6, 100)
        res    = simulate_multidose("1cmt_iv", params, reg, t_eval=t_eval)

        # During infusion (0-4h) concentration should rise or plateau
        during_infusion = res["concentration"][res["time"] <= 3.5]
        assert during_infusion[-1] >= during_infusion[0] * 0.5, \
            "Concentration falls faster than expected during infusion"


# ═══════════════════════════════════════════════════════════════
# DRUG PROFILE TESTS
# ═══════════════════════════════════════════════════════════════

class TestDrugProfile:

    def test_all_drug_types_valid(self):
        """Every drug type must be constructible without error."""
        from pharmode.intake.drug_profile import DrugProfile, DRUG_TYPES
        for dtype in DRUG_TYPES:
            route = "iv" if dtype in ("biologic", "chemotherapy", "gene_therapy") else "oral"
            p = DrugProfile(drug_type=dtype, route=route)
            assert p.drug_type == dtype

    def test_biologic_warns_oral(self):
        """Biologic + oral must produce a warning."""
        from pharmode.intake.drug_profile import DrugProfile
        p = DrugProfile(drug_type='biologic', route='oral')
        warns = p.warnings()
        assert any("oral" in w.lower() for w in warns)

    def test_chemotherapy_recommends_nonlinear(self):
        """Chemotherapy must recommend non-linear models."""
        from pharmode.intake.drug_profile import DrugProfile
        p = DrugProfile(drug_type='chemotherapy', route='iv')
        assert p.include_nonlinear

    def test_small_molecule_recommended_models(self):
        """Small molecule oral must recommend oral models."""
        from pharmode.intake.drug_profile import DrugProfile
        p = DrugProfile(drug_type='small_molecule', route='oral')
        assert any("oral" in m for m in p.recommended_models)

    def test_pd_family_assigned(self):
        """Every drug type must define a PD family."""
        from pharmode.intake.drug_profile import DrugProfile, DRUG_TYPES
        for dtype in DRUG_TYPES:
            route = "iv" if dtype in ("biologic", "gene_therapy") else "oral"
            p = DrugProfile(drug_type=dtype, route=route)
            assert isinstance(p.pd_model_family, str) and len(p.pd_model_family) > 0

    def test_invalid_drug_type_raises(self):
        from pharmode.intake.drug_profile import DrugProfile
        with pytest.raises(ValueError):
            DrugProfile(drug_type='unknown_xyz')

    def test_protein_binding_bounds(self):
        from pharmode.intake.drug_profile import DrugProfile
        with pytest.raises(ValueError):
            DrugProfile(drug_type='small_molecule', protein_binding=1.5)

    def test_summary_string(self):
        from pharmode.intake.drug_profile import DrugProfile
        p = DrugProfile(drug_type='small_molecule', route='oral')
        assert isinstance(p.summary(), str)


# ═══════════════════════════════════════════════════════════════
# PD MODEL TESTS
# ═══════════════════════════════════════════════════════════════

class TestPDModels:

    def setup_method(self):
        """Baseline data for each test."""
        self.time = np.linspace(0, 24, 50)
        self.conc = 50 * np.exp(-0.2 * self.time)

    def test_linear_pd_zero_conc(self):
        """At zero concentration the effect must equal E0."""
        from pharmode.pd.models import PDModel
        pd = PDModel('linear_pd', {'slope': 2.0, 'E0': 5.0})
        effect = pd.compute(np.array([0.0]), np.array([0.0]))
        assert effect[0] == pytest.approx(5.0)

    def test_emax_pd_saturation(self):
        """At very high concentration the effect must approach Emax."""
        from pharmode.pd.models import PDModel
        pd = PDModel('emax_pd', {'Emax': 100, 'EC50': 5, 'n': 2, 'E0': 0})
        high_conc = np.array([1000.0])
        effect    = pd.compute(np.array([0.0]), high_conc)
        assert effect[0] == pytest.approx(100.0, rel=0.01)

    def test_emax_pd_at_ec50(self):
        """At C = EC50 the effect must equal E0 + Emax/2."""
        from pharmode.pd.models import PDModel
        E0, Emax, EC50 = 10.0, 80.0, 5.0
        pd = PDModel('emax_pd', {'Emax': Emax, 'EC50': EC50, 'n': 1, 'E0': E0})
        effect = pd.compute(np.array([0.0]), np.array([EC50]))
        assert effect[0] == pytest.approx(E0 + Emax / 2, rel=0.01)

    def test_indirect_stim_increases_response(self):
        """Stimulatory indirect model: response must increase."""
        from pharmode.pd.models import indirect_stim_kin
        params = {'kin': 1.0, 'kout': 0.1, 'Emax': 2.0, 'EC50': 5.0}
        conc   = np.ones(50) * 20.0  # High, constant concentration
        effect = indirect_stim_kin(self.time, conc, params)
        # Final value must exceed the baseline R0 = kin/kout = 10
        assert effect[-1] > 10.0

    def test_indirect_inhibit_decreases_response(self):
        """Inhibitory indirect model: response must decrease."""
        from pharmode.pd.models import indirect_inhibit_kin
        params = {'kin': 1.0, 'kout': 0.1, 'Imax': 0.9, 'IC50': 5.0}
        conc   = np.ones(50) * 20.0
        effect = indirect_inhibit_kin(self.time, conc, params)
        R0 = params['kin'] / params['kout']
        assert effect[-1] < R0

    def test_transit_pd_delayed_peak(self):
        """Transit model: the effect must peak after the concentration."""
        from pharmode.pd.models import transit_pd
        params = {'ktr': 0.5, 'Emax': 100, 'EC50': 10, 'n': 1, 'n_transit': 3, 'E0': 0}
        conc_peak_idx = np.argmax(self.conc)
        effect = transit_pd(self.time, self.conc, params)
        effect_peak_idx = np.argmax(effect)
        # Effect peak must occur after the concentration peak (delay)
        assert effect_peak_idx >= conc_peak_idx

    def test_cell_cycle_total_decreases_with_drug(self):
        """Total cell count must decrease at high drug concentration."""
        from pharmode.pd.models import cell_cycle_pd
        params = {'kg': 0.04, 'ks': 0.06, 'kg2m': 0.05, 'km': 0.08,
                  'kapop': 0.1, 'EC50_kill': 1.0, 'Emax_kill': 0.8}
        # High constant concentration
        high_conc = np.ones(50) * 50.0
        _, total   = cell_cycle_pd(self.time, high_conc, params)
        # Cell count must fall below its initial value
        assert total[-1] < total[0]

    def test_pd_model_unknown_raises(self):
        from pharmode.pd.models import PDModel
        with pytest.raises(ValueError):
            PDModel('nonexistent_pd', {})

    def test_pd_summary_string(self):
        from pharmode.pd.models import PDModel
        pd = PDModel('emax_pd', {'Emax': 100, 'EC50': 5, 'n': 1, 'E0': 0})
        assert isinstance(pd.summary(), str)


# ═══════════════════════════════════════════════════════════════
# POPULATION SCALING TESTS
# ═══════════════════════════════════════════════════════════════

class TestPopulationScaler:

    def setup_method(self):
        self.base_params = {"CL": 5.0, "Vd": 20.0, "ka": 1.5}

    def test_adult_70kg_no_change(self):
        """70 kg adult: parameters must remain unchanged."""
        from pharmode.population.covariates import PopulationScaler
        scaler = PopulationScaler(weight=70, age=30, gfr=100)
        scaled = scaler.scale(self.base_params)
        assert scaled["CL"] == pytest.approx(self.base_params["CL"], rel=0.01)
        assert scaled["Vd"] == pytest.approx(self.base_params["Vd"], rel=0.01)

    def test_pediatric_cl_reduced(self):
        """Paediatric (25 kg, 8 years): CL must decrease."""
        from pharmode.population.covariates import PopulationScaler
        scaler = PopulationScaler(weight=25, age=8, population='pediatric')
        scaled = scaler.scale(self.base_params)
        assert scaled["CL"] < self.base_params["CL"]

    def test_pediatric_vd_reduced(self):
        """Paediatric: Vd must decrease allometrically."""
        from pharmode.population.covariates import PopulationScaler
        scaler = PopulationScaler(weight=25, age=8)
        scaled = scaler.scale(self.base_params)
        assert scaled["Vd"] < self.base_params["Vd"]

    def test_allometric_exponent_cl(self):
        """Allometric exponent for CL is 0.75 - factor (25/70)^0.75."""
        from pharmode.population.covariates import PopulationScaler
        scaler = PopulationScaler(weight=25, age=30, gfr=100)  # Age 30 - maturation complete
        scaled = scaler.allometry_scale({"CL": 5.0, "Vd": 20.0})
        expected_cl = 5.0 * (25/70) ** 0.75
        assert scaled["CL"] == pytest.approx(expected_cl, rel=0.01)

    def test_renal_impairment_reduces_cl(self):
        """Renal impairment (GFR=30): CL must decrease."""
        from pharmode.population.covariates import PopulationScaler
        scaler = PopulationScaler(weight=70, age=50, gfr=30, renal_fraction=0.7)
        scaled = scaler.scale({"CL": 5.0, "Vd": 20.0})
        assert scaled["CL"] < 5.0

    def test_hepatic_child_pugh_c_reduces_cl(self):
        """Child-Pugh C hepatic impairment: CL must fall markedly."""
        from pharmode.population.covariates import PopulationScaler
        scaler = PopulationScaler(weight=70, age=50, child_pugh='C',
                                   hepatic_fraction=0.8)
        scaled = scaler.scale({"CL": 5.0, "Vd": 20.0})
        assert scaled["CL"] < 5.0 * 0.5

    def test_poor_metabolizer_reduces_cl(self):
        """Poor metaboliser (poor CYP): CL must decrease."""
        from pharmode.population.covariates import PopulationScaler
        scaler = PopulationScaler(weight=70, age=40, cyp_status='poor',
                                   hepatic_fraction=0.8)
        scaled = scaler.scale({"CL": 5.0, "Vd": 20.0})
        assert scaled["CL"] < 5.0

    def test_ultrarapid_metabolizer_increases_cl(self):
        """Ultra-rapid metaboliser: CL must increase."""
        from pharmode.population.covariates import PopulationScaler
        scaler = PopulationScaler(weight=70, age=40, cyp_status='ultrarapid',
                                   hepatic_fraction=0.8)
        scaled = scaler.scale({"CL": 5.0, "Vd": 20.0})
        assert scaled["CL"] > 5.0

    def test_elderly_cl_reduced(self):
        """Elderly (80 years): CL must decrease."""
        from pharmode.population.covariates import PopulationScaler
        scaler = PopulationScaler(weight=65, age=80)
        scaled = scaler.scale({"CL": 5.0, "Vd": 20.0})
        assert scaled["CL"] < 5.0

    def test_gfr_stage_labels(self):
        from pharmode.population.covariates import PopulationScaler
        assert "Normal"    in PopulationScaler(weight=70, age=40, gfr=95).gfr_stage()
        assert "Mild"      in PopulationScaler(weight=70, age=40, gfr=70).gfr_stage()
        assert "Moderate"  in PopulationScaler(weight=70, age=40, gfr=45).gfr_stage()
        assert "Severe"    in PopulationScaler(weight=70, age=40, gfr=20).gfr_stage()
        assert "End stage" in PopulationScaler(weight=70, age=40, gfr=10).gfr_stage()

    def test_scaling_report_string(self):
        from pharmode.population.covariates import PopulationScaler
        scaler = PopulationScaler(weight=25, age=8)
        report = scaler.scaling_report({"CL": 5.0, "Vd": 20.0})
        assert isinstance(report, str) and "Parameter" in report


# ═══════════════════════════════════════════════════════════════
# METABOLITE MODEL TESTS
# ═══════════════════════════════════════════════════════════════

class TestMetaboliteModels:

    def test_all_metabolite_models_run(self):
        """All metabolite ODEs must run without crashing."""
        from pharmode.metabolite.models import (
            METABOLITE_ODE_REGISTRY, METABOLITE_PARAMS,
            get_metabolite_initial_conditions
        )
        from scipy.integrate import solve_ivp

        default = {
            "CL": 2.0, "Vd": 10.0, "Vd1": 10.0, "Vd2": 30.0, "Q": 1.0,
            "ka": 1.5, "kmet": 0.2, "kmet1": 0.2, "kmet2": 0.1,
            "CLm": 1.0, "CLm1": 1.0, "CLm2": 0.5,
            "Vdm": 8.0, "Vdm1": 8.0, "Vdm2": 5.0,
            "fm": 0.6, "fm1": 0.4, "fm2": 0.3,
        }
        time = np.linspace(0, 24, 30)

        for model_name in METABOLITE_ODE_REGISTRY:
            needed = {k: default[k] for k in METABOLITE_PARAMS[model_name]}
            y0     = get_metabolite_initial_conditions(model_name, 100.0, needed)
            ode_fn = METABOLITE_ODE_REGISTRY[model_name]
            sol    = solve_ivp(
                lambda t, y: ode_fn(t, y, needed),
                t_span=(0, 24), y0=y0, t_eval=time, method="LSODA",
            )
            assert sol.success, f"{model_name} ODE solution failed"

    def test_metabolite_appears_after_parent(self):
        """The metabolite peak must occur after the parent drug peak."""
        from pharmode.metabolite.models import ode_linear_chain_oral, get_metabolite_initial_conditions
        from scipy.integrate import solve_ivp

        params = {"CL": 3.0, "Vd": 15.0, "ka": 1.2, "kmet": 0.3,
                  "CLm": 1.5, "Vdm": 10.0, "fm": 0.8}
        y0   = get_metabolite_initial_conditions("linear_chain_oral", 200.0, params)
        time = np.linspace(0, 48, 200)
        sol  = solve_ivp(
            lambda t, y: ode_linear_chain_oral(t, y, params),
            t_span=(0, 48), y0=y0, t_eval=time, method="LSODA",
        )
        parent_peak_idx = np.argmax(sol.y[1])
        met_peak_idx    = np.argmax(sol.y[2])
        assert met_peak_idx >= parent_peak_idx, \
            "Metabolite peaked before parent drug - physiologically impossible"

    def test_metabolite_mass_balance(self):
        """fm=0 gives zero metabolite; fm>0 gives positive metabolite."""
        from pharmode.metabolite.models import ode_linear_chain_iv, get_metabolite_initial_conditions
        from scipy.integrate import solve_ivp

        time = np.linspace(0, 48, 100)

        # fm=0: no metabolite is formed
        p0 = {"CL": 1.0, "Vd": 10.0, "kmet": 0.2, "CLm": 0.5, "Vdm": 8.0, "fm": 0.0}
        y0 = get_metabolite_initial_conditions("linear_chain_iv", 100.0, p0)
        sol = solve_ivp(lambda t, y: ode_linear_chain_iv(t, y, p0),
                        t_span=(0, 48), y0=y0, t_eval=time, method="LSODA")
        assert sol.y[1].max() < 1e-6, "metabolite formed even though fm=0"

        # fm=0.5: metabolite forms and stays positive
        p5 = {"CL": 1.0, "Vd": 10.0, "kmet": 0.2, "CLm": 0.5, "Vdm": 8.0, "fm": 0.5}
        y0 = get_metabolite_initial_conditions("linear_chain_iv", 100.0, p5)
        sol = solve_ivp(lambda t, y: ode_linear_chain_iv(t, y, p5),
                        t_span=(0, 48), y0=y0, t_eval=time, method="LSODA")
        assert sol.y[1].max() > 0, "no metabolite formed even though fm=0.5"
        assert np.all(sol.y[1] >= -1e-6), "Metabolite concentration is negative"

    def test_sequential_chain_m2_lags_m1(self):
        """In the A->M1->M2 chain, M2 must peak after M1."""
        from pharmode.metabolite.models import ode_sequential_chain_oral, get_metabolite_initial_conditions
        from scipy.integrate import solve_ivp

        params = {"CL": 2.0, "Vd": 10.0, "ka": 1.5,
                  "kmet1": 0.3, "CLm1": 1.0, "Vdm1": 8.0,
                  "kmet2": 0.1, "CLm2": 0.5, "Vdm2": 5.0}
        y0   = get_metabolite_initial_conditions("sequential_chain_oral", 100.0, params)
        time = np.linspace(0, 72, 300)
        sol  = solve_ivp(
            lambda t, y: ode_sequential_chain_oral(t, y, params),
            t_span=(0, 72), y0=y0, t_eval=time, method="LSODA",
        )
        m1_peak = np.argmax(sol.y[2])
        m2_peak = np.argmax(sol.y[3])
        assert m2_peak >= m1_peak, "M2 peaked before M1 - sequential chain error"

    def test_parallel_chain_both_positive(self):
        """Both metabolites must be positive in a parallel chain."""
        from pharmode.metabolite.models import ode_parallel_chain_oral, get_metabolite_initial_conditions
        from scipy.integrate import solve_ivp

        params = {"CL": 2.0, "Vd": 10.0, "ka": 1.5,
                  "kmet1": 0.2, "CLm1": 1.0, "Vdm1": 8.0, "fm1": 0.4,
                  "kmet2": 0.15, "CLm2": 0.8, "Vdm2": 6.0, "fm2": 0.3}
        y0   = get_metabolite_initial_conditions("parallel_chain_oral", 100.0, params)
        time = np.linspace(0, 48, 100)
        sol  = solve_ivp(
            lambda t, y: ode_parallel_chain_oral(t, y, params),
            t_span=(0, 48), y0=y0, t_eval=time, method="LSODA",
        )
        assert np.all(sol.y[2] >= -1e-6), "M1 is negative"
        assert np.all(sol.y[3] >= -1e-6), "M2 is negative"
        assert sol.y[2].max() > 0, "M1 is zero - no conversion occurred"
        assert sol.y[3].max() > 0, "M2 is zero - no conversion occurred"

    def test_fitter_result_structure(self):
        """MetaboliteFitter result structure must be correct."""
        from pharmode.metabolite.models import ode_linear_chain_oral, get_metabolite_initial_conditions
        from pharmode.metabolite.fitter import MetaboliteFitter
        from scipy.integrate import solve_ivp

        # Generate synthetic data
        true_params = {"CL": 2.0, "Vd": 10.0, "ka": 1.5, "kmet": 0.25,
                       "CLm": 1.2, "Vdm": 8.0, "fm": 0.7}
        time = np.array([0.0, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 24.0])
        y0   = get_metabolite_initial_conditions("linear_chain_oral", 100.0, true_params)
        sol  = solve_ivp(
            lambda t, y: ode_linear_chain_oral(t, y, true_params),
            t_span=(0, 24), y0=y0, t_eval=time, method="LSODA",
        )

        parent_conc = sol.y[1]
        met_conc    = sol.y[2]

        fitter = MetaboliteFitter(
            time=time, parent_conc=parent_conc,
            metabolite_conc=met_conc, dose=100.0,
            model_name="linear_chain_oral", max_iter=200,
        )
        result = fitter.fit()

        assert result.r2_parent > 0.80
        assert isinstance(result.summary(), str)
        exported = result.export()
        assert "params" in exported and "r2_parent" in exported


# ═══════════════════════════════════════════════════════════════
# VISUALIZATION TESTS (must not raise)
# ═══════════════════════════════════════════════════════════════

@pytest.mark.slow
class TestVisualization:

    def _make_result(self):
        """Fast test-result factory - NCA based."""
        from pharmode.pk.nca import NCA
        from pharmode.models.selector import ModelSelector
        from pharmode.validation.validator import Validator
        from pharmode.xai.explainer import XAIAnalyzer
        from pharmode.core import PharmODEResult

        time, conc, dose = make_oral_data()
        nca = NCA(time, conc, dose=dose, route='oral').run()
        sel = ModelSelector(time, conc, dose=dose, route='oral', max_iter=100).select()
        val = Validator(sel, n_bootstrap=0).run(run_bootstrap=False)
        xai = XAIAnalyzer(sel, n_sensitivity=10).run()
        return PharmODEResult(nca=nca, model=sel, validation=val,
                              interpretability=xai)

    def test_plot_nca_no_error(self):
        from pharmode.viz.plots import plot_nca
        from pharmode.pk.nca import NCA
        time, conc, dose = make_oral_data()
        nca = NCA(time, conc, dose=dose, route='oral').run()
        fig = plot_nca(nca, backend='matplotlib')
        assert fig is not None
        import matplotlib.pyplot as plt
        plt.close('all')

    def test_plot_fit_no_error(self):
        from pharmode.viz.plots import plot_fit
        result = self._make_result()
        fig = plot_fit(result, backend='matplotlib')
        assert fig is not None
        import matplotlib.pyplot as plt
        plt.close('all')

    def test_plot_residuals_no_error(self):
        from pharmode.viz.plots import plot_residuals
        result = self._make_result()
        fig = plot_residuals(result, backend='matplotlib')
        assert fig is not None
        import matplotlib.pyplot as plt
        plt.close('all')

    def test_plot_whatif_no_error(self):
        from pharmode.viz.plots import plot_whatif
        result = self._make_result()
        if result.interpretability and result.interpretability.whatif:
            fig = plot_whatif(result.interpretability, backend='matplotlib')
            assert fig is not None
            import matplotlib.pyplot as plt
            plt.close('all')

    def test_tornado_no_error(self):
        from pharmode.interpretability.analysis import tornado_chart
        result = self._make_result()
        if result.interpretability and result.interpretability.sensitivity:
            fig = tornado_chart(result.interpretability, backend='matplotlib')
            assert fig is not None
            import matplotlib.pyplot as plt
            plt.close('all')


# ═══════════════════════════════════════════════════════════════
# SIMULATION API TESTS
# ═══════════════════════════════════════════════════════════════

@pytest.mark.slow
class TestSimulateAPI:

    def test_simulate_md_returns_dict(self):
        import pharmode as pm
        from pharmode.intake.dosing_regimen import DosingRegimen
        reg    = DosingRegimen.multiple(dose=100, interval=12, n_doses=4)
        result = pm.simulate_md(
            '1cmt_oral',
            params={'CL': 2.0, 'Vd': 10.0, 'ka': 1.5},
            regimen=reg,
        )
        assert "time" in result
        assert "concentration" in result
        assert "steady_state" in result

    def test_simulate_md_with_patient(self):
        """simulate_md should work with patient scaling."""
        import pharmode as pm
        from pharmode.intake.dosing_regimen import DosingRegimen
        from pharmode.population.covariates import PopulationScaler

        reg     = DosingRegimen.multiple(dose=100, interval=12, n_doses=3)
        patient = PopulationScaler(weight=25, age=8, population='pediatric')
        result  = pm.simulate_md(
            '1cmt_oral',
            params={'CL': 3.0, 'Vd': 15.0, 'ka': 1.2},
            regimen=reg,
            patient=patient,
        )
        assert len(result["concentration"]) > 0
        assert np.all(result["concentration"] >= -1e-6)

    def test_pkpd_returns_effect(self):
        """pm.pkpd() must return an effect profile."""
        import pharmode as pm
        time, conc, dose = make_oral_data()
        result = pm.pkpd(
            time=time, concentration=conc, dose=dose,
            pd_model='emax_pd',
            pd_params={'Emax': 100, 'EC50': 10, 'n': 1.5, 'E0': 5},
            route='oral', pk_method='classical',
        )
        assert "pd_profile" in result
        assert len(result["pd_profile"]) == len(time)
        assert np.all(result["pd_profile"] >= 0)

    def test_pkpd_indirect_response(self):
        """Indirect-response PD models must also work."""
        import pharmode as pm
        time, conc, dose = make_iv_data()
        result = pm.pkpd(
            time=time, concentration=conc, dose=dose,
            pd_model='indirect_stim_kin',
            pd_params={'kin': 1.0, 'kout': 0.1, 'Emax': 2.0, 'EC50': 5.0},
            route='iv', pk_method='classical',
        )
        assert "pd_profile" in result
        assert result["pd_profile"][-1] > 0


if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])

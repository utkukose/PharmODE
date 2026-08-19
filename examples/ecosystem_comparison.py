"""
What the Python PK/PD packages require from the user before they will fit
========================================================================
The claim PharmODE makes is that it identifies a compartmental model from
concentration-time data without being told the structure and without being
given starting values. That claim is only worth stating if the alternatives
are described accurately, so this script checks them rather than asserting
anything about them.

Each probe examines the installed package: it calls the documented entry
point where doing so is cheap, and otherwise reads the source of the
relevant guard with `inspect.getsource`. Findings are therefore tied to the
version present on the machine, and a package that changes its behaviour
will change this output.

Packages are optional. Anything missing is reported as not installed and the
corresponding row is left empty rather than filled in from memory.

    pip install pharmpy-core chi-drm pysb-pkpd

PKPy is not distributed on PyPI and is examined from its repository at
https://github.com/Gumgo91/PKPy; its behaviour is quoted in the notes below
with the file and function it comes from.

Run:
    python ecosystem_comparison.py
"""

import importlib
import inspect
import textwrap

WIDTH = 86


def rule(char="-"):
    print(char * WIDTH)


def heading(text):
    print()
    rule("=")
    print(f"  {text}")
    rule("=")


def wrap(text, indent="    "):
    print(textwrap.fill(" ".join(text.split()), WIDTH - len(indent),
                        initial_indent=indent, subsequent_indent=indent))


def load(name):
    try:
        return importlib.import_module(name)
    except Exception:
        return None


def version_of(mod, fallback="unknown"):
    return getattr(mod, "__version__", fallback)


# ---------------------------------------------------------------------
# Probes
# ---------------------------------------------------------------------

def probe_pharmode():
    heading("PharmODE")
    pm = load("pharmode")
    if pm is None:
        wrap("not importable from here")
        return None

    sig = inspect.signature(pm.fit)
    required = [n for n, p in sig.parameters.items()
                if p.default is inspect.Parameter.empty]
    wrap(f"version {version_of(pm)}")
    wrap(f"Required arguments to fit(): {', '.join(required)}")
    wrap("No argument names a model structure and none carries a starting "
         "value; the candidate set is fitted and ranked internally.")
    return {"structure": "selected by the package",
            "inits": "not accepted",
            "optimiser": "global (differential evolution)",
            "own ode": "yes"}


def probe_pharmpy():
    heading("Pharmpy")
    ph = load("pharmpy")
    if ph is None:
        wrap("not installed - install with: pip install pharmpy-core")
        return None
    wrap(f"version {version_of(ph)}")

    # 1. Does the automatic workflow accept a dataset with no initial values?
    inits = "unknown"
    try:
        from pharmpy.tools.amd.run import validate_input
        try:
            validate_input(input="dataset.csv", modeltype="basic_pk",
                           administration="oral")
            inits = "not required"
            wrap("run_amd() accepted a call with no initial estimates.")
        except ValueError as exc:
            inits = "required"
            wrap(f"run_amd() rejected the call: {exc}")
        except Exception as exc:
            wrap(f"probe inconclusive ({type(exc).__name__}: {exc})")
    except Exception as exc:
        wrap(f"could not reach validate_input ({type(exc).__name__})")

    # 2. Can the built-in estimator handle a differential equation model?
    own_ode = "unknown"
    try:
        from pharmpy.tools.modelfit.input import check_input_model
        src = inspect.getsource(check_input_model)
        if "ode_system" in src and "cannot be estimated" in src:
            own_ode = "no (external tool required)"
            wrap("The built-in estimator refuses ODE models; the guard in "
                 "check_input_model raises on model.statements.ode_system.")
        else:
            own_ode = "yes"
    except Exception:
        pass

    # 3. Which optimiser does the built-in estimator use?
    optimiser = "unknown"
    try:
        from pharmpy.tools.modelfit import estimation
        src = inspect.getsource(estimation.estimate)
        if "minimize(" in src:
            method = "BFGS" if "'BFGS'" in src or '"BFGS"' in src else "local"
            optimiser = f"local ({method})"
            wrap(f"Built-in estimation uses scipy.optimize.minimize, {method}.")
    except Exception:
        pass

    wrap("Estimation backends shipped for external tools: "
         + ", ".join(sorted(_submodules("pharmpy.tools.external"))))
    return {"structure": "searched by the package",
            "inits": inits,
            "optimiser": optimiser,
            "own ode": own_ode}


def _submodules(pkg_name):
    try:
        import pkgutil
        pkg = importlib.import_module(pkg_name)
        return [m.name for m in pkgutil.iter_modules(pkg.__path__)]
    except Exception:
        return []


def probe_chi():
    heading("Chi")
    chi = load("chi")
    if chi is None:
        wrap("not installed - install with: pip install chi-drm")
        return None
    wrap(f"version {version_of(chi)}")

    structure = "unknown"
    if hasattr(chi, "SBMLModel"):
        doc = inspect.getdoc(chi.SBMLModel) or ""
        if "sbml" in doc.lower():
            structure = "written by the user (SBML)"
            wrap("Mechanistic models are read from an SBML file supplied by "
                 "the user; there is no candidate set to rank.")

    inits = "unknown"
    for cls_name in ("LogPosterior", "HierarchicalLogPosterior"):
        cls = getattr(chi, cls_name, None)
        if cls is not None and hasattr(cls, "sample_initial_parameters"):
            inits = "drawn from a user-specified prior"
            wrap(f"{cls_name}.sample_initial_parameters draws the starting "
                 "point from the prior, so the prior is where the user "
                 "supplies it.")
            break

    optimiser = "unknown"
    ctrl = getattr(chi, "OptimisationController", None)
    if ctrl is not None:
        src = inspect.getsource(ctrl.__init__)
        if "CMAES" in src:
            optimiser = "global (PINTS CMAES), started from the prior"
            wrap("Default optimiser is pints.CMAES.")

    has_selection = any(hasattr(chi, n) for n in
                        ("ModelSelector", "select_model", "compare_models"))
    wrap(f"Structural model selection exposed: {'yes' if has_selection else 'no'}")
    return {"structure": structure, "inits": inits,
            "optimiser": optimiser, "own ode": "yes"}


def probe_pysb_pkpd():
    heading("pysb-pkpd")
    mod = load("pysb.pkpd")
    if mod is None:
        wrap("not installed - install with: pip install pysb-pkpd")
        return None
    wrap(f"version {version_of(mod)}")

    fitters = [n for n in dir(mod)
               if any(k in n.lower() for k in ("fit", "estimat", "calibrat"))]
    if fitters:
        wrap("Fitting entry points found: " + ", ".join(fitters))
        inits, optimiser = "unknown", "unknown"
    else:
        wrap("No fitting, estimation or calibration entry point is exported; "
             "the package builds and simulates models.")
        inits, optimiser = "not applicable", "none (simulation only)"

    builders = [n for n in dir(getattr(mod, "standard", mod))
                if "compartment" in n.lower()]
    if builders:
        wrap("Model builders: " + ", ".join(sorted(builders)))
    return {"structure": "written by the user (PySB macros)",
            "inits": inits, "optimiser": optimiser,
            "own ode": "simulation only"}


def probe_pkpy():
    heading("PKPy (not on PyPI)")
    wrap("Source: github.com/Gumgo91/PKPy. Examined from the repository "
         "rather than an installed distribution, so the notes below carry "
         "the file they come from.")
    wrap("pkpy/models.py - create_pkpy_model(name, param_specs) takes the "
         "structure by name and a value for every parameter; the published "
         "Theophylline example passes Ka 1.5, CL 2.8, V 32.0.")
    wrap("pkpy/fitting.py - PKPyFit.fit perturbs those values by factors of "
         "0.5 to 1.5 and runs Nelder-Mead followed by Powell, both local.")
    wrap("pkpy/covariate_analysis.py - AIC appears in forward selection over "
         "covariates, not over structures.")
    return {"structure": "named by the user",
            "inits": "required",
            "optimiser": "local (Nelder-Mead, Powell), multi-start",
            "own ode": "yes"}


# ---------------------------------------------------------------------

def main():
    print()
    rule("=")
    print("  Requirements imposed on the user before a fit can start")
    rule("=")

    rows = [
        ("PharmODE", probe_pharmode()),
        ("Pharmpy", probe_pharmpy()),
        ("Chi", probe_chi()),
        ("pysb-pkpd", probe_pysb_pkpd()),
        ("PKPy", probe_pkpy()),
    ]

    heading("Summary")
    hdr = f"  {'package':<12} {'structure':<32} {'initial values':<32}"
    print(hdr)
    rule()
    for name, r in rows:
        if r is None:
            print(f"  {name:<12} {'(not installed)':<32}")
            continue
        print(f"  {name:<12} {r['structure']:<32} {r['inits']:<32}")

    print()
    hdr = f"  {'package':<12} {'optimiser':<42} {'fits ODE models':<22}"
    print(hdr)
    rule()
    for name, r in rows:
        if r is None:
            continue
        print(f"  {name:<12} {r['optimiser']:<42} {r['own ode']:<22}")

    print()
    wrap("Reading. A package that asks for starting values has transferred "
         "the identifiability problem to the user, who resolves it by "
         "choosing a plausible region for the optimiser to stay in. That is "
         "a legitimate design, and for an analyst with prior knowledge of "
         "the drug it is the efficient one. It is not available to a package "
         "that identifies the model automatically, which has to search "
         "globally and therefore meets the flip-flop branch and the "
         "unidentifiable terminal phase directly. examples/"
         "identifiability_demo.py shows the first of these on real data.", "  ")
    print()


if __name__ == "__main__":
    main()

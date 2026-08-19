"""
PharmODE Interpretability / Explainability Module
======================================================
Deepens sensitivity analysis results visually and numerically.

Functions:
    tornado_chart(xai_result)       - Parameter impact ranking
    partial_dependence(sel, param)  - Single-parameter dependence curve
    sobol_indices(sel)              — Global sensitivity (Sobol S1, ST)
    correlation_heatmap(sel)        - Parameter correlation matrix
    posterior_density(bayes_result) - Bayesian parameter distributions
    interpretability_report(result) — All plots in one call
"""

import numpy as np
from pharmode._compat import trapezoid
import warnings
from typing import Optional, List, Dict, Tuple

try:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False

try:
    import matplotlib.pyplot as plt
    MPL_AVAILABLE = True
except ImportError:
    MPL_AVAILABLE = False

from scipy.integrate import solve_ivp
from pharmode.models.compartmental import (
    ODE_REGISTRY,
    get_initial_conditions,
    get_plasma_concentration_index,
)

COLORS = {
    "positive": "#2980B9",
    "negative": "#E74C3C",
    "neutral":  "#95A5A6",
    "sobol_s1": "#27AE60",
    "sobol_st": "#F39C12",
    "heatmap":  "RdBu_r",
}


def _solve_for_auc(model_name, params, dose, time):
    """AUC calculation for ODE solve."""
    try:
        y0      = get_initial_conditions(model_name, dose, params)
        ode_fn  = ODE_REGISTRY[model_name]
        p_idx   = get_plasma_concentration_index(model_name)
        sol = solve_ivp(
            fun=lambda t, y: ode_fn(t, y, params),
            t_span=(time[0], time[-1]),
            y0=y0, t_eval=time,
            method="LSODA", rtol=1e-5, atol=1e-8,
        )
        if sol.success:
            c = np.clip(sol.y[p_idx], 0, None)
            return float(trapezoid(c, time)), float(c.max())
        return None, None
    except Exception:
        return None, None


# ═══════════════════════════════════════════════════════════════
# 1. TORNADO CHART
# ═══════════════════════════════════════════════════════════════

def tornado_chart(xai_result, backend: str = "plotly", metric: str = "AUC"):
    """
    Parameter sensitivity ranking as a horizontal (tornado) bar chart.
    For each parameter: ±10% perturbation → AUC/Cmax % change.

    Parameters
    ----------
    xai_result : XAIAnalyzer.run() output
    metric     : 'AUC' or 'Cmax'
    """
    sensitivity = xai_result.sensitivity
    if not sensitivity:
        raise ValueError("Sensitivity data is empty.")

    params  = list(sensitivity.keys())
    scores  = [sensitivity[p] for p in params]

    # Sort high to low
    sorted_pairs = sorted(zip(scores, params), reverse=True)
    scores_s, params_s = zip(*sorted_pairs)
    scores_s = list(scores_s)
    params_s = list(params_s)

    if backend == "plotly":
        colors = [COLORS["positive"] if s > np.mean(scores_s) else COLORS["neutral"]
                  for s in scores_s]

        fig = go.Figure(go.Bar(
            x=scores_s,
            y=params_s,
            orientation='h',
            marker_color=colors,
            text=[f"{s:.2f}%" for s in scores_s],
            textposition='outside',
        ))

        fig.update_layout(
            title=f"PharmODE — Parameter Impact Ranking ({metric})",
            xaxis_title=f"{metric} Change (%)",
            yaxis_title="Parameter",
            template="plotly_white",
            yaxis=dict(autorange='reversed'),
            width=650, height=max(300, len(params_s) * 55 + 100),
        )
        return fig

    else:
        colors = [COLORS["positive"] if s > np.mean(scores_s) else COLORS["neutral"]
                  for s in scores_s]
        fig, ax = plt.subplots(figsize=(8, max(3, len(params_s) * 0.6 + 1.5)))
        bars = ax.barh(params_s[::-1], scores_s[::-1], color=colors[::-1])
        for bar, score in zip(bars, scores_s[::-1]):
            ax.text(score + 0.1, bar.get_y() + bar.get_height()/2,
                    f"{score:.2f}%", va='center', fontsize=9)
        ax.set_xlabel(f"{metric} Change (%)"); ax.set_title(
            f"PharmODE — Parameter Impact Ranking ({metric})")
        ax.grid(True, axis='x', alpha=0.3)
        plt.tight_layout()
        return fig


# ═══════════════════════════════════════════════════════════════
# 2. PARTIAL DEPENDENCE PLOT
# ═══════════════════════════════════════════════════════════════

def partial_dependence(
    selection_result,
    param: str,
    n_points: int = 30,
    range_factor: Tuple[float, float] = (0.2, 5.0),
    backend: str = "plotly",
):
    """
    How do AUC and Cmax change as a single parameter varies?
    All other parameters are held constant.

    Parameters
    ----------
    selection_result : ModelSelector.select() output or BayesResult
    param            : Name of the parameter to inspect (e.g. 'CL')
    n_points         : Number of scan points
    range_factor     : (lower_factor, upper_factor) - scanned as baseline x factor
    """
    model_name = selection_result.model_name
    params     = selection_result.params.copy()
    time       = selection_result.time
    dose       = selection_result.dose

    if param not in params:
        raise ValueError(f"'{param}' is not in this model. Available: {list(params.keys())}")

    base_val  = params[param]
    lo, hi    = base_val * range_factor[0], base_val * range_factor[1]
    param_range = np.linspace(lo, hi, n_points)

    aucs, cmaxs = [], []
    for val in param_range:
        p_mod = params.copy()
        p_mod[param] = val
        auc, cmax = _solve_for_auc(model_name, p_mod, dose, time)
        aucs.append(auc if auc else np.nan)
        cmaxs.append(cmax if cmax else np.nan)

    aucs   = np.array(aucs)
    cmaxs  = np.array(cmaxs)

    if backend == "plotly":
        fig = make_subplots(rows=1, cols=2,
                            subplot_titles=(f"AUC vs {param}", f"Cmax vs {param}"))

        for col, (y, label) in enumerate([(aucs, "AUC"), (cmaxs, "Cmax")], 1):
            fig.add_trace(go.Scatter(
                x=param_range, y=y,
                mode='lines', line=dict(width=2.5,
                    color="#2980B9" if col == 1 else "#E74C3C"),
                name=label,
            ), row=1, col=col)
            # Baseline marker
            fig.add_vline(x=base_val, line_dash="dash", line_color="gray",
                          annotation_text=f"Baseline\n{base_val:.3f}",
                          row=1, col=col)

        fig.update_layout(
            title=f"PharmODE — Partial Dependence: {param}",
            template="plotly_white",
            width=820, height=400,
            showlegend=False,
        )
        fig.update_xaxes(title_text=param)
        return fig

    else:
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))
        for ax, y, label, color in [
            (ax1, aucs,  "AUC",  "#2980B9"),
            (ax2, cmaxs, "Cmax", "#E74C3C"),
        ]:
            ax.plot(param_range, y, color=color, lw=2.5)
            ax.axvline(base_val, color='gray', ls='--', lw=1.5)
            ax.set_xlabel(param); ax.set_ylabel(label)
            ax.set_title(f"{label} vs {param}"); ax.grid(True, alpha=0.3)
        plt.suptitle(f"PharmODE — Partial Dependence: {param}", y=1.02)
        plt.tight_layout()
        return fig


# ═══════════════════════════════════════════════════════════════
# 3. SOBOL INDICES
# ═══════════════════════════════════════════════════════════════

def sobol_indices(
    selection_result,
    n_samples: int = 512,
    backend: str = "plotly",
):
    """
    Sobol global sensitivity indices.
    Computes S1 (first-order) and ST (total-effect) indices.

    S1: How much does the parameter explain on its own?
    ST: Total effect including interactions.
    ST - S1 > 0 indicates parameter interactions.
    """
    model_name = selection_result.model_name
    params     = selection_result.params
    time       = selection_result.time
    dose       = selection_result.dose
    param_names = list(params.keys())
    k           = len(param_names)

    base_vals = np.array([params[p] for p in param_names])

    # Saltelli sampling matrix (simplified version)
    np.random.seed(42)

    # A and B matrices (Sobol — two independent samples)
    def sample_matrix(n, k, base_vals, spread=0.5):
        """Log-uniform sampling: base * [1-spread, 1+spread]"""
        lo = base_vals * (1 - spread)
        hi = base_vals * (1 + spread)
        mat = np.zeros((n, k))
        for j in range(k):
            mat[:, j] = np.random.uniform(lo[j], hi[j], n)
        return mat

    A = sample_matrix(n_samples, k, base_vals)
    B = sample_matrix(n_samples, k, base_vals)

    def eval_auc(mat):
        aucs = np.zeros(mat.shape[0])
        for i, row in enumerate(mat):
            p = {name: val for name, val in zip(param_names, row)}
            auc, _ = _solve_for_auc(model_name, p, dose, time)
            aucs[i] = auc if auc else 0.0
        return aucs

    Ya = eval_auc(A)
    Yb = eval_auc(B)

    # Variance estimate
    Var_Y = np.var(np.concatenate([Ya, Yb]))
    if Var_Y < 1e-10:
        warnings.warn("Output variance is very small — Sobol indices are unreliable.")

    S1_list = []
    ST_list = []

    for j in range(k):
        # AB_j: column j taken from B, the remaining columns from A
        AB_j = A.copy()
        AB_j[:, j] = B[:, j]
        Yab_j = eval_auc(AB_j)

        # Jansen estimator
        s1 = max(0.0, float((Var_Y - 0.5 * np.mean((Yb - Yab_j)**2)) / (Var_Y + 1e-10)))
        st = max(0.0, float(0.5 * np.mean((Ya - Yab_j)**2) / (Var_Y + 1e-10)))
        S1_list.append(s1)
        ST_list.append(st)

    if backend == "plotly":
        fig = go.Figure()
        fig.add_trace(go.Bar(
            x=param_names, y=S1_list,
            name='S1 (first order)',
            marker_color=COLORS["sobol_s1"],
        ))
        fig.add_trace(go.Bar(
            x=param_names, y=ST_list,
            name='ST (total effect)',
            marker_color=COLORS["sobol_st"],
            opacity=0.7,
        ))
        fig.update_layout(
            title="PharmODE — Sobol Global Sensitivity Indices",
            xaxis_title="Parameter",
            yaxis_title="Sobol Index",
            yaxis_range=[0, min(1.0, max(ST_list)*1.2 + 0.05)],
            template="plotly_white",
            barmode='group',
            width=700, height=420,
        )
        return fig, {"S1": dict(zip(param_names, S1_list)),
                     "ST": dict(zip(param_names, ST_list))}

    else:
        x = np.arange(k)
        w = 0.35
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.bar(x - w/2, S1_list, w, label='S1 (first order)',
               color=COLORS["sobol_s1"])
        ax.bar(x + w/2, ST_list, w, label='ST (total effect)',
               color=COLORS["sobol_st"], alpha=0.7)
        ax.set_xticks(x); ax.set_xticklabels(param_names)
        ax.set_ylabel("Sobol Index"); ax.set_ylim(0, 1)
        ax.set_title("PharmODE — Sobol Global Sensitivity Indices")
        ax.legend(); ax.grid(True, axis='y', alpha=0.3)
        plt.tight_layout()
        return fig, {"S1": dict(zip(param_names, S1_list)),
                     "ST": dict(zip(param_names, ST_list))}


# ═══════════════════════════════════════════════════════════════
# 4. Correlation heatmap
# ═══════════════════════════════════════════════════════════════

def correlation_heatmap(selection_result, backend: str = "plotly"):
    """
    Parameter + AUC correlation heatmap via Monte Carlo sampling.
    """
    from pharmode.xai.explainer import XAIAnalyzer

    xai = XAIAnalyzer(selection_result)
    corr_matrix, names = xai.parameter_correlation(n_samples=300)

    if corr_matrix is None:
        raise ValueError("Correlation matrix could not be computed.")

    if backend == "plotly":
        fig = go.Figure(go.Heatmap(
            z=corr_matrix,
            x=names, y=names,
            colorscale='RdBu',
            zmin=-1, zmax=1,
            text=np.round(corr_matrix, 2),
            texttemplate="%{text}",
            colorbar=dict(title="Correlation"),
        ))
        fig.update_layout(
            title="PharmODE — Parameter Correlation Matrix",
            template="plotly_white",
            width=550, height=500,
        )
        return fig

    else:
        fig, ax = plt.subplots(figsize=(7, 6))
        im = ax.imshow(corr_matrix, cmap='RdBu', vmin=-1, vmax=1)
        ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=45, ha='right')
        ax.set_yticks(range(len(names))); ax.set_yticklabels(names)
        for i in range(len(names)):
            for j in range(len(names)):
                ax.text(j, i, f"{corr_matrix[i,j]:.2f}", ha='center', va='center',
                        fontsize=8, color='black' if abs(corr_matrix[i,j]) < 0.7 else 'white')
        plt.colorbar(im, ax=ax, label="Correlation")
        ax.set_title("PharmODE — Parameter Correlation Matrix")
        plt.tight_layout()
        return fig


# ═══════════════════════════════════════════════════════════════
# 5. POSTERIOR DENSITY (BAYESIAN)
# ═══════════════════════════════════════════════════════════════

def posterior_density(bayes_result, backend: str = "plotly"):
    """
    Shows the posterior distribution of each parameter from Bayesian engine results.
    """
    if not hasattr(bayes_result, 'trace') or bayes_result.trace is None:
        raise ValueError("This function works only with Bayesian engine results.")

    from scipy.stats import gaussian_kde

    trace      = bayes_result.trace
    param_names = list(bayes_result.params_mean.keys())
    n_params    = len(param_names)

    if backend == "plotly":
        fig = make_subplots(
            rows=1, cols=n_params,
            subplot_titles=param_names,
        )
        for i, param in enumerate(param_names, 1):
            samples = np.exp(trace.posterior[f"log_{param}"].values.flatten())
            x_range = np.linspace(samples.min(), samples.max(), 200)
            kde     = gaussian_kde(samples)

            # KDE curve
            fig.add_trace(go.Scatter(
                x=x_range, y=kde(x_range),
                fill='tozeroy', mode='lines',
                fillcolor='rgba(39,174,96,0.2)',
                line=dict(color='#27AE60', width=2),
                showlegend=False,
            ), row=1, col=i)

            # Mean ve CI
            mean = bayes_result.params_mean[param]
            ci   = bayes_result.params_ci.get(param, (mean, mean))
            fig.add_vline(x=mean, line_dash="dash", line_color="black",
                          line_width=1.5, row=1, col=i)
            fig.add_vrect(
                x0=ci[0], x1=ci[1],
                fillcolor="rgba(39,174,96,0.1)",
                line_width=0,
                row=1, col=i,
            )

        fig.update_layout(
            title="PharmODE — Bayesian Posterior Distributions",
            template="plotly_white",
            width=min(250*n_params + 100, 1200),
            height=380,
        )
        return fig

    else:
        from scipy.stats import gaussian_kde
        fig, axes = plt.subplots(1, n_params, figsize=(4*n_params, 4))
        if n_params == 1:
            axes = [axes]
        for ax, param in zip(axes, param_names):
            samples = np.exp(trace.posterior[f"log_{param}"].values.flatten())
            x_range = np.linspace(samples.min(), samples.max(), 200)
            kde     = gaussian_kde(samples)
            ax.fill_between(x_range, kde(x_range), alpha=0.3, color='#27AE60')
            ax.plot(x_range, kde(x_range), color='#27AE60', lw=2)
            mean = bayes_result.params_mean[param]
            ci   = bayes_result.params_ci.get(param, (mean, mean))
            ax.axvline(mean, color='black', ls='--', lw=1.5)
            ax.axvspan(ci[0], ci[1], alpha=0.1, color='green')
            ax.set_xlabel(param); ax.set_ylabel("Density")
            ax.set_title(param); ax.grid(True, alpha=0.3)
        plt.suptitle("PharmODE — Bayesian Posterior Distributions", y=1.02)
        plt.tight_layout()
        return fig


# ═══════════════════════════════════════════════════════════════
# 6. Full report
# ═══════════════════════════════════════════════════════════════

def interpretability_report(result, backend: str = "plotly") -> dict:
    """
    Generates all interpretability plots in one call.

    Returns
    -------
    dict: figure name -> figure
    """
    figs = {}

    sel = result.model
    if hasattr(sel, 'best') and sel.best:
        sel = sel.best

    # 1. Tornado
    if result.interpretability and result.interpretability.sensitivity:
        figs["tornado"] = tornado_chart(result.interpretability, backend=backend)

    # 2. Partial dependence for the most influential parameter
    if result.interpretability and result.interpretability.sensitivity:
        top_param = max(result.interpretability.sensitivity,
                        key=result.interpretability.sensitivity.get)
        try:
            figs["partial_dependence"] = partial_dependence(
                sel, top_param, backend=backend
            )
        except Exception as e:
            warnings.warn(f"PDP skipped: {e}")

    # 3. Sobol
    try:
        sobol_fig, sobol_vals = sobol_indices(sel, n_samples=256, backend=backend)
        figs["sobol"]       = sobol_fig
        figs["sobol_values"] = sobol_vals
    except Exception as e:
        warnings.warn(f"Sobol skipped: {e}")

    # 4. Correlation
    try:
        figs["correlation"] = correlation_heatmap(sel, backend=backend)
    except Exception as e:
        warnings.warn(f"Correlation heatmap skipped: {e}")

    # 5. Posterior density (Bayesian only)
    model = result.model
    bayes = getattr(model, 'bayesian', model if hasattr(model, 'trace') else None)
    if bayes and hasattr(bayes, 'trace') and bayes.trace is not None:
        try:
            figs["posterior"] = posterior_density(bayes, backend=backend)
        except Exception as e:
            warnings.warn(f"Posterior density skipped: {e}")

    return figs

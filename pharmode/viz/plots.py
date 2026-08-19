"""
PharmODE Visualization Module
================================
Matplotlib (static/publication quality) + Plotly (interactive/Jupyter) support.

Functions:
    plot_fit(result)              — Fit curve + confidence band
    plot_residuals(result)        — Residual analysis (2 panel)
    plot_nca(nca_result)          — NCA summary plot
    plot_comparison(result)       — Multi-engine comparison
    plot_whatif(xai_result)       — What-if simulation plot
    plot_all(result)              — All plots in one call

backend parameter: 'matplotlib' or 'plotly'
"""

import numpy as np
import warnings
from typing import Optional

# Lazy imports
try:
    import matplotlib.pyplot as plt
    import matplotlib.gridspec as gridspec
    MPL_AVAILABLE = True
except ImportError:
    MPL_AVAILABLE = False

try:
    import plotly.graph_objects as go
    import plotly.subplots as sp
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False


# ─────────────────────────────────────────────────────────────
# Colour palette (consistent across both backends)
# ─────────────────────────────────────────────────────────────
COLORS = {
    "observed":   "#2C3E50",
    "classical":  "#2980B9",
    "bayesian":   "#27AE60",
    "neural":     "#E74C3C",
    "ci_band":    "rgba(41, 128, 185, 0.15)",
    "residual":   "#8E44AD",
    "nca":        "#F39C12",
    "grid":       "#ECF0F1",
}


def _check_backend(backend: str):
    if backend == "matplotlib" and not MPL_AVAILABLE:
        raise ImportError("matplotlib is required: pip install pharmode[plot]")
    if backend == "plotly" and not PLOTLY_AVAILABLE:
        raise ImportError("plotly is required: pip install pharmode[plot]")


# ═══════════════════════════════════════════════════════════════
# 1. FIT PLOT
# ═══════════════════════════════════════════════════════════════

def plot_fit(result, backend: str = "plotly", title: Optional[str] = None):
    """
    Observed concentration vs model prediction.
    The 95% posterior band is also shown for Bayesian results.

    Parameters
    ----------
    result  : pm.fit() output (PharmODEResult)
    backend : 'plotly' or 'matplotlib'
    title   : Figure title (None -> automatic)
    """
    _check_backend(backend)

    time     = result.nca.time
    observed = result.nca.conc
    model    = result.model

    # Prediction and model name for the selected engine
    if hasattr(model, 'best') and model.best is not None:
        # method='all' → ComparisonResult
        pred       = model.best.predicted
        model_name = model.best.model_name
        has_ci     = hasattr(model.bayesian, 'predicted_ci') and model.bayesian is not None
        ci_lo      = model.bayesian.predicted_ci[0] if has_ci else None
        ci_hi      = model.bayesian.predicted_ci[1] if has_ci else None
    elif hasattr(model, 'predicted_ci'):
        # BayesResult
        pred       = model.predicted_mean
        model_name = model.model_name
        ci_lo, ci_hi = model.predicted_ci
        has_ci = True
    else:
        pred       = model.predicted
        model_name = model.model_name
        has_ci     = False
        ci_lo = ci_hi = None

    auto_title = title or f"PharmODE — Fit: {model_name}"

    if backend == "plotly":
        fig = go.Figure()

        # CI band
        if has_ci and ci_lo is not None:
            fig.add_trace(go.Scatter(
                x=np.concatenate([time, time[::-1]]),
                y=np.concatenate([ci_hi, ci_lo[::-1]]),
                fill='toself',
                fillcolor=COLORS["ci_band"],
                line=dict(color='rgba(0,0,0,0)'),
                name='95% Posterior Band',
                hoverinfo='skip',
            ))

        # Prediction
        fig.add_trace(go.Scatter(
            x=time, y=pred,
            mode='lines',
            line=dict(color=COLORS["classical"], width=2.5),
            name=f'Prediction ({model_name})',
        ))

        # Observed
        fig.add_trace(go.Scatter(
            x=time, y=observed,
            mode='markers',
            marker=dict(color=COLORS["observed"], size=9, symbol='circle',
                        line=dict(color='white', width=1.5)),
            name='Observed',
        ))

        fig.update_layout(
            title=dict(text=auto_title, font=dict(size=16)),
            xaxis_title="Time (h)",
            yaxis_title="Concentration",
            template="plotly_white",
            legend=dict(x=0.75, y=0.95),
            hovermode="x unified",
            width=750, height=430,
        )
        return fig

    else:  # matplotlib
        fig, ax = plt.subplots(figsize=(9, 5))
        if has_ci and ci_lo is not None:
            ax.fill_between(time, ci_lo, ci_hi, alpha=0.2,
                            color=COLORS["classical"], label='95% CI')
        ax.plot(time, pred, color=COLORS["classical"], lw=2.5,
                label=f'Prediction ({model_name})')
        ax.scatter(time, observed, color=COLORS["observed"], s=60, zorder=5,
                   edgecolors='white', linewidth=1.5, label='Observed')
        ax.set_xlabel("Time (h)", fontsize=12)
        ax.set_ylabel("Concentration", fontsize=12)
        ax.set_title(auto_title, fontsize=14)
        ax.legend(fontsize=10)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        return fig


# ═══════════════════════════════════════════════════════════════
# 2. RESIDUAL PLOT
# ═══════════════════════════════════════════════════════════════

def plot_residuals(result, backend: str = "plotly"):
    """
    Two-panel residual analysis:
      Left  — Residual vs. Time (systematic bias detection)
      Right — Residual histogram (normality check)
    """
    _check_backend(backend)

    time     = result.nca.time
    observed = result.nca.conc
    model    = result.model

    if hasattr(model, 'best') and model.best is not None:
        pred = model.best.predicted
    elif hasattr(model, 'predicted_mean'):
        pred = model.predicted_mean
    else:
        pred = model.predicted

    residuals = observed - pred
    res_std   = np.std(residuals)

    if backend == "plotly":
        fig = make_subplots(
            rows=1, cols=2,
            subplot_titles=("Residual vs. Time", "Residual Distribution"),
            horizontal_spacing=0.12,
        )

        # Sol: residual vs time
        fig.add_trace(go.Scatter(
            x=time, y=residuals,
            mode='markers+lines',
            marker=dict(color=COLORS["residual"], size=8),
            line=dict(color=COLORS["residual"], width=1, dash='dot'),
            name='Residual',
        ), row=1, col=1)

        # Zero line
        fig.add_hline(y=0, line_dash="dash", line_color="gray",
                      line_width=1.5, row=1, col=1)

        # ±2σ bands
        fig.add_hline(y=2*res_std,  line_dash="dot", line_color="orange",
                      line_width=1, annotation_text="+2σ", row=1, col=1)
        fig.add_hline(y=-2*res_std, line_dash="dot", line_color="orange",
                      line_width=1, annotation_text="-2σ", row=1, col=1)

        # Right: histogram
        fig.add_trace(go.Histogram(
            x=residuals, nbinsx=10,
            marker_color=COLORS["residual"],
            opacity=0.7,
            name='Distribution',
            showlegend=False,
        ), row=1, col=2)

        # Normal curve overlay
        x_norm = np.linspace(residuals.min(), residuals.max(), 100)
        from scipy.stats import norm
        y_norm = norm.pdf(x_norm, np.mean(residuals), res_std)
        y_norm_scaled = y_norm * len(residuals) * (residuals.max() - residuals.min()) / 10
        fig.add_trace(go.Scatter(
            x=x_norm, y=y_norm_scaled,
            mode='lines',
            line=dict(color='black', width=2, dash='dash'),
            name='Normal',
            showlegend=False,
        ), row=1, col=2)

        fig.update_xaxes(title_text="Time (h)", row=1, col=1)
        fig.update_yaxes(title_text="Residual", row=1, col=1)
        fig.update_xaxes(title_text="Residual", row=1, col=2)
        fig.update_yaxes(title_text="Frequency", row=1, col=2)

        fig.update_layout(
            title="PharmODE - Residual Analysis",
            template="plotly_white",
            width=850, height=400,
        )
        return fig

    else:
        from scipy.stats import norm
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

        ax1.scatter(time, residuals, color=COLORS["residual"], s=60, zorder=5)
        ax1.plot(time, residuals, color=COLORS["residual"], lw=1, ls='--', alpha=0.5)
        ax1.axhline(0, color='gray', lw=1.5, ls='--')
        ax1.axhline(2*res_std,  color='orange', lw=1, ls=':')
        ax1.axhline(-2*res_std, color='orange', lw=1, ls=':')
        ax1.set_xlabel("Time (h)"); ax1.set_ylabel("Residual")
        ax1.set_title("Residual vs. Time"); ax1.grid(True, alpha=0.3)

        ax2.hist(residuals, bins=10, color=COLORS["residual"], alpha=0.7, density=True)
        x_norm = np.linspace(residuals.min(), residuals.max(), 100)
        ax2.plot(x_norm, norm.pdf(x_norm, np.mean(residuals), res_std),
                 'k--', lw=2, label='Normal')
        ax2.set_xlabel("Residual"); ax2.set_ylabel("Density")
        ax2.set_title("Residual Distribution"); ax2.legend(); ax2.grid(True, alpha=0.3)

        plt.suptitle("PharmODE - Residual Analysis", fontsize=13, y=1.02)
        plt.tight_layout()
        return fig


# ═══════════════════════════════════════════════════════════════
# 3. NCA SUMMARY PLOT
# ═══════════════════════════════════════════════════════════════

def plot_nca(nca_result, backend: str = "plotly"):
    """
    NCA summary: on the concentration-time curve,
    Cmax, Tmax, AUC area, and t½ are marked.
    """
    _check_backend(backend)

    time = nca_result.time
    conc = nca_result.conc
    p    = nca_result.params

    if backend == "plotly":
        fig = go.Figure()

        # AUC area
        fig.add_trace(go.Scatter(
            x=time, y=conc,
            fill='tozeroy',
            fillcolor='rgba(243,156,18,0.15)',
            line=dict(color=COLORS["nca"], width=2.5),
            mode='lines',
            name='Concentration',
        ))

        # Observed points
        fig.add_trace(go.Scatter(
            x=time, y=conc,
            mode='markers',
            marker=dict(color=COLORS["observed"], size=8,
                        line=dict(color='white', width=1.5)),
            name='Observed',
        ))

        # Cmax marker
        if p.get("Cmax") and p.get("Tmax"):
            fig.add_annotation(
                x=p["Tmax"], y=p["Cmax"],
                text=f"Cmax={p['Cmax']:.1f}",
                showarrow=True, arrowhead=2,
                arrowcolor=COLORS["nca"], font=dict(color=COLORS["nca"]),
                ay=-35,
            )

        # t½ marker
        if p.get("t_half"):
            fig.add_vline(
                x=p["t_half"],
                line_dash="dot", line_color="gray", line_width=1.5,
                annotation_text=f"t½={p['t_half']:.1f}h",
            )

        ann_text = (
            f"AUC_last = {p.get('AUClast', 0):.1f}<br>"
            f"AUC_inf  = {p.get('AUCinf', 0):.1f}<br>"
            f"MRT      = {p.get('MRT', 0):.2f} h"
        )
        fig.add_annotation(
            x=0.98, y=0.95, xref="paper", yref="paper",
            text=ann_text, showarrow=False,
            bgcolor="white", bordercolor="lightgray", borderwidth=1,
            font=dict(size=11), align="left",
        )

        fig.update_layout(
            title="PharmODE — NCA Summary",
            xaxis_title="Time (h)",
            yaxis_title="Concentration",
            template="plotly_white",
            width=750, height=430,
        )
        return fig

    else:
        fig, ax = plt.subplots(figsize=(9, 5))
        ax.fill_between(time, conc, alpha=0.15, color=COLORS["nca"])
        ax.plot(time, conc, color=COLORS["nca"], lw=2.5)
        ax.scatter(time, conc, color=COLORS["observed"], s=60, zorder=5,
                   edgecolors='white', lw=1.5)
        if p.get("Cmax") and p.get("Tmax"):
            ax.annotate(f"Cmax={p['Cmax']:.1f}", xy=(p["Tmax"], p["Cmax"]),
                        xytext=(p["Tmax"]+1, p["Cmax"]*0.95),
                        arrowprops=dict(arrowstyle='->', color='orange'),
                        color='orange', fontsize=10)
        if p.get("t_half"):
            ax.axvline(p["t_half"], color='gray', ls=':', lw=1.5)
            ax.text(p["t_half"]+0.2, ax.get_ylim()[1]*0.9,
                    f"t½={p['t_half']:.1f}h", color='gray', fontsize=9)
        ax.set_xlabel("Time (h)"); ax.set_ylabel("Concentration")
        ax.set_title("PharmODE — NCA Summary"); ax.grid(True, alpha=0.3)
        plt.tight_layout()
        return fig


# ═══════════════════════════════════════════════════════════════
# 4. MULTIPLE MOTOR COMPARISON
# ═══════════════════════════════════════════════════════════════

def plot_comparison(result, backend: str = "plotly"):
    """
    Compares fit curves from the three engines when method='all'.
    """
    _check_backend(backend)

    model = result.model
    time  = result.nca.time
    obs   = result.nca.conc

    if not hasattr(model, 'classical'):
        warnings.warn("plot_comparison works only with method='all' results.")
        return plot_fit(result, backend=backend)

    engine_map = {
        "Classical":      (model.classical,  COLORS["classical"]),
        "Bayesian":    (model.bayesian,   COLORS["bayesian"]),
        "Neural ODE":  (model.neural,     COLORS["neural"]),
    }

    if backend == "plotly":
        fig = go.Figure()

        # Observed
        fig.add_trace(go.Scatter(
            x=time, y=obs,
            mode='markers',
            marker=dict(color=COLORS["observed"], size=9,
                        line=dict(color='white', width=1.5)),
            name='Observed',
        ))

        for label, (engine_result, color) in engine_map.items():
            if engine_result is None:
                continue
            pred = getattr(engine_result, 'predicted_mean', None) or engine_result.predicted
            r2   = engine_result.r2
            fig.add_trace(go.Scatter(
                x=time, y=pred,
                mode='lines',
                line=dict(color=color, width=2.5),
                name=f'{label} (R²={r2:.3f})',
            ))

        # Best-engine highlight
        if model.best_engine:
            fig.add_annotation(
                x=0.02, y=0.05, xref="paper", yref="paper",
                text=f"Best: {model.best_engine.upper()}",
                showarrow=False, bgcolor="white",
                bordercolor="green", borderwidth=1.5,
                font=dict(color="green", size=12),
            )

        fig.update_layout(
            title="PharmODE — Engine Comparison",
            xaxis_title="Time (h)",
            yaxis_title="Concentration",
            template="plotly_white",
            width=800, height=450,
            hovermode="x unified",
        )
        return fig

    else:
        fig, ax = plt.subplots(figsize=(10, 5.5))
        ax.scatter(time, obs, color=COLORS["observed"], s=70, zorder=5,
                   edgecolors='white', lw=1.5, label='Observed')
        for label, (engine_result, color) in engine_map.items():
            if engine_result is None:
                continue
            pred = getattr(engine_result, 'predicted_mean', None) or engine_result.predicted
            ax.plot(time, pred, color=color, lw=2.5,
                    label=f'{label} (R²={engine_result.r2:.3f})')
        ax.set_xlabel("Time (h)"); ax.set_ylabel("Concentration")
        ax.set_title("PharmODE — Engine Comparison")
        ax.legend(); ax.grid(True, alpha=0.3)
        plt.tight_layout()
        return fig


# ═══════════════════════════════════════════════════════════════
# 5. WHAT-IF PLOT
# ═══════════════════════════════════════════════════════════════

def plot_whatif(xai_result, backend: str = "plotly"):
    """
    What-if simulation plot.
    Concentration profile at different values of the selected parameter.
    """
    _check_backend(backend)

    if not hasattr(xai_result, 'whatif') or not xai_result.whatif:
        raise ValueError("No what-if data in the XAI result. Re-run with run_interpretability=True.")

    whatif    = xai_result.whatif
    t_eval    = getattr(xai_result, 'whatif_time', xai_result.time)
    param     = getattr(xai_result, 'whatif_param', '')

    # Colour scale
    n = len(whatif)
    import colorsys
    def get_color(i, n):
        hue = i / max(n-1, 1) * 0.7  # blue -> red
        r, g, b = colorsys.hsv_to_rgb(hue, 0.8, 0.85)
        return f'rgb({int(r*255)},{int(g*255)},{int(b*255)})'

    if backend == "plotly":
        fig = go.Figure()
        for i, (label, pred) in enumerate(whatif.items()):
            is_baseline = label == "Baseline"
            fig.add_trace(go.Scatter(
                x=t_eval, y=pred,
                mode='lines',
                line=dict(
                    color='black' if is_baseline else get_color(i, n),
                    width=3 if is_baseline else 1.8,
                    dash='solid' if is_baseline else 'dot' if 'Baseline' not in label else 'solid',
                ),
                name=label,
                opacity=1.0 if is_baseline else 0.85,
            ))

        fig.update_layout(
            title=f"PharmODE - What-If: {param}",
            xaxis_title="Time (h)",
            yaxis_title="Concentration",
            template="plotly_white",
            width=800, height=430,
            hovermode="x unified",
        )
        return fig

    else:
        import matplotlib.cm as cm
        fig, ax = plt.subplots(figsize=(10, 5))
        cmap = cm.get_cmap('RdYlBu_r', n)
        for i, (label, pred) in enumerate(whatif.items()):
            is_baseline = label == "Baseline"
            ax.plot(t_eval, pred,
                    color='black' if is_baseline else cmap(i/n),
                    lw=2.5 if is_baseline else 1.5,
                    ls='-' if is_baseline else '--',
                    label=label, alpha=0.9)
        ax.set_xlabel("Time (h)"); ax.set_ylabel("Concentration")
        ax.set_title(f"PharmODE — What-If: {param}")
        ax.legend(fontsize=8, ncol=2); ax.grid(True, alpha=0.3)
        plt.tight_layout()
        return fig


# ═══════════════════════════════════════════════════════════════
# 6. Combined call
# ═══════════════════════════════════════════════════════════════

def plot_all(result, backend: str = "plotly"):
    """
    Generates all plots in one call.
    Returns a dict: {'fit': fig, 'residuals': fig, 'nca': fig, ...}
    """
    figs = {}

    figs["fit"]       = plot_fit(result, backend=backend)
    figs["residuals"] = plot_residuals(result, backend=backend)
    figs["nca"]       = plot_nca(result.nca, backend=backend)

    if hasattr(result.model, 'classical'):
        figs["comparison"] = plot_comparison(result, backend=backend)

    if result.interpretability and hasattr(result.interpretability, 'whatif'):
        figs["whatif"] = plot_whatif(result.interpretability, backend=backend)

    return figs

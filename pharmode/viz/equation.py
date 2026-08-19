"""
PharmODE — Mathematical Model Visualizer
=========================================
Renders the discovered PK/PD ODE system as:
  1. LaTeX equations  (Jupyter / IPython display)
  2. Matplotlib figure (publication-quality static image)
  3. Plotly HTML panel (interactive, shareable)
  4. Compartment diagram (box-and-arrow schematic)

All four combined into a single call:
    from pharmode.viz.equation import show_model
    show_model(result)                        # auto-detect best backend
    show_model(result, backend='matplotlib')  # static PNG/PDF
    show_model(result, backend='plotly')      # interactive HTML
    show_model(result, backend='latex')       # Jupyter Math display
"""

import numpy as np
from typing import Optional, Dict, List, Tuple

# ─────────────────────────────────────────────────────────────────────────────
# LaTeX equation templates for every supported model
# ─────────────────────────────────────────────────────────────────────────────

# Each entry: (display_name, state_variables, latex_equations, compartment_diagram_spec)
MODEL_LATEX: Dict[str, dict] = {

    "1cmt_iv": {
        "name": "1-Compartment IV Bolus",
        "states": ["C"],
        "equations": [
            r"\frac{dC}{dt} = -\frac{CL}{V_d} \cdot C"
        ],
        "ic": r"C(0) = \frac{Dose}{V_d}",
        "derived": {
            r"k_e":   r"= \frac{CL}{V_d}",
            r"t_{1/2}": r"= \frac{\ln 2}{k_e}",
        },
        "compartments": ["Central (C)"],
        "arrows": [],
        "elim_from": "Central (C)",
    },

    "1cmt_oral": {
        "name": "1-Compartment Oral",
        "states": ["A", "C"],
        "equations": [
            r"\frac{dA}{dt} = -k_a \cdot A",
            r"\frac{dC}{dt} = \frac{k_a}{V_d} \cdot A - \frac{CL}{V_d} \cdot C",
        ],
        "ic": r"A(0) = Dose, \quad C(0) = 0",
        "derived": {
            r"k_e": r"= \frac{CL}{V_d}",
            r"t_{1/2}": r"= \frac{\ln 2}{k_e}",
            r"T_{max}": r"= \frac{\ln(k_a/k_e)}{k_a - k_e}",
        },
        "compartments": ["Absorption (A)", "Central (C)"],
        "arrows": [("Absorption (A)", "Central (C)", r"$k_a$")],
        "elim_from": "Central (C)",
    },

    "2cmt_iv": {
        "name": "2-Compartment IV Bolus",
        "states": ["C₁", "C₂"],
        "equations": [
            r"\frac{dC_1}{dt} = -\frac{CL+Q}{V_{d1}} C_1 + \frac{Q}{V_{d2}} C_2",
            r"\frac{dC_2}{dt} = \frac{Q}{V_{d1}} C_1 - \frac{Q}{V_{d2}} C_2",
        ],
        "ic": r"C_1(0) = \frac{Dose}{V_{d1}}, \quad C_2(0) = 0",
        "derived": {
            r"\alpha, \beta": r"\text{ (hybrid rate constants, biexponential decay)}",
        },
        "compartments": ["Central (C₁)", "Peripheral (C₂)"],
        "arrows": [
            ("Central (C₁)", "Peripheral (C₂)", r"$Q/V_{d1}$"),
            ("Peripheral (C₂)", "Central (C₁)", r"$Q/V_{d2}$"),
        ],
        "elim_from": "Central (C₁)",
    },

    "2cmt_oral": {
        "name": "2-Compartment Oral",
        "states": ["A", "C₁", "C₂"],
        "equations": [
            r"\frac{dA}{dt} = -k_a \cdot A",
            r"\frac{dC_1}{dt} = \frac{k_a}{V_{d1}} A - \frac{CL+Q}{V_{d1}} C_1 + \frac{Q}{V_{d2}} C_2",
            r"\frac{dC_2}{dt} = \frac{Q}{V_{d1}} C_1 - \frac{Q}{V_{d2}} C_2",
        ],
        "ic": r"A(0) = Dose, \quad C_1(0) = C_2(0) = 0",
        "derived": {
            r"k_e": r"= \frac{CL}{V_{d1}}",
            r"t_{1/2,\beta}": r"\text{ (terminal half-life, dominant)}",
        },
        "compartments": ["Absorption (A)", "Central (C₁)", "Peripheral (C₂)"],
        "arrows": [
            ("Absorption (A)", "Central (C₁)", r"$k_a$"),
            ("Central (C₁)", "Peripheral (C₂)", r"$Q/V_{d1}$"),
            ("Peripheral (C₂)", "Central (C₁)", r"$Q/V_{d2}$"),
        ],
        "elim_from": "Central (C₁)",
    },

    "3cmt_iv": {
        "name": "3-Compartment IV Bolus",
        "states": ["C₁", "C₂", "C₃"],
        "equations": [
            r"\frac{dC_1}{dt} = -\frac{CL+Q_2+Q_3}{V_{d1}} C_1 + \frac{Q_2}{V_{d2}} C_2 + \frac{Q_3}{V_{d3}} C_3",
            r"\frac{dC_2}{dt} = \frac{Q_2}{V_{d1}} C_1 - \frac{Q_2}{V_{d2}} C_2",
            r"\frac{dC_3}{dt} = \frac{Q_3}{V_{d1}} C_1 - \frac{Q_3}{V_{d3}} C_3",
        ],
        "ic": r"C_1(0) = \frac{Dose}{V_{d1}}, \quad C_2(0) = C_3(0) = 0",
        "derived": {},
        "compartments": ["Central (C₁)", "Peripheral 1 (C₂)", "Peripheral 2 (C₃)"],
        "arrows": [
            ("Central (C₁)", "Peripheral 1 (C₂)", r"$Q_2/V_{d1}$"),
            ("Peripheral 1 (C₂)", "Central (C₁)", r"$Q_2/V_{d2}$"),
            ("Central (C₁)", "Peripheral 2 (C₃)", r"$Q_3/V_{d1}$"),
            ("Peripheral 2 (C₃)", "Central (C₁)", r"$Q_3/V_{d3}$"),
        ],
        "elim_from": "Central (C₁)",
    },

    "3cmt_oral": {
        "name": "3-Compartment Oral",
        "states": ["A", "C₁", "C₂", "C₃"],
        "equations": [
            r"\frac{dA}{dt} = -k_a \cdot A",
            r"\frac{dC_1}{dt} = \frac{k_a}{V_{d1}} A - \frac{CL+Q_2+Q_3}{V_{d1}} C_1 + \frac{Q_2}{V_{d2}} C_2 + \frac{Q_3}{V_{d3}} C_3",
            r"\frac{dC_2}{dt} = \frac{Q_2}{V_{d1}} C_1 - \frac{Q_2}{V_{d2}} C_2",
            r"\frac{dC_3}{dt} = \frac{Q_3}{V_{d1}} C_1 - \frac{Q_3}{V_{d3}} C_3",
        ],
        "ic": r"A(0) = Dose, \quad C_1(0) = C_2(0) = C_3(0) = 0",
        "derived": {},
        "compartments": ["Absorption (A)", "Central (C₁)", "Peripheral 1 (C₂)", "Peripheral 2 (C₃)"],
        "arrows": [
            ("Absorption (A)", "Central (C₁)", r"$k_a$"),
            ("Central (C₁)", "Peripheral 1 (C₂)", r"$Q_2/V_{d1}$"),
            ("Peripheral 1 (C₂)", "Central (C₁)", r"$Q_2/V_{d2}$"),
            ("Central (C₁)", "Peripheral 2 (C₃)", r"$Q_3/V_{d1}$"),
            ("Peripheral 2 (C₃)", "Central (C₁)", r"$Q_3/V_{d3}$"),
        ],
        "elim_from": "Central (C₁)",
    },

    "1cmt_mm": {
        "name": "1-Compartment Michaelis-Menten Elimination",
        "states": ["C"],
        "equations": [
            r"\frac{dC}{dt} = -\frac{V_{max} \cdot C}{(K_m + C) \cdot V_d}",
        ],
        "ic": r"C(0) = \frac{Dose}{V_d}",
        "derived": {
            r"\text{At low } C": r": \approx -\frac{V_{max}}{K_m \cdot V_d} C \quad \text{(linear)}",
            r"\text{At high } C": r": \approx -\frac{V_{max}}{V_d} \quad \text{(zero-order)}",
        },
        "compartments": ["Central (C)"],
        "arrows": [],
        "elim_from": "Central (C)",
        "nonlinear": True,
    },

    "2cmt_mm": {
        "name": "2-Compartment Michaelis-Menten Elimination",
        "states": ["C₁", "C₂"],
        "equations": [
            r"\frac{dC_1}{dt} = -\frac{V_{max} C_1}{K_m + C_1} \cdot \frac{1}{V_{d1}} - \frac{Q}{V_{d1}} C_1 + \frac{Q}{V_{d2}} C_2",
            r"\frac{dC_2}{dt} = \frac{Q}{V_{d1}} C_1 - \frac{Q}{V_{d2}} C_2",
        ],
        "ic": r"C_1(0) = \frac{Dose}{V_{d1}}, \quad C_2(0) = 0",
        "derived": {},
        "compartments": ["Central (C₁)", "Peripheral (C₂)"],
        "arrows": [
            ("Central (C₁)", "Peripheral (C₂)", r"$Q/V_{d1}$"),
            ("Peripheral (C₂)", "Central (C₁)", r"$Q/V_{d2}$"),
        ],
        "elim_from": "Central (C₁)",
        "nonlinear": True,
    },

    "tmdd": {
        "name": "Target-Mediated Drug Disposition (TMDD)",
        "states": ["C", "R", "RC"],
        "equations": [
            r"\frac{dC}{dt}  = -\frac{CL}{V_d} C - k_{on} C R + k_{off} RC",
            r"\frac{dR}{dt}  = k_{syn} - k_{deg} R - k_{on} C R + k_{off} RC",
            r"\frac{dRC}{dt} = k_{on} C R - k_{off} RC - k_{int} RC",
        ],
        "ic": r"C(0) = \frac{Dose}{V_d}, \quad R(0) = \frac{k_{syn}}{k_{deg}}, \quad RC(0) = 0",
        "derived": {
            r"R_{ss}": r"= \frac{k_{syn}}{k_{deg}} \quad \text{(baseline receptor)}",
        },
        "compartments": ["Drug (C)", "Free Receptor (R)", "Complex (RC)"],
        "arrows": [
            ("Drug (C)", "Complex (RC)", r"$k_{on}$"),
            ("Complex (RC)", "Drug (C)", r"$k_{off}$"),
            ("Complex (RC)", "", r"$k_{int}$ (internalization)"),
        ],
        "elim_from": "Drug (C)",
        "nonlinear": True,
    },

    "neural_ode": {
        "name": "Neural ODE (Data-Driven)",
        "states": ["h"],
        "equations": [
            r"\frac{dh}{dt} = f_\theta(h, t) \quad \text{(neural network)}",
            r"C(t) = \text{Softplus}(W_{out} \cdot h(t))",
        ],
        "ic": r"h(0) = W_{in} \cdot \frac{Dose}{Dose_{max}}",
        "derived": {
            r"f_\theta": r"\text{: learned dynamics — no closed-form parameters}",
        },
        "compartments": ["Hidden State (h)"],
        "arrows": [],
        "elim_from": "",
        "note": "Neural ODE learns dynamics directly from data.\nNo interpretable rate constants.",
    },
}


# ─────────────────────────────────────────────────────────────────────────────
# Parameter formatting helpers
# ─────────────────────────────────────────────────────────────────────────────

PARAM_UNITS = {
    "CL":   "L/h",  "Q":   "L/h",  "Q2":  "L/h",  "Q3":  "L/h",
    "Vd":   "L",    "Vd1": "L",    "Vd2": "L",    "Vd3": "L",
    "ka":   "1/h",  "ke":  "1/h",
    "Vmax": "mg/h", "Km":  "mg/L",
    "kon":  "1/(h·conc)", "koff": "1/h", "ksyn": "conc/h",
    "kdeg": "1/h",  "kint": "1/h",
}

PARAM_LATEX = {
    "CL":   r"CL",   "Q":   r"Q",    "Q2":  r"Q_2",  "Q3":  r"Q_3",
    "Vd":   r"V_d",  "Vd1": r"V_{d1}", "Vd2": r"V_{d2}", "Vd3": r"V_{d3}",
    "ka":   r"k_a",  "ke":  r"k_e",
    "Vmax": r"V_{max}", "Km": r"K_m",
    "kon":  r"k_{on}",  "koff": r"k_{off}",
    "ksyn": r"k_{syn}", "kdeg": r"k_{deg}", "kint": r"k_{int}",
}


def _format_param_table(params: dict) -> List[Tuple[str, str, str]]:
    """Returns list of (symbol, value_str, unit) tuples."""
    rows = []
    for name, val in params.items():
        sym  = PARAM_LATEX.get(name, name)
        unit = PARAM_UNITS.get(name, "–")
        rows.append((sym, f"{val:.4f}", unit))
    return rows


# ─────────────────────────────────────────────────────────────────────────────
# Matplotlib renderer
# ─────────────────────────────────────────────────────────────────────────────

def _render_matplotlib(
    model_name: str,
    params: dict,
    r2: float = None,
    rmse: float = None,
    score: float = None,
    dose: float = None,
    figsize: Tuple[float, float] = (14, 9),
    dpi: int = 120,
    save_path: Optional[str] = None,
):
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

    spec = MODEL_LATEX.get(model_name, MODEL_LATEX.get("1cmt_oral"))
    is_nonlinear = spec.get("nonlinear", False)
    is_neural    = (model_name == "neural_ode")

    fig = plt.figure(figsize=figsize, dpi=dpi, facecolor="#FAFAFA")

    # ── Layout: left = diagram, right = equations + params ──────────────────
    gs  = fig.add_gridspec(1, 2, width_ratios=[1, 1.6], wspace=0.08)
    ax_diag = fig.add_subplot(gs[0])
    ax_eq   = fig.add_subplot(gs[1])

    for ax in [ax_diag, ax_eq]:
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis("off")

    # ── Title bar ────────────────────────────────────────────────────────────
    title_color = "#1A237E" if not is_nonlinear else "#4A148C"
    if is_neural:
        title_color = "#B71C1C"

    fig.text(
        0.5, 0.97,
        f"PharmODE  —  {spec['name']}",
        ha="center", va="top",
        fontsize=15, fontweight="bold", color=title_color,
        fontfamily="DejaVu Sans",
    )

    tag = "Non-linear" if is_nonlinear else ("Data-Driven" if is_neural else "Linear")
    fig.text(0.5, 0.935, tag, ha="center", va="top",
             fontsize=9, color="gray", style="italic")

    # ── LEFT: Compartment diagram ────────────────────────────────────────────
    compartments = spec["compartments"]
    n = len(compartments)

    # Positions
    positions = {}
    if n == 1:
        positions[compartments[0]] = (0.5, 0.55)
    elif n == 2:
        positions[compartments[0]] = (0.25, 0.55)
        positions[compartments[1]] = (0.72, 0.55)
    elif n == 3:
        positions[compartments[0]] = (0.18, 0.55)
        positions[compartments[1]] = (0.60, 0.70)
        positions[compartments[2]] = (0.60, 0.38)
    elif n == 4:
        positions[compartments[0]] = (0.15, 0.55)
        positions[compartments[1]] = (0.52, 0.70)
        positions[compartments[2]] = (0.85, 0.70)
        positions[compartments[3]] = (0.52, 0.38)

    # Box colors
    BOX_COLORS = {
        "Absorption": "#E3F2FD",
        "Central":    "#E8F5E9",
        "Peripheral": "#FFF3E0",
        "Drug":       "#E8F5E9",
        "Free":       "#F3E5F5",
        "Complex":    "#FCE4EC",
        "Hidden":     "#E0F2F1",
    }
    BORDER_COLORS = {
        "Absorption": "#1565C0",
        "Central":    "#2E7D32",
        "Peripheral": "#E65100",
        "Drug":       "#2E7D32",
        "Free":       "#6A1B9A",
        "Complex":    "#AD1457",
        "Hidden":     "#00695C",
    }

    def get_colors(cname):
        for key in BOX_COLORS:
            if key in cname:
                return BOX_COLORS[key], BORDER_COLORS[key]
        return "#F5F5F5", "#424242"

    # Draw compartments
    box_w, box_h = 0.30, 0.14
    for cname, (cx, cy) in positions.items():
        bg, border = get_colors(cname)
        rect = FancyBboxPatch(
            (cx - box_w/2, cy - box_h/2), box_w, box_h,
            boxstyle="round,pad=0.02",
            facecolor=bg, edgecolor=border, linewidth=2,
            transform=ax_diag.transAxes, zorder=3,
        )
        ax_diag.add_patch(rect)
        # Label
        short = cname.split("(")[0].strip()
        sym   = cname.split("(")[1].rstrip(")") if "(" in cname else cname
        ax_diag.text(cx, cy + 0.025, short, ha="center", va="center",
                     fontsize=8, color=border, fontweight="bold",
                     transform=ax_diag.transAxes, zorder=4)
        ax_diag.text(cx, cy - 0.025, sym, ha="center", va="center",
                     fontsize=11, color=border,
                     transform=ax_diag.transAxes, zorder=4)

    # Draw arrows between compartments
    for src, dst, label in spec.get("arrows", []):
        if src not in positions or dst not in positions:
            continue
        sx, sy = positions[src]
        dx, dy = positions[dst]
        # Offset to avoid box overlap
        mx, my = (sx + dx) / 2, (sy + dy) / 2
        ax_diag.annotate(
            "", xy=(dx, dy), xytext=(sx, sy),
            xycoords="axes fraction", textcoords="axes fraction",
            arrowprops=dict(
                arrowstyle="-|>", color="#546E7A",
                lw=1.5, mutation_scale=14,
                connectionstyle="arc3,rad=0.15",
            ),
            zorder=2,
        )
        ax_diag.text(mx + 0.04, my + 0.04, label,
                     ha="center", va="center", fontsize=7.5,
                     color="#455A64", transform=ax_diag.transAxes)

    # Elimination arrow
    elim_cmp = spec.get("elim_from", "")
    if elim_cmp and elim_cmp in positions:
        ex, ey = positions[elim_cmp]
        ax_diag.annotate(
            "", xy=(ex, ey - 0.22), xytext=(ex, ey - box_h/2),
            xycoords="axes fraction", textcoords="axes fraction",
            arrowprops=dict(arrowstyle="-|>", color="#C62828", lw=2,
                            mutation_scale=14),
        )
        ax_diag.text(ex + 0.07, ey - 0.22, r"Elimination (CL)",
                     ha="left", va="center", fontsize=7.5, color="#C62828",
                     transform=ax_diag.transAxes)

    # Dose input arrow
    if compartments:
        first_cmp = compartments[0]
        fx, fy = positions[first_cmp]
        ax_diag.annotate(
            "", xy=(fx, fy + box_h/2), xytext=(fx, fy + 0.22),
            xycoords="axes fraction", textcoords="axes fraction",
            arrowprops=dict(arrowstyle="-|>", color="#1565C0", lw=2,
                            mutation_scale=14),
        )
        ax_diag.text(fx, fy + 0.27, "Dose",
                     ha="center", va="bottom", fontsize=8.5,
                     fontweight="bold", color="#1565C0",
                     transform=ax_diag.transAxes)

    # Diagram title
    ax_diag.text(0.5, 0.05, "Compartment Diagram",
                 ha="center", va="bottom", fontsize=9,
                 color="#78909C", style="italic",
                 transform=ax_diag.transAxes)

    # ── RIGHT: Equations + Parameters ───────────────────────────────────────
    y_cursor = 0.93

    def write(text, x=0.04, dy=0.055, size=10, color="#212121",
              bold=False, math=False, italic=False):
        nonlocal y_cursor
        style = "italic" if italic else "normal"
        weight = "bold" if bold else "normal"
        if math:
            ax_eq.text(x, y_cursor, f"${text}$", ha="left", va="top",
                       fontsize=size, color=color,
                       transform=ax_eq.transAxes)
        else:
            ax_eq.text(x, y_cursor, text, ha="left", va="top",
                       fontsize=size, color=color, fontweight=weight,
                       style=style, transform=ax_eq.transAxes)
        y_cursor -= dy

    # Section: ODE System
    write("ODE System", size=11, bold=True, color=title_color, dy=0.06)

    for eq in spec["equations"]:
        write(eq, x=0.06, size=9.5, math=True, color="#1B5E20", dy=0.065)

    y_cursor -= 0.01

    # The same system with the estimated values substituted. Without this the
    # figure shows only the structure, which is not the identified model.
    if params and not is_neural:
        try:
            from pharmode.models.equations import _ode_lines, closed_form
            rows = _ode_lines(model_name, params)
        except Exception:
            rows = []
        if rows:
            write("Fitted Form:", size=9, bold=True, color="#37474F", dy=0.048)
            for lhs, _sym, num in rows:
                write(f"  {lhs} = {num}", x=0.06, size=8.5,
                      color="#0D47A1", dy=0.05)
            cf = closed_form(model_name, params, dose)
            if cf:
                write(f"  {cf}", x=0.06, size=8.5, color="#0D47A1", dy=0.055)
            y_cursor -= 0.008

    # Initial conditions
    write("Initial Conditions:", size=9, bold=True, color="#37474F", dy=0.048)
    write(spec["ic"], x=0.06, size=9, math=True, color="#4A148C", dy=0.06)

    # Derived quantities
    if spec.get("derived"):
        y_cursor -= 0.005
        write("Derived Quantities:", size=9, bold=True, color="#37474F", dy=0.048)
        for sym, expr in spec["derived"].items():
            write(f"{sym} {expr}", x=0.06, size=8.5, math=True,
                  color="#455A64", dy=0.052)

    # Note (for neural ODE)
    if spec.get("note"):
        y_cursor -= 0.01
        for line in spec["note"].split("\n"):
            write(f"  {line}", size=8, color="#B71C1C", italic=True, dy=0.042)

    # Separator
    y_cursor -= 0.01
    ax_eq.plot([0.02, 0.98], [y_cursor + 0.02, y_cursor + 0.02],
                  color='#CFD8DC', linewidth=0.8, transform=ax_eq.transAxes)
    y_cursor -= 0.03

    # Section: Fitted Parameters
    write("Fitted Parameters", size=11, bold=True, color=title_color, dy=0.055)

    if params and model_name != "neural_ode":
        rows = _format_param_table(params)
        col_x = [0.04, 0.36, 0.58, 0.80]
        headers = ["Parameter", "Symbol", "Value", "Unit"]
        for i, (hdr, cx) in enumerate(zip(headers, col_x)):
            ax_eq.text(cx, y_cursor, hdr, ha="left", va="top",
                       fontsize=8.5, fontweight="bold", color="#546E7A",
                       transform=ax_eq.transAxes)
        y_cursor -= 0.005
        ax_eq.plot([0.02, 0.98], [y_cursor, y_cursor],
                      color='#B0BEC5', linewidth=0.5, transform=ax_eq.transAxes)
        y_cursor -= 0.04

        for i, (sym, val, unit) in enumerate(rows):
            bg = "#F5F5F5" if i % 2 == 0 else "#FFFFFF"
            name = list(params.keys())[i]
            values_row = [name, f"${sym}$", val, unit]
            for j, (text, cx) in enumerate(zip(values_row, col_x)):
                math_mode = (j == 1)
                if math_mode:
                    ax_eq.text(cx, y_cursor, f"${sym}$", ha="left", va="top",
                               fontsize=8.5, color="#1A237E",
                               transform=ax_eq.transAxes)
                else:
                    c = "#212121" if j != 2 else "#2E7D32"
                    ax_eq.text(cx, y_cursor, text, ha="left", va="top",
                               fontsize=8.5, color=c,
                               transform=ax_eq.transAxes)
            y_cursor -= 0.045
    elif model_name == "neural_ode":
        write("  Parameters learned by the neural network.", size=8.5,
              color="#B71C1C", italic=True, dy=0.045)
        write("  No interpretable rate constants available.", size=8.5,
              color="#B71C1C", italic=True, dy=0.045)

    # Separator
    y_cursor -= 0.01
    ax_eq.plot([0.02, 0.98], [y_cursor + 0.015, y_cursor + 0.015],
                  color='#CFD8DC', linewidth=0.8, transform=ax_eq.transAxes)
    y_cursor -= 0.03

    # Goodness-of-fit footer
    gof_parts = []
    if r2    is not None: gof_parts.append(f"R² = {r2:.4f}")
    if rmse  is not None: gof_parts.append(f"RMSE = {rmse:.4f}")
    if score is not None: gof_parts.append(f"Trust Score = {score:.1f}/100")
    if gof_parts:
        write("Goodness of Fit:  " + "   |   ".join(gof_parts),
              size=8.5, color="#37474F", dy=0.04)

    # Thin border around entire figure
    fig.patch.set_edgecolor("#B0BEC5")
    fig.patch.set_linewidth(1.5)

    plt.tight_layout(rect=[0, 0, 1, 0.93])

    if save_path:
        fig.savefig(save_path, dpi=dpi, bbox_inches="tight",
                    facecolor=fig.get_facecolor())

    return fig


# ─────────────────────────────────────────────────────────────────────────────
# Plotly renderer
# ─────────────────────────────────────────────────────────────────────────────

def _render_plotly(model_name: str, params: dict,
                   r2=None, rmse=None, score=None):
    try:
        import plotly.graph_objects as go
        from plotly.subplots import make_subplots
    except ImportError:
        raise ImportError("plotly is required: pip install plotly")

    spec = MODEL_LATEX.get(model_name, MODEL_LATEX.get("1cmt_oral"))

    # Build equation text
    eq_lines = [f"<b>{spec['name']}</b><br><br>"]
    eq_lines.append("<b>ODE System:</b><br>")
    for eq in spec["equations"]:
        # Simple unicode substitution for Plotly (no LaTeX)
        eq_display = (eq
            .replace(r"\frac{d", "d").replace(r"}{dt}", "/dt =")
            .replace(r"\frac{", "").replace(r"}{", " / ").replace("}", "")
            .replace(r"\cdot", "×").replace(r"\quad", "  ")
            .replace(r"\text{", "").replace("\\", "")
            .strip()
        )
        eq_lines.append(f"  {eq_display}<br>")

    eq_lines.append("<br><b>Initial Conditions:</b><br>")
    ic_display = (spec["ic"]
        .replace(r"\frac{", "").replace(r"}{", "/").replace("}", "")
        .replace(r"\quad", "  ").replace("\\", "").strip()
    )
    eq_lines.append(f"  {ic_display}<br>")

    if spec.get("note"):
        eq_lines.append(f"<br><i>{spec['note']}</i>")

    eq_text = "".join(eq_lines)

    # Parameter table
    param_rows = _format_param_table(params) if params and model_name != "neural_ode" else []

    fig = make_subplots(
        rows=1, cols=2,
        column_widths=[0.45, 0.55],
        subplot_titles=["ODE System", "Fitted Parameters"],
        horizontal_spacing=0.08,
        specs=[[{"type": "xy"}, {"type": "table"}]],
    )

    # Left: equation as annotation (on xy axes)
    fig.add_trace(go.Scatter(x=[], y=[], mode="markers"), row=1, col=1)
    fig.add_annotation(
        x=0.01, y=0.97,
        xref="x", yref="y",
        text=eq_text, showarrow=False,
        align="left", valign="top",
        font=dict(size=11, family="Courier New, monospace"),
        row=1, col=1,
    )
    fig.update_xaxes(visible=False, row=1, col=1)
    fig.update_yaxes(visible=False, range=[0, 1], row=1, col=1)

    # Right: parameter table
    if param_rows:
        header_vals = ["Parameter", "Symbol", "Value", "Unit"]
        cell_vals = [
            [list(params.keys())[i] for i in range(len(param_rows))],
            [r[0] for r in param_rows],
            [r[1] for r in param_rows],
            [r[2] for r in param_rows],
        ]
        fig.add_trace(
            go.Table(
                header=dict(
                    values=header_vals,
                    fill_color="#1A237E",
                    font=dict(color="white", size=12),
                    align="left",
                ),
                cells=dict(
                    values=cell_vals,
                    fill_color=[["#F5F5F5", "#FFFFFF"] * (len(param_rows) // 2 + 1)],
                    font=dict(size=11),
                    align="left",
                ),
            ),
            row=1, col=2,
        )

    # GoF footer
    gof_parts = []
    if r2    is not None: gof_parts.append(f"R² = {r2:.4f}")
    if rmse  is not None: gof_parts.append(f"RMSE = {rmse:.4f}")
    if score is not None: gof_parts.append(f"Trust Score = {score:.1f}/100")
    subtitle = "   |   ".join(gof_parts) if gof_parts else ""

    fig.update_layout(
        title=dict(
            text=f"<b>PharmODE — {spec['name']}</b><br>"
                 f"<sup>{subtitle}</sup>",
            font=dict(size=14, color="#1A237E"),
            x=0.5,
        ),
        template="plotly_white",
        height=520,
        showlegend=False,
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# LaTeX / Jupyter renderer
# ─────────────────────────────────────────────────────────────────────────────

def _render_latex(model_name: str, params: dict,
                  r2=None, rmse=None, score=None) -> str:
    """Returns a LaTeX string suitable for IPython.display.Math or direct use."""
    spec = MODEL_LATEX.get(model_name, MODEL_LATEX.get("1cmt_oral"))

    lines = [
        r"\textbf{" + spec["name"].replace("_", r"\_") + r"}\\[6pt]",
        r"\textbf{ODE System:}\\[4pt]",
        r"\begin{aligned}",
    ]
    for eq in spec["equations"]:
        lines.append(eq + r"\\")
    lines += [r"\end{aligned}", r"\\[6pt]"]

    lines += [
        r"\textbf{Initial Conditions:}\\[2pt]",
        spec["ic"],
        r"\\[6pt]",
    ]

    if params and model_name != "neural_ode":
        lines += [
            r"\textbf{Fitted Parameters:}\\[4pt]",
            r"\begin{array}{llll}",
            r"\hline",
            r"\text{Parameter} & \text{Symbol} & \text{Value} & \text{Unit}\\",
            r"\hline",
        ]
        rows = _format_param_table(params)
        for name, (sym, val, unit) in zip(params.keys(), rows):
            unit_tex = unit.replace("/", r"/").replace("·", r"\cdot ")
            lines.append(
                rf"\text{{{name}}} & {sym} & {val} & \text{{{unit_tex}}} \\"
            )
        lines += [r"\hline", r"\end{array}", r"\\[6pt]"]

    gof_parts = []
    if r2    is not None: gof_parts.append(rf"R^2 = {r2:.4f}")
    if rmse  is not None: gof_parts.append(rf"\text{{RMSE}} = {rmse:.4f}")
    if score is not None: gof_parts.append(rf"\text{{Trust}} = {score:.1f}/100")
    if gof_parts:
        lines.append(r"\textbf{Goodness of Fit:}\quad " + r"\quad|\quad".join(gof_parts))

    return "\n".join(lines)


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def show_model(
    result,
    backend: str = "matplotlib",
    figsize: Tuple[float, float] = (14, 9),
    save_path: Optional[str] = None,
    dpi: int = 120,
):
    """
    Render the discovered PK/PD model as a mathematical diagram.

    Parameters
    ----------
    result   : PharmODEResult from pm.fit(), or any object with
               .model_name, .params, .score attributes.
               Can also pass a raw SelectionResult from ModelSelector.
    backend  : 'matplotlib' | 'plotly' | 'latex'
    figsize  : (width, height) in inches — matplotlib only
    save_path: Optional file path to save the figure (matplotlib only)
    dpi      : Resolution — matplotlib only

    Returns
    -------
    matplotlib Figure, plotly Figure, or LaTeX string

    Examples
    --------
    >>> result = pm.fit(time, conc, dose=100, route='oral')
    >>> fig = show_model(result)                        # matplotlib
    >>> fig = show_model(result, backend='plotly')      # interactive
    >>> latex = show_model(result, backend='latex')     # for Jupyter
    >>> show_model(result, save_path='model.png')       # save to file
    """
    # Extract fields from various result types
    if hasattr(result, 'model') and hasattr(result.model, 'model_name'):
        # PharmODEResult
        sel = result.model
        if hasattr(sel, 'best') and sel.best:
            model_name = sel.best.model_name
            params     = sel.best.params
            r2         = sel.best.r2
            rmse       = sel.best.rmse
        else:
            model_name = sel.model_name
            params     = sel.params
            r2         = getattr(sel, 'r2', None)
            rmse       = getattr(sel, 'rmse', None)
        score = getattr(result, 'score', None)
        dose  = getattr(sel, 'dose', None)
    elif hasattr(result, 'model_name'):
        # SelectionResult / BayesResult / NeuralResult
        model_name = result.model_name
        params     = getattr(result, 'params', {})
        r2         = getattr(result, 'r2', None)
        rmse       = getattr(result, 'rmse', None)
        score      = None
        dose       = getattr(result, 'dose', None)
    else:
        raise TypeError(
            "result must be a PharmODEResult, SelectionResult, "
            "BayesResult, or NeuralResult."
        )

    if backend == "matplotlib":
        return _render_matplotlib(
            model_name, params, r2, rmse, score, dose,
            figsize=figsize, dpi=dpi, save_path=save_path,
        )

    elif backend == "plotly":
        return _render_plotly(model_name, params, r2, rmse, score)

    elif backend == "latex":
        latex_str = _render_latex(model_name, params, r2, rmse, score)
        # Try to display in Jupyter automatically
        try:
            from IPython.display import Math, display
            display(Math(latex_str))
        except ImportError:
            pass
        return latex_str

    else:
        raise ValueError(
            f"Unknown backend: '{backend}'. "
            f"Choose from: 'matplotlib', 'plotly', 'latex'."
        )


def show_equation_only(model_name: str, params: dict = None) -> object:
    """
    Quick render for a known model name without a full fit result.

    Examples
    --------
    >>> from pharmode.viz.equation import show_equation_only
    >>> show_equation_only('2cmt_oral', params={'CL': 2.3, 'Vd1': 18.4, ...})
    """
    class _Stub:
        pass
    stub = _Stub()
    stub.model_name = model_name
    stub.params     = params or {}
    stub.r2         = None
    stub.rmse       = None
    return show_model(stub, backend="matplotlib")

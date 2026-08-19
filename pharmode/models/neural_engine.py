"""
Neural ODE Engine — PyTorch + torchdiffeq
==========================================
Learns the concentration-time data with a Neural ODE.

Classical approach: asks "is this 2-compartment or 3-compartment?"
Neural ODE:       learns directly from data, assumes no model structure.

Architecture:
    dh/dt = NeuralNet(h, t)   <- the network learns the derivative
    C(t)  = Linear(h(t))      <- hidden state -> concentration

Advantages:
    - Strong for unusual or complex kinetics
    - No need to assume a compartment count
    - Captures non-linear dynamics naturally

Constraint:
    - Risk of overfitting when data are sparse
    - Less interpretable than classical models
    - Higher computational cost
"""

from __future__ import annotations

import numpy as np
import warnings
from typing import Optional, Tuple

try:
    import torch
    import torch.nn as nn
    from torchdiffeq import odeint
    TORCH_AVAILABLE = True
    _Module = nn.Module
except ImportError:                       # pragma: no cover
    TORCH_AVAILABLE = False
    torch = None
    nn = None
    odeint = None

    class _Module:                        # placeholder base class
        """Stand-in for torch.nn.Module when PyTorch is unavailable.

        Instantiating any Neural ODE class without PyTorch installed
        raises a clear ImportError instead of a confusing NameError.
        """

        def __init__(self, *args, **kwargs):
            raise ImportError(
                "The Neural ODE engine requires PyTorch and torchdiffeq.\n"
                "Install them with:  pip install pharmode[neural]"
            )

TORCH_INSTALL_HINT = (
    "The Neural ODE engine requires PyTorch and torchdiffeq.\n"
    "Install them with:  pip install pharmode[neural]"
)


class ODEFunc(_Module):
    """
    Derivative function of the Neural ODE.
    dh/dt = f(h, t), where f is a neural network.
    """

    def __init__(self, hidden_dim: int = 32, state_dim: int = 4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, state_dim),
        )
        # Small initial weights — for stable dynamics
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                nn.init.normal_(layer.weight, 0, 0.01)
                nn.init.zeros_(layer.bias)

    def forward(self, t, h):
        return self.net(h)


class NeuralODEModel(_Module):
    """
    Complete Neural ODE model:
    hidden state → ODE → plasma concentration
    """

    def __init__(self, hidden_dim: int = 32, state_dim: int = 4):
        super().__init__()
        self.state_dim  = state_dim
        self.hidden_dim = hidden_dim

        self.ode_func   = ODEFunc(hidden_dim, state_dim)

        # Input projection: [dose, initial condition] → hidden state
        self.encoder = nn.Linear(1, state_dim)

        # Output projection: hidden state → concentration (positive)
        self.decoder = nn.Sequential(
            nn.Linear(state_dim, 1),
            nn.Softplus()   # always a positive output
        )

    def forward(self, t_span: torch.Tensor, dose: float) -> torch.Tensor:
        """
        Parameters
        ----------
        t_span : time-points tensor
        dose   : administered dose (for initial condition)

        Returns
        -------
        concentration profile [len(t_span)]
        """
        # Initial hidden state — derived from dose information
        dose_tensor = torch.tensor([[dose]], dtype=torch.float32)
        h0 = self.encoder(dose_tensor / (dose + 1e-6))  # normalize

        # ODE solution
        h_traj = odeint(
            self.ode_func,
            h0,
            t_span,
            method='dopri5',
            rtol=1e-4,
            atol=1e-5,
        )  # shape: [T, 1, state_dim]

        # Return concentration
        conc = self.decoder(h_traj[:, 0, :])  # shape: [T, 1]
        return conc.squeeze(-1)               # shape: [T]


class NeuralResult:
    """Neural ODE engine output."""

    def __init__(
        self,
        predicted: np.ndarray,
        r2: float,
        rmse: float,
        loss_history: list,
        model: Optional[object] = None,
    ):
        self.model_name  = "neural_ode"
        self.predicted   = predicted
        self.r2          = r2
        self.rmse        = rmse
        self.loss_history = loss_history
        self._model      = model

        # Compatibility
        self.params = {"model": "Neural ODE (parameter-free)"}
        self.aic    = np.nan
        self.bic    = np.nan
        self.params_mean = {}
        self.params_ci   = {}

    def summary(self) -> str:
        lines = [
            "=" * 55,
            "  PharmODE — Neural ODE Engine (PyTorch)",
            "=" * 55,
            "  Model      : Neural ODE (data-driven)",
            f"  R²         : {self.r2:.4f}",
            f"  RMSE       : {self.rmse:.4f}",
            f"  Training   : {len(self.loss_history)} epochs",
            (f"  Final loss : {self.loss_history[-1]:.6f}"
             if self.loss_history else "  Final loss : n/a"),
            "-" * 55,
            "  Note: Neural ODE is parameter-free.",
            "  The network learns the dynamics — use the",
            "  Interpretability Layer for explanation.",
            "=" * 55,
        ]
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "model_name":    "neural_ode",
            "r2":            self.r2,
            "rmse":          self.rmse,
            "loss_history":  self.loss_history,
            "predicted":     self.predicted.tolist(),
        }


class NeuralODEEngine:
    """
    PyTorch Neural ODE engine.

    Usage:
        engine = NeuralODEEngine(time, conc, dose)
        result = engine.run()
        print(result.summary())
    """

    def __init__(
        self,
        time: np.ndarray,
        concentration: np.ndarray,
        dose: float,
        route: str = "oral",
        hidden_dim: int = 32,
        state_dim: int = 4,
        n_epochs: int = 1500,
        lr: float = 5e-3,
        verbose: bool = False,
    ):
        if not TORCH_AVAILABLE:
            raise ImportError(TORCH_INSTALL_HINT)

        self.time    = np.asarray(time, dtype=float)
        self.conc    = np.asarray(concentration, dtype=float)
        self.dose    = float(dose)
        self.route   = route
        self.hidden_dim = hidden_dim
        self.state_dim  = state_dim
        self.n_epochs   = n_epochs
        self.lr         = lr
        self.verbose     = verbose

        # Torch tensors convert
        self.t_tensor = torch.tensor(self.time, dtype=torch.float32)
        self.c_tensor = torch.tensor(self.conc, dtype=torch.float32)

        # Normalise the concentration for training stability
        self.c_max = float(self.conc.max()) + 1e-6
        self.c_norm = self.c_tensor / self.c_max

    def run(self) -> NeuralResult:
        """Neural ODE'yi trains."""

        model = NeuralODEModel(
            hidden_dim=self.hidden_dim,
            state_dim=self.state_dim,
        )

        optimizer = torch.optim.Adam(model.parameters(), lr=self.lr)

        # Cosine annealing — slowly reduces the learning rate
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.n_epochs
        )

        loss_history = []
        best_loss    = float('inf')
        best_state   = None

        for epoch in range(self.n_epochs):
            optimizer.zero_grad()

            # Forward pass
            pred_norm = model(self.t_tensor, self.dose / self.c_max)

            # Normalised target
            target_norm = self.c_norm

            # MSE loss in log space, weighting small and large values equally
            log_pred   = torch.log(pred_norm + 1e-6)
            log_target = torch.log(target_norm + 1e-6)
            loss = torch.mean((log_pred - log_target) ** 2)

            loss.backward()

            # Gradient clipping — prevents exploding gradients
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()
            scheduler.step()

            loss_val = float(loss.item())
            loss_history.append(loss_val)

            # Save the best model
            if loss_val < best_loss:
                best_loss  = loss_val
                best_state = {k: v.clone() for k, v in model.state_dict().items()}

            if self.verbose and (epoch + 1) % 200 == 0:
                print(f"    Epoch {epoch+1:>4}/{self.n_epochs}  loss={loss_val:.6f}")

        # Restore the best model
        if best_state:
            model.load_state_dict(best_state)

        # Final prediction
        model.eval()
        with torch.no_grad():
            pred_norm = model(self.t_tensor, self.dose / self.c_max)
            predicted = (pred_norm * self.c_max).numpy()

        predicted = np.clip(predicted, 0, None)

        # Statistics
        residuals = self.conc - predicted
        ss_res = np.sum(residuals ** 2)
        ss_tot = np.sum((self.conc - np.mean(self.conc)) ** 2)
        r2   = float(1 - ss_res / ss_tot) if ss_tot > 0 else 0.0
        rmse = float(np.sqrt(np.mean(residuals ** 2)))

        return NeuralResult(
            predicted=predicted,
            r2=r2,
            rmse=rmse,
            loss_history=loss_history,
            model=model,
        )

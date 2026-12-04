"""
Liquid Neural Network (LNN) Module.
Implements Continuous-Time Adaptive Temporal Modeling for vehicular traffic dynamics.
Based on Liquid Time-Constant (LTC) and Closed-form Continuous-time (CfC) formulations.
Adapts dynamically to unexpected traffic shocks (accidents, sudden gridlocks, lane closures).
"""

import math
from typing import Optional, Tuple
import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    import types
    class _MockModule:
        def __init__(self, *args, **kwargs): pass
    nn = types.SimpleNamespace(Module=_MockModule)


if TORCH_AVAILABLE:
    class LiquidTimeConstantCell(nn.Module):
        """
        Closed-form Continuous-time (CfC) / Liquid Time-Constant (LTC) Cell.
        Solves continuous-time hidden state ODE:
            dh(t)/dt = - [1/tau + f(x, h)] * h(t) + A(x)
        using closed-form continuous relaxation over time interval delta_t:
            h(t + dt) = (1 - Gate(x, dt)) * h(t) + Gate(x, dt) * Target(x)
        """
        def __init__(self, input_dim: int, hidden_dim: int):
            super().__init__()
            self.input_dim = input_dim
            self.hidden_dim = hidden_dim

            # Candidate state generator A(x, h)
            self.w_candidate = nn.Linear(input_dim + hidden_dim, hidden_dim)

            # Continuous-time dynamic decay / time-constant gate tau(x, dt)
            self.w_gate_x = nn.Linear(input_dim, hidden_dim)
            self.w_gate_h = nn.Linear(hidden_dim, hidden_dim)
            self.time_decay_factor = nn.Parameter(torch.ones(hidden_dim) * 0.5)

            # Base conductance
            self.base_conductance = nn.Parameter(torch.ones(hidden_dim) * 0.1)

        def forward(
            self,
            x: torch.Tensor,
            h_prev: torch.Tensor,
            delta_t: Optional[torch.Tensor] = None
        ) -> torch.Tensor:
            """
            Args:
                x: [Batch, N, input_dim] or [Batch, input_dim]
                h_prev: [Batch, N, hidden_dim] or [Batch, hidden_dim]
                delta_t: [Batch, 1] or float interval (minutes elapsed)
            Returns:
                h_next: updated continuous hidden state
            """
            if delta_t is None:
                delta_t = torch.ones(1, device=x.device)

            combined = torch.cat([x, h_prev], dim=-1)
            target_state = torch.tanh(self.w_candidate(combined))

            # Dynamic time constant: tau varies dynamically with input and time step dt
            gate_input = self.w_gate_x(x) + self.w_gate_h(h_prev)
            # Continuous decay parameter: (base + softplus(w)) * dt
            decay_rate = F.softplus(self.base_conductance) + F.softplus(self.time_decay_factor) * F.relu(gate_input)
            
            # Continuous-time gating: 1 - exp(-decay_rate * delta_t)
            # Sigmoid bounded continuous transition
            decay_term = torch.exp(-torch.clamp(decay_rate * delta_t, min=1e-4, max=10.0))
            gate = 1.0 - decay_term

            # Liquid state transition
            h_next = decay_term * h_prev + gate * target_state
            return h_next


    class ClosedFormContinuousLNN(nn.Module):
        """
        Sequence processor wrapping the Liquid Time-Constant cells over temporal sequences.
        Processes arbitrary or irregularly sampled time intervals delta_t.
        """
        def __init__(self, input_dim: int, hidden_dim: int = 64, num_layers: int = 1):
            super().__init__()
            self.input_dim = input_dim
            self.hidden_dim = hidden_dim
            self.num_layers = num_layers

            self.cells = nn.ModuleList([
                LiquidTimeConstantCell(
                    input_dim if i == 0 else hidden_dim,
                    hidden_dim
                )
                for i in range(num_layers)
            ])
            self.norm = nn.LayerNorm(hidden_dim)

        def forward(
            self,
            x_seq: torch.Tensor,
            delta_t_seq: Optional[torch.Tensor] = None
        ) -> Tuple[torch.Tensor, torch.Tensor]:
            """
            Args:
                x_seq: [Batch, Seq_Len, N, Input_Dim]
                delta_t_seq: [Batch, Seq_Len] or None
            Returns:
                all_states: [Batch, Seq_Len, N, Hidden_Dim]
                final_state: [Batch, N, Hidden_Dim]
            """
            batch_size, seq_len, num_nodes, _ = x_seq.shape
            device = x_seq.device

            # Initialize continuous hidden states
            h_states = [
                torch.zeros(batch_size, num_nodes, self.hidden_dim, device=device)
                for _ in range(self.num_layers)
            ]

            all_outputs = []

            for t in range(seq_len):
                x_t = x_seq[:, t, :, :]  # [B, N, Input_Dim]
                dt = delta_t_seq[:, t].view(-1, 1, 1) if delta_t_seq is not None else torch.ones(1, 1, 1, device=device)

                layer_input = x_t
                for layer_idx, cell in enumerate(self.cells):
                    h_next = cell(layer_input, h_states[layer_idx], delta_t=dt)
                    h_states[layer_idx] = h_next
                    layer_input = h_next

                out_t = self.norm(h_states[-1])
                all_outputs.append(out_t)

            all_outputs = torch.stack(all_outputs, dim=1) # [B, Seq_Len, N, Hidden_Dim]
            final_state = all_outputs[:, -1, :, :]         # [B, N, Hidden_Dim]
            return all_outputs, final_state

else:
    # Standalone Numpy simulation of Liquid Cell
    class LiquidTimeConstantCell:
        def __init__(self, input_dim: int, hidden_dim: int):
            self.input_dim = input_dim
            self.hidden_dim = hidden_dim
            self.w = np.random.randn(input_dim + hidden_dim, hidden_dim) * 0.1

        def forward(self, x: np.ndarray, h_prev: np.ndarray, dt: float = 1.0) -> np.ndarray:
            comb = np.concatenate([x, h_prev], axis=-1)
            target = np.tanh(comb @ self.w)
            decay = np.exp(-0.5 * dt)
            return decay * h_prev + (1.0 - decay) * target

    class ClosedFormContinuousLNN:
        def __init__(self, input_dim: int, hidden_dim: int = 64):
            self.cell = LiquidTimeConstantCell(input_dim, hidden_dim)
            self.hidden_dim = hidden_dim

        def forward(self, x_seq: np.ndarray, delta_t_seq: Optional[np.ndarray] = None) -> Tuple[np.ndarray, np.ndarray]:
            B, S, N, _ = x_seq.shape
            h = np.zeros((B, N, self.hidden_dim))
            outs = []
            for t in range(S):
                dt = delta_t_seq[0, t] if delta_t_seq is not None else 1.0
                h = self.cell.forward(x_seq[:, t], h, dt=dt)
                outs.append(h)
            return np.stack(outs, axis=1), h

"""
Graph Neural Network (GNN) module for spatial road network feature extraction.
Implements spectral graph convolution and multi-layer spatial encoders.
Includes pure PyTorch implementation with fallback for flexibility.
"""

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
    # Mock nn.Module when torch is loading
    class _MockModule:
        def __init__(self, *args, **kwargs): pass
    nn = types.SimpleNamespace(Module=_MockModule)


if TORCH_AVAILABLE:
    class GraphConvLayer(nn.Module):
        """
        Graph Convolutional Layer based on Kipf & Welling (2017):
        Z = D^(-1/2) * (A + I) * D^(-1/2) * X * W + b
        Supports batch processing: [Batch, Nodes, In_Features] -> [Batch, Nodes, Out_Features]
        """
        def __init__(self, in_features: int, out_features: int, bias: bool = True):
            super().__init__()
            self.in_features = in_features
            self.out_features = out_features
            self.weight = nn.Parameter(torch.empty(in_features, out_features))
            if bias:
                self.bias = nn.Parameter(torch.empty(out_features))
            else:
                self.register_parameter('bias', None)
            self.reset_parameters()

        def reset_parameters(self):
            nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5) if 'math' in globals() else 2.236)
            if self.bias is not None:
                nn.init.zeros_(self.bias)

        def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
            """
            Args:
                x: [Batch, N, In_Features] or [N, In_Features]
                adj: [N, N] normalized adjacency matrix
            Returns:
                [Batch, N, Out_Features] or [N, Out_Features]
            """
            if x.dim() == 2:
                # [N, In_Features] @ [In_Features, Out_Features] -> [N, Out_Features]
                support = torch.matmul(x, self.weight)
                # [N, N] @ [N, Out_Features] -> [N, Out_Features]
                output = torch.matmul(adj, support)
                if self.bias is not None:
                    output = output + self.bias
                return output
            elif x.dim() == 3:
                # [Batch, N, In_Features] @ [In_Features, Out_Features] -> [Batch, N, Out_Features]
                support = torch.matmul(x, self.weight)
                # adj: [N, N], support: [B, N, Out_Features] -> [B, N, Out_Features]
                output = torch.einsum('nm, bmf -> bnf', adj, support)
                if self.bias is not None:
                    output = output + self.bias
                return output
            else:
                raise ValueError(f"Expected 2D or 3D tensor, got shape {x.shape}")


    class SpatialGNNEncoder(nn.Module):
        """
        Multi-layer Graph Neural Network for spatial dependency extraction
        across intersections and road corridors.
        """
        def __init__(
            self,
            in_features: int,
            hidden_features: int = 64,
            out_features: int = 64,
            num_layers: int = 2,
            dropout: float = 0.1
        ):
            super().__init__()
            self.layers = nn.ModuleList()
            self.norms = nn.ModuleList()
            self.dropout = nn.Dropout(dropout)

            # First layer
            self.layers.append(GraphConvLayer(in_features, hidden_features))
            self.norms.append(nn.LayerNorm(hidden_features))

            # Intermediate layers
            for _ in range(num_layers - 2):
                self.layers.append(GraphConvLayer(hidden_features, hidden_features))
                self.norms.append(nn.LayerNorm(hidden_features))

            # Final layer
            if num_layers > 1:
                self.layers.append(GraphConvLayer(hidden_features, out_features))
                self.norms.append(nn.LayerNorm(out_features))

        def forward(self, x: torch.Tensor, adj: torch.Tensor) -> torch.Tensor:
            """
            Args:
                x: [Batch, N, in_features] or [N, in_features]
                adj: [N, N] normalized adjacency matrix
            Returns:
                Spatial embeddings [Batch, N, out_features]
            """
            h = x
            for i, layer in enumerate(self.layers):
                residual = h if h.shape[-1] == layer.out_features else None
                h = layer(h, adj)
                h = self.norms[i](h)
                h = F.leaky_relu(h, negative_slope=0.2)
                h = self.dropout(h)
                if residual is not None:
                    h = h + residual
            return h

else:
    # Pure Python / Numpy fallback for environments without PyTorch
    class GraphConvLayer:
        def __init__(self, in_features: int, out_features: int):
            self.in_features = in_features
            self.out_features = out_features
            self.weight = np.random.randn(in_features, out_features) * 0.1
            self.bias = np.zeros(out_features)

        def forward(self, x: np.ndarray, adj: np.ndarray) -> np.ndarray:
            if x.ndim == 2:
                support = np.matmul(x, self.weight)
                return np.matmul(adj, support) + self.bias
            elif x.ndim == 3:
                support = np.matmul(x, self.weight)
                return np.einsum('nm, bmf -> bnf', adj, support) + self.bias

    class SpatialGNNEncoder:
        def __init__(self, in_features: int, hidden_features: int = 64, out_features: int = 64):
            self.layer1 = GraphConvLayer(in_features, hidden_features)
            self.layer2 = GraphConvLayer(hidden_features, out_features)

        def forward(self, x: np.ndarray, adj: np.ndarray) -> np.ndarray:
            h1 = np.maximum(0, self.layer1.forward(x, adj))
            h2 = np.maximum(0, self.layer2.forward(h1, adj))
            return h2

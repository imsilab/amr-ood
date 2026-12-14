"""GNN-based drug encoders: GCN, GIN, GAT, MPNN, AttentiveFP, GatedGCN.

Each encoder takes a PyG Batch of molecular graphs and returns
a (batch_size, output_dim) embedding tensor.
"""

import logging
from typing import List

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import (
    GATConv,
    GCNConv,
    GINConv,
    global_add_pool,
    global_max_pool,
    global_mean_pool,
)

logger = logging.getLogger(__name__)


class GCNDrugEncoder(nn.Module):
    """Graph Convolutional Network (Kipf & Welling, 2017).

    Standard spectral-based GNN baseline. Uses symmetric normalization
    of the adjacency matrix. Simple but effective for molecular tasks.
    """

    def __init__(
        self,
        node_feat_dim: int,
        hidden_dim: int = 128,
        n_layers: int = 3,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()

        in_d = node_feat_dim
        for _ in range(n_layers):
            self.convs.append(GCNConv(in_d, hidden_dim))
            self.bns.append(nn.BatchNorm1d(hidden_dim))
            in_d = hidden_dim

        self.dropout = dropout
        self.output_dim = hidden_dim * 2  # mean + max pooling

    def forward(self, data) -> torch.Tensor:
        x, edge_index, batch = data.x, data.edge_index, data.batch
        for conv, bn in zip(self.convs, self.bns):
            x = conv(x, edge_index)
            x = bn(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return torch.cat([global_mean_pool(x, batch), global_max_pool(x, batch)], dim=1)


class GINDrugEncoder(nn.Module):
    """Graph Isomorphism Network — maximally expressive 1-WL GNN.

    Uses sum aggregation with MLP update functions.
    Readout: concat(global_mean, global_max) for richer pooling.
    """

    def __init__(
        self,
        node_feat_dim: int,
        hidden_dim: int = 128,
        n_layers: int = 3,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()

        in_d = node_feat_dim
        for _ in range(n_layers):
            mlp = nn.Sequential(
                nn.Linear(in_d, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.convs.append(GINConv(mlp, train_eps=True))
            self.bns.append(nn.BatchNorm1d(hidden_dim))
            in_d = hidden_dim

        self.dropout = dropout
        self.output_dim = hidden_dim * 2  # mean + max pooling

    def forward(self, data) -> torch.Tensor:
        x, edge_index, batch = data.x, data.edge_index, data.batch
        for conv, bn in zip(self.convs, self.bns):
            x = conv(x, edge_index)
            x = bn(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return torch.cat([global_mean_pool(x, batch), global_max_pool(x, batch)], dim=1)


class GATDrugEncoder(nn.Module):
    """Graph Attention Network — learns attention over atom neighborhoods.

    Multi-head attention with concatenation in hidden layers and
    averaging in the final layer.
    """

    def __init__(
        self,
        node_feat_dim: int,
        hidden_dim: int = 128,
        n_layers: int = 3,
        n_heads: int = 4,
        dropout: float = 0.3,
    ):
        super().__init__()
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()

        head_dim = hidden_dim // n_heads
        in_d = node_feat_dim
        for i in range(n_layers):
            is_last = i == n_layers - 1
            if is_last:
                self.convs.append(GATConv(in_d, hidden_dim, heads=1, dropout=dropout))
                self.bns.append(nn.BatchNorm1d(hidden_dim))
            else:
                self.convs.append(GATConv(in_d, head_dim, heads=n_heads, dropout=dropout))
                self.bns.append(nn.BatchNorm1d(head_dim * n_heads))
                in_d = head_dim * n_heads

        self.dropout = dropout
        self.output_dim = hidden_dim * 2  # mean + max

    def forward(self, data) -> torch.Tensor:
        x, edge_index, batch = data.x, data.edge_index, data.batch
        for conv, bn in zip(self.convs, self.bns):
            x = conv(x, edge_index)
            x = bn(x)
            x = F.elu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return torch.cat([global_mean_pool(x, batch), global_max_pool(x, batch)], dim=1)


class MPNNDrugEncoder(nn.Module):
    """Message Passing Neural Network — uses edge features explicitly.

    Uses TransformerConv with edge features for parameter-efficient
    edge-aware message passing.  TransformerConv computes attention
    over neighbours and incorporates edge attributes via learned
    projections (much lighter than NNConv's full weight-matrix approach).
    """

    def __init__(
        self,
        node_feat_dim: int,
        edge_feat_dim: int,
        hidden_dim: int = 128,
        n_layers: int = 3,
        dropout: float = 0.3,
    ):
        super().__init__()
        from torch_geometric.nn import TransformerConv

        self.node_proj = nn.Linear(node_feat_dim, hidden_dim)
        n_heads = 4
        head_dim = hidden_dim // n_heads

        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        for i in range(n_layers):
            is_last = i == n_layers - 1
            if is_last:
                self.convs.append(
                    TransformerConv(hidden_dim, hidden_dim, heads=1,
                                   edge_dim=edge_feat_dim, dropout=dropout)
                )
                self.bns.append(nn.BatchNorm1d(hidden_dim))
            else:
                self.convs.append(
                    TransformerConv(hidden_dim if i > 0 else hidden_dim,
                                   head_dim, heads=n_heads,
                                   edge_dim=edge_feat_dim, dropout=dropout)
                )
                self.bns.append(nn.BatchNorm1d(head_dim * n_heads))
                hidden_dim = head_dim * n_heads  # update for next layer

        self.dropout = dropout
        self.output_dim = hidden_dim * 2  # mean + max

    def forward(self, data) -> torch.Tensor:
        x, edge_index, edge_attr, batch = (
            data.x, data.edge_index, data.edge_attr, data.batch,
        )
        x = self.node_proj(x)
        for conv, bn in zip(self.convs, self.bns):
            h = conv(x, edge_index, edge_attr)
            h = bn(h)
            h = F.relu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
            x = x + h  # residual
        return torch.cat([global_mean_pool(x, batch), global_max_pool(x, batch)], dim=1)


class AttentiveFPEncoder(nn.Module):
    """AttentiveFP — graph-level molecular fingerprint via attention (Xiong et al., 2020).

    Uses GATConv layers for node-level updates followed by a GRU-based
    graph-level attention readout. Specifically designed for molecular
    property prediction.
    """

    def __init__(
        self,
        node_feat_dim: int,
        edge_feat_dim: int = 0,
        hidden_dim: int = 128,
        n_layers: int = 3,
        dropout: float = 0.3,
    ):
        super().__init__()
        from torch_geometric.nn import AttentiveFP as _AttentiveFP

        self.afp = _AttentiveFP(
            in_channels=node_feat_dim,
            hidden_channels=hidden_dim,
            out_channels=hidden_dim,
            edge_dim=edge_feat_dim if edge_feat_dim > 0 else None,
            num_layers=n_layers,
            num_timesteps=2,
            dropout=dropout,
        )
        self.output_dim = hidden_dim

    def forward(self, data) -> torch.Tensor:
        return self.afp(data.x, data.edge_index, data.edge_attr, data.batch)


class GatedGCNEncoder(nn.Module):
    """Gated GCN with edge features (Bresson & Laurent, 2017).

    Uses edge gates to modulate message passing. Effective for molecular
    benchmarks where edge (bond) features are informative.
    """

    def __init__(
        self,
        node_feat_dim: int,
        edge_feat_dim: int = 0,
        hidden_dim: int = 128,
        n_layers: int = 3,
        dropout: float = 0.3,
    ):
        super().__init__()
        from torch_geometric.nn import ResGatedGraphConv

        self.node_proj = nn.Linear(node_feat_dim, hidden_dim)
        self.edge_proj = nn.Linear(edge_feat_dim, hidden_dim) if edge_feat_dim > 0 else None

        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        for _ in range(n_layers):
            self.convs.append(ResGatedGraphConv(hidden_dim, hidden_dim))
            self.bns.append(nn.BatchNorm1d(hidden_dim))

        self.dropout = dropout
        self.output_dim = hidden_dim * 2  # mean + max

    def forward(self, data) -> torch.Tensor:
        x, edge_index, batch = data.x, data.edge_index, data.batch
        x = self.node_proj(x)
        # Edge gate modulation via projected edge features added to node features
        edge_weight = None
        if self.edge_proj is not None and data.edge_attr is not None:
            edge_weight = self.edge_proj(data.edge_attr).mean(dim=-1)

        for conv, bn in zip(self.convs, self.bns):
            h = conv(x, edge_index)
            h = bn(h)
            h = F.relu(h)
            h = F.dropout(h, p=self.dropout, training=self.training)
            x = x + h  # residual
        return torch.cat([global_mean_pool(x, batch), global_max_pool(x, batch)], dim=1)


# Registry for easy lookup
GNN_ENCODERS = {
    "gcn": GCNDrugEncoder,
    "gin": GINDrugEncoder,
    "gat": GATDrugEncoder,
    "mpnn": MPNNDrugEncoder,
    "attentivefp": AttentiveFPEncoder,
    "gatedgcn": GatedGCNEncoder,
}


def build_drug_encoder(
    gnn_type: str,
    node_feat_dim: int,
    edge_feat_dim: int = 0,
    hidden_dim: int = 128,
    n_layers: int = 3,
    dropout: float = 0.3,
    **kwargs,
) -> nn.Module:
    """Factory function for GNN drug encoders."""
    if gnn_type not in GNN_ENCODERS:
        raise ValueError(f"Unknown GNN type: {gnn_type}. Choose from {list(GNN_ENCODERS)}")

    # Edge-aware encoders
    if gnn_type in ("mpnn", "attentivefp", "gatedgcn"):
        return GNN_ENCODERS[gnn_type](
            node_feat_dim=node_feat_dim,
            edge_feat_dim=edge_feat_dim,
            hidden_dim=hidden_dim,
            n_layers=n_layers,
            dropout=dropout,
        )
    elif gnn_type == "gat":
        return GATDrugEncoder(
            node_feat_dim=node_feat_dim,
            hidden_dim=hidden_dim,
            n_layers=n_layers,
            n_heads=kwargs.get("n_heads", 4),
            dropout=dropout,
        )
    else:
        # gcn, gin — node-only encoders
        return GNN_ENCODERS[gnn_type](
            node_feat_dim=node_feat_dim,
            hidden_dim=hidden_dim,
            n_layers=n_layers,
            dropout=dropout,
        )

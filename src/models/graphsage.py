"""GraphSAGE (Hamilton et al., 2017).

Uzorkovanje susjeda + naucena agregacija (MEAN, MAX ili LSTM).
Za jednostavnost koristimo full-batch (bez uzorkovanja) ovdje -
ponasa se kao GraphSAGE s svim susjedima. To je OK za Cora/Citeseer/PubMed.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv


class GraphSAGE(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, num_layers=2,
                 aggregator='mean', dropout=0.5):
        """
        Args:
            in_dim: ulazna dimenzija
            hidden_dim: skrivena dimenzija
            out_dim: broj klasa
            num_layers: broj SAGE slojeva (>=1)
            aggregator: 'mean', 'max' ili 'lstm'
            dropout: vjerojatnost dropouta
        """
        super().__init__()
        assert num_layers >= 1
        assert aggregator in ('mean', 'max', 'lstm')
        self.num_layers = num_layers
        self.dropout = dropout

        # PyG SAGEConv prima 'aggr' parametar
        aggr_map = {'mean': 'mean', 'max': 'max', 'lstm': 'lstm'}
        aggr = aggr_map[aggregator]

        self.convs = nn.ModuleList()
        if num_layers == 1:
            self.convs.append(SAGEConv(in_dim, out_dim, aggr=aggr))
        else:
            self.convs.append(SAGEConv(in_dim, hidden_dim, aggr=aggr))
            for _ in range(num_layers - 2):
                self.convs.append(SAGEConv(hidden_dim, hidden_dim, aggr=aggr))
            self.convs.append(SAGEConv(hidden_dim, out_dim, aggr=aggr))

    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x  # logiti

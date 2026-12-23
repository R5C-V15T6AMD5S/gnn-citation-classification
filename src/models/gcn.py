"""GCN - Graph Convolutional Network (Kipf & Welling, 2017).

Svaki sloj: H^(l+1) = sigma(D^-1/2 (A+I) D^-1/2 H^(l) W^(l))
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv


class GCN(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, num_layers=2, dropout=0.5):
        """
        Args:
            in_dim: dimenzija ulaznih znacajki (npr. 1433 za Coru)
            hidden_dim: skrivena dimenzija (npr. 16)
            out_dim: broj klasa (npr. 7 za Coru)
            num_layers: broj GCN slojeva (>=1). 2 je standard.
                        Vise slojeva demonstrira over-smoothing.
            dropout: vjerojatnost dropouta
        """
        super().__init__()
        assert num_layers >= 1
        self.num_layers = num_layers
        self.dropout = dropout

        self.convs = nn.ModuleList()
        if num_layers == 1:
            self.convs.append(GCNConv(in_dim, out_dim))
        else:
            # Ulazni sloj
            self.convs.append(GCNConv(in_dim, hidden_dim))
            # Skriveni slojevi
            for _ in range(num_layers - 2):
                self.convs.append(GCNConv(hidden_dim, hidden_dim))
            # Izlazni sloj
            self.convs.append(GCNConv(hidden_dim, out_dim))

    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x  # logiti, bez softmaxa (koristi se CrossEntropyLoss)

"""GAT - Graph Attention Network (Velickovic et al., 2018).

Svaki sloj: mehanizam paznje po bridu.
   alpha_ij = softmax(LeakyReLU(a^T [W h_i || W h_j]))
   h_i' = sigma(sum_j alpha_ij W h_j)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv


class GAT(nn.Module):
    def __init__(self, in_dim, hidden_dim, out_dim, num_layers=2,
                 num_heads=8, dropout=0.6):
        """
        Args:
            in_dim: dimenzija ulaznih znacajki
            hidden_dim: skrivena dimenzija PO GLAVI (ne ukupno)
            out_dim: broj klasa
            num_layers: broj GAT slojeva (>=1)
            num_heads: broj glava paznje po sloju
            dropout: vjerojatnost dropouta
        """
        super().__init__()
        assert num_layers >= 1
        self.num_layers = num_layers
        self.dropout = dropout

        self.convs = nn.ModuleList()

        if num_layers == 1:
            self.convs.append(GATConv(
                in_dim, out_dim,
                heads=1, concat=False,
                dropout=dropout
            ))
        else:
            # Ulazni + skriveni slojevi: konkateniraj glave
            self.convs.append(GATConv(
                in_dim, hidden_dim,
                heads=num_heads, concat=True,
                dropout=dropout
            ))
            for _ in range(num_layers - 2):
                self.convs.append(GATConv(
                    hidden_dim * num_heads, hidden_dim,
                    heads=num_heads, concat=True,
                    dropout=dropout
                ))
            # Izlazni sloj: uprosjeci glave (concat=False)
            self.convs.append(GATConv(
                hidden_dim * num_heads, out_dim,
                heads=1, concat=False,
                dropout=dropout
            ))

    def forward(self, x, edge_index):
        for i, conv in enumerate(self.convs):
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = conv(x, edge_index)
            if i < len(self.convs) - 1:
                x = F.elu(x)
        return x  # logiti

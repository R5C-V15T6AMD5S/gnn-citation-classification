"""GNN modeli i MLP baseline."""
from .gcn import GCN
from .gat import GAT
from .graphsage import GraphSAGE
from .mlp import MLP


def build_model(name: str, in_dim: int, out_dim: int, config: dict):
    """Factory: vrati model prema imenu iz configa."""
    name = name.lower()
    if name == 'gcn':
        return GCN(
            in_dim=in_dim,
            hidden_dim=config['hidden_dim'],
            out_dim=out_dim,
            num_layers=config.get('num_layers', 2),
            dropout=config.get('dropout', 0.5),
        )
    elif name == 'gat':
        return GAT(
            in_dim=in_dim,
            hidden_dim=config['hidden_dim'],
            out_dim=out_dim,
            num_layers=config.get('num_layers', 2),
            num_heads=config.get('num_heads', 8),
            dropout=config.get('dropout', 0.6),
        )
    elif name == 'graphsage':
        return GraphSAGE(
            in_dim=in_dim,
            hidden_dim=config['hidden_dim'],
            out_dim=out_dim,
            num_layers=config.get('num_layers', 2),
            aggregator=config.get('aggregator', 'mean'),
            dropout=config.get('dropout', 0.5),
        )
    elif name == 'mlp':
        return MLP(
            in_dim=in_dim,
            hidden_dim=config['hidden_dim'],
            out_dim=out_dim,
            num_layers=config.get('num_layers', 2),
            dropout=config.get('dropout', 0.5),
        )
    else:
        raise ValueError(f"Nepoznat model: {name}")


__all__ = ['GCN', 'GAT', 'GraphSAGE', 'MLP', 'build_model']

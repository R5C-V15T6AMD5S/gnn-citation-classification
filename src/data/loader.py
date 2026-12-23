"""Ucitavanje citatnih mreza (Cora, Citeseer, PubMed)."""

from torch_geometric.datasets import Planetoid
import torch_geometric.transforms as T


# Mapiranje imena skupa na kanonski oblik + info
DATASET_INFO = {
    'cora':     {'name': 'Cora',     'num_classes': 7, 'num_features': 1433},
    'citeseer': {'name': 'Citeseer', 'num_classes': 6, 'num_features': 3703},
    'pubmed':   {'name': 'PubMed',   'num_classes': 3, 'num_features': 500},
}


def load_dataset(name: str, root: str = 'data/'):
    """
    Ucitaj Planetoid skup. Preuzima automatski ako ne postoji.

    Args:
        name: 'Cora', 'Citeseer' ili 'PubMed' (case-insensitive)
        root: folder gdje se spremaju podaci

    Returns:
        dataset: torch_geometric.datasets.Planetoid objekt
                 dataset[0] je Data objekt s:
                   - x: značajke čvorova [N, F]
                   - edge_index: bridovi [2, E]
                   - y: oznake [N]
                   - train_mask, val_mask, test_mask: bool maske
    """
    key = name.lower()
    if key not in DATASET_INFO:
        raise ValueError(f"Nepoznat skup: {name}. Dostupno: {list(DATASET_INFO.keys())}")

    canonical_name = DATASET_INFO[key]['name']

    dataset = Planetoid(
        root=root,
        name=canonical_name,
        transform=T.NormalizeFeatures()  # row-normalize znacajki
    )
    return dataset


if __name__ == '__main__':
    # Smoke test: preuzmi sva tri skupa i ispisi osnovne info
    for name in ['Cora', 'Citeseer', 'PubMed']:
        print(f"\n=== {name} ===")
        ds = load_dataset(name)
        data = ds[0]
        print(f"  Cvorovi:     {data.num_nodes}")
        print(f"  Bridovi:     {data.num_edges}")
        print(f"  Znacajke:    {data.num_node_features}")
        print(f"  Klase:       {ds.num_classes}")
        print(f"  Train/val/test: {data.train_mask.sum().item()}/"
              f"{data.val_mask.sum().item()}/{data.test_mask.sum().item()}")

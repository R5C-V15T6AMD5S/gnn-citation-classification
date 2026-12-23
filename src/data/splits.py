"""Alternativne podjele podataka (random split)."""

import torch


def apply_random_split(data, train_ratio: float = 0.1, val_ratio: float = 0.1,
                       seed: int = 0):
    """
    Zamijeni Planetoid train/val/test maske sa slucajnom podjelom.

    Shchur et al. (2018) su pokazali da standardni Planetoid split sustavno
    favorizira neke modele. Random split daje realisticniju sliku.

    Args:
        data: torch_geometric.data.Data objekt (modificira se in-place)
        train_ratio: udio train skupa (default 10%)
        val_ratio: udio val skupa (default 10%)
        seed: za reproducibilnost
    Returns:
        data: isti objekt s novim maskama
    """
    N = data.num_nodes
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(N, generator=g)

    n_train = int(N * train_ratio)
    n_val = int(N * val_ratio)

    train_idx = perm[:n_train]
    val_idx = perm[n_train:n_train + n_val]
    test_idx = perm[n_train + n_val:]

    train_mask = torch.zeros(N, dtype=torch.bool)
    val_mask = torch.zeros(N, dtype=torch.bool)
    test_mask = torch.zeros(N, dtype=torch.bool)

    train_mask[train_idx] = True
    val_mask[val_idx] = True
    test_mask[test_idx] = True

    data.train_mask = train_mask
    data.val_mask = val_mask
    data.test_mask = test_mask
    return data

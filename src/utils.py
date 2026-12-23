"""Pomocne funkcije: seedovi, logging, YAML učitavanje."""

import os
import random
import yaml
import logging
import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Postavi sve seedove za reproducibilnost."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    # Deterministicki algoritmi
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_config(path: str) -> dict:
    """Ucitaj YAML config fajl."""
    with open(path, 'r') as f:
        return yaml.safe_load(f)


def setup_logger(name: str, log_file: str = None, level=logging.INFO):
    """Stvori logger koji pise u konzolu i opcionalno u fajl."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.handlers.clear()

    formatter = logging.Formatter(
        '%(asctime)s | %(levelname)s | %(message)s',
        datefmt='%H:%M:%S'
    )

    # Konzola
    console = logging.StreamHandler()
    console.setFormatter(formatter)
    logger.addHandler(console)

    # Fajl (ako je zadan)
    if log_file:
        os.makedirs(os.path.dirname(log_file), exist_ok=True)
        fh = logging.FileHandler(log_file, mode='w')
        fh.setFormatter(formatter)
        logger.addHandler(fh)

    return logger


def count_parameters(model: torch.nn.Module) -> int:
    """Vrati broj trenabilnih parametara modela."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_device() -> torch.device:
    """Vrati CUDA ako je dostupno, inace CPU."""
    return torch.device('cuda' if torch.cuda.is_available() else 'cpu')

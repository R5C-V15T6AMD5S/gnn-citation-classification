"""Evaluacija istreniranog checkpointa + generiranje confusion matrice.

Primjer:
    python -m src.eval --checkpoint checkpoints/gcn_cora_seed0.pt
"""

import os
import argparse
import torch
import numpy as np
from sklearn.metrics import (accuracy_score, f1_score, classification_report,
                             confusion_matrix)
from src.data import load_dataset, apply_random_split
from src.models import build_model
from src.utils import get_device


def load_checkpoint(path: str):
    """Vrati (model_state_dict, meta) iz checkpointa."""
    ckpt = torch.load(path, map_location='cpu', weights_only=False)
    return ckpt


def evaluate_checkpoint(ckpt_path: str, plot_confusion: bool = True,
                        output_dir: str = 'results/figures'):
    device = get_device()
    ckpt = load_checkpoint(ckpt_path)

    # Rekonstruiraj model
    model = build_model(
        name=ckpt['config']['model'],
        in_dim=ckpt['num_features'],
        out_dim=ckpt['num_classes'],
        config=ckpt['config']
    )
    model.load_state_dict(ckpt['model_state'])
    model = model.to(device).eval()

    # Ucitaj podatke
    dataset = load_dataset(ckpt['dataset'])
    data = dataset[0]
    if ckpt.get('split') == 'random':
        data = apply_random_split(data, seed=ckpt['seed'])
    data = data.to(device)

    with torch.no_grad():
        out = model(data.x, data.edge_index)
        pred = out[data.test_mask].argmax(dim=1).cpu().numpy()
        y_true = data.y[data.test_mask].cpu().numpy()

    acc = accuracy_score(y_true, pred)
    f1 = f1_score(y_true, pred, average='macro', zero_division=0)

    print(f"\n=== Evaluacija: {os.path.basename(ckpt_path)} ===")
    print(f"Dataset:   {ckpt['dataset']}")
    print(f"Model:     {ckpt['config']['model']}")
    print(f"Seed:      {ckpt['seed']}")
    print(f"Split:     {ckpt.get('split', 'planetoid')}")
    print(f"Test accuracy: {acc:.4f}")
    print(f"Test macro-F1: {f1:.4f}")
    print("\nClassification report:")
    print(classification_report(y_true, pred, zero_division=0))

    # Confusion matrix
    if plot_confusion:
        try:
            import matplotlib.pyplot as plt
            import seaborn as sns
            cm = confusion_matrix(y_true, pred)
            fig, ax = plt.subplots(figsize=(8, 6))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
            ax.set_xlabel('Predviđeno')
            ax.set_ylabel('Stvarno')
            ax.set_title(f"Confusion matrix — {ckpt['config']['model'].upper()} "
                         f"na {ckpt['dataset']}")
            os.makedirs(output_dir, exist_ok=True)
            fname = (f"cm_{ckpt['config']['model']}_"
                     f"{ckpt['dataset'].lower()}_seed{ckpt['seed']}.png")
            out_path = os.path.join(output_dir, fname)
            plt.tight_layout()
            plt.savefig(out_path, dpi=150)
            plt.close()
            print(f"\nConfusion matrica spremljena: {out_path}")
        except ImportError:
            print("Instaliraj matplotlib + seaborn za confusion matricu.")

    return {'accuracy': acc, 'f1': f1, 'y_true': y_true, 'y_pred': pred}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True,
                        help='Put do .pt fajla')
    parser.add_argument('--no-plot', action='store_true',
                        help='Preskoci confusion matricu')
    args = parser.parse_args()

    evaluate_checkpoint(args.checkpoint, plot_confusion=not args.no_plot)


if __name__ == '__main__':
    main()

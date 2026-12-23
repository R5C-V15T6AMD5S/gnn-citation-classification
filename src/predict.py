"""Inferencija za pojedinacni cvor.

Primjer:
    python -m src.predict --checkpoint checkpoints/gcn_cora_seed0.pt --node-id 1234
"""

import argparse
import torch
import torch.nn.functional as F
from src.data import load_dataset
from src.models import build_model
from src.utils import get_device


# Imena klasa po skupu (iz originalnih skupova podataka)
CLASS_NAMES = {
    'Cora': ['Case_Based', 'Genetic_Algorithms', 'Neural_Networks',
             'Probabilistic_Methods', 'Reinforcement_Learning',
             'Rule_Learning', 'Theory'],
    'Citeseer': ['Agents', 'AI', 'DB', 'IR', 'ML', 'HCI'],
    'PubMed': ['Diabetes_Mellitus_Experimental',
               'Diabetes_Mellitus_Type_1',
               'Diabetes_Mellitus_Type_2'],
}


def predict_node(ckpt_path: str, node_id: int):
    device = get_device()
    ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)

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
    data = dataset[0].to(device)

    if node_id < 0 or node_id >= data.num_nodes:
        raise ValueError(f"Node ID mora biti u rasponu [0, {data.num_nodes - 1}]")

    # Inferencija
    with torch.no_grad():
        logits = model(data.x, data.edge_index)
        probs = F.softmax(logits[node_id], dim=0).cpu().numpy()

    true_label = data.y[node_id].item()
    pred_label = probs.argmax()
    class_names = CLASS_NAMES.get(ckpt['dataset'],
                                  [f"class_{i}" for i in range(len(probs))])

    # Ispis
    print(f"\n=== Predikcija za rad #{node_id} u {ckpt['dataset']} ===")
    print(f"Model: {ckpt['config']['model'].upper()} (seed {ckpt['seed']})")
    print(f"\nStvarna klasa: {class_names[true_label]}")
    print(f"Predvidjena:   {class_names[pred_label]} "
          f"({'TOCNO' if pred_label == true_label else 'KRIVO'})")
    print(f"\nVjerojatnosti po klasama:")

    # Sortiraj od najvece ka najmanjoj
    sorted_idx = probs.argsort()[::-1]
    for i, idx in enumerate(sorted_idx):
        mark = ' <- PREDIKCIJA' if idx == pred_label else ''
        true_mark = ' *' if idx == true_label else ''
        print(f"  {class_names[idx]:30s} → {probs[idx]:.4f}{mark}{true_mark}")

    print(f"\n* = stvarna klasa")
    return probs, true_label, pred_label


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--node-id', type=int, required=True,
                        help='ID cvora (indeks u grafu)')
    args = parser.parse_args()
    predict_node(args.checkpoint, args.node_id)


if __name__ == '__main__':
    main()

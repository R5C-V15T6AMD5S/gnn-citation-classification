"""Trening petlja za jedan eksperiment.

Primjer:
    python -m src.train --config configs/gcn.yaml --dataset Cora --seed 0
"""

import os
import argparse
import csv
import time
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score, accuracy_score

from src.utils import set_seed, load_config, setup_logger, count_parameters, get_device
from src.data import load_dataset, apply_random_split
from src.models import build_model


def train_epoch(model, data, optimizer):
    model.train()
    optimizer.zero_grad()
    out = model(data.x, data.edge_index)
    loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask])
    loss.backward()
    optimizer.step()
    return loss.item()


@torch.no_grad()
def evaluate(model, data, mask):
    """Vrati (accuracy, macro-F1) na danoj maski."""
    model.eval()
    out = model(data.x, data.edge_index)
    pred = out[mask].argmax(dim=1)
    y_true = data.y[mask].cpu().numpy()
    y_pred = pred.cpu().numpy()
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
    return acc, f1


def run_one_experiment(config: dict, dataset_name: str, seed: int,
                       split: str = 'planetoid',
                       num_layers_override: int = None,
                       save_checkpoint: bool = True,
                       verbose: bool = False) -> dict:
    """
    Pokreni jedan trening + evaluacija.
    Trenira PUNIH `epochs` epoha (bez early stoppinga).
    Vraca najbolji test acc/f1 iz iteracije s najboljim val_acc
    (standardno 'validation-based model selection' iz Kipf 2017).

    Returns:
        dict s kljucevima: test_acc, test_f1, val_acc, val_f1, best_epoch, train_time
    """
    set_seed(seed)
    device = get_device()

    # 1) Ucitaj podatke
    dataset = load_dataset(dataset_name)
    data = dataset[0]
    if split == 'random':
        data = apply_random_split(data, seed=seed)
    data = data.to(device)

    # 2) Napravi model
    model_cfg = dict(config)  # copy
    if num_layers_override is not None:
        model_cfg['num_layers'] = num_layers_override

    model = build_model(
        name=config['model'],
        in_dim=dataset.num_features,
        out_dim=dataset.num_classes,
        config=model_cfg
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config['learning_rate'],
        weight_decay=config['weight_decay']
    )

    # 3) Trening - PUNIH 200 epoha, prati najbolji val_acc model
    # Validation-based model selection (bez early stoppinga).
    best_val_acc = 0.0
    best_test_acc = 0.0
    best_test_f1 = 0.0
    best_val_f1 = 0.0
    best_epoch = 0
    best_model_state = None

    t0 = time.time()
    for epoch in range(1, config['epochs'] + 1):
        loss = train_epoch(model, data, optimizer)
        val_acc, val_f1 = evaluate(model, data, data.val_mask)
        test_acc, test_f1 = evaluate(model, data, data.test_mask)

        # Pamti NAJBOLJI model (po val_acc)
        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_val_f1 = val_f1
            best_test_acc = test_acc
            best_test_f1 = test_f1
            best_epoch = epoch
            if save_checkpoint:
                best_model_state = {k: v.cpu().clone()
                                    for k, v in model.state_dict().items()}

        if verbose and epoch % 20 == 0:
            print(f"  epoch {epoch:3d} | loss {loss:.4f} | "
                  f"val acc {val_acc:.4f} | test acc {test_acc:.4f} "
                  f"| best val {best_val_acc:.4f} @ ep {best_epoch}")

    train_time = time.time() - t0

    # Spremi checkpoint najboljeg modela (na kraju)
    if save_checkpoint and best_model_state is not None:
        os.makedirs('checkpoints', exist_ok=True)
        layers_tag = f"_L{model_cfg['num_layers']}" if num_layers_override else ""
        split_tag = f"_{split}" if split != 'planetoid' else ""
        ckpt_name = (f"{config['model']}_{dataset_name.lower()}"
                     f"_seed{seed}{layers_tag}{split_tag}.pt")
        torch.save({
            'model_state': best_model_state,
            'config': model_cfg,
            'dataset': dataset_name,
            'seed': seed,
            'split': split,
            'num_features': dataset.num_features,
            'num_classes': dataset.num_classes,
            'best_epoch': best_epoch,
            'best_val_acc': best_val_acc,
            'best_test_acc': best_test_acc,
        }, f"checkpoints/{ckpt_name}")

    return {
        'model': config['model'],
        'dataset': dataset_name,
        'seed': seed,
        'split': split,
        'num_layers': model_cfg['num_layers'],
        'test_acc': best_test_acc,
        'test_f1': best_test_f1,
        'val_acc': best_val_acc,
        'val_f1': best_val_f1,
        'best_epoch': best_epoch,
        'train_time': train_time,
        'num_params': count_parameters(model),
    }


def append_result_to_csv(result: dict, csv_path: str):
    """Dopisi jedan rezultat u CSV. Stvori fajl s headerom ako ne postoji."""
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    file_exists = os.path.exists(csv_path)
    with open(csv_path, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(result.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(result)


def main():
    parser = argparse.ArgumentParser(description="GNN trening")
    parser.add_argument('--config', required=True, help='Put do YAML configa')
    parser.add_argument('--dataset', required=True,
                        choices=['Cora', 'Citeseer', 'PubMed'])
    parser.add_argument('--seed', type=int, default=None,
                        help='Seed (ako je dat, pokrece samo jedan run; '
                             'inace sve seedove iz configa)')
    parser.add_argument('--split', default='planetoid',
                        choices=['planetoid', 'random'])
    parser.add_argument('--num-layers', type=int, default=None,
                        help='Override broja slojeva (za ablaciju dubine)')
    parser.add_argument('--output-csv', default='results/tables/main_results.csv',
                        help='Gdje spremati rezultate')
    parser.add_argument('--no-save', action='store_true',
                        help='Ne spremaj checkpointove')
    parser.add_argument('--verbose', action='store_true')
    args = parser.parse_args()

    config = load_config(args.config)
    seeds = [args.seed] if args.seed is not None else config['seeds']

    logger = setup_logger('train')
    logger.info(f"Model: {config['model']} | Dataset: {args.dataset} | "
                f"Split: {args.split} | Seeds: {seeds}")

    results = []
    for seed in seeds:
        logger.info(f"--- Seed {seed} ---")
        r = run_one_experiment(
            config=config,
            dataset_name=args.dataset,
            seed=seed,
            split=args.split,
            num_layers_override=args.num_layers,
            save_checkpoint=not args.no_save,
            verbose=args.verbose,
        )
        logger.info(f"  test_acc={r['test_acc']:.4f} test_f1={r['test_f1']:.4f} "
                    f"(best epoch {r['best_epoch']}/{config['epochs']}, "
                    f"{r['train_time']:.1f}s)")
        results.append(r)
        append_result_to_csv(r, args.output_csv)

    # Sazetak (ako vise seedova)
    if len(results) > 1:
        import statistics
        accs = [r['test_acc'] for r in results]
        f1s = [r['test_f1'] for r in results]
        logger.info(f"=== Sazetak {len(results)} runova ===")
        logger.info(f"  test accuracy: {statistics.mean(accs):.4f} "
                    f"± {statistics.stdev(accs):.4f}")
        logger.info(f"  test macro-F1: {statistics.mean(f1s):.4f} "
                    f"± {statistics.stdev(f1s):.4f}")


if __name__ == '__main__':
    main()

# Arhitektura koda

Ovaj dokument objašnjava **kako je kod organiziran** i **gdje što ide**.

## Protok podataka

```
         configs/*.yaml                data/
              │                          │
              ▼                          ▼
         ┌─────────────────────────────────────┐
         │          src/train.py               │
         │  1. load_config()                   │
         │  2. load_dataset()                  │
         │  3. build_model()                   │
         │  4. training loop + early stopping  │
         │  5. save checkpoint + CSV result    │
         └─────────────────────────────────────┘
                       │
                       ▼
            checkpoints/*.pt
            results/tables/*.csv
                       │
                       ▼
            src/eval.py  →  results/figures/*.png
            src/predict.py → stdout
```

## Moduli

### `src/data/`
- `loader.py` — ucitavanje Planetoid skupova (Cora, Citeseer, PubMed)
- `splits.py` — zamjena Planetoid split-a s random splitom

### `src/models/`
Svaka arhitektura u svom fajlu. Sve naslijedjuju `torch.nn.Module`.
- `gcn.py` — GCN (Kipf & Welling, 2017)
- `gat.py` — GAT (Velickovic et al., 2018)
- `graphsage.py` — GraphSAGE (Hamilton et al., 2017)
- `mlp.py` — MLP baseline (ignorira graf)

Svi primaju iste argumente u konstruktoru:
- `in_dim`, `hidden_dim`, `out_dim`, `num_layers`, `dropout`

`__init__.py` sadrzi factory funkciju `build_model(name, ...)` koja odabire
pravi model po stringu iz configa.

### `src/train.py`
Glavna trening skripta. Funkcija `run_one_experiment()` radi:
1. Postavi seed
2. Ucitaj podatke (opcionalno promijeni split)
3. Napravi model
4. Trenira s Adam optimizatorom + CrossEntropyLoss
5. Early stopping na validacijskom accuracyju (patience 10)
6. Vrati najbolji test accuracy i F1 (iz iteracije s najboljim val)
7. Spremi checkpoint najbolje iteracije

### `src/eval.py`
Standalone evaluacija: ucitaj checkpoint, pokazi tocnost na testu,
nacrtaj confusion matricu.

### `src/predict.py`
Inferencija za jedan cvor: ucitaj checkpoint, ispisi vjerojatnosti
po klasama za dati node ID.

## Dizajn odluke

- **PyTorch Geometric** umjesto vlastite implementacije message passinga -
  manje mogucnosti za bugove, vise fokusa na eksperiment.
- **YAML konfiguracije** umjesto CLI argumenata - svi hiperparametri na jednom mjestu,
  lako verzionirati promjene.
- **CSV rezultati** umjesto JSON/SQLite - lako otvoriti u Excelu/pandas za vizualizaciju.
- **Full-batch trening** umjesto mini-batch - skupovi su mali (do 20k cvorova),
  stane u memoriju bez problema.
- **Early stopping na validaciji** - sprjecava overfitting, posebno za GAT s puno parametara.

## Hiperparametri

Svi preuzeti iz **originalnih radova** radi fair usporedbe. Nisu
tuningani za ove konkretne eksperimente - cilj je reproducirati brojeve,
ne pobijediti ih.

| Hiperparametar | GCN | GAT | GraphSAGE | MLP |
|---|---|---|---|---|
| hidden_dim | 16 | 8 (po glavi) | 16 | 64 |
| num_layers | 2 | 2 | 2 | 2 |
| dropout | 0.5 | 0.6 | 0.5 | 0.5 |
| learning_rate | 0.01 | 0.005 | 0.01 | 0.01 |
| weight_decay | 5e-4 | 5e-4 | 5e-4 | 5e-4 |
| epochs (max) | 200 | 200 | 200 | 200 |
| patience | 10 | 10 | 10 | 10 |
| num_heads | - | 8 | - | - |

## Reproducibilnost

- Svi seedovi su fiksirani (`torch`, `numpy`, `random`)
- `torch.backends.cudnn.deterministic = True`
- Isti config + isti seed → isti rezultat (do numeric precision)
- 10 razlicitih seedova po eksperimentu → mjeri varijancu

## Sto se spremi gdje

| Što | Gdje |
|---|---|
| Treniranjene težine modela | `checkpoints/*.pt` |
| Rezultati eksperimenata (tablice) | `results/tables/*.csv` |
| Grafovi (confusion matrica, ablacije) | `results/figures/*.png` |
| Training logovi (opcionalno) | `results/logs/*.log` |

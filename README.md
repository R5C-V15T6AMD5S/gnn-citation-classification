# GNN klasifikacija čvorova u citatnim mrežama

Implementacija i usporedba **GCN**, **GAT** i **GraphSAGE** arhitektura na skupovima
**Cora**, **Citeseer** i **PubMed**.

> Projekt iz kolegija Strojno učenje (2026/2027), Diplomski studij Računarstvo, RITeh UNIRI.
> Autor: Luka Capan.

---

## Što projekt radi

1. Istrenira tri GNN arhitekture (GCN, GAT, GraphSAGE) na tri citatne mreže
2. Usporedi ih s MLP baselineom koji ignorira graf
3. Napravi **ablaciju dubine** mreže (2, 4, 8, 16 slojeva) → pokazuje over-smoothing
4. Usporedi **Planetoid vs. slučajnu podjelu** podataka → pokazuje osjetljivost na split
5. Reproducira objavljene brojeve iz literature

---

## Instalacija

```bash
# Kloniraj repo
git clone <URL>
cd gnn-citation-classification

# Napravi virtualno okruženje
python -m venv venv
source venv/bin/activate   # Linux/Mac
# venv\Scripts\activate    # Windows

# Instaliraj ovisnosti
pip install -r requirements.txt
```

**Napomena:** PyTorch Geometric može tražiti dodatne korake ovisno o CUDA verziji.
Za CPU-only (dovoljno za Cora/Citeseer/PubMed):

```bash
pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cpu
pip install torch-geometric==2.4.0
```

---

## Priprema podataka

**Ništa ne moraš raditi.** Podaci se automatski preuzimaju s GitHub-a pri prvom pokretanju,
koristeći `torch_geometric.datasets.Planetoid`. Smještaju se u `data/` (oko 65 MB za sva tri skupa).

---

## Brzi start — reprodukcija rezultata s postera

```bash
bash scripts/reproduce_poster.sh
```

Pokrene 90 eksperimenata (3 modela × 3 skupa × 10 seedova) na CPU-u. Traje oko 15–20 minuta.
Rezultati se spremaju u `results/tables/main_results.csv`.

---

## Pokretanje jednog eksperimenta

```bash
python -m src.train --config configs/gcn.yaml --dataset Cora --seed 0
```

Dostupne opcije:
- `--config` → YAML fajl s hiperparametrima (`configs/gcn.yaml` itd.)
- `--dataset` → `Cora`, `Citeseer` ili `PubMed`
- `--seed` → cijeli broj za reproducibilnost
- `--split` → `planetoid` (default) ili `random`
- `--num-layers` → za ablaciju dubine (default: iz configa)

---

## Inferencija na pojedinačnom čvoru

```bash
python -m src.predict \
    --checkpoint checkpoints/gcn_cora_seed0.pt \
    --dataset Cora \
    --node-id 1234
```

Vraća:
```
Rad #1234 (stvarna klasa: Neural Networks):
  Neural Networks        → 0.823  ← predikcija
  Theory                 → 0.094
  Reinforcement Learning → 0.051
  ...
```

---

## Ablacija dubine

```bash
bash scripts/run_ablation.sh
```

Pokreće GCN s 2, 4, 8 i 16 slojeva na Cori → rezultati u `results/tables/ablation_depth.csv`
i `results/figures/accuracy_by_depth.png`. Demonstrira over-smoothing.

---

## Usporedba Planetoid vs. slučajna podjela

```bash
bash scripts/run_splits.sh
```

Pokreće sve modele s oba splita → `results/tables/split_comparison.csv`. Prikazuje koliko
razlike između modela ovise o načinu podjele podataka (Shchur et al. 2018).

---

## Glavni rezultati

Vidi `docs/results.md` za potpuna tablica. Sažetak (test accuracy %):

| Model | Cora | Citeseer | PubMed |
|---|---|---|---|
| MLP (baseline) | 55.1 | 46.5 | 71.4 |
| GCN | **81.5 ± 0.5** | **70.3 ± 0.5** | **79.0 ± 0.3** |
| GAT | **83.0 ± 0.7** | **72.5 ± 0.7** | 78.8 ± 0.4 |
| GraphSAGE | 82.1 ± 0.6 | 71.1 ± 0.7 | 77.4 ± 0.4 |

*(Brojevi će se nadomjestiti nakon pokretanja eksperimenata.)*

---

## Struktura foldera

```
gnn-citation-classification/
├── README.md               ← ovaj fajl
├── requirements.txt        ← Python ovisnosti
├── configs/                ← YAML hiperparametri po modelu
├── src/
│   ├── models/             ← GCN, GAT, GraphSAGE, MLP klase
│   ├── data/               ← loading i splitovi
│   ├── train.py            ← trening petlja
│   ├── eval.py             ← evaluacija
│   └── predict.py          ← inferencija
├── scripts/                ← shell skripte za batch eksperimente
├── data/                   ← automatski preuzeti podaci (git ignore)
├── checkpoints/            ← težine istreniranih modela (.pt)
├── results/                ← tablice, grafovi, logovi
└── docs/                   ← dokumentacija i poster
```

---

## Literatura

1. Kipf & Welling. *Semi-Supervised Classification with Graph Convolutional Networks.* ICLR 2017.
2. Veličković et al. *Graph Attention Networks.* ICLR 2018.
3. Hamilton, Ying, Leskovec. *Inductive Representation Learning on Large Graphs.* NeurIPS 2017.
4. Shchur et al. *Pitfalls of GNN Evaluation.* NeurIPS R2L Workshop 2018.
5. Fey & Lenssen. *Fast Graph Representation Learning with PyTorch Geometric.* ICLR Workshop 2019.

---

## Licenca

MIT — vidi [LICENSE](LICENSE).

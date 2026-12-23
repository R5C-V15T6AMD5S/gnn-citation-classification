# Klasifikacija čvorova u citatnim mrežama primjenom GNN-a

Usporedba **GCN**, **GAT** i **GraphSAGE** arhitektura na skupovima
**Cora**, **Citeseer** i **PubMed** — reprodukcija objavljenih rezultata,
empirijska demonstracija over-smoothinga i analiza utjecaja podjele podataka.

> **Projekt iz kolegija Strojno učenje** (2026/2027)  
> Diplomski studij Računarstvo, Tehnički fakultet, Sveučilište u Rijeci  
> Autor: **Luka Capan**  
> Mentori: prof. dr. sc. Ivan Štajduhar, doc. dr. sc. Franko Hržić

---

## Sadržaj

- [Što projekt radi](#što-projekt-radi)
- [Glavni rezultati](#glavni-rezultati)
- [Instalacija](#instalacija)
- [Reprodukcija rezultata](#reprodukcija-rezultata)
- [Pojedinačna evaluacija i inferencija](#pojedinačna-evaluacija-i-inferencija)
- [Struktura foldera](#struktura-foldera)
- [Literatura](#literatura)

---

## Što projekt radi

1. Istrenira tri jezgrene GNN arhitekture (**GCN**, **GAT**, **GraphSAGE**) na tri klasične citatne mreže
2. Usporedi ih s **MLP baselineom** koji ignorira graf → izmjeri doprinos strukturne informacije
3. Ablacija dubine (**2 / 4 / 8 / 16 slojeva**) → empirijska demonstracija **over-smoothinga**
4. Usporedba **Planetoid vs. slučajne podjele** → potvrda nalaza Shchur et al. (2018) o sistemskim pristranostima standardnog splita
5. Reprodukcija objavljenih brojeva iz literature

---

## Glavni rezultati

### Test accuracy (%) — prosjek ± std od 10 seedova

| Model | Cora | Citeseer | PubMed |
|---|---|---|---|
| MLP (baseline) | 59.2 ± 0.8 | 60.3 ± 1.0 | 73.4 ± 0.3 |
| **GCN** | **81.4 ± 0.9** | **70.3 ± 1.2** | **79.3 ± 0.5** |
| **GAT** | **82.4 ± 1.0** | **71.0 ± 0.8** | 77.6 ± 0.2 |
| **GraphSAGE** | 80.1 ± 0.5 | 70.1 ± 1.0 | 77.2 ± 0.6 |

**Usporedba s literaturom** (vrijednosti iz Kipf&Welling 2017, Veličković 2018, Hamilton 2017):

| Model | Cora | Citeseer | PubMed |
|---|---|---|---|
| GCN | lit. 81.5 → **-0.1%** ✓ | lit. 70.3 → **0.0%** ✓ | lit. 79.0 → **+0.3%** ✓ |
| GAT | lit. 83.0 → **-0.6%** ✓ | lit. 72.5 → **-1.5%** ✓ | lit. 79.0 → **-1.4%** ✓ |
| GraphSAGE | lit. 82.0 → **-1.9%** ✓ | lit. 71.0 → **-0.9%** ✓ | lit. 77.0 → **+0.2%** ✓ |

**→ Sva tri GNN modela reproduciraju literaturu s odstupanjem < 2%.**

### Doprinos grafa (GNN vs. MLP bez strukture)

| Skup | Najbolji GNN | MLP | **Doprinos grafa** |
|---|---|---|---|
| Cora | 82.4% (GAT) | 59.2% | **+23.2%** |
| Citeseer | 71.0% (GAT) | 60.3% | **+10.7%** |
| PubMed | 79.3% (GCN) | 73.4% | **+5.9%** |

### Ablacija dubine — demonstracija over-smoothinga

| Broj slojeva GCN | Test accuracy | Napomena |
|---|---|---|
| **2** | **81.4% ± 0.9** | standardno, najbolji |
| 4 | 71.5% ± 3.1 | pad ~10% |
| 8 | **26.9% ± 8.6** | **tek 12% iznad slučajnog pogađanja (14.3%)** |
| 16 | 26.8% ± 5.3 | ne popravlja se |

Rezultat potvrđuje teorijski nalaz Li et al. (2018) — duboke GCN mreže konvergiraju prema Laplaceovom smoothingu i gube razlikovnu moć.

### Planetoid vs. slučajni split (Cora)

| Model | Planetoid | Random | Razlika |
|---|---|---|---|
| GCN | 81.4% | 81.7% | +0.3% |
| GAT | 82.4% | 82.8% | +0.4% |
| GraphSAGE | 80.1% | 82.2% | **+2.1%** |
| **Raspon između modela** | **2.2%** | **1.1%** | **prepolovljen** |

GraphSAGE koji je bio najgori na Planetoidu postaje praktički izjednačen s GAT-om na random splitu. Potvrđuje Shchur et al. (2018): **standardni split sustavno favorizira određene arhitekture**.

---

## Instalacija

**Testirano na:** Python 3.11, Linux (Fedora 44). Trebao bi raditi i na macOS / Windows.

```bash
git clone https://github.com/R5C-V15T6AMD5S/gnn-citation-classification.git
cd gnn-citation-classification

# conda (preporučeno)
conda create -n gnn python=3.11 -y
conda activate gnn

# ili venv
python3.11 -m venv venv
source venv/bin/activate

pip install -r requirements.txt
```

**Napomena:** `requirements.txt` fiksira `torch==2.5.0` i `torch-geometric==2.5.3` — novije verzije PyG-a imaju bugove s JIT kompajliranjem.

### Priprema podataka

**Ništa ne moraš raditi.** Skupovi (Cora, Citeseer, PubMed) preuzimaju se **automatski** pri prvom pokretanju preko `torch_geometric.datasets.Planetoid`. Smještaju se u `data/` (oko 65 MB ukupno).

---

## Reprodukcija rezultata

### Reprodukcija glavne tablice

```bash
bash scripts/reproduce_poster.sh
```

- 4 modela × 3 skupa × 10 seedova = **120 runova**
- Trajanje: ~45-60 min na CPU-u
- Rezultat: `results/tables/main_results.csv`

### Ablacija dubine

```bash
bash scripts/run_ablation.sh
```

GCN s 2/4/8/16 slojeva na Cori, 10 seedova svaki.
Rezultat: `results/tables/ablation_depth.csv`

### Planetoid vs. slučajni split

```bash
bash scripts/run_splits.sh
```

Sva 3 GNN modela na Cora+Citeseer, oba splita.
Rezultat: `results/tables/split_comparison.csv`

### Generiranje svih grafova za poster

```bash
python scripts/make_figures.py
```

Generira tri slike u `results/figures/`:
- `main_results.png` — bar chart svih modela × svih skupova
- `ablation_depth.png` — over-smoothing kao funkcija dubine
- `split_comparison.png` — Planetoid vs random za Cora/Citeseer

### Sumarizacija brojeva

```bash
python scripts/summarize_results.py --input results/tables/main_results.csv
```

Ispisuje lijepu tablicu mean±std grupirano po modelu/skupu/splitu.

---

## Pojedinačna evaluacija i inferencija

### Trening jednog modela

```bash
python -m src.train --config configs/gcn.yaml --dataset Cora --seed 0 --verbose
```

Opcije:
- `--config` — YAML s hiperparametrima (`gcn.yaml`, `gat.yaml`, `graphsage.yaml`, `mlp.yaml`)
- `--dataset` — `Cora`, `Citeseer` ili `PubMed`
- `--seed` — za reproducibilnost (ako izostaviš, pokrene sve seedove iz configa)
- `--split` — `planetoid` (default) ili `random`
- `--num-layers N` — override broja slojeva (za ablaciju)

### Evaluacija istreniranog modela + confusion matrica

```bash
python -m src.eval --checkpoint checkpoints/gat_cora_seed0.pt
```

Ispisuje precision/recall/F1 po klasi + sprema confusion matricu u `results/figures/`.

### Inferencija za pojedinačni čvor

```bash
python -m src.predict --checkpoint checkpoints/gat_cora_seed0.pt --node-id 1234
```

**Primjer outputa:**
```
=== Predikcija za rad #1234 u Cora ===
Model: GAT (seed 0)

Stvarna klasa: Reinforcement_Learning
Predvidjena:   Reinforcement_Learning (TOCNO)

Vjerojatnosti po klasama:
  Reinforcement_Learning         → 0.4953 <- PREDIKCIJA *
  Probabilistic_Methods          → 0.1614
  Case_Based                     → 0.1165
  Rule_Learning                  → 0.0647
  Neural_Networks                → 0.0577
  Theory                         → 0.0554
  Genetic_Algorithms             → 0.0490

* = stvarna klasa
```

---

## Struktura foldera

```
gnn-citation-classification/
├── README.md                    ← ovaj fajl
├── requirements.txt             ← pinned Python ovisnosti
├── LICENSE                      ← MIT
│
├── configs/                     ← YAML hiperparametri po modelu
│   ├── gcn.yaml
│   ├── gat.yaml
│   ├── graphsage.yaml
│   └── mlp.yaml
│
├── src/
│   ├── models/                  ← GCN, GAT, GraphSAGE, MLP klase
│   │   ├── gcn.py
│   │   ├── gat.py
│   │   ├── graphsage.py
│   │   └── mlp.py
│   ├── data/
│   │   ├── loader.py            ← Planetoid loading
│   │   └── splits.py            ← random split generator
│   ├── train.py                 ← trening + logging u CSV
│   ├── eval.py                  ← evaluacija + confusion matrica
│   ├── predict.py               ← inferencija za 1 čvor
│   └── utils.py                 ← seed, config, logger
│
├── scripts/
│   ├── reproduce_poster.sh      ← svi 120 runova za glavnu tablicu
│   ├── run_ablation.sh          ← ablacija dubine
│   ├── run_splits.sh            ← Planetoid vs random
│   ├── make_figures.py          ← generira 3 grafa za poster
│   └── summarize_results.py     ← CSV → lijepa tablica
│
├── data/                        ← auto-preuzeti podaci (gitignore)
├── checkpoints/                 ← istrenirani modeli (.pt)
├── results/
│   ├── tables/                  ← CSV rezultati
│   └── figures/                 ← PNG grafovi
└── docs/
    ├── architecture.md          ← kako je kod organiziran
    └── results.md               ← detaljni rezultati
```

---

## Hiperparametri

Svi preuzeti iz **originalnih radova** radi fair usporedbe (nisu tjunirani).

| Hiperparametar | GCN | GAT | GraphSAGE | MLP |
|---|---|---|---|---|
| Skrivena dimenzija | 16 | 8 (po glavi) | 16 | 64 |
| Broj slojeva | 2 | 2 | 2 | 2 |
| Broj glava pažnje | — | 8 | — | — |
| Dropout | 0.5 | 0.6 | 0.5 | 0.5 |
| Learning rate | 0.01 | 0.005 | 0.01 | 0.01 |
| Weight decay | 5e-4 | 5e-4 | 5e-4 | 5e-4 |
| Epohe | 200 | 200 | 200 | 200 |
| Optimizer | Adam | Adam | Adam | Adam |

---

## Ograničenja

- Testirano samo na **homofilnim skupovima** (Cora, Citeseer, PubMed). Ne znamo kako modeli rade na heterofilnim grafovima gdje povezani čvorovi imaju različite oznake.
- **Bez hyperparameter tuninga** — korišteni su hiperparametri iz literature. Vlastiti tuning vjerojatno bi dao nešto bolje rezultate.
- **Ablacija dubine samo za GCN** — nije testirano kako GAT i GraphSAGE reagiraju na više slojeva.
- **OGB-arxiv nije testiran** — spomenut u projektu kao opcionalan, ali za ovu razinu reprodukcije dovoljni su klasični skupovi.

---

## Literatura

1. Kipf, T. N., & Welling, M. (2017). *Semi-Supervised Classification with Graph Convolutional Networks.* ICLR. [arXiv:1609.02907](https://arxiv.org/abs/1609.02907)
2. Veličković, P., Cucurull, G., Casanova, A., Romero, A., Liò, P., & Bengio, Y. (2018). *Graph Attention Networks.* ICLR. [arXiv:1710.10903](https://arxiv.org/abs/1710.10903)
3. Hamilton, W., Ying, Z., & Leskovec, J. (2017). *Inductive Representation Learning on Large Graphs.* NeurIPS. [arXiv:1706.02216](https://arxiv.org/abs/1706.02216)
4. Shchur, O., Mumme, M., Bojchevski, A., & Günnemann, S. (2018). *Pitfalls of Graph Neural Network Evaluation.* NeurIPS R2L Workshop. [arXiv:1811.05868](https://arxiv.org/abs/1811.05868)
5. Li, Q., Han, Z., & Wu, X.-M. (2018). *Deeper Insights into Graph Convolutional Networks for Semi-Supervised Learning.* AAAI.
6. Yang, Z., Cohen, W. W., & Salakhutdinov, R. (2016). *Revisiting Semi-Supervised Learning with Graph Embeddings.* ICML. — Planetoid split
7. Fey, M., & Lenssen, J. E. (2019). *Fast Graph Representation Learning with PyTorch Geometric.* ICLR Workshop.
8. Sen, P., Namata, G., Bilgic, M., Getoor, L., Galligher, B., & Eliassi-Rad, T. (2008). *Collective Classification in Network Data.* AI Magazine — originalni Cora/Citeseer/PubMed.

---

## Licenca

MIT — vidi [LICENSE](LICENSE).

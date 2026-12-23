# Podaci

Svi skupovi podataka (**Cora**, **Citeseer**, **PubMed**) se **automatski preuzimaju**
pri prvom pokretanju bilo kojeg skripta, koristeći `torch_geometric.datasets.Planetoid`.

- Izvor: https://github.com/kimiyoung/planetoid
- Ukupna veličina: oko 65 MB (nakon procesiranja)

Ne trebaš ništa ručno raditi — samo pokreni npr.:

```bash
python -c "from src.data import load_dataset; load_dataset('Cora')"
```

Nakon preuzimanja, podaci su u strukturi:

```
data/
├── Cora/
│   ├── raw/       (originalni fajlovi)
│   └── processed/ (PyG format)
├── Citeseer/
│   ├── raw/
│   └── processed/
└── PubMed/
    ├── raw/
    └── processed/
```

## Backup download (ako PyG ne proradi)

Ručno preuzimanje originalnih fajlova:

```bash
mkdir -p data/Cora/raw && cd data/Cora/raw
for f in ind.cora.x ind.cora.tx ind.cora.allx ind.cora.y ind.cora.ty ind.cora.ally ind.cora.graph ind.cora.test.index; do
    wget https://github.com/kimiyoung/planetoid/raw/master/data/$f
done
```

Isto za `Citeseer` i `PubMed` (zamijeni `cora` u imenima fajlova).

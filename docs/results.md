# Rezultati

Ovaj dokument se **puni nakon pokretanja eksperimenata**. Trenutno sadrži
**ciljne vrijednosti iz literature** (kao reference) i **mjesta za vlastite izmjerene brojeve**.

## Glavni rezultati

### Test accuracy (%)

| Model | Cora | Citeseer | PubMed |
|---|---|---|---|
| MLP (baseline) | 55.1 / _TBD_ | 46.5 / _TBD_ | 71.4 / _TBD_ |
| GCN | 81.5 / _TBD_ | 70.3 / _TBD_ | 79.0 / _TBD_ |
| GAT | 83.0 / _TBD_ | 72.5 / _TBD_ | 79.0 / _TBD_ |
| GraphSAGE | ~82 / _TBD_ | ~71 / _TBD_ | ~77 / _TBD_ |

*Format: literatura / izmjereno (prosjek od 10 seedova ± std).*

### Test macro-F1 (%)

| Model | Cora | Citeseer | PubMed |
|---|---|---|---|
| MLP | _TBD_ | _TBD_ | _TBD_ |
| GCN | _TBD_ | _TBD_ | _TBD_ |
| GAT | _TBD_ | _TBD_ | _TBD_ |
| GraphSAGE | _TBD_ | _TBD_ | _TBD_ |

---

## Ablacija dubine (GCN na Cori)

| Broj slojeva | Test accuracy | Napomena |
|---|---|---|
| 2 | _TBD_ | standard, očekuje se najbolji |
| 4 | _TBD_ | pocetak degradacije |
| 8 | _TBD_ | over-smoothing primjetljiv |
| 16 | _TBD_ | ozbiljan over-smoothing |

Očekujemo **pad točnosti** s rastom dubine — to je over-smoothing.

---

## Planetoid vs. slučajni split

| Model | Dataset | Planetoid acc | Random acc | Razlika |
|---|---|---|---|---|
| GCN | Cora | _TBD_ | _TBD_ | _TBD_ |
| GAT | Cora | _TBD_ | _TBD_ | _TBD_ |
| GraphSAGE | Cora | _TBD_ | _TBD_ | _TBD_ |
| ... | ... | ... | ... | ... |

Očekujemo da se **razlike između modela** smanje na slučajnim splitovima
(Shchur et al. 2018).

---

## Kako generirati brojeve

```bash
# Glavna tablica
bash scripts/reproduce_poster.sh
python scripts/summarize_results.py --input results/tables/main_results.csv

# Ablacija dubine
bash scripts/run_ablation.sh
python scripts/summarize_results.py --input results/tables/ablation_depth.csv

# Split usporedba
bash scripts/run_splits.sh
python scripts/summarize_results.py --input results/tables/split_comparison.csv
```

---

## Diskusija (ispuniti nakon eksperimenata)

### Reprodukcija brojeva iz literature
_Ovdje usporediti izmjerene brojeve s literaturom i objasniti odstupanja._

### Over-smoothing
_Ovdje interpretirati ablaciju dubine. Nacrtati accuracy po broju slojeva._

### Osjetljivost na podjelu podataka
_Potvrđuje li nalaz Shchur et al. (2018)?_

### Ograničenja
_Što nismo napravili i zašto (npr. OGB-arxiv, hyperparameter tuning, heterofilni skupovi)._

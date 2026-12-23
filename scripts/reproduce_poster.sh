#!/bin/bash
# Reprodukcija glavnih rezultata s postera.
# Pokrece sve 4 arhitekture na sva 3 skupa s 10 seedova (90 runova).
# Traje oko 15-20 min na CPU-u.

set -e
cd "$(dirname "$0")/.."

echo "=========================================="
echo "Reprodukcija glavnih rezultata s postera"
echo "=========================================="

# Obrisi stari CSV ako postoji
RESULTS_CSV="results/tables/main_results.csv"
rm -f "$RESULTS_CSV"

for model in mlp gcn gat graphsage; do
    for dataset in Cora Citeseer PubMed; do
        echo ""
        echo "--- $model na $dataset ---"
        python -m src.train \
            --config "configs/${model}.yaml" \
            --dataset "$dataset" \
            --output-csv "$RESULTS_CSV"
    done
done

echo ""
echo "=========================================="
echo "Gotovo. Rezultati: $RESULTS_CSV"
echo "=========================================="

#!/bin/bash
# Usporedba Planetoid splita vs. slucajnog splita.
# Pokazuje koliko razlike izmedju modela ovise o podjeli podataka
# (Shchur et al., 2018).

set -e
cd "$(dirname "$0")/.."

echo "=========================================="
echo "Planetoid vs. slucajni split"
echo "=========================================="

SPLIT_CSV="results/tables/split_comparison.csv"
rm -f "$SPLIT_CSV"

for split in planetoid random; do
    for model in gcn gat graphsage; do
        for dataset in Cora Citeseer; do
            echo ""
            echo "--- $model na $dataset ($split split) ---"
            python -m src.train \
                --config "configs/${model}.yaml" \
                --dataset "$dataset" \
                --split "$split" \
                --output-csv "$SPLIT_CSV" \
                --no-save
        done
    done
done

echo ""
echo "Rezultati: $SPLIT_CSV"
echo "Ocekuj: razlike izmedju modela su manje na slucajnim splitovima."

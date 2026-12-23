#!/bin/bash
# Ablacija dubine mreze - demonstracija over-smoothinga.
# Pokrene GCN s 2, 4, 8, 16 slojeva na Cori.

set -e
cd "$(dirname "$0")/.."

echo "=========================================="
echo "Ablacija dubine GCN mreze (Cora)"
echo "=========================================="

ABLATION_CSV="results/tables/ablation_depth.csv"
rm -f "$ABLATION_CSV"

for layers in 2 4 8 16; do
    echo ""
    echo "--- GCN s $layers slojeva ---"
    python -m src.train \
        --config configs/gcn.yaml \
        --dataset Cora \
        --num-layers "$layers" \
        --output-csv "$ABLATION_CSV" \
        --no-save
done

echo ""
echo "Rezultati: $ABLATION_CSV"
echo "Ocekuj: accuracy pada s dubinom (over-smoothing)"

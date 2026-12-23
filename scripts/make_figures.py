#!/usr/bin/env python
"""Generira kljucne slike za poster 2 iz CSV rezultata.

Pokreni iz root foldera projekta:
    python scripts/make_figures.py
"""

import csv
import os
from collections import defaultdict
import statistics
import matplotlib.pyplot as plt
import numpy as np

FIGDIR = 'results/figures'
os.makedirs(FIGDIR, exist_ok=True)

# ============================================================
# 1. ABLACIJA DUBINE - udarni grafikon za over-smoothing
# ============================================================
print("Crtam ablaciju dubine...")

ablation = defaultdict(list)
with open('results/tables/ablation_depth.csv') as f:
    for row in csv.DictReader(f):
        ablation[int(row['num_layers'])].append(float(row['test_acc']))

depths = sorted(ablation.keys())
means = [statistics.mean(ablation[d]) * 100 for d in depths]
stds  = [statistics.stdev(ablation[d]) * 100 for d in depths]

fig, ax = plt.subplots(figsize=(8, 5))
ax.errorbar(depths, means, yerr=stds, marker='o', linewidth=2.5,
            markersize=10, capsize=6, color='#004888', ecolor='#cc5500')
ax.axhline(y=100/7, color='gray', linestyle='--', linewidth=1.5,
           label=f'Slučajno pogađanje (1/7 = {100/7:.1f}%)')

ax.set_xlabel('Broj slojeva GCN-a', fontsize=12)
ax.set_ylabel('Test accuracy (%)', fontsize=12)
ax.set_title('Ablacija dubine: over-smoothing na Cori', fontsize=13, fontweight='bold')
ax.set_xticks(depths)
ax.set_ylim(0, 100)
ax.grid(True, alpha=0.3)
ax.legend(loc='upper right')

# Annotate values
for d, m, s in zip(depths, means, stds):
    ax.annotate(f'{m:.1f}%', xy=(d, m), xytext=(d, m+5),
                ha='center', fontsize=10, fontweight='bold')

plt.tight_layout()
plt.savefig(os.path.join(FIGDIR, 'ablation_depth.png'), dpi=200)
plt.close()
print(f"  → {FIGDIR}/ablation_depth.png")

# ============================================================
# 2. SPLIT USPOREDBA - dokaz Shchurove tvrdnje
# ============================================================
print("Crtam split usporedbu...")

split_data = defaultdict(list)
with open('results/tables/split_comparison.csv') as f:
    for row in csv.DictReader(f):
        key = (row['model'], row['dataset'], row['split'])
        split_data[key].append(float(row['test_acc']))

models = ['gcn', 'gat', 'graphsage']
datasets = ['Cora', 'Citeseer']

fig, axes = plt.subplots(1, 2, figsize=(11, 5))
colors = {'planetoid': '#004888', 'random': '#cc5500'}

for ax, dataset in zip(axes, datasets):
    x = np.arange(len(models))
    width = 0.35

    for i, split in enumerate(['planetoid', 'random']):
        values = [statistics.mean(split_data[(m, dataset, split)])*100
                  for m in models]
        errs   = [statistics.stdev(split_data[(m, dataset, split)])*100
                  for m in models]
        offset = (i - 0.5) * width
        bars = ax.bar(x + offset, values, width, yerr=errs,
                       color=colors[split], label=split.capitalize(),
                       capsize=4, alpha=0.85)
        for b, v in zip(bars, values):
            ax.text(b.get_x() + b.get_width()/2, v + 0.5, f'{v:.1f}',
                    ha='center', fontsize=9)

    ax.set_xticks(x)
    ax.set_xticklabels([m.upper() for m in models])
    ax.set_ylabel('Test accuracy (%)')
    ax.set_title(f'{dataset}')
    ax.set_ylim(60, 90 if dataset == 'Cora' else 80)
    ax.legend(loc='lower right')
    ax.grid(True, alpha=0.3, axis='y')

fig.suptitle('Planetoid vs. slučajni split: razlike između modela se smanjuju',
             fontsize=13, fontweight='bold')
plt.tight_layout()
plt.savefig(os.path.join(FIGDIR, 'split_comparison.png'), dpi=200)
plt.close()
print(f"  → {FIGDIR}/split_comparison.png")

# ============================================================
# 3. GLAVNI REZULTATI - bar chart po modelu i skupu
# ============================================================
print("Crtam glavnu tablicu rezultata...")

main = defaultdict(list)
with open('results/tables/main_results.csv') as f:
    for row in csv.DictReader(f):
        key = (row['model'], row['dataset'])
        main[key].append(float(row['test_acc']))

all_models = ['mlp', 'gcn', 'gat', 'graphsage']
all_datasets = ['Cora', 'Citeseer', 'PubMed']

fig, ax = plt.subplots(figsize=(10, 5.5))
x = np.arange(len(all_datasets))
width = 0.2
colors_m = {'mlp': '#888888', 'gcn': '#004888',
            'gat': '#cc5500', 'graphsage': '#2e8b57'}

for i, model in enumerate(all_models):
    values = [statistics.mean(main[(model, ds)])*100 for ds in all_datasets]
    errs   = [statistics.stdev(main[(model, ds)])*100 for ds in all_datasets]
    offset = (i - 1.5) * width
    bars = ax.bar(x + offset, values, width, yerr=errs,
                   color=colors_m[model], label=model.upper(),
                   capsize=4, alpha=0.85)
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width()/2, v + 0.5, f'{v:.1f}',
                ha='center', fontsize=8, rotation=0)

ax.set_xticks(x)
ax.set_xticklabels(all_datasets, fontsize=11)
ax.set_ylabel('Test accuracy (%)', fontsize=12)
ax.set_title('Rezultati po modelu i skupu (10 seedova, Planetoid split)',
             fontsize=13, fontweight='bold')
ax.set_ylim(40, 90)
ax.legend(loc='lower right', ncol=4)
ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig(os.path.join(FIGDIR, 'main_results.png'), dpi=200)
plt.close()
print(f"  → {FIGDIR}/main_results.png")

print("\nGotovo. Sve slike su u", FIGDIR)

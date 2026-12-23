#!/usr/bin/env python
"""Sazme rezultate iz CSV-a u prikladnu tablicu za poster.

Primjer:
    python scripts/summarize_results.py --input results/tables/main_results.csv
"""

import argparse
import pandas as pd


def summarize(csv_path: str):
    df = pd.read_csv(csv_path)
    if df.empty:
        print("CSV je prazan.")
        return

    # Grupiraj po (model, dataset, split, num_layers) i izracunaj mean+std
    group_cols = ['model', 'dataset', 'split']
    if 'num_layers' in df.columns and df['num_layers'].nunique() > 1:
        group_cols.append('num_layers')

    grouped = df.groupby(group_cols).agg(
        acc_mean=('test_acc', 'mean'),
        acc_std=('test_acc', 'std'),
        f1_mean=('test_f1', 'mean'),
        f1_std=('test_f1', 'std'),
        n_runs=('test_acc', 'count'),
    ).reset_index()

    # Formatiraj kao postotke za citljivost
    for col in ['acc_mean', 'acc_std', 'f1_mean', 'f1_std']:
        grouped[col] = (grouped[col] * 100).round(2)

    grouped['test_acc'] = grouped.apply(
        lambda r: f"{r['acc_mean']:.1f} ± {r['acc_std']:.1f}", axis=1)
    grouped['test_f1'] = grouped.apply(
        lambda r: f"{r['f1_mean']:.1f} ± {r['f1_std']:.1f}", axis=1)

    display_cols = group_cols + ['test_acc', 'test_f1', 'n_runs']
    print(grouped[display_cols].to_string(index=False))

    # Spremi u latex/markdown
    out_md = csv_path.replace('.csv', '_summary.md')
    with open(out_md, 'w') as f:
        f.write("# Sazetak rezultata\n\n")
        f.write(grouped[display_cols].to_markdown(index=False))
    print(f"\nSpremljeno: {out_md}")


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--input', default='results/tables/main_results.csv')
    args = p.parse_args()
    summarize(args.input)

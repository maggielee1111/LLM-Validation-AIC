#!/usr/bin/env python3
"""
Step 3: Result Classification and Descriptive Statistics

Reads the LLM summary analysis CSV, merges model ranks from an external
predictions file, applies Criterion 1 and Criterion 2 classification rules,
computes descriptive statistics, and optionally generates histograms.

Classification rules:
  Criterion 1:
    - Neutral Relation       if R_u >= 0.99
    - Potentially Therapeutic if R_p >= R_n
    - Potentially Adverse Effect if R_n > R_p

  Criterion 2:
    - Potentially Therapeutic if R_p > 0
    - No Positive Sign        otherwise

Usage:
    python scripts/3_result_classification.py \
        --input ./results/realtime_summary_analysis.csv \
        --output ./results/classified_summary.csv \
        --ranks ./data/drugs_for_llm_validation_updated.xlsx \
        --predictions ./data/hfad_probabilities.tsv \
        --disease-id 99214
"""

import argparse
import pandas as pd
import numpy as np
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.config import OUTPUT_DIR


# ---------------------------------------------------------------------------
# Classification Logic
# ---------------------------------------------------------------------------

def apply_classifications(df):
    """
    Apply Criterion 1 and Criterion 2 classification rules.

    Criterion 1 (three-way):
        - Neutral Relation         if R_neutral >= 0.99
        - Potentially Therapeutic  if R_positive >= R_negative
        - Potentially Adverse Effect otherwise

    Criterion 2 (binary):
        - Potentially Therapeutic  if R_positive > 0
        - No Positive Sign         otherwise
    """
    df['Total_Analyzed'] = df['Positive'] + df['Neutral'] + df['Negative']

    df['Rate_Positive'] = df['Positive'] / df['Total_Analyzed']
    df['Rate_Neutral'] = df['Neutral'] / df['Total_Analyzed']
    df['Rate_Negative'] = df['Negative'] / df['Total_Analyzed']
    df[['Rate_Positive', 'Rate_Neutral', 'Rate_Negative']] = (
        df[['Rate_Positive', 'Rate_Neutral', 'Rate_Negative']].fillna(0)
    )

    def criterion_1(row):
        r_u = row['Rate_Neutral']
        r_p = row['Rate_Positive']
        r_n = row['Rate_Negative']
        if r_u >= 0.99:
            return "Neutral Relation"
        elif r_p >= r_n:
            return "Potentially Therapeutic"
        else:
            return "Potentially Adverse Effect"

    def criterion_2(row):
        if row['Rate_Positive'] > 0:
            return "Potentially Therapeutic"
        else:
            return "No Positive Sign"

    df['Criterion_1'] = df.apply(criterion_1, axis=1)
    df['Criterion_2'] = df.apply(criterion_2, axis=1)
    return df


def merge_model_ranks(df, ranks_path):
    """
    Merge model-specific ranks from the external validation file.

    The ranks file is expected to have columns:
        Disease_ID, Drug_ID, Model, rank
    """
    if not ranks_path or not os.path.exists(ranks_path):
        print(f"Ranks file not found: {ranks_path}. Skipping rank merge.")
        return df

    print(f"Merging model ranks from {ranks_path}...")
    ranks_df = pd.read_excel(ranks_path)

    ranks_subset = ranks_df[['Disease_ID', 'Drug_ID', 'Model', 'rank']].copy()
    ranks_subset.columns = ['disease_id', 'drug_id', 'Model', 'rank']

    # Clean NaN/none values
    ranks_subset = ranks_subset.replace(['none', 'None', 'NONE', ''], np.nan)
    ranks_subset = ranks_subset.dropna(subset=['disease_id', 'drug_id', 'Model'])
    ranks_subset = ranks_subset.drop_duplicates(subset=['disease_id', 'drug_id', 'Model'])

    merged = df.merge(ranks_subset, on=['disease_id', 'drug_id', 'Model'], how='left')
    print(f"  Rank filled: {merged['rank'].notna().sum()}/{len(merged)}")
    return merged


def merge_learnprime_ranks(df, predictions_path, disease_id=99214, n_top=50):
    """
    Merge LearnPrime (Hetionet) ranks from the predictions TSV file.

    Ranks are computed by sorting predictions for the given disease_id
    in descending order and taking the top N.
    """
    if not predictions_path or not os.path.exists(predictions_path):
        print(f"Predictions file not found: {predictions_path}. Skipping LearnPrime ranks.")
        return df

    print(f"Merging LearnPrime ranks from {predictions_path}...")
    pred_df = pd.read_csv(predictions_path, sep='\t')

    filtered = pred_df[pred_df['disease_id'] == disease_id].sort_values(
        'prediction', ascending=False
    ).head(n_top).copy()
    filtered['rank_learnprime'] = range(1, len(filtered) + 1)

    merged = df.merge(
        filtered[['drug_id', 'disease_id', 'rank_learnprime']],
        on=['drug_id', 'disease_id'],
        how='left'
    )
    print(f"  LearnPrime rank filled: {merged['rank_learnprime'].notna().sum()}/{len(merged)}")
    return merged


def print_descriptive_stats(df, disease_id=None):
    """Print descriptive statistics for the classified results."""
    if disease_id is not None:
        df_sub = df[df['disease_id'].astype(str).str.contains(str(disease_id), na=False)]
    else:
        df_sub = df

    print(f"\n{'='*50}")
    print(f"Descriptive Statistics ({len(df_sub)} drug-disease pairs)")
    print(f"{'='*50}")

    if 'Total_Abstracts' in df_sub.columns:
        data = df_sub['Total_Abstracts']
        print(f"  Total Abstracts per pair:")
        print(f"    Mean:   {data.mean():.2f}")
        print(f"    Median: {data.median():.2f}")
        print(f"    SD:     {data.std():.2f}")
        print(f"    Range:  {data.min()} - {data.max()}")

    print(f"\n  Criterion 1 distribution:")
    print(df_sub['Criterion_1'].value_counts().to_string(header=False))
    print(f"\n  Criterion 2 distribution:")
    print(df_sub['Criterion_2'].value_counts().to_string(header=False))


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Classify LLM analysis results")
    parser.add_argument("--input", default=os.path.join(OUTPUT_DIR, "realtime_summary_analysis.csv"),
                        help="Input summary CSV from Step 2")
    parser.add_argument("--output", default=os.path.join(OUTPUT_DIR, "classified_summary.csv"),
                        help="Output classified CSV")
    parser.add_argument("--ranks", default=None,
                        help="Optional: Excel file with model ranks (Disease_ID, Drug_ID, Model, rank)")
    parser.add_argument("--predictions", default=None,
                        help="Optional: Hetionet predictions TSV for LearnPrime rank merge")
    parser.add_argument("--disease-id", type=int, default=99214,
                        help="Disease ID for LearnPrime rank filtering")
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"Error: Input file not found at {args.input}")
        sys.exit(1)

    print(f"Loading data from {args.input}...")
    df = pd.read_csv(args.input)
    print(f"Loaded {len(df)} rows")

    # Merge ranks if provided
    if args.ranks:
        df = merge_model_ranks(df, args.ranks)
    if args.predictions:
        df = merge_learnprime_ranks(df, args.predictions, disease_id=args.disease_id)

    # Apply classification
    df = apply_classifications(df)

    # Save
    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    df.to_csv(args.output, index=False)
    print(f"\nClassified results saved to: {args.output}")

    # Print statistics
    print_descriptive_stats(df, disease_id=args.disease_id)

    # Preview
    print(f"\nSample results:")
    display_cols = ['drug_name', 'disease_name']
    if 'Model' in df.columns:
        display_cols.append('Model')
    display_cols.extend(['Criterion_1', 'Criterion_2'])
    print(df[display_cols].head(10).to_string(index=False))


if __name__ == "__main__":
    main()

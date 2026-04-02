#!/usr/bin/env python3
"""
Step 4: Cross-Model and Cross-Disease Analysis

Cross-references results from separate validation folders (e.g. AD and AIC)
and applies classification rules across multiple models (Hetio/RLR, CompGCN,
TxGNN) and disease tables (eAICTable1, eAICTable2).

This script:
  1. Loads the full summary analysis from the AD/AIC validation folder
  2. Filters for specific diseases (Alzheimer, AIC)
  3. Merges LLM analysis results with model prediction ranks
  4. Applies the Criterion 1 / Criterion 2 classification rules

Usage:
    python scripts/4_cross_model_analysis.py \
        --summary ./results/summary_analysis_full.xlsx \
        --model-ranks ./data/model_predictions_with_ranks.xlsx \
        --output ./results/cross_model_analysis.xlsx
"""

import argparse
import pandas as pd
import numpy as np
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.config import OUTPUT_DIR


# ---------------------------------------------------------------------------
# Classification Rules
# ---------------------------------------------------------------------------

def determine_relation_criterion1(row):
    """
    Criterion 1 (three-way classification):
      - Neutral Relation          if Neutral_Percent > 99
      - Potentially Therapeutic   if Positive_Percent > Negative_Percent
      - Potentially Adverse Effect otherwise
    """
    if row.get('Neutral_Percent', 0) > 99:
        return 'Neutral Relation'
    elif row.get('Positive_Percent', 0) > row.get('Negative_Percent', 0):
        return 'Potentially Therapeutic'
    else:
        return 'Potentially Adverse Effect'


def determine_relation_criterion2(row):
    """
    Criterion 2 (binary classification):
      - Potentially Therapeutic  if Positive_Percent > 0
      - No Positive Sign         otherwise
    """
    if row.get('Positive_Percent', 0) > 0:
        return 'Potentially Therapeutic'
    else:
        return 'No Positive Sign'


# ---------------------------------------------------------------------------
# Cross-Reference Functions
# ---------------------------------------------------------------------------

def filter_by_disease(df, disease_name):
    """Filter the summary dataframe for a specific disease (case-insensitive)."""
    mask = df['Disease_name'].str.lower() == disease_name.lower()
    filtered = df[mask].copy()
    print(f"  Filtered for '{disease_name}': {len(filtered)} rows")
    return filtered


def merge_with_model_ranks(analysis_df, ranks_df, merge_on='mapping_key',
                           columns_to_merge=None):
    """
    Merge LLM analysis results with model prediction data using a mapping key.

    Creates mapping keys from Drug_name + Model (for AD) or
    entity_name + tail_name (for AIC tables).
    """
    if columns_to_merge is None:
        columns_to_merge = [
            'Analyzed_Abstracts', 'Positive_Count', 'Neutral_Count',
            'Negative_Count', 'Positive_Percent', 'Neutral_Percent',
            'Negative_Percent', 'Overall_Assessment'
        ]

    # Only merge columns that exist in the analysis df
    available_cols = [c for c in columns_to_merge if c in analysis_df.columns]

    result = pd.merge(
        ranks_df,
        analysis_df[[merge_on] + available_cols],
        on=merge_on,
        how='left'
    )

    if merge_on == 'mapping_key':
        result = result.drop('mapping_key', axis=1, errors='ignore')

    return result


def apply_new_relation_rules(df):
    """Apply both Criterion 1 and Criterion 2 classification rules."""
    if 'Neutral_Percent' in df.columns:
        df['Criterion_1'] = df.apply(determine_relation_criterion1, axis=1)
        df['Criterion_2'] = df.apply(determine_relation_criterion2, axis=1)
    else:
        print("  WARNING: Neutral_Percent column not found. Skipping classification.")
    return df


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Cross-model and cross-disease analysis of LLM validation results"
    )
    parser.add_argument("--summary", required=True,
                        help="Path to full summary analysis file (Excel/CSV)")
    parser.add_argument("--model-ranks", default=None,
                        help="Optional: model prediction ranks file (Excel)")
    parser.add_argument("--output", default=os.path.join(OUTPUT_DIR, "cross_model_analysis.xlsx"),
                        help="Output file path")
    parser.add_argument("--disease", default=None,
                        help="Filter for a specific disease name (e.g. 'Alzheimer disease')")
    args = parser.parse_args()

    # Load summary analysis
    print(f"Loading summary analysis from {args.summary}...")
    if args.summary.endswith('.csv'):
        summary_df = pd.read_csv(args.summary)
    else:
        summary_df = pd.read_excel(args.summary)
    print(f"  Loaded {len(summary_df)} rows")
    print(f"  Columns: {summary_df.columns.tolist()}")

    # Optional disease filter
    if args.disease:
        summary_df = filter_by_disease(summary_df, args.disease)

    # Apply classification rules
    summary_df = apply_new_relation_rules(summary_df)

    # Optional: merge with model ranks
    if args.model_ranks and os.path.exists(args.model_ranks):
        print(f"\nMerging with model ranks from {args.model_ranks}...")
        ranks_df = pd.read_excel(args.model_ranks)
        print(f"  Ranks file: {len(ranks_df)} rows")

        # Create mapping keys for merging
        if 'Drug_name' in summary_df.columns and 'Model' in summary_df.columns:
            summary_df['mapping_key'] = (
                summary_df['Drug_name'].astype(str) + '_' +
                summary_df['Model'].str.lower()
            )
        if 'Name' in ranks_df.columns and 'Model' in ranks_df.columns:
            ranks_df['mapping_key'] = (
                ranks_df['Name'].astype(str) + '_' +
                ranks_df['Model'].str.lower()
            )
            summary_df = merge_with_model_ranks(summary_df, ranks_df)

    # Save output
    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    if args.output.endswith('.csv'):
        summary_df.to_csv(args.output, index=False)
    else:
        summary_df.to_excel(args.output, index=False)

    print(f"\nResults saved to: {args.output}")
    print(f"Total rows: {len(summary_df)}")

    # Summary statistics
    if 'Criterion_1' in summary_df.columns:
        print(f"\nCriterion 1 distribution:")
        print(summary_df['Criterion_1'].value_counts().to_string())
    if 'Criterion_2' in summary_df.columns:
        print(f"\nCriterion 2 distribution:")
        print(summary_df['Criterion_2'].value_counts().to_string())


if __name__ == "__main__":
    main()

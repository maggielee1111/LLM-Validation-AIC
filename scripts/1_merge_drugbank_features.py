#!/usr/bin/env python3
"""
Step 1: Merge DrugBank Features into PubMed Abstracts

Reads drug_features.csv (with node_index as drug_id), reads the PubMed abstracts
Excel file, merges drug features (mechanism_of_action, protein_binding,
pharmacodynamics, category), and saves the merged file.

This script:
1. Loads drug_features.csv with error handling for malformed lines
2. Loads hfad_pubmed_abstracts.xlsx
3. Merges on node_index = drug_id
4. Saves the merged file with feature overlap reporting
5. Prints summary statistics

Usage:
    python scripts/1_merge_drugbank_features.py \\
        --drug-features ./data/drug_features.csv \\
        --abstracts ./data/hfad_pubmed_abstracts.xlsx \\
        --output ./results/hfad_pubmed_abstracts_with_features.xlsx
"""

import argparse
import pandas as pd
import os
import sys
import logging

# Add parent directory to path for config import
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.config import DRUGBANK_FEATURES_FILE, OUTPUT_DIR, ABSTRACTS_INPUT_FILE

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

# Columns to merge from drug_features.csv
FEATURE_COLUMNS = [
    "mechanism_of_action",
    "protein_binding",
    "pharmacodynamics",
    "category"
]


def merge_drug_features(drug_features_path, abstracts_path, output_path):
    """
    Merge drug features into the abstracts file.

    Parameters:
    -----------
    drug_features_path : str
        Path to drug_features.csv (contains node_index as drug_id)
    abstracts_path : str
        Path to hfad_pubmed_abstracts.xlsx
    output_path : str
        Path where to save the merged output file
    """
    logger.info("=" * 80)
    logger.info("Merging Drug Features into Abstracts File")
    logger.info("=" * 80)

    # 1. Load drug features with error handling
    logger.info(f"\n[Step 1] Loading drug features from: {drug_features_path}")

    if not os.path.exists(drug_features_path):
        logger.error(f"ERROR: Drug features file not found: {drug_features_path}")
        return None

    # Try different approaches to handle malformed CSV
    try:
        # First attempt: use on_bad_lines='skip' to skip problematic rows
        drug_features_df = pd.read_csv(drug_features_path, on_bad_lines='skip')
        logger.info(f"  Loaded {len(drug_features_df)} drug entries (skipped bad lines)")
    except Exception as e1:
        logger.warning(f"  First attempt failed: {e1}")
        try:
            # Second attempt: use python engine which is more forgiving
            drug_features_df = pd.read_csv(
                drug_features_path, engine='python', on_bad_lines='skip'
            )
            logger.info(f"  Loaded {len(drug_features_df)} drug entries (python engine)")
        except Exception as e2:
            logger.warning(f"  Second attempt failed: {e2}")
            try:
                # Third attempt: read with error_bad_lines=False (older pandas)
                drug_features_df = pd.read_csv(
                    drug_features_path, error_bad_lines=False, warn_bad_lines=True
                )
                logger.info(f"  Loaded {len(drug_features_df)} drug entries")
            except Exception as e3:
                logger.error(f"ERROR: Could not read drug features file: {e3}")
                return None

    logger.info(f"  Columns: {drug_features_df.columns.tolist()}")

    # Check if node_index exists
    if 'node_index' not in drug_features_df.columns:
        logger.error("ERROR: 'node_index' column not found in drug_features.csv")
        logger.error(f"  Available columns: {drug_features_df.columns.tolist()}")
        return None

    # 2. Load abstracts file
    logger.info(f"\n[Step 2] Loading abstracts from: {abstracts_path}")

    if not os.path.exists(abstracts_path):
        logger.error(f"ERROR: Abstracts file not found: {abstracts_path}")
        return None

    abstracts_df = pd.read_excel(abstracts_path)
    logger.info(f"  Loaded {len(abstracts_df)} abstract entries")
    logger.info(f"  Columns: {abstracts_df.columns.tolist()}")

    # Check if drug_id exists
    if 'drug_id' not in abstracts_df.columns:
        logger.error("ERROR: 'drug_id' column not found in abstracts file")
        logger.error(f"  Available columns: {abstracts_df.columns.tolist()}")
        return None

    # 3. Prepare drug features for merging
    logger.info(f"\n[Step 3] Preparing drug features for merge...")

    # Check which feature columns are available
    available_features = [col for col in FEATURE_COLUMNS if col in drug_features_df.columns]
    missing_features = [col for col in FEATURE_COLUMNS if col not in drug_features_df.columns]

    logger.info(f"  Available feature columns: {available_features}")
    if missing_features:
        logger.info(f"  Missing feature columns: {missing_features}")

    # Select only the columns we need
    columns_to_select = ['node_index'] + available_features
    drug_features_subset = drug_features_df[columns_to_select].copy()

    # Rename node_index to drug_id for merging
    drug_features_subset = drug_features_subset.rename(columns={'node_index': 'drug_id'})

    # Remove duplicates (keep first occurrence)
    drug_features_subset = drug_features_subset.drop_duplicates(subset=['drug_id'])
    logger.info(f"  Unique drugs in features file: {len(drug_features_subset)}")

    # 4. Merge
    logger.info(f"\n[Step 4] Merging on drug_id...")

    # Get unique drug_ids in abstracts
    unique_drug_ids = abstracts_df['drug_id'].unique()
    logger.info(f"  Unique drug_ids in abstracts: {len(unique_drug_ids)}")

    # Convert both to same type for matching
    abstracts_df['drug_id'] = abstracts_df['drug_id'].astype(str).str.strip()
    drug_features_subset['drug_id'] = drug_features_subset['drug_id'].astype(str).str.strip()

    # Check overlap
    overlap = set(abstracts_df['drug_id'].unique()) & set(drug_features_subset['drug_id'])
    logger.info(f"  Matching drug_ids: {len(overlap)}")

    if len(overlap) == 0:
        logger.warning("\n  WARNING: No matching drug_ids found!")
        logger.info(f"  Sample drug_ids in abstracts: {list(abstracts_df['drug_id'].unique())[:5]}")
        logger.info(f"  Sample drug_ids in features: {list(drug_features_subset['drug_id'].unique())[:5]}")

    # Perform merge
    merged_df = abstracts_df.merge(
        drug_features_subset,
        on='drug_id',
        how='left'
    )

    logger.info(f"  Merged dataframe rows: {len(merged_df)}")

    # Check how many rows got features
    for col in available_features:
        non_null_count = merged_df[col].notna().sum()
        pct = (non_null_count / len(merged_df) * 100) if len(merged_df) > 0 else 0
        logger.info(f"  {col}: {non_null_count}/{len(merged_df)} rows have data ({pct:.1f}%)")

    # 5. Save merged file
    logger.info(f"\n[Step 5] Saving merged file to: {output_path}")

    # Create output directory if needed
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    merged_df.to_excel(output_path, index=False)
    logger.info(f"  Saved successfully!")

    # 6. Print summary
    logger.info("\n" + "=" * 80)
    logger.info("Merge Complete!")
    logger.info("=" * 80)
    logger.info(f"Output file: {output_path}")
    logger.info(f"Total rows: {len(merged_df)}")
    logger.info(f"Columns: {merged_df.columns.tolist()}")
    logger.info(f"\nFeature coverage:")
    for col in available_features:
        non_null_count = merged_df[col].notna().sum()
        pct = (non_null_count / len(merged_df) * 100) if len(merged_df) > 0 else 0
        logger.info(f"  {col}: {pct:.1f}%")

    return merged_df


def main():
    parser = argparse.ArgumentParser(
        description="Merge DrugBank Features into PubMed Abstracts",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage with defaults from config:
  python 1_merge_drugbank_features.py

  # Override input/output paths:
  python 1_merge_drugbank_features.py \\
    --drug-features ./data/drug_features.csv \\
    --abstracts ./results/hfad_pubmed_abstracts.xlsx \\
    --output ./results/hfad_pubmed_abstracts_with_features.xlsx
        """
    )

    parser.add_argument(
        "--drug-features",
        default=DRUGBANK_FEATURES_FILE,
        help=f"Path to drug_features.csv (default: {DRUGBANK_FEATURES_FILE})"
    )
    parser.add_argument(
        "--abstracts",
        default=ABSTRACTS_INPUT_FILE,
        help=f"Path to PubMed abstracts Excel file (default: {ABSTRACTS_INPUT_FILE})"
    )
    parser.add_argument(
        "--output",
        default=os.path.join(OUTPUT_DIR, 'hfad_pubmed_abstracts_with_features.xlsx'),
        help=f"Output file path (default: {os.path.join(OUTPUT_DIR, 'hfad_pubmed_abstracts_with_features.xlsx')})"
    )

    args = parser.parse_args()

    # Create parent directory of output file if needed
    os.makedirs(os.path.dirname(args.output), exist_ok=True)

    # Add file handler for logging
    log_file = os.path.join(
        os.path.dirname(args.output),
        'merge_drugbank_features.log'
    )
    file_handler = logging.FileHandler(log_file, mode='a')
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(file_handler)

    merged_df = merge_drug_features(
        args.drug_features,
        args.abstracts,
        args.output
    )

    if merged_df is not None:
        logger.info("\n\nPreview of merged data (first 5 rows):")
        logger.info("\n" + str(merged_df.head()))


if __name__ == "__main__":
    main()

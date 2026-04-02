#!/usr/bin/env python3
"""
Step 0: PubMed Abstract Extraction Pipeline

Extracts top-N drug predictions from Hetionet (RLR), adds DrugBank
features and MeSH synonyms, searches PubMed for drug-disease co-occurrences,
and fetches abstracts.

Search criteria:
  - Single search strategy (no multi-hop fallback)
  - [Title/Abstract] field only
  - All drug/disease synonyms used
  - Disease phrases decomposed into individual cardiac terms for improved recall

Parameters:
  - since_year = 2000
  - max_results per query = 200
  - max_abstracts per pair = 200

Usage:
    export ENTREZ_EMAIL="your.email@example.com"
    python scripts/0_pubmed_abstract_extraction.py \\
        --predictions ./data/hfad_probabilities.tsv \\
        --drugbank ./data/drugbank_features.csv \\
        --output-dir ./results
"""

import argparse
import pandas as pd
import numpy as np
import requests
import time
import json
import os
import sys
import logging
from datetime import datetime
from urllib.parse import quote
from Bio import Entrez, Medline

# Add parent directory to path for config import
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.config import (
    ENTREZ_EMAIL, PUBMED_SINCE_YEAR, PUBMED_MAX_RESULTS,
    MAX_ABSTRACTS_PER_PAIR, DISEASE_IDS, N_TOP_PER_DISEASE,
    PREDICTIONS_FILE, DRUGBANK_FEATURES_FILE, OUTPUT_DIR
)

# Configure logging — outputs to both console and file for background runs
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),  # console
    ]
)
logger = logging.getLogger(__name__)

# NCBI Entrez configuration
Entrez.email = ENTREZ_EMAIL

# ==============================================================================
# Step 1: Extract Top 50 Drugs per Disease
# ==============================================================================

def extract_top_drugs_per_disease(input_file, disease_ids, n_top=50):
    """
    Extract top N drugs for each specified disease based on prediction rank.
    """
    logger.info(f"Loading predictions from {input_file}")

    df = pd.read_csv(input_file, sep='\t')

    logger.info(f"Total rows loaded: {len(df)}")
    logger.info(f"Columns: {df.columns.tolist()}")

    df_filtered = df[df['disease_id'].isin(disease_ids)].copy()

    logger.info(f"Rows for diseases {disease_ids}: {len(df_filtered)}")

    top_drugs_list = []

    for disease_id in disease_ids:
        disease_df = df_filtered[df_filtered['disease_id'] == disease_id].copy()
        disease_df = disease_df.sort_values('disease_percentile', ascending=False)
        top_n = disease_df.head(n_top).copy()
        top_n['rank_in_disease'] = range(1, len(top_n) + 1)
        top_drugs_list.append(top_n)

        logger.info(f"Disease {disease_id}: Selected top {len(top_n)} drugs")
        if len(top_n) > 0:
            logger.info(f"  Top drug: {top_n.iloc[0]['drug_name']} (percentile: {top_n.iloc[0]['disease_percentile']:.4f})")

    top_drugs_df = pd.concat(top_drugs_list, ignore_index=True)
    logger.info(f"Total top drugs extracted: {len(top_drugs_df)}")

    return top_drugs_df


# ==============================================================================
# Step 2: Add Drug Features from Knowledge Graph
# ==============================================================================

def add_drug_features(drugs_df, kg_csv_path):
    """Add drug features from knowledge graph CSV file."""
    logger.info(f"Loading drug features from {kg_csv_path}")

    kg_df = pd.read_csv(kg_csv_path)
    logger.info(f"Knowledge graph entries: {len(kg_df)}")

    kg_features = kg_df.drop_duplicates(subset=['entity']).copy()
    kg_features = kg_features.rename(columns={'entity': 'drug_id', 'score': 'kg_score'})

    feature_cols = ['drug_id', 'kg_score']
    if 'is_fda_approved' in kg_features.columns:
        feature_cols.append('is_fda_approved')

    drugs_with_features = drugs_df.merge(kg_features[feature_cols], on='drug_id', how='left')
    logger.info(f"Added KG features. Rows after merge: {len(drugs_with_features)}")

    return drugs_with_features


def add_drugbank_features(drugs_df, drugbank_csv_path):
    """Add DrugBank features like description, mechanism of action, etc."""
    logger.info(f"Loading DrugBank features from {drugbank_csv_path}")

    try:
        drugbank_df = pd.read_csv(drugbank_csv_path)
        logger.info(f"DrugBank entries: {len(drugbank_df)}")

        feature_cols = ['drug_id']
        for col in ['description', 'mechanism_of_action', 'pharmacodynamics',
                    'protein_binding', 'Indication']:
            if col in drugbank_df.columns:
                feature_cols.append(col)

        drugbank_subset = drugbank_df[feature_cols].drop_duplicates(subset=['drug_id'])

        drugs_with_db = drugs_df.merge(drugbank_subset, on='drug_id', how='left')
        logger.info(f"Added DrugBank features. Rows: {len(drugs_with_db)}")
        return drugs_with_db

    except FileNotFoundError:
        logger.warning(f"DrugBank file not found: {drugbank_csv_path}")
        return drugs_df


# ==============================================================================
# Step 3: Add Drug and Disease Synonyms
# ==============================================================================

def get_mesh_synonyms(term_name, max_retries=3):
    """Query MeSH SPARQL endpoint to get synonyms for a drug or disease."""
    query = f"""
    PREFIX rdf: <http://www.w3.org/1999/02/22-rdf-syntax-ns#>
    PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
    PREFIX meshv: <http://id.nlm.nih.gov/mesh/vocab#>

    SELECT ?altLabel
    WHERE {{
      ?descriptor rdfs:label "{term_name}"@en .
      ?descriptor meshv:concept ?concept .
      ?concept meshv:term ?term .
      ?term meshv:altLabel ?altLabel .
      FILTER(?altLabel != "{term_name}"@en)
    }}
    """

    encoded_query = quote(query)
    url = f"http://id.nlm.nih.gov/mesh/sparql?query={encoded_query}&format=json&limit=50"

    for attempt in range(max_retries):
        try:
            headers = {'Accept': 'application/json', 'User-Agent': 'Mozilla/5.0'}
            response = requests.get(url, headers=headers, timeout=10)

            if response.status_code == 200:
                data = response.json()
                synonyms = []
                if 'results' in data and 'bindings' in data['results']:
                    for binding in data['results']['bindings']:
                        if 'altLabel' in binding and 'value' in binding['altLabel']:
                            synonym = binding['altLabel']['value']
                            if synonym.lower() != term_name.lower():
                                synonyms.append(synonym)
                return list(set(synonyms))[:10]

            time.sleep(0.5)

        except Exception as e:
            logger.warning(f"MeSH query error for '{term_name}' (attempt {attempt+1}): {e}")
            time.sleep(1)

    return []


# Manual disease synonyms mapping for HFAD diseases
# IMPROVED: Added decomposed single-word/short cardiac terms for better recall
DISEASE_SYNONYMS_MANUAL = {
    # doxorubicin induced cardiomyopathy (disease_id 99367)
    99367: [
        # --- Full phrase synonyms (original) ---
        "doxorubicin induced cardiomyopathy",
        "doxorubicin cardiomyopathy",
        "doxorubicin cardiotoxicity",
        "doxorubicin cardiac toxicity",
        "doxorubicin heart failure",
        "doxorubicin induced heart failure",
        "adriamycin cardiomyopathy",
        "adriamycin cardiotoxicity",
        "doxorubicin induced cardiac dysfunction",
        # --- Decomposed short terms (NEW — improves recall) ---
        "cardiomyopathy",
        "cardiotoxicity",
        "cardiac toxicity",
        "heart failure",
        "cardiac dysfunction",
        "myocardial injury",
        "myocardial damage",
        "left ventricular dysfunction",
        "cardiac injury",
        "ventricular dysfunction",
        "myocardial toxicity",
    ],
    # cardiomyopathy due to anthracyclines (disease_id 99214)
    99214: [
        # --- Full phrase synonyms (original) ---
        "anthracycline cardiomyopathy",
        "anthracycline induced cardiomyopathy",
        "anthracycline cardiotoxicity",
        "anthracycline cardiac toxicity",
        "anthracycline heart failure",
        "anthracycline induced heart failure",
        "anthracycline induced cardiac dysfunction",
        "chemotherapy induced cardiomyopathy",
        "chemotherapy cardiotoxicity",
        # --- Decomposed short terms (NEW — improves recall) ---
        "cardiomyopathy",
        "cardiotoxicity",
        "cardiac toxicity",
        "heart failure",
        "cardiac dysfunction",
        "myocardial injury",
        "myocardial damage",
        "left ventricular dysfunction",
        "cardiac injury",
        "ventricular dysfunction",
        "myocardial toxicity",
        "chemotherapy cardiac toxicity",
        "chemotherapy heart failure",
    ]
}


def add_synonyms(drugs_df):
    """Add drug and disease synonyms to the dataframe."""
    logger.info("Adding drug and disease synonyms...")

    drugs_df['drug_synonyms'] = ''
    drugs_df['disease_synonyms'] = ''

    unique_drugs = drugs_df[['drug_id', 'drug_name']].drop_duplicates()
    unique_diseases = drugs_df[['disease_id', 'disease_name']].drop_duplicates()

    drug_syn_cache = {}
    disease_syn_cache = {}

    # Fetch drug synonyms from MeSH
    logger.info(f"Fetching synonyms for {len(unique_drugs)} unique drugs...")
    for idx, row in unique_drugs.iterrows():
        drug_name = row['drug_name']
        if drug_name and not pd.isna(drug_name):
            synonyms = get_mesh_synonyms(drug_name)
            drug_syn_cache[row['drug_id']] = '; '.join(synonyms) if synonyms else ''
            time.sleep(0.3)

            if (len(drug_syn_cache)) % 10 == 0:
                logger.info(f"  Processed {len(drug_syn_cache)}/{len(unique_drugs)} drugs")

    # Use manual disease synonyms
    logger.info(f"Adding synonyms for {len(unique_diseases)} unique diseases...")
    for idx, row in unique_diseases.iterrows():
        disease_id = row['disease_id']
        disease_name = row['disease_name']

        if disease_id in DISEASE_SYNONYMS_MANUAL:
            synonyms = DISEASE_SYNONYMS_MANUAL[disease_id]
            synonyms = [s for s in synonyms if s.lower() != disease_name.lower()]
            disease_syn_cache[disease_id] = '; '.join(synonyms)
            logger.info(f"  Disease {disease_id}: Added {len(synonyms)} synonyms (incl. decomposed terms)")
        else:
            if disease_name and not pd.isna(disease_name):
                synonyms = get_mesh_synonyms(disease_name)
                disease_syn_cache[disease_id] = '; '.join(synonyms) if synonyms else ''
                time.sleep(0.3)

    drugs_df['drug_synonyms'] = drugs_df['drug_id'].map(drug_syn_cache).fillna('')
    drugs_df['disease_synonyms'] = drugs_df['disease_id'].map(disease_syn_cache).fillna('')

    logger.info("Synonyms added successfully")
    return drugs_df


# ==============================================================================
# Step 4: Search PubMed (NO-HOP: Single Strategy, Title/Abstract Only)
# ==============================================================================

def search_pubmed_for_pair(drug_name, drug_synonyms, disease_name, disease_synonyms,
                          disease_id=None, since_year=2000, max_results=200):
    """
    Search PubMed for articles about a drug-disease pair.

    NO-HOP version with improved recall:
      - Still single strategy, [Title/Abstract] only
      - Disease synonyms now include decomposed short terms like
        "cardiotoxicity", "heart failure" etc. so the query becomes:

        ("drug_name"[TIAB] OR "synonym1"[TIAB] OR ...)
        AND
        ("doxorubicin cardiotoxicity"[TIAB] OR "cardiotoxicity"[TIAB] OR "heart failure"[TIAB] OR ...)
        AND 2000:3000[dp]

      This catches articles that mention the drug + any cardiac term
      in Title/Abstract, without switching to [All Fields] or [MeSH].
    """
    # Prepare drug terms - no truncation, use all synonyms
    drug_terms = [drug_name]
    if drug_synonyms:
        drug_terms.extend([s.strip() for s in drug_synonyms.split(';') if s.strip()])
    drug_terms = list(dict.fromkeys([t for t in drug_terms if t]))

    # Prepare disease terms - use manual synonyms if available, no truncation
    disease_terms = [disease_name]
    if disease_id and disease_id in DISEASE_SYNONYMS_MANUAL:
        disease_terms.extend(DISEASE_SYNONYMS_MANUAL[disease_id])
    if disease_synonyms:
        disease_terms.extend([s.strip() for s in disease_synonyms.split(';') if s.strip()])
    disease_terms = list(dict.fromkeys([t for t in disease_terms if t]))

    if not drug_terms or not disease_terms:
        return []

    try:
        # Single strategy: Title/Abstract only
        drug_query = ' OR '.join([f'"{term}"[Title/Abstract]' for term in drug_terms])
        disease_query = ' OR '.join([f'"{term}"[Title/Abstract]' for term in disease_terms])
        query = f"({drug_query}) AND ({disease_query}) AND {since_year}:3000[dp]"

        handle = Entrez.esearch(db="pubmed", term=query, retmax=max_results)
        record = Entrez.read(handle)
        handle.close()

        pmids = record["IdList"]
        total_count = int(record.get("Count", len(pmids)))

        logger.info(f"  {drug_name} x {disease_name}: found {len(pmids)} articles (total available: {total_count})")

        return pmids

    except Exception as e:
        logger.error(f"PubMed search error for {drug_name} x {disease_name}: {e}")
        return []


def add_pubmed_ids(drugs_df, since_year=2000, max_results=200):
    """
    Add PubMed IDs for each drug-disease pair.
    """
    logger.info("Searching PubMed for drug-disease publications...")
    logger.info(f"Search parameters: since_year={since_year}, max_results={max_results}")
    logger.info(f"Search strategy: Single strategy, [Title/Abstract] only, no fallback")

    drugs_df['pubmed_ids'] = ''
    drugs_df['pubmed_count'] = 0

    total_found = 0

    for idx, row in drugs_df.iterrows():
        try:
            pubmed_ids = search_pubmed_for_pair(
                row['drug_name'],
                row.get('drug_synonyms', ''),
                row['disease_name'],
                row.get('disease_synonyms', ''),
                disease_id=row.get('disease_id'),
                since_year=since_year,
                max_results=max_results
            )

            drugs_df.at[idx, 'pubmed_ids'] = '; '.join(pubmed_ids)
            drugs_df.at[idx, 'pubmed_count'] = len(pubmed_ids)
            total_found += len(pubmed_ids)

            if (idx + 1) % 10 == 0:
                logger.info(f"  Progress: {idx+1}/{len(drugs_df)} pairs searched ({total_found} articles total)")

            time.sleep(0.5)  # NCBI rate limiting

        except Exception as e:
            logger.error(f"Error searching PubMed for row {idx}: {e}")

    logger.info(f"PubMed search completed. Total articles found: {total_found}")

    return drugs_df


# ==============================================================================
# Step 5: Fetch PubMed Abstracts
# ==============================================================================

def fetch_pubmed_abstract(pubmed_id):
    """Fetch title and abstract for a PubMed ID."""
    try:
        handle = Entrez.efetch(db="pubmed", id=pubmed_id, rettype="medline", retmode="text")
        record = Medline.read(handle)
        handle.close()

        return {
            'pubmed_id': pubmed_id,
            'title': record.get('TI', ''),
            'abstract': record.get('AB', '')
        }

    except Exception as e:
        logger.warning(f"Error fetching abstract for {pubmed_id}: {e}")
        return {'pubmed_id': pubmed_id, 'title': '', 'abstract': ''}


def fetch_all_abstracts(drugs_df, max_abstracts_per_pair=200, output_dir=''):
    """
    Fetch abstracts for all PubMed IDs in the dataframe.
    Uses a cache to avoid fetching the same PMID twice.
    """
    logger.info(f"Fetching PubMed abstracts (max {max_abstracts_per_pair} per pair)...")

    # Collect all unique PubMed IDs first
    all_unique_pmids = set()
    for idx, row in drugs_df.iterrows():
        pubmed_ids_str = row.get('pubmed_ids', '')
        if pubmed_ids_str:
            pmids = [pid.strip() for pid in pubmed_ids_str.split(';') if pid.strip()]
            all_unique_pmids.update(pmids[:max_abstracts_per_pair])

    logger.info(f"Total unique PubMed IDs to fetch: {len(all_unique_pmids)}")

    # Fetch all unique abstracts into a cache
    abstracts_cache = {}
    for i, pmid in enumerate(all_unique_pmids):
        if (i + 1) % 50 == 0:
            logger.info(f"  Fetching abstract {i+1}/{len(all_unique_pmids)}")

        abstracts_cache[pmid] = fetch_pubmed_abstract(pmid)
        time.sleep(0.4)

        # Periodic save to avoid losing progress
        if (i + 1) % 500 == 0 and output_dir:
            cache_file = os.path.join(output_dir, 'abstracts_cache_checkpoint.json')
            with open(cache_file, 'w') as f:
                json.dump(abstracts_cache, f)
            logger.info(f"  Saved abstract cache checkpoint ({len(abstracts_cache)} abstracts)")

    logger.info(f"Fetched {len(abstracts_cache)} unique abstracts")

    # Build the long-format result dataframe
    abstracts_list = []
    for idx, row in drugs_df.iterrows():
        pubmed_ids_str = row.get('pubmed_ids', '')

        if pubmed_ids_str:
            pubmed_ids = [pid.strip() for pid in pubmed_ids_str.split(';') if pid.strip()]
            pubmed_ids = pubmed_ids[:max_abstracts_per_pair]

            for pid in pubmed_ids:
                abstract_data = abstracts_cache.get(pid, {
                    'pubmed_id': pid, 'title': '', 'abstract': ''
                }).copy()

                abstract_data['drug_id'] = row['drug_id']
                abstract_data['drug_name'] = row['drug_name']
                abstract_data['disease_id'] = row['disease_id']
                abstract_data['disease_name'] = row['disease_name']
                abstract_data['rank_in_disease'] = row.get('rank_in_disease', '')
                abstract_data['prediction'] = row.get('prediction', '')

                abstracts_list.append(abstract_data)

    abstracts_df = pd.DataFrame(abstracts_list)
    logger.info(f"Total abstract rows (long format): {len(abstracts_df)}")

    return abstracts_df


# ==============================================================================
# Main Pipeline
# ==============================================================================

def main():
    parser = argparse.ArgumentParser(
        description="PubMed Abstract Extraction Pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Basic usage with defaults from config:
  python 0_pubmed_abstract_extraction.py

  # Override input/output paths:
  python 0_pubmed_abstract_extraction.py \\
    --predictions ./data/hfad_probabilities.tsv \\
    --drugbank ./data/drugbank_features.csv \\
    --output-dir ./results

  # Adjust search parameters:
  python 0_pubmed_abstract_extraction.py \\
    --since-year 2015 \\
    --max-results 100 \\
    --n-top 25
        """
    )

    parser.add_argument(
        "--predictions",
        default=PREDICTIONS_FILE,
        help=f"Path to predictions TSV file (default: {PREDICTIONS_FILE})"
    )
    parser.add_argument(
        "--drugbank",
        default=DRUGBANK_FEATURES_FILE,
        help=f"Path to DrugBank features CSV (default: {DRUGBANK_FEATURES_FILE})"
    )
    parser.add_argument(
        "--output-dir",
        default=OUTPUT_DIR,
        help=f"Output directory for results (default: {OUTPUT_DIR})"
    )
    parser.add_argument(
        "--n-top",
        type=int,
        default=N_TOP_PER_DISEASE,
        help=f"Number of top drugs per disease (default: {N_TOP_PER_DISEASE})"
    )
    parser.add_argument(
        "--since-year",
        type=int,
        default=PUBMED_SINCE_YEAR,
        help=f"Minimum publication year for PubMed (default: {PUBMED_SINCE_YEAR})"
    )
    parser.add_argument(
        "--max-results",
        type=int,
        default=PUBMED_MAX_RESULTS,
        help=f"Max results per PubMed query (default: {PUBMED_MAX_RESULTS})"
    )
    parser.add_argument(
        "--max-abstracts",
        type=int,
        default=MAX_ABSTRACTS_PER_PAIR,
        help=f"Max abstracts per drug-disease pair (default: {MAX_ABSTRACTS_PER_PAIR})"
    )

    args = parser.parse_args()

    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)

    # Add file handler for logging
    log_file = os.path.join(args.output_dir, 'pubmed_extraction.log')
    file_handler = logging.FileHandler(log_file, mode='a')
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(file_handler)

    logger.info("=" * 80)
    logger.info("PubMed Abstract Extraction Pipeline (NO-HOP, Improved Recall)")
    logger.info(f"  Search: [Title/Abstract] only, single strategy, no fallback")
    logger.info(f"  Disease synonyms: expanded with decomposed cardiac terms")
    logger.info(f"  Since year: {args.since_year}")
    logger.info(f"  Max results per query: {args.max_results}")
    logger.info(f"  Max abstracts per pair: {args.max_abstracts}")
    logger.info("=" * 80)

    # Step 1: Extract top drugs
    logger.info(f"\n[Step 1/5] Extracting top {args.n_top} drugs per disease...")
    top_drugs_df = extract_top_drugs_per_disease(
        args.predictions, DISEASE_IDS, args.n_top
    )

    intermediate_file = os.path.join(args.output_dir, 'hfad_top_drugs_basic.csv')
    top_drugs_df.to_csv(intermediate_file, index=False)
    logger.info(f"Saved basic top drugs to {intermediate_file}")

    # Step 2: Add drug features (if files exist)
    logger.info("\n[Step 2/5] Adding drug features...")

    if os.path.exists(args.drugbank):
        top_drugs_df = add_drugbank_features(top_drugs_df, args.drugbank)
    else:
        logger.warning(f"DrugBank file not found: {args.drugbank}")

    # Step 3: Add synonyms
    logger.info("\n[Step 3/5] Adding drug and disease synonyms...")
    top_drugs_df = add_synonyms(top_drugs_df)

    with_synonyms_file = os.path.join(args.output_dir, 'hfad_top_drugs_with_synonyms.xlsx')
    top_drugs_df.to_excel(with_synonyms_file, index=False)
    logger.info(f"Saved drugs with synonyms to {with_synonyms_file}")

    # Step 4: Search PubMed (NO-HOP: single strategy)
    logger.info("\n[Step 4/5] Searching PubMed for publications (NO-HOP)...")
    top_drugs_df = add_pubmed_ids(
        top_drugs_df, since_year=args.since_year, max_results=args.max_results
    )

    with_pubmed_file = os.path.join(args.output_dir, 'hfad_top_drugs_with_pubmed.xlsx')
    top_drugs_df.to_excel(with_pubmed_file, index=False)
    logger.info(f"Saved drugs with PubMed IDs to {with_pubmed_file}")

    # Step 5: Fetch abstracts
    logger.info("\n[Step 5/5] Fetching PubMed abstracts...")
    abstracts_df = fetch_all_abstracts(
        top_drugs_df, max_abstracts_per_pair=args.max_abstracts, output_dir=args.output_dir
    )

    abstracts_file = os.path.join(args.output_dir, 'hfad_pubmed_abstracts.xlsx')
    abstracts_df.to_excel(abstracts_file, index=False)
    logger.info(f"Saved PubMed abstracts to {abstracts_file}")

    # Final summary
    logger.info("\n" + "=" * 80)
    logger.info("Pipeline Completed Successfully!")
    logger.info("=" * 80)
    logger.info(f"Total drugs: {len(top_drugs_df)}")
    logger.info(f"Total PubMed articles: {top_drugs_df['pubmed_count'].sum()}")
    logger.info(f"Total abstracts fetched: {len(abstracts_df)}")
    logger.info(f"\nOutput files in: {args.output_dir}")
    logger.info(f"  1. hfad_top_drugs_with_pubmed.xlsx (main output)")
    logger.info(f"  2. hfad_pubmed_abstracts.xlsx (abstracts)")
    logger.info(f"  3. pubmed_extraction.log (this log)")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Step 5: ClinicalTrials.gov Validation

Validates drug repurposing candidates against ClinicalTrials.gov using the v2
API. For each drug-disease pair classified in Step 3, searches for existing
clinical trials and retrieves trial details (phase, status, conditions,
completion date).

Search strategies (tried in order):
  1. drug AND (Cardiomyopathy OR Heart Failure)
  2. drug AND Doxorubicin Induced Cardiomyopathy
  3. drug AND Anthracycline Cardiomyopathy

Usage:
    python scripts/5_clinical_trial_validation.py \
        --input ./results/classified_summary.csv \
        --output ./results/clinical_trial_validation.csv
"""

import argparse
import pandas as pd
import requests
import time
import urllib.parse
import re
import json
import os
import sys
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.config import OUTPUT_DIR


# ---------------------------------------------------------------------------
# ClinicalTrials.gov API Helpers
# ---------------------------------------------------------------------------

def clean_term(term):
    """Clean and prepare search terms by removing special characters."""
    if not isinstance(term, str):
        return ""
    cleaned = re.sub(r'[^\w\s]', '', term)
    return cleaned.strip()


def get_nested_value(data, path, default="Unknown"):
    """Safely access nested dictionary values using dot-notation path."""
    try:
        obj = data
        for key in path.split('.'):
            if obj is None:
                return default
            if isinstance(obj, list):
                try:
                    key = int(key)
                    if key >= len(obj):
                        return default
                    obj = obj[key]
                except (ValueError, IndexError):
                    return default
            elif isinstance(obj, dict):
                obj = obj.get(key)
            else:
                return default
        return obj if obj is not None else default
    except (AttributeError, KeyError, TypeError, IndexError):
        return default


def get_trial_details(nct_id):
    """
    Retrieve detailed information for a specific clinical trial by NCT ID
    using the ClinicalTrials.gov v2 API.

    Returns dict with: nct_id, brief_title, official_title,
    primary_completion_date, study_phase, conditions, status
    """
    try:
        url = f"https://clinicaltrials.gov/api/v2/studies/{nct_id}?format=json"
        response = requests.get(url, timeout=30)

        if response.status_code == 200:
            study_data = response.json()

            primary_completion_date = get_nested_value(
                study_data,
                'protocolSection.statusModule.primaryCompletionDateStruct.date'
            )
            primary_completion_date_type = get_nested_value(
                study_data,
                'protocolSection.statusModule.primaryCompletionDateStruct.type',
                default=None
            )

            phases_list = get_nested_value(
                study_data, 'protocolSection.designModule.phases', []
            )
            study_phase = "Unknown"
            if isinstance(phases_list, list) and phases_list:
                valid_phases = [p for p in phases_list if p and isinstance(p, str)]
                if valid_phases:
                    study_phase = valid_phases[0]

            conditions_list = get_nested_value(
                study_data, 'protocolSection.conditionsModule.conditions', []
            )
            if not isinstance(conditions_list, list) or not conditions_list:
                conditions = ["Unknown"]
            else:
                conditions = [str(c) for c in conditions_list if c]
                if not conditions:
                    conditions = ["None Provided"]

            status = get_nested_value(
                study_data, 'protocolSection.statusModule.overallStatus'
            )
            brief_title = get_nested_value(
                study_data, 'protocolSection.identificationModule.briefTitle'
            )
            official_title = get_nested_value(
                study_data, 'protocolSection.identificationModule.officialTitle'
            )

            return {
                "nct_id": nct_id,
                "brief_title": brief_title,
                "official_title": official_title,
                "primary_completion_date": primary_completion_date,
                "primary_completion_date_type": primary_completion_date_type,
                "study_phase": study_phase,
                "conditions": conditions,
                "status": status
            }

        elif response.status_code == 404:
            print(f"  NCT ID {nct_id}: Not found (404)")
            return None
        else:
            print(f"  NCT ID {nct_id}: Request failed ({response.status_code})")
            return None

    except requests.exceptions.RequestException as e:
        print(f"  Network error for {nct_id}: {e}")
        return None
    except Exception as e:
        print(f"  Unexpected error for {nct_id}: {e}")
        return None


def search_clinical_trials_v2(drug, disease="cardiomyopathy"):
    """
    Search for clinical trials using the ClinicalTrials.gov v2 API.

    Tries three query approaches in order:
      1. drug AND (Cardiomyopathy OR Heart Failure)
      2. drug AND Doxorubicin Induced Cardiomyopathy
      3. drug AND Anthracycline Cardiomyopathy

    Returns a list of NCT IDs if found, empty list otherwise.
    """
    drug_clean = clean_term(drug)
    base_url = "https://clinicaltrials.gov/api/v2/studies"

    query_approaches = [
        {
            "url": (f"{base_url}?query.term={urllib.parse.quote(drug_clean)}"
                    "+AND+(Cardiomyopathy+OR+Heart+Failure)&pageSize=100&format=json"),
            "desc": "drug AND (Cardiomyopathy OR Heart Failure)"
        },
        {
            "url": (f"{base_url}?query.term={urllib.parse.quote(drug_clean)}"
                    "+AND+Doxorubicin+Induced+Cardiomyopathy&pageSize=100&format=json"),
            "desc": "drug AND Doxorubicin Induced Cardiomyopathy"
        },
        {
            "url": (f"{base_url}?query.term={urllib.parse.quote(drug_clean)}"
                    "+AND+Anthracycline+Cardiomyopathy&pageSize=100&format=json"),
            "desc": "drug AND Anthracycline Cardiomyopathy"
        }
    ]

    for approach in query_approaches:
        try:
            response = requests.get(approach["url"], timeout=30)

            if response.status_code == 200:
                results = response.json()

                if 'studies' in results and results['studies']:
                    nct_ids = [
                        study.get('protocolSection', {})
                             .get('identificationModule', {})
                             .get('nctId')
                        for study in results['studies']
                    ]
                    nct_ids = [nid for nid in nct_ids if nid]

                    if nct_ids:
                        print(f"  Found {len(nct_ids)} trials for {drug_clean} "
                              f"using {approach['desc']}")

                        # If not explicitly searching cardiomyopathy, filter results
                        if "cardiomyopathy" not in approach["desc"].lower():
                            filtered = _filter_cardiomyopathy_trials(results['studies'])
                            if filtered:
                                return filtered
                        else:
                            return nct_ids

            time.sleep(0.3)

        except Exception as e:
            print(f"  Error searching for {drug_clean}: {e}")
            continue

    return []


def _filter_cardiomyopathy_trials(studies):
    """Filter a list of study results for cardiomyopathy-related trials."""
    filtered_ids = []
    for study in studies:
        conditions = []
        try:
            conditions = [
                c.lower() for c in
                study.get('protocolSection', {})
                     .get('conditionsModule', {})
                     .get('conditions', [])
            ]
        except (AttributeError, TypeError):
            pass

        keywords = []
        try:
            keywords = [
                k.lower() for k in
                study.get('protocolSection', {})
                     .get('conditionsModule', {})
                     .get('keywords', [])
            ]
        except (AttributeError, TypeError):
            pass

        title = ""
        try:
            title = study.get('protocolSection', {}).get(
                'identificationModule', {}
            ).get('officialTitle', '').lower()
        except (AttributeError, TypeError):
            pass

        brief_desc = ""
        try:
            brief_desc = study.get('protocolSection', {}).get(
                'descriptionModule', {}
            ).get('briefSummary', '').lower()
        except (AttributeError, TypeError):
            pass

        if (any('cardiomyopathy' in c for c in conditions) or
                any('cardiomyopathy' in k for k in keywords) or
                'cardiomyopathy' in title or
                'cardiomyopathy' in brief_desc):
            nct_id = (study.get('protocolSection', {})
                           .get('identificationModule', {})
                           .get('nctId'))
            if nct_id:
                filtered_ids.append(nct_id)

    return filtered_ids


# ---------------------------------------------------------------------------
# Row-level Processing
# ---------------------------------------------------------------------------

def process_drug_row(row):
    """
    Process a single drug row: search for clinical trials, get details for
    ALL found trials, and aggregate details into the row's columns.
    """
    drug = row.get("drug_name", "")
    disease = row.get("disease_name", "")

    # Initialize columns
    row["has_clinical_trial"] = "No"
    row["clinical_trial_count"] = 0
    row["clinical_trial_id"] = None
    row["additional_trials"] = None
    row["search_status"] = "Not Processed"
    row["primary_completion_date"] = None
    row["study_phase"] = None
    row["trial_conditions"] = None
    row["trial_status"] = None
    row["trial_title"] = None

    if not isinstance(drug, str) or not drug.strip():
        row["search_status"] = "Skipped - Invalid drug name"
        return row

    if not (isinstance(disease, str) and
            ("cardiomyopathy" in disease.lower() or
             "heartfailure" in disease.lower())):
        row["search_status"] = "Skipped - Not cardiomyopathy related"
        return row

    print(f"  Searching for {drug}...")
    trial_ids = search_clinical_trials_v2(drug)

    if not trial_ids:
        row["search_status"] = "No trials found"
        return row

    row["has_clinical_trial"] = "Yes"
    row["clinical_trial_count"] = len(trial_ids)
    row["clinical_trial_id"] = trial_ids[0]
    if len(trial_ids) > 1:
        row["additional_trials"] = ",".join(trial_ids[1:])

    # Aggregate details from ALL trials
    all_phases, all_statuses, all_dates, all_titles, all_conds = [], [], [], [], []

    for nct_id in trial_ids:
        details = get_trial_details(nct_id)
        if details:
            all_phases.append(details.get("study_phase", "Unknown"))
            all_statuses.append(details.get("status", "Unknown"))
            date_str = details.get('primary_completion_date', 'Unknown')
            date_type = details.get('primary_completion_date_type', 'N/A')
            all_dates.append(f"{date_str} ({date_type})")
            all_titles.append(details.get("brief_title", "Unknown"))
            all_conds.append("; ".join(details.get("conditions", ["Unknown"])))
        else:
            all_phases.append("Retrieval Failed")
            all_statuses.append("Retrieval Failed")
            all_dates.append("Retrieval Failed")
            all_titles.append("Retrieval Failed")
            all_conds.append("Retrieval Failed")
        time.sleep(0.3)

    sep = " || "
    row["study_phase"] = sep.join(all_phases)
    row["trial_status"] = sep.join(all_statuses)
    row["primary_completion_date"] = sep.join(all_dates)
    row["trial_title"] = sep.join(all_titles)
    row["trial_conditions"] = " --- ".join(all_conds)
    row["search_status"] = "Success - Found and processed details"

    return row


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Validate drug candidates against ClinicalTrials.gov"
    )
    parser.add_argument("--input",
                        default=os.path.join(OUTPUT_DIR, "classified_summary.csv"),
                        help="Input classified summary CSV from Step 3")
    parser.add_argument("--output",
                        default=os.path.join(OUTPUT_DIR, "clinical_trial_validation.csv"),
                        help="Output CSV with clinical trial annotations")
    parser.add_argument("--batch-size", type=int, default=20,
                        help="Number of drugs per batch")
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"Error: Input file not found at {args.input}")
        sys.exit(1)

    print(f"Loading data from {args.input}...")
    data = pd.read_csv(args.input)
    print(f"Loaded {len(data)} rows")

    # Initialize output columns
    for col in ["has_clinical_trial", "clinical_trial_count", "clinical_trial_id",
                 "additional_trials", "search_status", "primary_completion_date",
                 "study_phase", "trial_conditions", "trial_status", "trial_title"]:
        data[col] = None
    data["has_clinical_trial"] = "No"
    data["clinical_trial_count"] = 0

    columns_to_update = [
        "has_clinical_trial", "clinical_trial_count", "clinical_trial_id",
        "additional_trials", "search_status", "primary_completion_date",
        "study_phase", "trial_conditions", "trial_status", "trial_title"
    ]

    batch_size = args.batch_size
    total_batches = (len(data) + batch_size - 1) // batch_size

    print(f"Processing {len(data)} drugs in {total_batches} batches...")

    for i in tqdm(range(0, len(data), batch_size), total=total_batches,
                  desc="Processing drug batches"):
        batch_indices = data.index[i:min(i + batch_size, len(data))]

        for idx in batch_indices:
            row_to_process = data.loc[idx].copy()
            updated_row = process_drug_row(row_to_process)
            for col in columns_to_update:
                data.loc[idx, col] = updated_row.get(col)

        time.sleep(1)

        # Intermediate save every 5 batches
        if i > 0 and (i // batch_size) % 5 == 0:
            intermediate_path = args.output.replace('.csv', '_intermediate.csv')
            data.to_csv(intermediate_path, index=False)
            print(f"\nSaved intermediate results to {intermediate_path}")

    # Save final results
    os.makedirs(os.path.dirname(args.output) or '.', exist_ok=True)
    data.to_csv(args.output, index=False)
    print(f"\nFinal results saved to: {args.output}")

    # Print summary
    trials_found = data[data["has_clinical_trial"] == "Yes"]
    print(f"\n{'='*50}")
    print(f"Summary")
    print(f"{'='*50}")
    print(f"Total drugs examined:            {len(data)}")
    print(f"Drugs with clinical trials:      {len(trials_found)}")
    if len(data) > 0:
        print(f"Percentage with trials:          {len(trials_found)/len(data)*100:.1f}%")

    if len(trials_found) > 0:
        print(f"\nDrugs with cardiomyopathy clinical trials:")
        for _, row in trials_found.head(5).iterrows():
            print(f"  - {row.get('drug_name', 'N/A')}: "
                  f"{row.get('clinical_trial_count', 0)} trials "
                  f"(NCT: {row.get('clinical_trial_id', 'N/A')})")


if __name__ == "__main__":
    main()

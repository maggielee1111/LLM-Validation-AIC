#!/usr/bin/env python3
"""
Step 2: LLM-Guided Abstract Analysis (with Study Type Classification)

Uses GPT-4.1 (via OpenAI Responses API) to classify each PubMed abstract for
a drug-disease pair as Positive/Neutral/Negative and determine the Study_Type
(Human/Animal_in_vivo/In_vitro/Review/Computational/Not_specified).

Features:
  - Resume-capable: skips already-processed abstracts
  - Exponential backoff with jitter for rate limits
  - Real-time CSV output (each abstract saved immediately)
  - Batch processing with configurable batch size

Usage:
    export OPENAI_API_KEY="sk-..."
    python scripts/2_llm_abstract_analysis.py \
        --input ./data/hfad_top100_pubmed_abstracts_with_features.xlsx \
        --output-dir ./results \
        --disease-id 99214
"""

import argparse
import pandas as pd
import time
import random
import numpy as np
import os
import re
import sys
from collections import Counter
from openai import OpenAI, RateLimitError, APIError

# Add parent directory to path for config import
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from scripts.config import (
    OPENAI_API_KEY, LLM_MODEL, LLM_TEMPERATURE, LLM_MAX_RETRIES,
    ABSTRACTS_INPUT_FILE, OUTPUT_DIR,
    ABSTRACT_OUTPUT_CSV, SUMMARY_OUTPUT_CSV
)


# ---------------------------------------------------------------------------
# Prompt Construction
# ---------------------------------------------------------------------------

def construct_comprehensive_prompt(row, abstract):
    """
    Build the LLM prompt that includes drug info, disease info, and the abstract.

    The prompt instructs the model to:
      1. Classify effectiveness as Positive/Neutral/Negative
      2. Classify the study type (Human/Animal_in_vivo/In_vitro/Review/
         Computational/Not_specified)
      3. Provide a brief explanation citing evidence from the abstract

    CRITICAL: The model is instructed to answer strictly based on the provided
    text and NOT use outside knowledge.
    """
    drug_name = row['drug_name']
    disease_name = row['disease_name']

    prompt = (
        f"You are an expert biomedical researcher. Your task is to determine whether {drug_name} is effective "
        f"against {disease_name}, AND to classify the study type described in the abstract.\n\n"
        f"CRITICAL INSTRUCTION: Answer strictly based ONLY on the provided text below. "
        f"Do not use outside knowledge or prior training data regarding this drug or disease. "
        f"If the abstract does not explicitly state the drug is effective for this specific disease, classify as Neutral.\n"
        f"--- BEGIN PROVIDED TEXT ---\n"
        f"[Drug Info]: {drug_name}\n"
    )

    # Add key drug information fields (from merged drug_features.csv)
    key_fields = ['description', 'mechanism_of_action', 'protein_binding', 'pharmacodynamics', 'category']
    for field in key_fields:
        if field in row.index and pd.notnull(row[field]) and row[field]:
            value = str(row[field])
            prompt += f"{field.replace('_', ' ').title()}: {value}\n"

    # Add drug synonyms (if available)
    drug_synonyms = []
    for i in range(1, 11):
        syn_col = f"drug_synonym{i}"
        if syn_col in row.index and pd.notnull(row[syn_col]) and row[syn_col]:
            drug_synonyms.append(str(row[syn_col]))
    if drug_synonyms:
        prompt += f"Drug Synonyms: {', '.join(drug_synonyms)}\n"

    # Add disease information
    prompt += f"\nDISEASE INFORMATION:\n"
    prompt += f"Disease: {disease_name}\n"

    # Add disease synonyms (if available)
    disease_synonyms = []
    for i in range(1, 11):
        syn_col = f"disease_synonym{i}"
        if syn_col in row.index and pd.notnull(row[syn_col]) and row[syn_col]:
            disease_synonyms.append(str(row[syn_col]))
    if disease_synonyms:
        prompt += f"Disease Synonyms: {', '.join(disease_synonyms)}\n"

    prompt += f"[Abstract]: {abstract}\n"
    prompt += f"--- END PROVIDED TEXT ---\n\n"

    prompt += (
        "Based solely on the text delimited above, provide your assessment in the following format:\n\n"
        "Result: [Positive/Neutral/Negative] \n"
        "(Definitions: \n"
        "- Positive: The text explicitly indicates the drug is effective.\n"
        "- Neutral: The text is uncertain, provides insufficient evidence, or describes a study with no clear conclusion.\n"
        "- Negative: The text indicates the drug is harmful or ineffective.)\n\n"
        "Study_Type: [Human/Animal_in_vivo/In_vitro/Review/Computational/Not_specified]\n"
        "(Definitions:\n"
        "- Human: The abstract describes a clinical trial, cohort study, case report, retrospective study, "
        "or any other study conducted in human patients or participants.\n"
        "- Animal_in_vivo: The abstract describes an in vivo experiment in animals (e.g., mice, rats, rabbits, "
        "zebrafish, dogs, pigs, or any animal model). Keywords include 'mouse', 'mice', 'rat', 'murine', "
        "'animal model', 'in vivo', 'xenograft', etc.\n"
        "- In_vitro: The abstract describes only cell culture, cell line, or in vitro experiments with no "
        "animal or human subjects.\n"
        "- Review: The abstract is a review article, meta-analysis, or systematic review summarizing existing literature.\n"
        "- Computational: The abstract describes only computational, bioinformatics, molecular docking, "
        "or in silico analysis with no wet-lab experiments.\n"
        "- Not_specified: The abstract does not provide enough information to determine the study type.)\n\n"
        "Explanation: Provide a brief explanation in 2-3 sentences citing specific evidence strictly from the provided abstract."
    )
    return prompt


# ---------------------------------------------------------------------------
# OpenAI API Call with Retry
# ---------------------------------------------------------------------------

def call_gpt_with_retry(client, prompt, model, temperature, max_retries=5):
    """
    Call the OpenAI Responses API with exponential backoff retry logic.

    Uses the 'responses' endpoint (model: gpt-4.1) with temperature=0.2
    for consistent, reproducible classifications.
    """
    for attempt in range(max_retries):
        try:
            response = client.responses.create(
                model=model,
                input=prompt,
                temperature=temperature,
            )
            # Extract text from the response output
            for item in response.output:
                if hasattr(item, "type") and item.type == "message":
                    if hasattr(item, "content"):
                        for content_item in item.content:
                            if hasattr(content_item, "text"):
                                return content_item.text.strip()
            return "No output found in response structure."

        except RateLimitError as e:
            print(f"Rate limit error (attempt {attempt+1}/{max_retries}): {e}")
            if attempt == max_retries - 1:
                return f"API call error after {max_retries} attempts: {str(e)}"
            wait_time = (2 ** attempt) + random.uniform(0, 1) + 20
            print(f"Waiting {wait_time:.2f} seconds before retrying...")
            time.sleep(wait_time)

        except APIError as e:
            print(f"API error (attempt {attempt+1}/{max_retries}): {e}")
            if attempt == max_retries - 1:
                return f"API call error after {max_retries} attempts: {str(e)}"
            wait_time = (2 ** attempt) + random.uniform(0, 1) + 5
            print(f"Waiting {wait_time:.2f} seconds before retrying...")
            time.sleep(wait_time)

        except Exception as e:
            print(f"Unexpected error (attempt {attempt+1}/{max_retries}): {e}")
            if attempt == max_retries - 1:
                return f"API call error after {max_retries} attempts: {str(e)}"
            wait_time = (2 ** attempt) + random.uniform(0, 1)
            print(f"Waiting {wait_time:.2f} seconds before retrying...")
            time.sleep(wait_time)

    return "Failed after maximum retry attempts"


# ---------------------------------------------------------------------------
# Output Parsing
# ---------------------------------------------------------------------------

def parse_assessment_output(output):
    """
    Parse the LLM output to extract Result, Study_Type, and Explanation.

    Expected format:
        Result: [Positive/Neutral/Negative]
        Study_Type: [Human/Animal_in_vivo/In_vitro/Review/Computational/Not_specified]
        Explanation: [explanation]
    """
    result = "Unknown"
    study_type = "Not_specified"
    explanation = ""

    if output and not output.startswith("API call error"):
        # --- Parse Result ---
        result_match = re.search(r'result:\s*(positive|neutral|negative)', output.lower())
        if result_match:
            result = result_match.group(1).capitalize()

        if result == "Unknown":
            alt_result_match = re.search(r'result\s*[-:]\s*(positive|neutral|negative)', output.lower())
            if alt_result_match:
                result = alt_result_match.group(1).capitalize()

        # --- Parse Study_Type ---
        study_type_match = re.search(
            r'study[_ ]?type:\s*(human|animal[_ ]?in[_ ]?vivo|in[_ ]?vitro|review|computational|not[_ ]?specified)',
            output.lower()
        )
        if study_type_match:
            raw_study = study_type_match.group(1).strip()
            study_type_map = {
                'human': 'Human',
                'animal_in_vivo': 'Animal_in_vivo',
                'animal in vivo': 'Animal_in_vivo',
                'in_vitro': 'In_vitro',
                'in vitro': 'In_vitro',
                'review': 'Review',
                'computational': 'Computational',
                'not_specified': 'Not_specified',
                'not specified': 'Not_specified',
            }
            study_type = study_type_map.get(raw_study, 'Not_specified')

        # Broader keyword detection for Study_Type if regex didn't match
        if study_type == "Not_specified":
            output_lower = output.lower()
            study_section_match = re.search(
                r'study[_ ]?type[:\s-]+(.*?)(?:\n|explanation)', output_lower, re.DOTALL
            )
            if study_section_match:
                section = study_section_match.group(1).strip()
                if 'human' in section or 'clinical' in section or 'patient' in section:
                    study_type = 'Human'
                elif any(kw in section for kw in ['animal', 'in vivo', 'mice', 'mouse', 'rat', 'murine']):
                    study_type = 'Animal_in_vivo'
                elif 'in vitro' in section or 'cell' in section:
                    study_type = 'In_vitro'
                elif 'review' in section or 'meta-analysis' in section or 'systematic' in section:
                    study_type = 'Review'
                elif 'computational' in section or 'in silico' in section or 'docking' in section:
                    study_type = 'Computational'

        # --- Parse Explanation ---
        explanation_match = re.search(
            r'explanation:\s*(.*?)(?:\n\n|\n*$)', output, re.IGNORECASE | re.DOTALL
        )
        if explanation_match:
            explanation = explanation_match.group(1).strip()
        else:
            after_result = re.search(
                r'(positive|neutral|negative)[.:]\s*(.*?)(?:\n\n|\n*$)', output.lower(), re.DOTALL
            )
            if after_result:
                explanation = after_result.group(2).strip()

    # Fallback: if parsing failed entirely
    if result == "Unknown" and not explanation:
        explanation = output
        if "positive" in output.lower() and "negative" not in output.lower():
            result = "Positive"
        elif "negative" in output.lower() and "positive" not in output.lower():
            result = "Negative"
        elif "neutral" in output.lower() or "insufficient evidence" in output.lower():
            result = "Neutral"

    return result, study_type, explanation


# ---------------------------------------------------------------------------
# Main Analysis Loop
# ---------------------------------------------------------------------------

def analyze_drug_disease_abstracts(df, client, model, temperature, max_retries,
                                   abstract_output_path, summary_output_path,
                                   batch_size=5, max_abstracts_per_pair=200):
    """
    Iterate over drug-disease pairs, classify each abstract with the LLM,
    and save results in real time.
    """
    # 1. LOAD PREVIOUS RESULTS (RESUME LOGIC)
    processed_cache = {}

    os.makedirs(os.path.dirname(abstract_output_path), exist_ok=True)

    if os.path.exists(abstract_output_path):
        print("Loading existing results to resume...")
        try:
            existing_df = pd.read_csv(abstract_output_path, on_bad_lines='skip')
            for _, row in existing_df.iterrows():
                key = (str(row['drug_name']), str(row['disease_name']), str(row['pubmed_id']))
                processed_cache[key] = row.to_dict()
            print(f"Loaded {len(processed_cache)} previously processed abstracts.")
        except Exception as e:
            print(f"Could not read existing file: {e}. Starting fresh.")
    else:
        pd.DataFrame(columns=[
            "drug_id", "drug_name", "disease_id", "disease_name",
            "pubmed_id", "title", "Result", "Study_Type", "Explanation", "Raw_Output"
        ]).to_csv(abstract_output_path, index=False)
        pd.DataFrame(columns=[
            "drug_id", "drug_name", "disease_id", "disease_name",
            "Total_Abstracts", "Analyzed",
            "Positive", "Neutral", "Negative", "Overall_Assessment",
            "Human_Studies", "Animal_in_vivo_Studies", "In_vitro_Studies",
            "Review_Studies", "Computational_Studies", "Not_specified_Studies"
        ]).to_csv(summary_output_path, index=False)

    # 2. GROUPING by drug-disease pairs
    def standardize_value(val):
        if pd.isna(val) or (isinstance(val, str) and val.lower() in ('none', 'null', '')):
            return 'Missing_Value'
        return val

    df_filtered = df.copy()

    pairs_with_count = df_filtered.groupby(['drug_id', 'disease_id']).agg({
        'drug_name': 'first',
        'disease_name': 'first',
        'pubmed_id': 'count'
    }).reset_index()
    pairs_with_count.rename(columns={'pubmed_id': 'available_abstracts'}, inplace=True)
    pairs_with_count = pairs_with_count.sort_values(['disease_name', 'drug_name'])

    print(f"Processing {len(df_filtered)} rows after filtering")
    print(f"Found {len(pairs_with_count)} unique drug-disease pairs")

    # 3. PROCESSING LOOP
    for _, pair_row in pairs_with_count.iterrows():
        drug_id = pair_row['drug_id']
        disease_id = pair_row['disease_id']
        drug_name = pair_row['drug_name']
        disease_name = pair_row['disease_name']

        def is_val(row_val, target):
            return standardize_value(row_val) == standardize_value(target)

        mask = (df_filtered['drug_id'].apply(lambda x: is_val(x, drug_id)) &
                df_filtered['disease_id'].apply(lambda x: is_val(x, disease_id)))
        group = df_filtered[mask]

        if len(group) > max_abstracts_per_pair:
            group = group.head(max_abstracts_per_pair)

        print(f"\nAnalyzing {drug_name} for {disease_name} ({len(group)} abstracts)")

        pair_results = []

        for batch_idx, batch_df in enumerate(np.array_split(group, max(1, len(group) // batch_size))):
            for idx, row in batch_df.iterrows():
                pubmed_id = str(row.get('pubmed_id', 'Unknown'))
                title = row.get('title', 'No title')

                cache_key = (str(drug_name), str(disease_name), pubmed_id)
                if cache_key in processed_cache:
                    pair_results.append(processed_cache[cache_key])
                    continue

                print(f"  Processing new abstract: {pubmed_id}")

                abstract_text = row.get('abstract', '')
                if pd.isnull(abstract_text) or len(str(abstract_text)) < 50:
                    title_text = row.get('title', '')
                    abstract_text = f"TITLE ONLY: {title_text}"

                prompt = construct_comprehensive_prompt(row, abstract_text)
                output = call_gpt_with_retry(client, prompt, model, temperature, max_retries)
                result, study_type, explanation = parse_assessment_output(output)

                abstract_result = {
                    "drug_id": drug_id,
                    "drug_name": drug_name,
                    "disease_id": disease_id,
                    "disease_name": disease_name,
                    "pubmed_id": pubmed_id,
                    "title": title,
                    "Result": result,
                    "Study_Type": study_type,
                    "Explanation": explanation,
                    "Raw_Output": output
                }

                # Save IMMEDIATELY to disk
                pd.DataFrame([abstract_result]).to_csv(
                    abstract_output_path, mode='a', header=False, index=False
                )
                pair_results.append(abstract_result)
                processed_cache[cache_key] = abstract_result

            if batch_idx < max(1, len(group) // batch_size) - 1:
                time.sleep(1)

        # 4. GENERATE & SAVE SUMMARY STATISTICS
        if pair_results:
            result_counts = Counter([str(r.get("Result", "Unknown")).capitalize() for r in pair_results])
            total = len(pair_results)

            pos_pct = (result_counts.get("Positive", 0) / total) * 100
            neg_pct = (result_counts.get("Negative", 0) / total) * 100
            neu_pct = (result_counts.get("Neutral", 0) / total) * 100

            overall = "Inconclusive"
            if pos_pct >= 60:
                overall = "Positive"
            elif neg_pct >= 60:
                overall = "Negative"
            elif neu_pct >= 60:
                overall = "Neutral"
            elif pos_pct > neu_pct + 20 and pos_pct > neg_pct + 20:
                overall = "Likely Positive"
            elif neg_pct > neu_pct + 20 and neg_pct > pos_pct + 20:
                overall = "Likely Negative"

            study_type_counts = Counter([str(r.get("Study_Type", "Not_specified")) for r in pair_results])

            summary_row = {
                "drug_id": drug_id,
                "drug_name": drug_name,
                "disease_id": disease_id,
                "disease_name": disease_name,
                "Total_Abstracts": len(group),
                "Analyzed": total,
                "Positive": result_counts.get("Positive", 0),
                "Neutral": result_counts.get("Neutral", 0),
                "Negative": result_counts.get("Negative", 0),
                "Overall_Assessment": overall,
                "Human_Studies": study_type_counts.get("Human", 0),
                "Animal_in_vivo_Studies": study_type_counts.get("Animal_in_vivo", 0),
                "In_vitro_Studies": study_type_counts.get("In_vitro", 0),
                "Review_Studies": study_type_counts.get("Review", 0),
                "Computational_Studies": study_type_counts.get("Computational", 0),
                "Not_specified_Studies": study_type_counts.get("Not_specified", 0),
            }

            pd.DataFrame([summary_row]).to_csv(
                summary_output_path, mode='a',
                header=not os.path.exists(summary_output_path), index=False
            )

            print(f"  -> Result:     Pos: {pos_pct:.1f}% | Neu: {neu_pct:.1f}% | Neg: {neg_pct:.1f}% -> {overall}")
            print(f"  -> Study Type: Human: {study_type_counts.get('Human', 0)} | "
                  f"Animal: {study_type_counts.get('Animal_in_vivo', 0)} | "
                  f"In_vitro: {study_type_counts.get('In_vitro', 0)} | "
                  f"Review: {study_type_counts.get('Review', 0)} | "
                  f"Computational: {study_type_counts.get('Computational', 0)}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="LLM-guided PubMed abstract analysis for drug-disease pairs"
    )
    parser.add_argument("--input", default=ABSTRACTS_INPUT_FILE,
                        help="Path to abstracts Excel file (with drug features merged)")
    parser.add_argument("--output-dir", default=OUTPUT_DIR,
                        help="Output directory for results")
    parser.add_argument("--disease-id", type=int, default=None,
                        help="Filter to a specific disease_id (e.g. 99214)")
    parser.add_argument("--batch-size", type=int, default=5,
                        help="Number of abstracts per batch")
    parser.add_argument("--max-abstracts", type=int, default=200,
                        help="Max abstracts per drug-disease pair")
    parser.add_argument("--model", default=LLM_MODEL, help="OpenAI model name")
    parser.add_argument("--temperature", type=float, default=LLM_TEMPERATURE)
    args = parser.parse_args()

    # Validate API key
    api_key = OPENAI_API_KEY
    if not api_key:
        print("ERROR: OPENAI_API_KEY environment variable is not set.")
        print("  export OPENAI_API_KEY='sk-...'")
        sys.exit(1)

    client = OpenAI(api_key=api_key)

    # Set output paths
    abstract_output = os.path.join(args.output_dir, "realtime_abstract_analysis.csv")
    summary_output = os.path.join(args.output_dir, "realtime_summary_analysis.csv")

    # Load input data
    if not os.path.exists(args.input):
        print(f"Input file not found: {args.input}")
        print("Please run scripts 0 and 1 first to create the merged abstracts file.")
        sys.exit(1)

    print(f"Loading data from {args.input}...")
    df_full = pd.read_excel(args.input)

    print(f"Loaded {len(df_full)} rows")
    print(f"Columns: {df_full.columns.tolist()}")

    required_cols = ['drug_id', 'drug_name', 'disease_id', 'disease_name', 'pubmed_id', 'abstract']
    missing_cols = [col for col in required_cols if col not in df_full.columns]
    if missing_cols:
        print(f"WARNING: Missing required columns: {missing_cols}")

    feature_cols = ['mechanism_of_action', 'protein_binding', 'pharmacodynamics', 'category']
    available_features = [col for col in feature_cols if col in df_full.columns]
    print(f"Available drug feature columns: {available_features}")

    # Optional disease filter
    if args.disease_id is not None:
        df_full = df_full[df_full['disease_id'] == args.disease_id]
        print(f"\n*** Filtered to disease_id={args.disease_id}: {len(df_full)} rows ***\n")

    analyze_drug_disease_abstracts(
        df_full,
        client=client,
        model=args.model,
        temperature=args.temperature,
        max_retries=LLM_MAX_RETRIES,
        abstract_output_path=abstract_output,
        summary_output_path=summary_output,
        batch_size=args.batch_size,
        max_abstracts_per_pair=args.max_abstracts
    )
    print("Analysis completed.")


if __name__ == "__main__":
    main()

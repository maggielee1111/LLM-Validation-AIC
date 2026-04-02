#!/usr/bin/env python3
"""
Centralized configuration for the LLM-guided abstract analysis pipeline.

All paths and API keys are read from environment variables or command-line
arguments so that no sensitive information is committed to version control.

Usage:
    export ENTREZ_EMAIL="your.email@example.com"
    export OPENAI_API_KEY="sk-..." (if using LLM analysis scripts)

    # Then run any script in this folder, e.g.:
    python scripts/0_pubmed_abstract_extraction.py --predictions ./data/hfad_probabilities.tsv
"""

import os

# ---------------------------------------------------------------------------
# NCBI / PubMed settings (REQUIRED)
# ---------------------------------------------------------------------------
ENTREZ_EMAIL = os.environ.get("ENTREZ_EMAIL", "your.email@example.com")

# ---------------------------------------------------------------------------
# OpenAI / LLM settings (optional, for LLM analysis scripts)
# ---------------------------------------------------------------------------
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
LLM_MODEL = "gpt-4.1"            # Model used for abstract analysis
LLM_TEMPERATURE = 0.2            # Low temperature for consistent results
LLM_MAX_RETRIES = 5              # Max API call retries with exponential backoff

# ---------------------------------------------------------------------------
# PubMed search parameters
# ---------------------------------------------------------------------------
PUBMED_SINCE_YEAR = 2000
PUBMED_MAX_RESULTS = 200          # Max PubMed results per query
MAX_ABSTRACTS_PER_PAIR = 200      # Max abstracts to fetch per drug-disease pair

# ---------------------------------------------------------------------------
# Disease configuration
# ---------------------------------------------------------------------------
DISEASE_IDS = [99214, 99367]      # AIC disease IDs in Hetionet
#   99214 = cardiomyopathy due to anthracyclines
#   99367 = doxorubicin-induced cardiomyopathy
N_TOP_PER_DISEASE = 50            # Top N drugs per disease (50 × 2 = 100 total)

# ---------------------------------------------------------------------------
# Default file paths (relative to project root)
# Override via CLI args --predictions, --drugbank, --output-dir
# ---------------------------------------------------------------------------
# Input files
PREDICTIONS_FILE = os.environ.get(
    "PREDICTIONS_FILE",
    "./data/hfad_probabilities.tsv"
)
DRUGBANK_FEATURES_FILE = os.environ.get(
    "DRUGBANK_FEATURES_FILE",
    "./data/drug_features.csv"
)
ABSTRACTS_INPUT_FILE = os.environ.get(
    "ABSTRACTS_INPUT_FILE",
    "./data/hfad_top100_pubmed_abstracts.xlsx"
)

# Output directory
OUTPUT_DIR = os.environ.get("OUTPUT_DIR", "./results")
ABSTRACT_OUTPUT_CSV = os.path.join(OUTPUT_DIR, "realtime_abstract_analysis.csv")
SUMMARY_OUTPUT_CSV = os.path.join(OUTPUT_DIR, "realtime_summary_analysis.csv")

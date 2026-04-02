# LLM-Guided Literature Validation for Anthracycline-Induced Cardiomyopathy Drug Repurposing

This repository implements the **LLM-guided PubMed abstract analysis pipeline** for validating drug repurposing candidates predicted by knowledge graph reasoning models for **Anthracycline-Induced Cardiomyopathy (AIC)**.

> **Note:** This repository contains the analysis for the **Hetionet (RLR)** model predictions only. The CompGCN and TxGNN model analyses were conducted in separate repositories following the same pipeline logic and settings.

## Paper

*From Computational Prediction to In Vivo Experimental Validation: A Translational AI Pipeline for Anthracycline-Induced Cardiotoxicity*

<!-- Update with your publication link and DOI when available -->

## Overview

The pipeline takes top-ranked drug candidates from a knowledge graph drug repurposing model, searches PubMed for evidence of drug-disease associations, then uses a large language model (GPT-4.1) to classify each abstract as thearapeutic (Positive), neutral (Neutral), or contradicting (Negative) the predicted therapeutic relationship. It also classifies each study type (Human, Animal in vivo, In vitro, Review, Computational) and validates candidates against ClinicalTrials.gov.

## Pipeline Steps

| Step | Script | Description |
|------|--------|-------------|
| 0 | `scripts/0_pubmed_abstract_extraction.py` | Extract top-50 drug predictions per disease, add DrugBank features and MeSH synonyms, search PubMed for drug-disease co-occurrences, and fetch abstracts |
| 1 | `scripts/1_merge_drugbank_features.py` | Merge DrugBank features (mechanism of action, protein binding, pharmacodynamics, category) into the abstract dataset |
| 2 | `scripts/2_llm_abstract_analysis.py` | LLM-guided classification of each abstract: effectiveness (Positive/Neutral/Negative) and study type (Human/Animal/In_vitro/Review/Computational) |
| 3 | `scripts/3_result_classification.py` | Apply Criterion 1 (three-way) and Criterion 2 (binary) classification rules; compute descriptive statistics |
| 4 | `scripts/4_cross_model_analysis.py` | Cross-reference results across multiple models (Hetio/RLR, CompGCN, TxGNN) and disease tables |
| 5 | `scripts/5_clinical_trial_validation.py` | Validate drug candidates against ClinicalTrials.gov v2 API |

All scripts share a centralized configuration in `scripts/config.py` — paths and API keys are read from environment variables, so **no sensitive information is committed to version control**.

## Setup

### Requirements

- Python 3.10+
- An OpenAI API key (for Step 2)
- An email address registered with NCBI (for PubMed access in Step 0)

### Installation

```bash
pip install -r requirements.txt
```

### Environment Variables

```bash
export ENTREZ_EMAIL="your.email@example.com"   # Required for PubMed API
export OPENAI_API_KEY="sk-..."                  # Required for Step 2
```

## Usage

Run the pipeline steps in order:

```bash
# Step 0: Extract drugs, search PubMed, fetch abstracts
python scripts/0_pubmed_abstract_extraction.py \
    --predictions ./data/hfad_probabilities.tsv \
    --drugbank ./data/drug_features.csv \
    --output-dir ./results

# Step 1: Merge DrugBank features into abstracts
python scripts/1_merge_drugbank_features.py \
    --drug-features ./data/drug_features.csv \
    --abstracts ./results/hfad_pubmed_abstracts.xlsx \
    --output ./results/hfad_pubmed_abstracts_with_features.xlsx

# Step 2: LLM abstract analysis
python scripts/2_llm_abstract_analysis.py \
    --input ./results/hfad_pubmed_abstracts_with_features.xlsx \
    --output-dir ./results \
    --disease-id 99214

# Step 3: Classification and statistics
python scripts/3_result_classification.py \
    --input ./results/realtime_summary_analysis.csv \
    --output ./results/classified_summary.csv

# Step 5: ClinicalTrials.gov validation
python scripts/5_clinical_trial_validation.py \
    --input ./results/classified_summary.csv \
    --output ./results/clinical_trial_validation.csv
```

Each script supports `--help` for a full list of options.

## Data

Input data files are not included due to size. See [`data/README.md`](data/README.md) for descriptions and instructions on how to obtain them.

**Target diseases:**
- Disease ID 99214: Cardiomyopathy due to anthracyclines

## Classification Criteria

**Criterion 1 (three-way):**
- *Neutral Relation* — if neutral rate >= 99%
- *Potentially Therapeutic* — if positive rate >= negative rate
- *Potentially Adverse Effect* — otherwise

**Criterion 2 (binary):**
- *Potentially Therapeutic* — if positive rate > 0
- *No Positive Sign* — otherwise

## Notebooks

The `notebooks/` folder contains the original Jupyter notebooks used during development. These provide interactive exploration and visualization but are functionally equivalent to the scripts.

## LLM Configuration

- **Model:** GPT-4.1 (OpenAI Responses API)
- **Temperature:** 0.2
- **Max retries:** 5 (exponential backoff with jitter)
- **Max abstracts per drug-disease pair:** 200

## License

<!-- Add your license here, e.g.: -->
MIT License

## Citation

```bibtex
@article{li2026bridging,
  author  = {Li, M. and Niu, S. and Xu, Y. and others},
  title   = {Bridging the computational-experimental gap: leveraging large language model to prioritize {A}lzheimer’s therapeutics based on comparison of learning models},
  journal = {Circulation Research},
  year    = {2021},
  volume  = {129},
  number  = {8},
  pages   = {e166--e182},
  doi     = {10.1161/CIRCRESAHA.121.319104}
}
  
@article{wang2021atg7,
  title={atg7-Based Autophagy Activation Reverses Doxorubicin-Induced Cardiotoxicity},
  author={Wang, Yong and Lu, Xiaoguang and Wang, Xiaoping and Qiu, Qi and Zhu, Ping and Ma, Lin and Ma, Xiao and Herrmann, Joerg and Lin, Xueying and Wang, Wei and Xu, Xiaolei},
  journal={Circulation Research},
  volume={129},
  number={8},
  pages={e166--e182},
  year={2021},
  publisher={American Heart Association},
  doi={10.1161/CIRCRESAHA.121.319104}
}

```

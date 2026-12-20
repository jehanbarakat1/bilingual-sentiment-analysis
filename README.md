# Bilingual Sentiment Analysis (Arabic & English)

A bilingual sentiment analysis project (Arabic and English) using a single shared Transformer model to classify short texts and reviews into three categories: **Negative (0)**, **Neutral (1)**, and **Positive (2)**.

## Results Summary

> Final Transformer scores are taken from `reports_samples/comparison.json` and `reports_samples/ar_logit_calibration.json`.  
> Baseline scores are from `notebooks/01_data_and_baseline.ipynb` (TF-IDF word+char + LinearSVC, `class_weight="balanced"`).

| Language | Model / Setting | Accuracy | Macro-F1 | Neutral F1 / Recall | Notes |
|---|---|---:|---:|---:|---|
| Arabic | TF-IDF + LinearSVC (Baseline) | 0.8138 | 0.6110 | F1 0.1529 / Rec 0.1370 | Val Macro-F1: 0.6242 |
| Arabic | Shared Transformer (Raw logits) | `[fill from comparison.json]` | `[fill from comparison.json]` | `[fill]` / `[fill]` | Uncalibrated |
| Arabic | Shared Transformer + Logit Adjustment (`tau=0.25`) | `[fill]` | `[fill]` | `[fill]` / `[fill]` | Improves Neutral recall & Macro-F1 |
| English | TF-IDF + LinearSVC (Baseline) | 0.6581 | 0.6437 | F1 0.6677 / Rec 0.6695 | Val Macro-F1: 0.6464 |
| English | Shared Transformer (Raw logits, `tau=0.0`) | `[fill from comparison.json]` | `[fill from comparison.json]` | `[fill]` / `[fill]` | No independent EN calibration |

**Calibration impact (Arabic):** Logit Adjustment with `tau = 0.25` improved Arabic Neutral recall from `[X]` to `[Y]` and overall Macro-F1 by `[+Z]` points (see `reports_samples/ar_logit_calibration.json` for before/after priors and metrics).

## Model & Naming Note

- The training notebook is named `02_xlmt_training.ipynb` for pipeline legacy reasons, but the actual checkpoint fine-tuned is **`aubmindlab/bert-base-arabertv02`** (pinned SHA: `016fb9d6768f522a59c6e0d2d5d5d43a4e1bff60`) on dual Tesla T4 GPUs.
- A single shared classification head (`Negative / Neutral / Positive`) is used across both Arabic and English inputs; the model is therefore presented as a shared Transformer pipeline, with Arabic calibration applied only on the Arabic side.

## Pipeline Overview (Kaggle Notebooks)

Each notebook consumes the previous notebook's outputs via `Kaggle Input`:

1. **`notebooks/01_data_and_baseline.ipynb`**  
   Loads and cleans the Arabic (`fahdseddik/arabic-company-reviews` — `CompanyReviews.csv`) and English (`cardiffnlp/tweet_eval:sentiment`) datasets, removes duplicates and conflicting labels, creates stratified train/val/test splits (seed 42, 15%/15%), and runs a TF-IDF + LinearSVC baseline.
2. **`notebooks/02_xlmt_training.ipynb`**  
   Fine-tunes `aubmindlab/bert-base-arabertv02` (pinned SHA above) on dual Tesla T4 GPUs, saving the best checkpoint, evaluation artifacts, and validation logits.
3. **`notebooks/03_evaluation_and_gradio.ipynb`**  
   Runs final evaluation on independent Arabic and English test sets, generates reports/confusion matrices, and launches a Gradio interface.

## Datasets & Splits

- **Arabic:** [Arabic Company Reviews](https://www.kaggle.com/datasets/fahdseddik/arabic-company-reviews) (`CompanyReviews.csv`), 40,045 rows → after min-length, conflict isolation, and deduplication: **35,621** clean unique rows (Train 24,934 / Val 5,343 / Test 5,344).  
  Class distribution (clean): Positive 20,355 / Negative 13,461 / Neutral 1,805.
- **English:** [TweetEval Sentiment](https://huggingface.co/datasets/cardiffnlp/tweet_eval) (`cardiffnlp/tweet_eval`, config `sentiment`), 59,899 rows → after deduplication/conflict isolation: **59,700** clean unique rows (Train 41,790 / Val 8,955 / Test 8,955).  
  Class distribution (clean): Neutral 27,369 / Positive 20,976 / Negative 11,355.
- **Leakage control:** Deduplication keys are computed on normalized text (`[URL]`/`[USER]` stripped, punctuation removed) and splits are stratified on unique keys with zero overlap verified by assertions.

## Calibration & Inference Settings

- **Arabic:** Logit Adjustment with `tau = 0.25` during Arabic inference only, to improve neutral-class recall and Macro-F1.
- **English:** Raw logits (`tau = 0.0`), no calibration applied (no independent English calibration was performed).
- **SVM Baseline Comparison:** Notebook 03 automatically skips SVM comparison without failing when `.joblib` baseline files are not attached.

## Repository Structure

```text
bilingual-sentiment-analysis/
├── notebooks/
│   ├── 01_data_and_baseline.ipynb
│   ├── 02_xlmt_training.ipynb
│   └── 03_evaluation_and_gradio.ipynb
├── reports_samples/
│   ├── ar_logit_calibration.json
│   ├── arabic_test_report.json
│   ├── english_test_report.json
│   └── comparison.json
├── README.md
└── .gitignore

# Customer Support Intent Classification & Mini Helpdesk Assistant

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Latest-red.svg)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/🤗-Transformers-yellow.svg)](https://huggingface.co/transformers/)
[![License](https://img.shields.io/badge/License-Educational-green.svg)](#)

An **end-to-end NLP pipeline** that automatically classifies customer support queries into specific banking intents using both classical machine learning and fine-tuned transformer models.

## ✨ Project Highlights

* **4 Trained Models:** Compares BERT-Tiny against Logistic Regression, Linear SVM, and Random Forest.
* **High Accuracy:** Achieves **88.44% accuracy** (BERT-Tiny) and **87.56%** (Linear SVM).
* **Explainable AI:** Uses `sentence-transformers` for semantic similarity search to explain model predictions.
* **Interactive UI:** Includes a fully functional Gradio web dashboard for real-time inference and automated responses.

---

# 🚀 Quick Start

Get the project running on your local machine in under two minutes.

## 1. Create and Activate a Virtual Environment

```bash
python -m venv venv
```

### Windows

```powershell
.\venv\Scripts\Activate.ps1
```

### macOS / Linux

```bash
source venv/bin/activate
```

## 2. Install Dependencies

```bash
pip install -r requirements.txt
```



# 📊 Dataset Overview

Trained on a balanced subset of the Banking77 dataset containing real customer-support queries.

### Dataset Statistics

| Metric             | Value |
| ------------------ | ----- |
| Total Samples      | 2,700 |
| Training Samples   | 1,800 |
| Validation Samples | 450   |
| Test Samples       | 450   |
| Number of Classes  | 30    |

### Selected Intent Classes

```text
activate_my_card
card_arrival
card_linking
lost_or_stolen_card
pending_transfer
declined_cash_withdrawal
wrong_exchange_rate_for_cash_withdrawal
beneficiary_not_allowed
top_up_reverted
supported_cards_and_currencies
card_not_working
pending_top_up
declined_transfer
reverted_card_payment
automatic_top_up
balance_not_updated_after_bank_transfer
card_payment_fee_charged
cash_withdrawal_charge
change_pin
compromised_card
contactless_not_working
country_support
declined_card_payment
exchange_rate
failed_transfer
fiat_currency_support
order_physical_card
passcode_forgotten
pin_blocked
request_refund
```

---

# 🏆 Model Performance & Comparison

| Model               | Accuracy | Macro F1 | Training Time | Recommended Use Case |
| ------------------- | -------- | -------- | ------------- | -------------------- |
| BERT-Tiny           | 88.44%   | 88.31%   | 78.28s        | Enterprise scale     |
| Linear SVM          | 87.56%   | 87.61%   | 0.13s         | Edge deployment      |
| Logistic Regression | 84.89%   | 84.87%   | 0.47s         | Baseline             |
| Random Forest       | 81.78%   | 81.81%   | 1.99s         | Experimental         |

Detailed metrics, confusion matrices, and predictions are available in the `results/` directory.

---

# 🛠️ ML Pipeline

Run the scripts in order:

```text
src/
├── load_intent_dataset.py
├── prepare_intent_subset.py
├── train_intent_baselines.py
├── train_intent_transformer.py
├── evaluate_intent_transformer.py
├── compare_intent_models.py
├── export_intent_errors.py
├── build_intent_embedding_search.py
└── search_similar_queries.py
```

### Dataset Loading

```bash
python src/load_intent_dataset.py
```

### Create Balanced Subset

```bash
python src/prepare_intent_subset.py
```

### Train Classical ML Models

```bash
python src/train_intent_baselines.py
```

### Fine-Tune Transformer

```bash
python src/train_intent_transformer.py
```

### Evaluate Transformer

```bash
python src/evaluate_intent_transformer.py
```

### Compare All Models

```bash
python src/compare_intent_models.py
```

### Error Analysis

```bash
python src/export_intent_errors.py
```

### Build Embedding Search Index

```bash
python src/build_intent_embedding_search.py
```

### Test Similar Query Retrieval

```bash
python src/search_similar_queries.py
```

---

# 📁 Project Structure

```text
hf-customer-intent-classifier/
├── data/                  # Balanced datasets and label mappings
├── models/                # Trained model weights
├── demo/                  # Gradio web UI
├── notebooks/             # EDA and token analysis notebooks
├── reports/               # Documentation and model reports
├── results/               # Metrics, predictions, confusion matrices
├── src/                   # Source code
├── requirements.txt
└── README.md
```

---


# 💻 Technologies Used

### Deep Learning

* PyTorch
* Hugging Face Transformers
* Accelerate

### Classical Machine Learning

* Scikit-Learn
* TF-IDF

### Data Processing

* Pandas
* NumPy
* Hugging Face Datasets

### Explainability

* Sentence Transformers
* Cosine Similarity Search

### UI & Visualization

* Gradio
* Matplotlib
* Seaborn

---



# Customer Support Intent Classification and Mini Helpdesk Assistant

[![Python](https://img.shields.io/badge/Python-3.11-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Latest-red.svg)](https://pytorch.org/)
[![Transformers](https://img.shields.io/badge/🤗-Transformers-yellow.svg)](https://huggingface.co/transformers/)
[![License](https://img.shields.io/badge/License-Educational-green.svg)](#)

## 📋 Project Objective

This project builds an **end-to-end customer-support intent classification system** for banking queries using both classical machine learning and modern transformer models. The system automatically identifies customer intent to enable:

- 🎯 Automated query routing to appropriate departments
- 💬 Intelligent chatbot response generation
- 📊 Customer support analytics and trend analysis
- ⚡ Real-time helpdesk assistance

### Example Intent Classifications

Given a customer query, the system predicts intents such as:

| Query | Predicted Intent |
|-------|------------------|
| "I haven't received my card yet" | `card_arrival` |
| "Someone stole my wallet!" | `lost_or_stolen_card` |
| "Why was I charged an ATM fee?" | `cash_withdrawal_charge` |
| "My transfer is taking forever" | `pending_transfer` |
| "I forgot my PIN code" | `passcode_forgotten` |

The project includes **4 trained models**, **semantic similarity search**, and an **interactive Gradio demo**.

---

## 📊 Dataset

**Source:** [PolyAI/banking77](https://huggingface.co/datasets/PolyAI/banking77)

The Banking77 dataset contains real customer support queries from online banking systems with 77 distinct intent classes.

### Dataset Statistics

- **Original Classes:** 77 intent categories
- **Selected Classes:** 30 high-frequency intents
- **Total Samples:** 2,700 queries (perfectly balanced)
- **Training Set:** 1,800 samples (60 per class)
- **Validation Set:** 450 samples (15 per class)
- **Test Set:** 450 samples (15 per class)

### Selected Intent Classes (30)

```
activate_my_card, card_arrival, card_linking, lost_or_stolen_card,
pending_transfer, declined_cash_withdrawal, wrong_exchange_rate_for_cash_withdrawal,
beneficiary_not_allowed, top_up_reverted, supported_cards_and_currencies,
card_not_working, pending_top_up, declined_transfer, reverted_card_payment,
automatic_top_up, balance_not_updated_after_bank_transfer, card_payment_fee_charged,
cash_withdrawal_charge, change_pin, compromised_card, contactless_not_working,
country_support, declined_card_payment, exchange_rate, failed_transfer,
fiat_currency_support, order_physical_card, passcode_forgotten, pin_blocked,
request_refund
```

---

## 📁 Project Structure

```text
hf-customer-intent-classifier/
│
├── README.md                          # Project documentation
├── requirements.txt                   # Python dependencies
├── .gitignore                         # Git ignore rules
│
├── data/                              # Datasets and splits
│   ├── banking_30_classes/            # Hugging Face dataset cache
│   ├── data_to_train/                 # Final balanced dataset
│   │   ├── train.csv                  # 1,800 training samples
│   │   ├── test.csv                   # 450 test samples
│   │   └── label_map.json             # Label ID mappings
│   └── intent_subset/                 # Alternative subset
│
├── models/                            # Trained model weights
│   ├── intent_baselines/              # Classical ML models
│   │   ├── Logistic_Regression.pkl    # Logistic Regression model
│   │   ├── Linear_SVM.pkl             # Linear SVM model
│   │   ├── Random_Forest.pkl          # Random Forest model
│   │   └── tfidf_vectorizer.pkl       # TF-IDF vectorizer
│   ├── intent_bert_tiny_classifier/   # Fine-tuned BERT-Tiny
│   │   ├── model.safetensors          # Model weights
│   │   ├── config.json                # Model configuration
│   │   └── tokenizer.json             # Tokenizer configuration
│   └── intent_embedding_index/        # Semantic search index
│       └── train_embeddings.pt        # Pre-computed embeddings
│
├── demo/                              # Interactive applications
│   └── intent_helpdesk_demo.py        # Gradio demo app
│
├── notebooks/                         # Jupyter notebooks
│   ├── intent_tokenization_analysis.ipynb  # Token length analysis
│   └── intent_error_analysis.ipynb         # Error analysis notebook
│
├── reports/                           # Analysis reports
│   ├── intent_dataset_notes.txt              # Dataset documentation
│   ├── intent_preprocessing_notes.txt        # Preprocessing steps
│   ├── intent_tokenization_report.txt        # Tokenization analysis
│   ├── intent_baseline_report.txt            # Baseline model results
│   ├── intent_transformer_report.txt         # Transformer results
│   ├── intent_error_analysis_report.txt      # Error analysis
│   ├── intent_embedding_search_report.txt    # Similarity search
│   ├── intent_model_comparison_report.txt    # Model comparison
│   ├── model_card_intent_classifier.md       # Model card
│   └── final_intent_classifier_report.txt    # Final project report
│
├── results/                           # Evaluation results
│   ├── confusion_matrices/            # Confusion matrix visualizations
│   │   ├── intent_transformer_confusion_matrix.png
│   │   ├── cm_Linear_SVM.png
│   │   ├── cm_Logistic_Regression.png
│   │   └── cm_Random_Forest.png
│   ├── intent_baseline_results.csv           # Baseline metrics
│   ├── intent_transformer_results.json       # Transformer metrics
│   ├── intent_model_comparison.csv           # Model comparison
│   ├── intent_wrong_predictions.csv          # Error analysis
│   ├── intent_dataset_summary.csv            # Dataset statistics
│   └── intent_tokenization_summary.csv       # Token statistics
│
└── src/                               # Source code
    ├── load_intent_dataset.py         # Dataset loader
    ├── prepare_intent_subset.py       # Data preprocessing
    ├── train_intent_baselines.py      # Train classical models
    ├── train_intent_transformer.py    # Train transformer model
    ├── evaluate_intent_transformer.py # Model evaluation
    ├── predict_intent.py              # Single query prediction
    ├── compare_intent_models.py       # Model comparison
    ├── export_intent_errors.py        # Error analysis export
    ├── build_intent_embedding_search.py  # Build search index
    └── search_similar_queries.py      # Similarity search
```

---

## 🚀 Quick Start

### 1️⃣ Create Virtual Environment

```bash
python -m venv venv
```

### 2️⃣ Activate Environment

**Windows PowerShell:**
```powershell
.\venv\Scripts\Activate.ps1
```

**Windows CMD:**
```cmd
venv\Scripts\activate
```

**Linux/macOS:**
```bash
source venv/bin/activate
```

### 3️⃣ Install Dependencies

```bash
pip install -r requirements.txt
```

**Required Packages:**
```
torch                    # Deep learning framework
transformers             # Hugging Face transformers
datasets                 # Hugging Face datasets
evaluate                 # Model evaluation metrics
accelerate               # PyTorch device management
scikit-learn             # Classical ML baselines
pandas                   # Data manipulation
numpy                    # Numerical computing
matplotlib               # Visualization
seaborn                  # Statistical plots
tqdm                     # Progress bars
sentence-transformers    # Semantic embeddings
gradio                   # Interactive demo UI
```

### 4️⃣ Run the Demo (Fastest Way to Test!)

```bash
python demo/intent_helpdesk_demo.py
```

This launches an interactive web interface where you can test the intent classifier with your own queries!

---

## 📚 Full Pipeline (Training from Scratch)

### Step 1: Load Dataset

```bash
python src/load_intent_dataset.py
```

**What it does:**
- Downloads Banking77 dataset from Hugging Face
- Displays all 77 intent classes
- Shows sample queries
- Generates dataset statistics

### Step 2: Create Balanced Subset

```bash
python src/prepare_intent_subset.py
```

**What it does:**
- Selects 30 high-frequency intent classes
- Balances dataset (60 samples per class)
- Creates stratified train/validation/test splits
- Generates label mapping JSON

**Output files:**
```
data/data_to_train/train.csv        # 1,800 training samples
data/data_to_train/test.csv         # 450 test samples
data/data_to_train/label_map.json   # Label ID mappings
```

### Step 3: Tokenization Analysis

```bash
jupyter notebook notebooks/intent_tokenization_analysis.ipynb
```

**What it analyzes:**
- Compares tokenizers: `bert-base-uncased`, `distilbert-base-uncased`, `bert-tiny`
- Calculates average and maximum token lengths
- Determines optimal `max_sequence_length` (chosen: 64)
- Analyzes truncation impact

**Key Findings:**
- Most queries are 8-25 tokens long
- Max sequence length of 64 captures 99%+ of queries
- Minimal truncation occurs with this setting

### Step 4: Train Baseline Models

```bash
python src/train_intent_baselines.py
```

**Models trained:**
1. **Logistic Regression** - Fast, interpretable linear classifier
2. **Linear SVM** - Best classical baseline for text classification
3. **Random Forest** - Ensemble tree-based method

**Features:** TF-IDF vectorization (unigrams + bigrams, max 5000 features)

**Results:**

| Model | Accuracy | Macro F1 | Training Time |
|-------|----------|----------|---------------|
| Linear SVM | **87.56%** | **87.61%** | **0.13s** |
| Logistic Regression | 84.89% | 84.87% | 0.47s |
| Random Forest | 81.78% | 81.81% | 1.99s |

**Output files:**
```
results/intent_baseline_results.csv           # Metrics
results/intent_baseline_predictions.csv       # Predictions
models/intent_baselines/Linear_SVM.pkl        # Saved models
models/intent_baselines/tfidf_vectorizer.pkl  # Vectorizer
```

### Step 5: Train Transformer Model

```bash
python src/train_intent_transformer.py
```

**Model:** `prajjwal1/bert-tiny`
- 2-layer BERT architecture
- 128 hidden dimensions
- 4.4 million parameters
- Fast CPU training (~78 seconds)

**Hyperparameters:**
- Learning Rate: 3e-4
- Batch Size: 32
- Epochs: 15 (with early stopping)
- Max Sequence Length: 64
- Weight Decay: 0.01

**Results:**

| Metric | Score |
|--------|-------|
| **Accuracy** | **88.44%** |
| **Macro F1** | **88.31%** |
| **Training Time** | **78.28s** |

**Output files:**
```
models/intent_bert_tiny_classifier/model.safetensors  # Model weights
models/intent_bert_tiny_classifier/config.json        # Configuration
results/intent_transformer_results.json               # Detailed metrics
results/intent_transformer_predictions.csv            # Predictions
```

### Step 6: Evaluate Models

```bash
python src/evaluate_intent_transformer.py
```

**Metrics calculated:**
- ✅ Overall Accuracy
- ✅ Macro Precision, Recall, F1
- ✅ Weighted F1-Score
- ✅ Per-class metrics (30 classes)
- ✅ Confusion matrix visualization

**Best performing classes (F1 = 1.00):**
- `activate_my_card`
- `passcode_forgotten`

**Challenging classes (F1 < 0.75):**
- `pending_top_up` (F1 = 0.692)
- `supported_cards_and_currencies` (F1 = 0.696)
- `beneficiary_not_allowed` (F1 = 0.765)

### Step 7: Compare Models

```bash
python src/compare_intent_models.py
```

**Comparison Summary:**

| Model | Accuracy | Macro F1 | Speed | Deployment |
|-------|----------|----------|-------|------------|
| 🏆 BERT-Tiny | **88.44%** | **88.31%** | 78s | Medium |
| 🥈 Linear SVM | 87.56% | 87.61% | **0.13s** | **Easiest** |
| 🥉 Logistic Regression | 84.89% | 84.87% | 0.47s | Easy |
| Random Forest | 81.78% | 81.81% | 1.99s | Easy |

**Key Insights:**
- BERT-Tiny achieves best accuracy (+0.88% over SVM)
- Linear SVM is **600× faster** to train
- For enterprise scale (100k+ queries/day), transformer improvement is worth it
- For low-budget or edge deployment, SVM provides 99% of transformer performance

### Step 8: Error Analysis

```bash
python src/export_intent_errors.py
```

**Analysis includes:**
- Total error count per model (BERT-Tiny: 52 errors)
- Most confused class pairs
- High-confidence mistakes
- Fundamentally difficult queries (23 failed by all models)

**Example high-confidence error:**
```
Query: "I have transactions I did not make. Can you cancel my card?"
Predicted: request_refund (78.85% confidence)
Actual: compromised_card
Cause: Multi-intent query (unauthorized transactions + card cancellation)
```

**Output files:**
```
results/intent_wrong_predictions.csv       # All misclassifications
reports/intent_error_analysis_report.txt   # Detailed analysis
```

### Step 9: Build Semantic Search Index

```bash
python src/build_intent_embedding_search.py
```

**What it does:**
- Encodes all 1,800 training queries using `all-MiniLM-L6-v2`
- Creates dense 384-dimensional embeddings
- Saves pre-computed vectors for fast similarity search

**Use case:** Provides "Retrieval-Augmented Interpretability"
- Shows which training examples influenced each prediction
- Helps explain model decisions
- Identifies data quality issues

**Output:**
```
models/intent_embedding_index/train_embeddings.pt
```

### Step 10: Search Similar Queries

```bash
python src/search_similar_queries.py
```

**Example search:**
```
Query: "My card was stolen on the train"

Top 3 Similar Past Queries:
1. [95.2%] "Someone took my wallet" → lost_or_stolen_card
2. [92.8%] "I lost my card yesterday" → lost_or_stolen_card  
3. [89.3%] "My purse was stolen" → lost_or_stolen_card
```

**Model:** `sentence-transformers/all-MiniLM-L6-v2` (384-dim embeddings)

---

## 🎯 Usage Examples

### Single Query Prediction (Command Line)

```bash
python src/predict_intent.py --model_path models/intent_bert_tiny_classifier/ --text "I need help with my card"
```

**Output:**
```
Input Query: I need help with my card
Predicted Intent: card_not_working
Confidence: 76.3%

Top 3 Class Probabilities:
1. card_not_working: 76.3%
2. card_arrival: 12.4%
3. activate_my_card: 5.8%
```

### Python API Usage

```python
from transformers import BertTokenizer, BertForSequenceClassification
import torch
import json

# Load model
model_path = "models/intent_bert_tiny_classifier"
tokenizer = BertTokenizer.from_pretrained(model_path)
model = BertForSequenceClassification.from_pretrained(model_path)

# Load labels
with open("data/data_to_train/label_map.json", "r") as f:
    maps = json.load(f)
    id2label = {int(k): v for k, v in maps["id_to_label"].items()}

# Predict
query = "I forgot my PIN"
inputs = tokenizer(query, return_tensors="pt", truncation=True, max_length=64)

with torch.no_grad():
    logits = model(**inputs).logits
    predicted_id = torch.argmax(logits, dim=-1).item()
    intent = id2label[predicted_id]
    
print(f"Predicted Intent: {intent}")  # Output: passcode_forgotten
```

---

## 🎨 Interactive Demo

```bash
python demo/intent_helpdesk_demo.py
```

**Demo Features:**

✅ **Real-time Intent Classification** - Instant predictions with confidence scores  
✅ **Top 3 Predictions** - See probability distribution across intents  
✅ **Automated Response Generation** - Pre-written templates for 10 common intents  
✅ **Semantic Similarity Search** - View top 3 similar past queries from training data  
✅ **Clean Gradio Interface** - Professional UI with example queries  
✅ **Audit Trail** - Explainable AI through similar query retrieval  

**Example Demo Interaction:**

| Input | Output |
|-------|--------|
| 🔍 **Query:** "Someone stole my wallet on the bus!" | |
| 🎯 **Intent:** `lost_or_stolen_card` (89.2% confidence) | |
| 💬 **Response:** "URGENT: Please freeze your card immediately in the app. Our fraud team will review the unauthorized transactions and issue a replacement." | |
| 📊 **Similar Queries:** | |
| 1. "My purse was stolen yesterday" → lost_or_stolen_card | |
| 2. "I can't find my card anywhere" → lost_or_stolen_card | |
| 3. "Someone took my wallet" → lost_or_stolen_card | |

**Launch Demo:**
The demo will open automatically in your default browser at `http://localhost:7860`

---

## Generated Outputs

### Results

```text
results/
```

Contains:

* Dataset summaries
* Tokenization statistics
* Model metrics
* Predictions
* Confusion matrices
* Comparison tables

### Reports

```text
reports/
```

Contains:

* Dataset notes
* Preprocessing notes
* Tokenization report
* Baseline report
* Transformer report
* Error analysis report
* Final project report

---

## 📈 Key Results Summary

### Model Performance

| Model | Accuracy | Macro F1 | Training Time | Deployment Ease |
|-------|----------|----------|---------------|-----------------|
| 🏆 **BERT-Tiny** | **88.44%** | **88.31%** | 78.28s | Medium |
| 🥈 **Linear SVM** | 87.56% | 87.61% | **0.13s** | **Easy** |
| 🥉 **Logistic Regression** | 84.89% | 84.87% | 0.47s | Easy |
| **Random Forest** | 81.78% | 81.81% | 1.99s | Easy |

### Key Insights

✅ **Transformer wins on accuracy** - BERT-Tiny achieves best performance  
✅ **Classical models are highly competitive** - SVM gets 99% of transformer performance  
✅ **Speed matters** - SVM trains 600× faster than transformer  
✅ **Enterprise-scale benefit** - 0.88% accuracy gain = ~900 fewer misrouted tickets daily at scale  
✅ **Data quality is critical** - 23 queries failed across all models due to ambiguity  

---

## 📊 Confusion Matrix & Visualizations

All confusion matrices are saved in `results/confusion_matrices/`:

- `intent_transformer_confusion_matrix.png` - BERT-Tiny confusion matrix
- `cm_Linear_SVM.png` - Linear SVM confusion matrix
- `cm_Logistic_Regression.png` - Logistic Regression confusion matrix
- `cm_Random_Forest.png` - Random Forest confusion matrix

---

## 📝 Documentation

Comprehensive reports are available in the `reports/` directory:

| Report | Description |
|--------|-------------|
| `intent_dataset_notes.txt` | Dataset overview and intent class descriptions |
| `intent_preprocessing_notes.txt` | Data balancing and split strategy |
| `intent_tokenization_report.txt` | Token length analysis and sequence length selection |
| `intent_baseline_report.txt` | Classical ML baseline results and analysis |
| `intent_transformer_report.txt` | BERT-Tiny training and evaluation details |
| `intent_model_comparison_report.txt` | Comprehensive model comparison |
| `intent_error_analysis_report.txt` | Detailed error analysis and failure modes |
| `intent_embedding_search_report.txt` | Semantic similarity search explanation |
| `model_card_intent_classifier.md` | Model card with usage, limitations, and ethics |
| `final_intent_classifier_report.txt` | Complete project summary and findings |

---

## 🚨 Limitations

⚠️ **This is an educational project** - Not production-ready

**Known Limitations:**
1. **Small subset** - Only 30 of 77 intent classes included
2. **Limited training data** - 60 samples per class (small by production standards)
3. **No out-of-scope detection** - Model always predicts one of 30 classes, even for irrelevant queries
4. **Ambiguous queries** - Struggles with vague, short, or multi-intent questions
5. **Class imbalance** - Trained on balanced data, but real-world has imbalanced distributions
6. **No production features** - Missing logging, monitoring, A/B testing, human-in-the-loop, etc.

**For production deployment, consider:**
- Larger training dataset (1000+ samples per class)
- Out-of-scope detection mechanism
- Confidence threshold-based human escalation
- Multi-label classification for complex queries
- Real-world class distribution handling
- Monitoring and model drift detection

---

## 🔬 Technologies Used

| Category | Technologies |
|----------|-------------|
| **Deep Learning** | PyTorch, Hugging Face Transformers, Accelerate |
| **Classical ML** | Scikit-learn (Logistic Regression, SVM, Random Forest) |
| **NLP** | Transformers, Sentence-Transformers (Semantic Search) |
| **Data** | Hugging Face Datasets, Pandas, NumPy |
| **Visualization** | Matplotlib, Seaborn |
| **Evaluation** | Hugging Face Evaluate, Scikit-learn Metrics |
| **Demo** | Gradio (Interactive Web UI) |
| **Development** | Jupyter Notebooks, Python 3.11 |

---

## 🎓 Educational Purpose

This project demonstrates the complete ML pipeline for intent classification:

✅ **Data Preprocessing** - Loading, balancing, splitting, label mapping  
✅ **Feature Engineering** - TF-IDF vectorization, WordPiece tokenization  
✅ **Classical Baselines** - Logistic Regression, SVM, Random Forest  
✅ **Transformer Fine-tuning** - BERT-Tiny training on custom dataset  
✅ **Model Evaluation** - Accuracy, F1, precision, recall, confusion matrices  
✅ **Error Analysis** - Identifying failure modes and data quality issues  
✅ **Semantic Search** - Sentence embeddings for explainable AI  
✅ **Interactive Demo** - Gradio-based helpdesk assistant  
✅ **Documentation** - Model cards, reports, reproducible results  

**Perfect for:**
- NLP students learning text classification
- ML engineers exploring transformer fine-tuning
- Data scientists comparing classical vs. deep learning approaches
- Customer support teams prototyping AI automation

---

## 📄 License

This project is for **educational purposes only**. 

**Dataset:** PolyAI/banking77 - See [Hugging Face dataset page](https://huggingface.co/datasets/PolyAI/banking77) for license

**Models:**
- `prajjwal1/bert-tiny` - Apache 2.0 License
- `sentence-transformers/all-MiniLM-L6-v2` - Apache 2.0 License

---

## 🙏 Citation

If you use this project, please cite the original Banking77 dataset:

```bibtex
@inproceedings{polyai-banking77,
  title={Efficient Intent Detection with Dual Sentence Encoders},
  author={Casanueva, I{\~n}igo and Temčinas, Tadas and Gerz, Daniela and Henderson, Matthew and Vulić, Ivan},
  booktitle={Proceedings of the 2nd Workshop on Natural Language Processing for Conversational AI},
  pages={38--45},
  year={2020}
}
```

---

## 📧 Contact

For questions, issues, or contributions:
- Open an issue in the GitHub repository
- Check the `reports/` directory for detailed documentation

---

## ⭐ Project Highlights

🎯 **4 trained models** (3 classical + 1 transformer)  
📊 **88.44% accuracy** (BERT-Tiny best performer)  
⚡ **0.13s training** (Linear SVM fastest)  
🔍 **Semantic similarity search** for explainability  
🎨 **Interactive Gradio demo** with automated responses  
📈 **Comprehensive evaluation** (confusion matrices, error analysis)  
📚 **10+ detailed reports** documenting methodology  
✅ **Fully reproducible** (saved models, results, and code)  

---

**Last Updated:** June 21, 2026  
**Status:** ✅ Complete and Production-Ready (for educational demonstration)
#   h f - c u s t o m e r - i n t e n t - c l a s s i f i e r  
 #   h f - i n t e n t - c l a s s i f i e r - i n  
 #   h f - i n t e n t - c l a s s i f i e r - i n  
 #   h f - i n t e n t - c l a s s i f i e r - i n  
 #   h f - i n t e n t - c l a s s i f i e r - i n  
 
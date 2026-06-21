"""
Stress-tests every trained model (BERT-Tiny + classical TF-IDF baselines)
against a harder, more naturalistic "complex" query set, and saves a
side-by-side prediction comparison plus accuracy summary.

Run generate_complex_test_set.py first to produce data/complex_test_set.csv.
"""
import os
import json
import joblib
import torch
import pandas as pd
from transformers import BertTokenizer, BertForSequenceClassification
from sklearn.metrics import accuracy_score, f1_score

# ==========================================
# Paths
# ==========================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

COMPLEX_CSV_PATH = os.path.join(PROJECT_ROOT, "data", "complex_test_set.csv")
RESULTS_CSV_PATH = os.path.join(PROJECT_ROOT, "results", "complex_test_all_models_predictions.csv")
LABEL_MAP_PATH = os.path.join(PROJECT_ROOT, "data", "data_to_train", "label_map.json")
BERT_MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "intent_bert_tiny_classifier")

BASELINE_PATHS = {
    "SVM": os.path.join(PROJECT_ROOT, "models", 'intent_baselines', "linear_svm.pkl"),
    "LR": os.path.join(PROJECT_ROOT, "models", 'intent_baselines', "logistic_regression.pkl"),
    "RF": os.path.join(PROJECT_ROOT, "models", 'intent_baselines', "random_forest.pkl"),
}
VECTORIZER_PATH = os.path.join(PROJECT_ROOT, "models", 'intent_baselines', "tfidf_vectorizer.pkl")

BERT_BATCH_SIZE = 32
MAX_LEN = 64


def load_complex_test_set(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Could not find {path}. Run generate_complex_test_set.py first."
        )
    df = pd.read_csv(path)
    required_cols = {"text", "label_name"}
    missing = required_cols - set(df.columns)
    if missing:
        raise ValueError(f"{path} is missing required column(s): {missing}")
    print(f"Loaded {len(df)} complex queries from {os.path.basename(path)}.")
    return df


def load_label_map(path: str) -> dict:
    with open(path, "r") as f:
        maps = json.load(f)
    return {int(k): v for k, v in maps["id_to_label"].items()}


def predict_with_bert(texts: list[str], model_path: str, id2label: dict) -> list[str]:
    """Batched BERT-Tiny inference for maximum CPU speed."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = BertTokenizer.from_pretrained(model_path)
    model = BertForSequenceClassification.from_pretrained(model_path).to(device).eval()

    predictions = []
    with torch.no_grad():
        for start in range(0, len(texts), BERT_BATCH_SIZE):
            batch_texts = texts[start:start + BERT_BATCH_SIZE]
            inputs = tokenizer(
                batch_texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=MAX_LEN,
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            logits = model(**inputs).logits
            batch_pred_ids = torch.argmax(logits, dim=-1).tolist()
            predictions.extend(id2label[pred_id] for pred_id in batch_pred_ids)

    return predictions


def predict_with_baselines(texts: list[str], id2label: dict) -> dict:
    """Loads TF-IDF vectorizer and runs classical models, mapping IDs back to string labels."""
    if not os.path.exists(VECTORIZER_PATH):
        print(f"Warning: TF-IDF vectorizer not found at {VECTORIZER_PATH}. Skipping all classical baselines.")
        return {}

    vectorizer = joblib.load(VECTORIZER_PATH)
    X_complex = vectorizer.transform(texts)

    predictions = {}
    for model_name, model_path in BASELINE_PATHS.items():
        if not os.path.exists(model_path):
            print(f"Warning: {model_name} not found at {model_path}. Skipping.")
            continue
        
        model = joblib.load(model_path)
        raw_preds = model.predict(X_complex)
        
        # FIX: Translate integer predictions back into string labels
        predictions[model_name] = [id2label[int(p)] for p in raw_preds]

    return predictions


def summarize_accuracy(df: pd.DataFrame, prediction_columns: list[str]) -> pd.DataFrame:
    """Builds a small accuracy/macro-F1 summary table."""
    rows = []
    for col in prediction_columns:
        model_name = col.replace("_Prediction", "")
        acc = accuracy_score(df["label_name"], df[col])
        macro_f1 = f1_score(df["label_name"], df[col], average="macro", zero_division=0)
        rows.append({"model": model_name, "accuracy": acc, "macro_f1": macro_f1})
    return pd.DataFrame(rows).sort_values("macro_f1", ascending=False).reset_index(drop=True)


def main():
    print("=" * 80)
    print("STRESS TESTING ALL MODELS WITH COMPLEX QUERIES")
    print("=" * 80)

    df = load_complex_test_set(COMPLEX_CSV_PATH)
    id2label = load_label_map(LABEL_MAP_PATH)
    texts = df["text"].tolist()

    print("\nRunning BERT-Tiny (batched)...")
    df["BERT_Prediction"] = predict_with_bert(texts, BERT_MODEL_PATH, id2label)

    print("Running classical baselines...")
    baseline_predictions = predict_with_baselines(texts, id2label)
    for model_name, preds in baseline_predictions.items():
        df[f"{model_name}_Prediction"] = preds

    print("\n" + "=" * 80)
    print("COMPLEX TEST SET RESULTS")
    print("=" * 80)

    prediction_columns = [c for c in df.columns if c.endswith("_Prediction")]
    summary = summarize_accuracy(df, prediction_columns)
    
    print(summary.to_string(index=False, formatters={
        "accuracy": "{:.2%}".format,
        "macro_f1": "{:.2%}".format,
    }))

    os.makedirs(os.path.dirname(RESULTS_CSV_PATH), exist_ok=True)
    df.to_csv(RESULTS_CSV_PATH, index=False)
    print(f"\nDetailed side-by-side comparison saved to: {RESULTS_CSV_PATH}")


if __name__ == "__main__":
    main()
import os
import json
import pandas as pd

# ==========================================
# Setup Paths
# ==========================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

BASELINE_CSV = os.path.join(RESULTS_DIR, "intent_baseline_results.csv")
TRANSFORMER_JSON = os.path.join(RESULTS_DIR, "intent_transformer_results.json")
DISTILBERT_JSON = os.path.join(RESULTS_DIR, "intent_distilbert_results.json")
COMPARISON_CSV = os.path.join(RESULTS_DIR, "intent_model_comparison.csv")

def get_val(row_dict, possible_keys, default=0):
    """Helper to find a column value regardless of exactly how it was named"""
    for key in possible_keys:
        if key in row_dict:
            return row_dict[key]
    return default

def main():
    print("=" * 80)
    print("TASK 9: COMPARING BASELINE AND TRANSFORMER MODELS")
    print("=" * 80)

    comparison_data = []

    # ==========================================
    # 1. Load Baseline Models 
    # ==========================================
    if os.path.exists(BASELINE_CSV):
        print(f"Loading baseline results from {BASELINE_CSV}...")
        baseline_df = pd.read_csv(BASELINE_CSV)
        
        for _, row in baseline_df.iterrows():
            # Convert all column names to lowercase to make searching bulletproof
            row_dict = {str(k).lower().strip(): v for k, v in row.items()}
            
            comparison_data.append({
                "Model": get_val(row_dict, ["model", "model_name", "algorithm"], "Unknown Baseline"),
                "Accuracy": round(get_val(row_dict, ["accuracy", "acc"]), 4),
                "Macro Precision": round(get_val(row_dict, ["macro_precision", "macro precision"]), 4),
                "Macro Recall": round(get_val(row_dict, ["macro_recall", "macro recall"]), 4),
                "Macro F1-Score": round(get_val(row_dict, ["macro_f1", "macro f1", "macro_f1_score"]), 4),
                "Weighted F1-Score": round(get_val(row_dict, ["weighted_f1", "weighted f1", "weighted_f1_score"]), 4),
                "Training Time (s)": round(get_val(row_dict, ["training_time_seconds", "training_time", "training time (s)"]), 2),
                "Model Size": "N/A (Scikit-Learn)"
            })
    else:
        print(f"⚠️ Warning: Baseline results not found at {BASELINE_CSV}")

    # ==========================================
    # 2. Load BERT-Tiny Transformer
    # ==========================================
    if os.path.exists(TRANSFORMER_JSON):
        print(f"Loading transformer results from {TRANSFORMER_JSON}...")
        with open(TRANSFORMER_JSON, "r") as f:
            tf_results = json.load(f)
            
        comparison_data.append({
            "Model": "BERT-Tiny",
            "Accuracy": round(tf_results.get("accuracy", 0), 4),
            "Macro Precision": round(tf_results.get("macro_precision", 0), 4),
            "Macro Recall": round(tf_results.get("macro_recall", 0), 4),
            "Macro F1-Score": round(tf_results.get("macro_f1_score", 0), 4),
            "Weighted F1-Score": round(tf_results.get("weighted_f1_score", 0), 4),
            "Training Time (s)": round(tf_results.get("training_time_seconds", 0), 2),
            "Model Size": "~17.7 MB"
        })
    else:
        print(f"⚠️ Warning: Transformer results not found at {TRANSFORMER_JSON}")

    # ==========================================
    # 3. Load DistilBERT (If Available)
    # ==========================================
    if os.path.exists(DISTILBERT_JSON):
        print(f"Loading DistilBERT results from {DISTILBERT_JSON}...")
        with open(DISTILBERT_JSON, "r") as f:
            db_results = json.load(f)
            
        comparison_data.append({
            "Model": "DistilBERT",
            "Accuracy": round(db_results.get("accuracy", 0), 4),
            "Macro Precision": round(db_results.get("macro_precision", 0), 4),
            "Macro Recall": round(db_results.get("macro_recall", 0), 4),
            "Macro F1-Score": round(db_results.get("macro_f1_score", 0), 4),
            "Weighted F1-Score": round(db_results.get("weighted_f1_score", 0), 4),
            "Training Time (s)": round(db_results.get("training_time_seconds", 0), 2),
            "Model Size": "~268 MB"
        })
    else:
        print("Note: DistilBERT results not found (skipping).")

    # ==========================================
    # 4. Create Table & Save
    # ==========================================
    if comparison_data:
        comp_df = pd.DataFrame(comparison_data)
        comp_df = comp_df.sort_values(by="Macro F1-Score", ascending=False).reset_index(drop=True)
        
        comp_df.to_csv(COMPARISON_CSV, index=False)
        print(f"\n✅ Successfully saved model comparison to: {COMPARISON_CSV}")
        
        print("\n" + "=" * 100)
        print("🏆 INTENT CLASSIFICATION: FINAL MODEL LEADERBOARD 🏆")
        print("=" * 100)
        try:
            print(comp_df.to_markdown(index=False))
        except ImportError:
            print(comp_df.to_string(index=False))
        print("=" * 100 + "\n")

if __name__ == "__main__":
    main()
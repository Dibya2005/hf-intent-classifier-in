import os
import pandas as pd

# ==========================================
# Setup Paths
# ==========================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

# Paths to prediction files
TF_PREDS_CSV = os.path.join(RESULTS_DIR, "intent_transformer_predictions.csv")
BASELINE_PREDS_CSV = os.path.join(RESULTS_DIR, "intent_baseline_predictions.csv") 
WRONG_PREDS_CSV = os.path.join(RESULTS_DIR, "intent_wrong_predictions.csv")

def extract_errors(file_path, default_model_name):
    if not os.path.exists(file_path):
        print(f"Skipping {default_model_name} (Prediction file not found: {file_path})")
        return pd.DataFrame()
    
    df = pd.read_csv(file_path)
    
    # Filter only the wrong predictions
    errors = df[df["true_label_id"] != df["predicted_label_id"]].copy()
    
    # If the CSV already has a 'model' column (like your baselines do), keep the real name!
    # It will keep Logistic_Regression, Linear_SVM, and Random_Forest automatically.
    if "model" not in errors.columns:
        errors.insert(0, "model", default_model_name)
    
    # Ensure we only keep the exactly requested columns
    columns_to_keep = [
        "model", "text", "true_label_id", "true_label_name", 
        "predicted_label_id", "predicted_label_name", "confidence"
    ]
    
    # Handle baseline models that might not have confidence scores natively outputted
    if "confidence" not in errors.columns:
        errors["confidence"] = "N/A"
        
    return errors[columns_to_keep]

def main():
    print("=" * 60)
    print("TASK 10.2: EXPORTING WRONG PREDICTIONS (ALL MODELS)")
    print("=" * 60)

    error_dfs = []

    # Extract BERT-Tiny Errors
    tf_errors = extract_errors(TF_PREDS_CSV, "BERT-Tiny")
    if not tf_errors.empty:
        error_dfs.append(tf_errors)

    # Extract ALL Baseline Errors
    base_errors = extract_errors(BASELINE_PREDS_CSV, "Baselines")
    if not base_errors.empty:
        error_dfs.append(base_errors)

    # Combine and save
    if error_dfs:
        final_errors_df = pd.concat(error_dfs, ignore_index=True)
        final_errors_df.to_csv(WRONG_PREDS_CSV, index=False)
        
        # Print a summary so you can see all models were captured
        print(f"✅ Extracted {len(final_errors_df)} total errors.")
        print("-" * 40)
        print("📊 ERROR BREAKDOWN BY MODEL:")
        print(final_errors_df["model"].value_counts().to_string())
        print("-" * 40)
        print(f"✅ Saved to: {WRONG_PREDS_CSV}")
    else:
        print("❌ No prediction files found. Cannot extract errors.")

if __name__ == "__main__":
    main()
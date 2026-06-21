import os
import time
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_recall_fscore_support, 
    classification_report, confusion_matrix
)

# ==========================================
# Setup Paths (Step 5.1)
# ==========================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

DATA_DIR = os.path.join(PROJECT_ROOT, "data", "data_to_train") # From Task 3
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
CM_DIR = os.path.join(RESULTS_DIR, "confusion_matrices")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models", "intent_baselines")

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(CM_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

def main():
    print("="*50)
    print("Step 5.1: Loading Data and TF-IDF Vectorization")
    print("="*50)
    
    # Load the subset created previously
    train_df = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
    test_df = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
    
    X_train_text = train_df['text']
    y_train = train_df['label_id']
    X_test_text = test_df['text']
    y_test = test_df['label_id']
    
    # Extract unique label names for reports in the correct order
    labels_map = test_df.drop_duplicates(subset=['label_id']).sort_values('label_id')
    target_names = labels_map['label_name'].tolist()

    # Create TF-IDF Features
    print("Extracting TF-IDF features...")
    vectorizer = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_train = vectorizer.fit_transform(X_train_text)
    X_test = vectorizer.transform(X_test_text)
    
    # Save the vectorizer
    joblib.dump(vectorizer, os.path.join(MODELS_DIR, "tfidf_vectorizer.pkl"))

    # Define the models (Steps 5.2, 5.3, 5.4)
    models = {
        "Logistic_Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Linear_SVM": LinearSVC(dual=False, random_state=42),
        "Random_Forest": RandomForestClassifier(n_estimators=100, random_state=42)
    }

    all_predictions = []
    all_metrics = []

    # ==========================================
    # Train and Evaluate Loop (Step 5.5)
    # ==========================================
    # ==========================================
    # Train and Evaluate Loop (Step 5.5)
    # ==========================================
    for model_name, model in models.items():
        print(f"\nTraining {model_name}...")
        
        # Track training time
        start_time = time.time()
        model.fit(X_train, y_train)
        training_time = time.time() - start_time
        
        # Save the model (Step 5.9)
        joblib.dump(model, os.path.join(MODELS_DIR, f"{model_name}.pkl"))
        
        # Predict on Test Set
        y_pred = model.predict(X_test)
        
        # Calculate Metrics
        acc = accuracy_score(y_test, y_pred)
        precision, recall, f1_macro, _ = precision_recall_fscore_support(y_test, y_pred, average='macro')
        _, _, f1_weighted, _ = precision_recall_fscore_support(y_test, y_pred, average='weighted')
        
        all_metrics.append({
            "model": model_name,
            "accuracy": acc,
            "macro_precision": precision,
            "macro_recall": recall,
            "macro_f1": f1_macro,
            "weighted_f1": f1_weighted,
            "training_time_seconds": round(training_time, 4)
        })
        
        print(f"{model_name} Results -> Acc: {acc:.4f} | Macro F1: {f1_macro:.4f} | Time: {training_time:.2f}s")
        
        # Print full classification report (per-class metrics)
        print(f"\nClassification Report for {model_name}:")
        print(classification_report(y_test, y_pred, target_names=target_names))
        
        # Save Predictions (Step 5.6 setup)
        for idx, text in enumerate(X_test_text):
            all_predictions.append({
                "model": model_name,
                "text": text,
                "true_label_id": y_test.iloc[idx],
                "true_label_name": target_names[y_test.iloc[idx]],
                "predicted_label_id": y_pred[idx],
                "predicted_label_name": target_names[y_pred[idx]]
            })
        
            
        # Generate and Save Confusion Matrix (Step 5.8)
        cm = confusion_matrix(y_test, y_pred)
        print(f"\nRaw Confusion Matrix for {model_name}:")
        print(cm)
        plt.figure(figsize=(12, 10))
        
        # ---> THIS IS THE LINE THAT WAS FIXED <---
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=target_names, yticklabels=target_names)
        
        plt.title(f"Confusion Matrix: {model_name}")
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.xticks(rotation=90)
        plt.tight_layout()
        plt.savefig(os.path.join(CM_DIR, f"cm_{model_name}.png"))
        plt.close()

    # ==========================================
    # Save Results to CSV (Steps 5.6 & 5.7)
    # ==========================================
    print("\n" + "="*50)
    print("Saving Predictions and Metrics...")
    
    pred_df = pd.DataFrame(all_predictions)
    pred_df.to_csv(os.path.join(RESULTS_DIR, "intent_baseline_predictions.csv"), index=False)
    
    metrics_df = pd.DataFrame(all_metrics)
    metrics_df.to_csv(os.path.join(RESULTS_DIR, "intent_baseline_results.csv"), index=False)
    
    print("Task 5 Complete! All files saved successfully.")

if __name__ == "__main__":
    main()
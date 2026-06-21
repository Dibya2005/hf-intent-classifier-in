import os
import time
import json
import torch
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from datasets import Dataset
from transformers import (
    BertTokenizer,
    BertForSequenceClassification,
    TrainingArguments,
    Trainer,
    EarlyStoppingCallback,
)
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split

# ==========================================
# Setup Paths & Variables
# ==========================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

DATA_DIR = os.path.join(PROJECT_ROOT, "data", "data_to_train")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
CM_DIR = os.path.join(RESULTS_DIR, "confusion_matrices")
MODEL_SAVE_DIR = os.path.join(PROJECT_ROOT, "models", "intent_bert_tiny_classifier")

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(CM_DIR, exist_ok=True)
os.makedirs(MODEL_SAVE_DIR, exist_ok=True)

# ==========================================
# Hyperparameters
# ==========================================
# bert-tiny (2 layers, hidden=128) is a low-capacity model. It needs a
# noticeably higher LR and more epochs than bert-base to leave the
# near-random region of the loss landscape. 5e-5 / 3 epochs (bert-base
# defaults) is the single biggest reason a bert-tiny run can stay stuck
# near a degenerate/near-random macro-F1.
MODEL_NAME = "prajjwal1/bert-tiny"
MAX_LEN = 64
BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 0.01
WARMUP_RATIO = 0.1
SEED = 42
EARLY_STOPPING_PATIENCE = 3
VAL_SIZE = 0.15  # carved out of train, never touches test


def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    acc = accuracy_score(labels, preds)
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, preds, average="macro", zero_division=0
    )
    _, _, f1_weighted, _ = precision_recall_fscore_support(
        labels, preds, average="weighted", zero_division=0
    )
    return {
        "accuracy": acc,
        "f1_macro": f1,
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_weighted": f1_weighted,
    }


def sanity_check_labels(df, id2label, label2id, name):
    """
    Catches the #1 cause of a stuck-near-random F1 on a multi-class task:
    a mismatch between label_id values in the CSV and the label_map.json.
    """
    ids_in_df = set(df["label_id"].unique().tolist())
    ids_in_map = set(id2label.keys())

    missing_from_map = ids_in_df - ids_in_map
    assert not missing_from_map, (
        f"[{name}] label_id values {missing_from_map} appear in the data but "
        f"have no entry in label_map.json's id_to_label. This alone can collapse "
        f"F1 to near-random because the model is being trained against ids it "
        f"can't resolve to real classes."
    )

    # Confirm label_id is contiguous starting at 0 (what the model expects)
    expected_ids = set(range(len(id2label)))
    assert ids_in_map == expected_ids, (
        f"[{name}] id_to_label keys are {sorted(ids_in_map)} but should be a "
        f"contiguous range 0..{len(id2label)-1}. Non-contiguous ids passed into "
        f"`num_labels=N` will silently misalign the classification head."
    )

    # Spot-check a handful of rows: does label2id[true text] == label_id?
    sample = df.sample(min(20, len(df)), random_state=SEED)
    mismatches = 0
    for _, row in sample.iterrows():
        if "label" in row and row["label"] in label2id:
            if label2id[row["label"]] != row["label_id"]:
                mismatches += 1
    if mismatches:
        print(
            f"WARNING [{name}]: {mismatches}/{len(sample)} sampled rows have a "
            f"label_id that disagrees with label2id[label_text]. This is very "
            f"likely the root cause of degenerate F1 — fix the label encoding "
            f"step that produced this CSV before retraining."
        )

    print(f"[{name}] label sanity check passed: {len(id2label)} classes, "
          f"{len(df)} rows, label_id range [{df['label_id'].min()}, {df['label_id'].max()}].")


def main():
    print("=" * 60)
    print("TASK 6: FINE-TUNING BERT-TINY FOR INTENT CLASSIFICATION")
    print("=" * 60)

    # 1. Load Data and Label Mappings
    print("Loading data and label maps...")
    train_df_full = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))
    test_df = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))

    with open(os.path.join(DATA_DIR, "label_map.json"), "r") as f:
        maps = json.load(f)
        id2label = {int(k): v for k, v in maps["id_to_label"].items()}
        label2id = maps["label_to_id"]

    target_names = [id2label[i] for i in range(len(id2label))]
    num_labels = len(id2label)

    # --- Diagnostics that catch the most common causes of stuck/degenerate F1 ---
    sanity_check_labels(train_df_full, id2label, label2id, "train")
    sanity_check_labels(test_df, id2label, label2id, "test")

    print("\nTrain class distribution (top 5 / bottom 5 by count):")
    counts = train_df_full["label_id"].value_counts()
    print(counts.head(5))
    print("...")
    print(counts.tail(5))
    if counts.max() / max(counts.min(), 1) > 10:
        print(
            "WARNING: severe class imbalance detected (max/min count ratio "
            f"= {counts.max() / counts.min():.1f}). Macro-F1 will be dragged "
            "down hard by rare classes. Class weighting is enabled below to help."
        )

    # 2. Carve out a real validation split from train (test stays untouched until final eval)
    train_df, val_df = train_test_split(
        train_df_full,
        test_size=VAL_SIZE,
        random_state=SEED,
        stratify=train_df_full["label_id"],
    )
    print(f"\nSplit sizes -> train: {len(train_df)}, val: {len(val_df)}, test: {len(test_df)}")

    train_dataset = Dataset.from_pandas(train_df.reset_index(drop=True))
    val_dataset = Dataset.from_pandas(val_df.reset_index(drop=True))
    test_dataset = Dataset.from_pandas(test_df.reset_index(drop=True))

    # 3. Tokenization
    print(f"Loading Tokenizer: {MODEL_NAME}")
    tokenizer = BertTokenizer.from_pretrained(MODEL_NAME)

    def tokenize_function(examples):
        return tokenizer(
            examples["text"],
            padding="max_length",
            truncation=True,
            max_length=MAX_LEN,
        )

    print("Tokenizing datasets...")
    train_encoded = train_dataset.map(tokenize_function, batched=True)
    val_encoded = val_dataset.map(tokenize_function, batched=True)
    test_encoded = test_dataset.map(tokenize_function, batched=True)

    for ds_name, ds in [("train", train_encoded), ("val", val_encoded), ("test", test_encoded)]:
        ds_renamed = ds.rename_column("label_id", "labels")
        ds_renamed.set_format("torch", columns=["input_ids", "attention_mask", "labels"])
        if ds_name == "train":
            train_encoded = ds_renamed
        elif ds_name == "val":
            val_encoded = ds_renamed
        else:
            test_encoded = ds_renamed

    # 4. Class weights to counter imbalance (helps macro-F1 specifically)
    class_counts = train_df["label_id"].value_counts().sort_index()
    class_counts = class_counts.reindex(range(num_labels), fill_value=1)  # avoid div-by-zero for unseen classes
    weights = (class_counts.sum() / (num_labels * class_counts)).values.astype(np.float32)
    class_weights_tensor = torch.tensor(weights)
    print("\nClass weights (min/max):", weights.min(), weights.max())

    # 5. Load the Model
    print(f"Loading Model: {MODEL_NAME}")
    model = BertForSequenceClassification.from_pretrained(
        MODEL_NAME,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    class_weights_tensor = class_weights_tensor.to(device)

    # Custom Trainer to apply class-weighted loss (plain Trainer ignores imbalance)
    class WeightedTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            logits = outputs.logits
            loss_fct = torch.nn.CrossEntropyLoss(weight=class_weights_tensor)
            loss = loss_fct(logits.view(-1, num_labels), labels.view(-1))
            return (loss, outputs) if return_outputs else loss

    # 6. Training Arguments
    training_args = TrainingArguments(
        output_dir=MODEL_SAVE_DIR,
        num_train_epochs=EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        warmup_ratio=WARMUP_RATIO,
        lr_scheduler_type="cosine",
        seed=SEED,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="f1_macro",
        greater_is_better=True,
        disable_tqdm=False,
        logging_dir=os.path.join(RESULTS_DIR, "logs"),
        logging_steps=50,
        report_to="none",
    )

    trainer = WeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=train_encoded,
        eval_dataset=val_encoded,  # validation split, NOT test — test is held out for final eval only
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=EARLY_STOPPING_PATIENCE)],
    )

    # 7. Execute Training
    print("\nStarting Training...")
    start_time = time.time()
    trainer.train()
    training_time = time.time() - start_time
    print(f"Training completed in {training_time:.2f} seconds.")

    # 8. Save Final Model
    print(f"Saving final model to {MODEL_SAVE_DIR}...")
    trainer.save_model(MODEL_SAVE_DIR)
    tokenizer.save_pretrained(MODEL_SAVE_DIR)

    # 9. Evaluate on the held-out TEST set (first and only time it's touched)
    print("Generating predictions on the test set...")
    predictions_output = trainer.predict(test_encoded)

    logits = predictions_output.predictions
    probs = torch.nn.functional.softmax(torch.tensor(logits), dim=-1).numpy()
    confidences = np.max(probs, axis=1)
    predicted_ids = np.argmax(logits, axis=-1)
    true_ids = predictions_output.label_ids

    # 10. Save Predictions CSV
    preds_df = pd.DataFrame({
        "text": test_df["text"].reset_index(drop=True),
        "true_label_id": true_ids,
        "true_label_name": [id2label[i] for i in true_ids],
        "predicted_label_id": predicted_ids,
        "predicted_label_name": [id2label[i] for i in predicted_ids],
        "confidence": np.round(confidences, 4),
    })
    preds_csv_path = os.path.join(RESULTS_DIR, "intent_transformer_predictions.csv")
    preds_df.to_csv(preds_csv_path, index=False)

    # 11. Calculate Full Metrics and Save JSON
    class_report_dict = classification_report(
        true_ids, predicted_ids, target_names=target_names, output_dict=True, zero_division=0
    )

    final_metrics = {
        "accuracy": class_report_dict["accuracy"],
        "macro_precision": class_report_dict["macro avg"]["precision"],
        "macro_recall": class_report_dict["macro avg"]["recall"],
        "macro_f1_score": class_report_dict["macro avg"]["f1-score"],
        "weighted_f1_score": class_report_dict["weighted avg"]["f1-score"],
        "training_time_seconds": round(training_time, 2),
        "per_class_metrics": {},
    }

    for label in target_names:
        if label in class_report_dict:
            final_metrics["per_class_metrics"][label] = {
                "precision": class_report_dict[label]["precision"],
                "recall": class_report_dict[label]["recall"],
                "f1_score": class_report_dict[label]["f1-score"],
            }

    metrics_json_path = os.path.join(RESULTS_DIR, "intent_transformer_results.json")
    with open(metrics_json_path, "w") as f:
        json.dump(final_metrics, f, indent=4)

    # 12. Save Confusion Matrix
    cm = confusion_matrix(true_ids, predicted_ids)
    print(cm)
    plt.figure(figsize=(14, 12))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Purples",
                xticklabels=target_names, yticklabels=target_names)
    plt.title("Confusion Matrix: BERT-Tiny")
    plt.ylabel("True Label")
    plt.xlabel("Predicted Label")
    plt.xticks(rotation=90)
    plt.tight_layout()
    plt.savefig(os.path.join(CM_DIR, "intent_transformer_confusion_matrix.png"))
    plt.close()

    # 13. Flag worst-performing classes for quick triage
    per_class = final_metrics["per_class_metrics"]
    worst = sorted(per_class.items(), key=lambda kv: kv[1]["f1_score"])[:5]
    print("\nLowest-F1 classes (check these for data quality / overlap issues):")
    for name, m in worst:
        print(f"  {name}: f1={m['f1_score']:.3f} precision={m['precision']:.3f} recall={m['recall']:.3f}")

    print("\n" + "=" * 60)
    print("Task 6 Complete! Model saved successfully.")
    print(f"Accuracy: {final_metrics['accuracy']:.4f} | Macro F1: {final_metrics['macro_f1_score']:.4f}")
    print("=" * 60)


if __name__ == "__main__":
    main()
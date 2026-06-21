print("Starting prediction script...") # <-- If you don't see this, the file isn't saving correctly!

import os
import json
import argparse
import torch
import pandas as pd
from transformers import BertTokenizer, BertForSequenceClassification

# ==========================================
# Setup Paths & Load Label Map
# ==========================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
LABEL_MAP_PATH = os.path.join(PROJECT_ROOT, "data", "data_to_train", "label_map.json")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
CUSTOM_PREDICTIONS_CSV = os.path.join(RESULTS_DIR, "intent_custom_predictions.csv")

os.makedirs(RESULTS_DIR, exist_ok=True)

def load_label_map():
    if not os.path.exists(LABEL_MAP_PATH):
        raise FileNotFoundError(f"Cannot find label map at {LABEL_MAP_PATH}")
    with open(LABEL_MAP_PATH, "r") as f:
        maps = json.load(f)
        return {int(k): v for k, v in maps["id_to_label"].items()}

def predict_text(text, model, tokenizer, device, id2label):
    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=64)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probabilities = torch.nn.functional.softmax(logits, dim=-1).squeeze().tolist()

    predicted_id = int(torch.argmax(logits, dim=-1).item())
    predicted_label = id2label[predicted_id]
    confidence = probabilities[predicted_id]

    all_class_probs = [{"label": id2label[i], "probability": prob} for i, prob in enumerate(probabilities)]
    all_class_probs = sorted(all_class_probs, key=lambda x: x["probability"], reverse=True)
    return predicted_id, predicted_label, confidence, all_class_probs

def main():
    print("Parsing arguments...")
    parser = argparse.ArgumentParser(description="Predict Customer Intent using Fine-Tuned BERT-Tiny")
    parser.add_argument("--model_path", type=str, required=True, help="Path to the saved model directory")
    parser.add_argument("--text", type=str, help="A single customer query to classify")
    parser.add_argument("--run_custom_tests", action="store_true", help="Run 20 custom queries and save to CSV")
    args = parser.parse_args()

    if not args.text and not args.run_custom_tests:
        print("Error: You must provide either --text or --run_custom_tests")
        return

    id2label = load_label_map()
    print(f"Loading model from {args.model_path}...")
    
    tokenizer = BertTokenizer.from_pretrained(args.model_path)
    model = BertForSequenceClassification.from_pretrained(args.model_path)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    model.eval()

    if args.text:
        pred_id, pred_label, conf, all_probs = predict_text(args.text, model, tokenizer, device, id2label)
        print("\n" + "="*50)
        print("🎯 PREDICTION RESULTS")
        print("="*50)
        print(f"Input Text           : \"{args.text}\"")
        print(f"Predicted Label ID   : {pred_id}")
        print(f"Predicted Label Name : {pred_label}")
        print(f"Confidence Score     : {conf:.4f} ({(conf*100):.2f}%)")

    if args.run_custom_tests:
        print("Running 20 custom test queries...")
        custom_queries = [
            "I just got the envelope in the mail, how do I turn the plastic on?",
            "It has been over two weeks, when is my replacement getting here?",
            "Can you walk me through syncing this new card to my mobile app?",
            "My wallet was stolen on the subway, please block my account immediately!",
            "I see a 500 dollar charge from a store I have never been to.",
            "I sent money to my sister an hour ago but it still hasn't cleared.",
            "Why was my attempt to wire funds to my landlord rejected?",
            "I am trying to send funds but the app says this recipient is blocked.",
            "My employer wired my salary yesterday but my balance is still totally empty.",
            "The cash machine outside the bank just refused to give me my money.",
            "I took out Yen in Tokyo and the conversion math looks completely wrong.",
            "The ATM hit me with a 3 dollar surcharge for taking out a twenty.",
            "Do you accept American Express or Discover for reloading my balance?",
            "My account reload was cancelled and the money was sent back to my bank.",
            "How do I set up my account so it reloads automatically when it hits zero?",
            "I added 50 bucks an hour ago but it is still showing as processing.",
            "Every time I swipe at the grocery store register, the machine beeps and gives an error.",
            "My tap-to-pay is completely broken, I have to insert the chip everywhere.",
            "I was hit with a weird extra fee when buying lunch today.",
            "I want to update my 4-digit code to something I will actually remember."
        ]
        results = []
        for query in custom_queries:
            pred_id, pred_label, conf, _ = predict_text(query, model, tokenizer, device, id2label)
            results.append({
                "text": query,
                "predicted_label_id": pred_id,
                "predicted_label_name": pred_label,
                "confidence": round(conf, 4)
            })
        df = pd.DataFrame(results)
        df.to_csv(CUSTOM_PREDICTIONS_CSV, index=False)
        print(f"✅ Successfully saved 20 custom predictions to: {CUSTOM_PREDICTIONS_CSV}")

# THIS PART IS CRITICAL - DO NOT DELETE
if __name__ == "__main__":
    main()
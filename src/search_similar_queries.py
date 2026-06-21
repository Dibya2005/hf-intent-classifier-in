import os
import json
import torch
import pandas as pd
import argparse
from sentence_transformers import SentenceTransformer, util
from transformers import BertTokenizer, BertForSequenceClassification

# ==========================================
# Setup Paths
# ==========================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

BERT_MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "intent_bert_tiny_classifier")
LABEL_MAP_PATH = os.path.join(PROJECT_ROOT, "data", "data_to_train", "label_map.json")
INDEX_DATA_PATH = os.path.join(PROJECT_ROOT, "models", "intent_embedding_index", "train_embeddings.pt")
RESULTS_CSV = os.path.join(PROJECT_ROOT, "results", "intent_similarity_search_examples.csv")

def load_label_map():
    with open(LABEL_MAP_PATH, "r") as f:
        maps = json.load(f)
        return {int(k): v for k, v in maps["id_to_label"].items()}

def predict_classifier_intent(text, model, tokenizer, device, id2label):
    inputs = tokenizer(text, return_tensors="pt", padding=True, truncation=True, max_length=64)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        logits = model(**inputs).logits
        pred_id = int(torch.argmax(logits, dim=-1).item())
        confidence = torch.nn.functional.softmax(logits, dim=-1).squeeze()[pred_id].item()
    return id2label[pred_id], confidence

def search_similar(query_text, embedder, corpus_embeddings, corpus_texts, corpus_labels, top_k=5):
    query_embedding = embedder.encode(query_text, convert_to_tensor=True)
    
    # Compute cosine similarities
    cos_scores = util.cos_sim(query_embedding, corpus_embeddings)[0]
    
    # Get the top_k highest scores
    top_results = torch.topk(cos_scores, k=top_k)
    
    results = []
    for score, idx in zip(top_results[0], top_results[1]):
        results.append({
            "score": score.item(),
            "text": corpus_texts[idx],
            "label": corpus_labels[idx]
        })
    return results

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--text", type=str, help="A single query to search and classify")
    parser.add_argument("--batch", action="store_true", help="Run automated examples and save to CSV")
    args = parser.parse_args()

    if not args.text and not args.batch:
        print("Provide --text \"your query\" OR --batch to generate the CSV.")
        return

    # Load everything
    print("Loading models and embedding index...")
    id2label = load_label_map()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    # 1. Load BERT-Tiny Classifier
    tokenizer = BertTokenizer.from_pretrained(BERT_MODEL_PATH)
    clf_model = BertForSequenceClassification.from_pretrained(BERT_MODEL_PATH).to(device).eval()
    
    # 2. Load Embedder and Index
    embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    index_data = torch.load(INDEX_DATA_PATH)
    corpus_embeddings = index_data["embeddings"].to(device)
    corpus_texts = index_data["texts"]
    corpus_labels = index_data["labels"]

    # --- SINGLE QUERY EVALUATION (Steps 11.4 & 11.5) ---
    if args.text:
        pred_label, conf = predict_classifier_intent(args.text, clf_model, tokenizer, device, id2label)
        similar_examples = search_similar(args.text, embedder, corpus_embeddings, corpus_texts, corpus_labels)

        print("\n" + "=" * 80)
        print(f"QUERY: \"{args.text}\"")
        print("-" * 80)
        print(f"🤖 CLASSIFIER PREDICTION: {pred_label} (Confidence: {conf:.4f})")
        print("-" * 80)
        print("🔍 TOP 5 SIMILAR TRAINING EXAMPLES:")
        for i, res in enumerate(similar_examples, 1):
            print(f"  {i}. [{res['label']}] (Score: {res['score']:.4f}) -> \"{res['text']}\"")
        print("=" * 80 + "\n")

    # --- BATCH RUN AND EXPORT TO CSV (Step 11.6) ---
    if args.batch:
        print("Running batch tests and saving to CSV...")
        test_queries = [
            "My card was stolen on the bus!",
            "Why did I get charged an extra 3 dollars at the ATM?",
            "I want to send money to my landlord in Spain.",
            "Can I use my American Express card?",
            "My contactless tap isn't working at the grocery store."
        ]

        csv_data = []
        for q in test_queries:
            pred_label, conf = predict_classifier_intent(q, clf_model, tokenizer, device, id2label)
            sim_results = search_similar(q, embedder, corpus_embeddings, corpus_texts, corpus_labels, top_k=5)
            
            for rank, res in enumerate(sim_results, 1):
                csv_data.append({
                    "test_query": q,
                    "classifier_prediction": pred_label,
                    "classifier_confidence": round(conf, 4),
                    "search_rank": rank,
                    "similar_training_text": res["text"],
                    "similar_training_label": res["label"],
                    "similarity_score": round(res["score"], 4)
                })

        df = pd.DataFrame(csv_data)
        os.makedirs(os.path.dirname(RESULTS_CSV), exist_ok=True)
        df.to_csv(RESULTS_CSV, index=False)
        print(f"✅ Saved similarity search examples to: {RESULTS_CSV}")

if __name__ == "__main__":
    main()
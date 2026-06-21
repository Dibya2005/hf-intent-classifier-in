import os
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer

# ==========================================
# Setup Paths
# ==========================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

TRAIN_CSV = os.path.join(PROJECT_ROOT, "data", "data_to_train", "train.csv")
INDEX_DIR = os.path.join(PROJECT_ROOT, "models", "intent_embedding_index")
os.makedirs(INDEX_DIR, exist_ok=True)

INDEX_DATA_PATH = os.path.join(INDEX_DIR, "train_embeddings.pt")

def main():
    print("=" * 60)
    print("TASK 11.1 & 11.2: BUILDING EMBEDDING INDEX")
    print("=" * 60)

    # 1. Load Training Data
    if not os.path.exists(TRAIN_CSV):
        print(f"❌ Error: Cannot find training data at {TRAIN_CSV}")
        return
    
    print(f"Loading training data from {TRAIN_CSV}...")
    df = pd.read_csv(TRAIN_CSV)
    
    # Extract texts and labels
    texts = df["text"].tolist()
    labels = df["label_name"].tolist() if "label_name" in df.columns else df["label"].tolist()

    # 2. Load Sentence Transformer
    model_name = "sentence-transformers/all-MiniLM-L6-v2"
    print(f"Downloading/Loading SentenceTransformer: {model_name}...")
    embedder = SentenceTransformer(model_name)

    # 3. Generate Embeddings
    print(f"Encoding {len(texts)} training queries (this might take a minute)...")
    embeddings = embedder.encode(texts, convert_to_tensor=True, show_progress_bar=True)

    # 4. Save Embeddings and Metadata
    print(f"Saving index to {INDEX_DATA_PATH}...")
    save_data = {
        "embeddings": embeddings,
        "texts": texts,
        "labels": labels
    }
    torch.save(save_data, INDEX_DATA_PATH)
    
    print("✅ Successfully built and saved embedding index!")

if __name__ == "__main__":
    main()
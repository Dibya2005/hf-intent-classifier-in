import os
import json
import torch
import pandas as pd
import gradio as gr
from transformers import BertTokenizer, BertForSequenceClassification
from sentence_transformers import SentenceTransformer, util

# ==========================================
# 1. Setup Paths
# ==========================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

BERT_MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "intent_bert_tiny_classifier")
LABEL_MAP_PATH = os.path.join(PROJECT_ROOT, "data", "data_to_train", "label_map.json")
INDEX_DATA_PATH = os.path.join(PROJECT_ROOT, "models", "intent_embedding_index", "train_embeddings.pt")

# ==========================================
# 2. Define Response Templates (Step 12.7)
# ==========================================
RESPONSE_TEMPLATES = {
    "card_arrival": "Your card delivery may take a few business days. Please check the expected delivery date in your account.",
    "compromised_card": "URGENT: Please freeze your card immediately in the app. Our fraud team will review the unauthorized transactions and issue a replacement.",
    "cash_withdrawal_charge": "Some ATM providers charge an independent fee. We also apply a small fee if you exceed your monthly free withdrawal limit.",
    "failed_transfer": "Transfers can fail due to incorrect recipient details or insufficient funds. Please verify the account details and try again.",
    "declined_card_payment": "Your payment may have been declined due to frozen status, insufficient funds, or a security block. Check your app for the specific decline reason.",
    "pending_transfer": "Bank transfers usually complete within 1-2 business days depending on the receiving institution. Please allow up to 48 hours for the funds to settle.",
    "exchange_rate": "We use the real-time interbank exchange rate for all transactions. You can view the live rate in your app before confirming an exchange.",
    "passcode_forgotten": "To reset your passcode, please tap 'Forgot Passcode' on the login screen and follow the identity verification steps.",
    "supported_cards_and_currencies": "We support topping up via Visa, Mastercard, and most major debit cards. We currently hold balances in over 30 major fiat currencies.",
    "card_linking": "To link your new card, navigate to the 'Cards' tab in your mobile app, select 'Link Card', and enter the 16-digit card number."
}

DEFAULT_RESPONSE = "I understand you need help with this issue. Let me connect you with a live support agent who can assist you further."

# ==========================================
# 3. Load Models & Data (Step 12.2)
# ==========================================
print("Loading models... (This may take a moment)")
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load Label Map
with open(LABEL_MAP_PATH, "r") as f:
    maps = json.load(f)
    id2label = {int(k): v for k, v in maps["id_to_label"].items()}

# Load BERT-Tiny
tokenizer = BertTokenizer.from_pretrained(BERT_MODEL_PATH)
clf_model = BertForSequenceClassification.from_pretrained(BERT_MODEL_PATH).to(device).eval()

# Load Sentence Embedder & Index
embedder = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
index_data = torch.load(INDEX_DATA_PATH)
corpus_embeddings = index_data["embeddings"].to(device)
corpus_texts = index_data["texts"]
corpus_labels = index_data["labels"]
print("Models loaded successfully!")

# ==========================================
# 4. Processing Logic (Steps 12.3 - 12.6)
# ==========================================
def process_customer_query(query_text):
    if not query_text.strip():
        return "N/A", {}, "Please enter a query.", pd.DataFrame()

    # --- Classifier Prediction ---
    inputs = tokenizer(query_text, return_tensors="pt", padding=True, truncation=True, max_length=64)
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    with torch.no_grad():
        logits = clf_model(**inputs).logits
        probs = torch.nn.functional.softmax(logits, dim=-1).squeeze()
    
    # Get Top 3 Predictions
    top3_probs, top3_indices = torch.topk(probs, k=3)
    top3_dict = {id2label[idx.item()]: prob.item() for prob, idx in zip(top3_probs, top3_indices)}
    
    # Best Prediction
    best_intent = id2label[top3_indices[0].item()]
    best_conf = top3_probs[0].item()
    
    # Fetch Template
    suggested_response = RESPONSE_TEMPLATES.get(best_intent, DEFAULT_RESPONSE)

    # --- Similarity Search ---
    query_embedding = embedder.encode(query_text, convert_to_tensor=True)
    cos_scores = util.cos_sim(query_embedding, corpus_embeddings)[0]
    top3_sim = torch.topk(cos_scores, k=3)
    
    sim_data = []
    for score, idx in zip(top3_sim[0], top3_sim[1]):
        sim_data.append({
            "Similarity": f"{score.item():.1%}",
            "Training Label": corpus_labels[idx],
            "Past Query": corpus_texts[idx]
        })
    sim_df = pd.DataFrame(sim_data)

    # Format main output
    intent_display = f"**{best_intent}**\n*(Confidence: {best_conf:.1%})*"
    
    return intent_display, top3_dict, suggested_response, sim_df

# ==========================================
# 5. Build Gradio UI (Step 12.1 & 12.8)
# ==========================================
with gr.Blocks(title="AI Helpdesk Demo", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🎧 Smart Customer Helpdesk Dashboard")
    gr.Markdown("Type a customer query below to see how the AI classifies it, retrieves similar past cases, and suggests a response.")
    
    with gr.Row():
        with gr.Column(scale=1):
            query_input = gr.Textbox(label="Customer Query", lines=3, placeholder="e.g., I lost my card on the train!")
            submit_btn = gr.Button("Analyze Query", variant="primary")
            
            gr.Markdown("### Examples")
            gr.Examples(
                examples=[
                    "I haven't received my new card yet, where is it?",
                    "Someone stole my wallet on the bus!",
                    "Why did I get charged an extra fee at the ATM?",
                    "My transfer to my landlord is taking forever.",
                    "The card machine declined my payment at the grocery store.",
                    "What is the current exchange rate for Euros?",
                    "I forgot the pin code to log into my app.",
                    "Can I top up using an American Express card?",
                    "How do I activate the new replacement card you sent?",
                    "I want to cancel a transaction I didn't make."
                ],
                inputs=query_input
            )
            
        with gr.Column(scale=1):
            intent_output = gr.Markdown(label="Predicted Intent")
            response_output = gr.Textbox(label="Suggested Automated Response", lines=3, interactive=False)
            probs_output = gr.Label(label="Top 3 Class Probabilities", num_top_classes=3)
            
    gr.Markdown("### 🔍 Audit Trail: Top 3 Similar Past Queries")
    gr.Markdown("Retrieving semantic matches from the training dataset to explain the model's decision.")
    similar_output = gr.Dataframe(headers=["Similarity", "Training Label", "Past Query"], interactive=False)

    submit_btn.click(
        fn=process_customer_query,
        inputs=query_input,
        outputs=[intent_output, probs_output, response_output, similar_output]
    )

if __name__ == "__main__":
    print("Launching Gradio interface...")
    demo.launch(share=False)
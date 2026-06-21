# Model Card: Customer Intent Classifier

## 1. Model Description

**Overview:** This model is a fine-tuned sequence classifier designed to categorize customer support queries into specific banking intents. It acts as the routing engine for an automated helpdesk system, analyzing natural language inputs to determine the customer's underlying goal. 

**Model Details:**

* **Base Model:** `prajjwal1/bert-tiny` (A compact, 2-layer, 128-hidden-dimension transformer)
* **Model Type:** Text Classification (Sequence Classification)
* **Language:** English


---

## 2. Intended Use

**Primary Use Cases:**
This model was developed primarily for **educational customer-support intent classification**. It demonstrates how lightweight transformer architectures can be leveraged within a B.Tech computer science environment to build responsive, low-latency chatbot prototypes and automated ticket-routing pipelines.

**Out-of-Scope Use Cases:**
This model is a prototype and should not be deployed in a production banking environment without a human-in-the-loop fallback system. It is not designed to handle highly sensitive account actions or authenticate users.

---

## 3. Training Data

**Dataset:** PolyAI/banking77
The model was fine-tuned on a curated subset of the public `banking77` dataset, which consists of online banking queries annotated by customer service experts.

**Data Splits & Volume:**
* **Selected Intent Classes:** 30 specific banking intents (e.g., `activate_my_card`, `lost_or_stolen_card`, `exchange_rate`, `compromised_card`, `passcode_forgotten`).
* **Number of Training Samples:** 1,800
* **Number of Validation Samples:** 450
* **Number of Test Samples:** 450

---

## 4. Limitations & Bias

Machine learning models inherit blind spots from their training data and architectural constraints. Users and reviewers should be aware that this classifier may fail or produce unreliable results under the following conditions:

1. **Ambiguous Queries:** Queries that lack specific context or overlap heavily with multiple categories (e.g., "I need help with my card" could imply it is lost, broken, or not yet activated).
2. **Very Short Queries:** Inputs consisting of only one or two words (e.g., "Help", "Declined") do not provide enough semantic context for the transformer's attention mechanisms to work effectively.
3. **Queries Outside Selected Classes:** The model was trained on a strict subset of 30 classes. If a user asks about an unsupported topic (e.g., "How do I secure an auto loan?"), the model will forcibly misclassify it into one of the 30 known buckets.
4. **Mixed-Intent Queries:** The model uses a softmax output, meaning it assumes exactly *one* intent per query. If a customer says, "I lost my card and also what is the exchange rate for Euros?", the model cannot tag both intents.
5. **Out-of-Domain Customer Messages:** The model's vocabulary and embeddings are highly specialized for fintech/banking. It will perform poorly on general conversational chitchat, heavy slang, or support queries for unrelated industries (like e-commerce or healthcare).

---

## 5. Evaluation Results

The model was evaluated on a held-out test set of 450 strictly unseen queries to ensure generalizability. It significantly outperformed classical machine learning baselines (Logistic Regression, Linear SVM, Random Forest).

**Core Metrics:**
* **Accuracy:** 88.44%
* **Macro F1-Score:** 88.31%
* **Weighted F1-Score:** 88.31%

**Visual Audit:**
 please review the full confusion matrix plotted during the evaluation phase:
> `results/confusion_matrices/intent_transformer_confusion_matrix.png`

---

## 6. Usage Command

You can interact with the trained model directly via the command line. Ensure your virtual environment is active, and run the following prediction script from the root directory:

```bash
python src/predict_intent.py --model_path models/intent_bert_tiny_classifier/ --text "I need help with my card"
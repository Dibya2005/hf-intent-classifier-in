import os
import json
import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import train_test_split

# ==========================================
# Setup Paths
# ==========================================
script_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(script_dir)
SUBSET_DIR = os.path.join(project_root, "data", "intent_subset")

os.makedirs(SUBSET_DIR, exist_ok=True)

# ==========================================
# Step 3.1 & 3.2: Load Dataset and Select 15 Classes
# ==========================================
print("Loading PolyAI/banking77 dataset...")
dataset = load_dataset("PolyAI/banking77")

# Convert Hugging Face dataset to Pandas DataFrames
df_train = dataset['train'].to_pandas()
df_test = dataset['test'].to_pandas()

# Combine train and test so we can do our own custom 70/15/15 splits
df_all = pd.concat([df_train, df_test], ignore_index=True)

# Get the original label names from the Hugging Face dataset features
original_label_names = dataset['train'].features['label'].names
df_all['label_name'] = df_all['label'].apply(lambda x: original_label_names[x])

# We mapped your suggested concepts to actual available banking77 string labels
selected_classes = [
    "activate_my_card", 
    "card_arrival", 
    "card_linking", 
    "lost_or_stolen_card", 
    "pending_transfer", 
    "declined_cash_withdrawal", 
    "wrong_exchange_rate_for_cash_withdrawal", 
    "beneficiary_not_allowed", 
    "top_up_reverted", 
    "supported_cards_and_currencies", 
    "card_not_working", 
    "pending_top_up", 
    "declined_transfer", 
    "reverted_card_payment", 
    "automatic_top_up"
]

print(f"Filtering down to {len(selected_classes)} specific intent classes...")
df_subset = df_all[df_all['label_name'].isin(selected_classes)].copy()

# ==========================================
# Step 3.3: Balance the dataset
# ==========================================
# Find the class with the smallest number of examples
min_count = df_subset['label_name'].value_counts().min()
print(f"Balancing dataset: downsampling all classes to exactly {min_count} samples each...")

# Group by label and randomly sample 'min_count' rows for each
df_balanced = df_subset.groupby('label_name').sample(n=min_count, random_state=42)

# ==========================================
# Step 3.5: Create and Save Label Mapping
# ==========================================
# Now that we have 15 classes, they need new IDs from 0 to 14
label_to_id = {label: i for i, label in enumerate(selected_classes)}
id_to_label = {str(i): label for i, label in enumerate(selected_classes)}

df_balanced['label_id'] = df_balanced['label_name'].map(label_to_id)

map_path = os.path.join(SUBSET_DIR, "label_map.json")
with open(map_path, "w") as f:
    json.dump({
        "id_to_label": id_to_label, 
        "label_to_id": label_to_id
    }, f, indent=4)
print(f"Saved label mapping to: {map_path}")

# ==========================================
# Step 3.4: Create Train/Val/Test Splits
# ==========================================
print("Splitting into Train (70%), Validation (15%), and Test (15%)...")

# First split: Separate out 70% for training, leaving 30% for temp
train_df, temp_df = train_test_split(
    df_balanced, 
    test_size=0.30, 
    stratify=df_balanced['label_id'], 
    random_state=42
)

# Second split: Split the remaining 30% in half to get 15% Val / 15% Test
val_df, test_df = train_test_split(
    temp_df, 
    test_size=0.50, 
    stratify=temp_df['label_id'], 
    random_state=42
)

print(f"Train size: {len(train_df)} | Val size: {len(val_df)} | Test size: {len(test_df)}")

# ==========================================
# Step 3.6: Save CSV Files
# ==========================================
columns_to_save = ['text', 'label_id', 'label_name']

train_df[columns_to_save].to_csv(os.path.join(SUBSET_DIR, "train.csv"), index=False)
val_df[columns_to_save].to_csv(os.path.join(SUBSET_DIR, "val.csv"), index=False)
test_df[columns_to_save].to_csv(os.path.join(SUBSET_DIR, "test.csv"), index=False)

print(f"Successfully saved train.csv, val.csv, and test.csv in {SUBSET_DIR}/")
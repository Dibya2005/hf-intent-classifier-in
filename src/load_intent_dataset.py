import os
import json
import pandas as pd
from sklearn.model_selection import train_test_split

# ==========================================
# CONSTANTS & SETUP
# ==========================================
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
SAVE_DIR = os.path.join(DATA_DIR, "data_to_train")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")

# Full master list (Only used if the CSV relies on integer IDs)
BANKING77_LABELS = [
    'activate_my_card', 'age_limit', 'apple_pay_or_google_pay', 'atm_support',
    'automatic_top_up', 'balance_not_updated_after_bank_transfer',
    'balance_not_updated_after_cheque_or_cash_deposit', 'beneficiary_not_allowed',
    'cancel_transfer', 'card_about_to_expire', 'card_acceptance', 'card_arrival',
    'card_delivery_estimate', 'card_linking', 'card_not_working',
    'card_payment_fee_charged', 'card_payment_not_recognised',
    'card_payment_wrong_exchange_rate', 'card_swallowed', 'cash_withdrawal_charge',
    'cash_withdrawal_not_recognised', 'change_pin', 'compromised_card',
    'contactless_not_working', 'country_support', 'declined_card_payment',
    'declined_cash_withdrawal', 'declined_transfer', 'direct_debit_payment_not_recognised',
    'disposable_card_limits', 'edit_personal_details', 'exchange_charge',
    'exchange_rate', 'exchange_via_app', 'extra_charge_on_statement',
    'failed_transfer', 'fiat_currency_support', 'get_disposable_virtual_card',
    'get_physical_card', 'getting_spare_card', 'getting_virtual_card',
    'lost_or_stolen_card', 'lost_or_stolen_phone', 'order_physical_card',
    'passcode_forgotten', 'pending_card_payment', 'pending_cash_withdrawal',
    'pending_top_up', 'pending_transfer', 'pin_blocked', 'receiving_money',
    'refund_not_showing_up', 'request_refund', 'reverted_card_payment',
    'supported_cards_and_currencies', 'terminate_account',
    'top_up_by_bank_transfer_charge', 'top_up_by_card_charge',
    'top_up_by_cash_or_cheque', 'top_up_failed', 'top_up_limits', 'top_up_reverted',
    'topping_up_by_card', 'transaction_charged_twice', 'transfer_fee_charged',
    'transfer_into_account', 'transfer_not_received_by_recipient',
    'transfer_timing', 'unable_to_verify_identity', 'verify_my_identity',
    'verify_source_of_funds', 'verify_top_up', 'virtual_card_not_working',
    'visa_or_mastercard', 'why_verify_identity', 'wrong_amount_of_cash_received',
    'wrong_exchange_rate_for_cash_withdrawal'
]

SELECTED_30_CLASSES = [
    "activate_my_card", "card_arrival", "card_linking", "lost_or_stolen_card", 
    "pending_transfer", "declined_cash_withdrawal", "wrong_exchange_rate_for_cash_withdrawal", 
    "beneficiary_not_allowed", "top_up_reverted", "supported_cards_and_currencies", 
    "card_not_working", "pending_top_up", "declined_transfer", "reverted_card_payment", 
    "automatic_top_up", "balance_not_updated_after_bank_transfer", "card_payment_fee_charged", 
    "cash_withdrawal_charge", "change_pin", "compromised_card", "contactless_not_working", 
    "country_support", "declined_card_payment", "exchange_rate", "failed_transfer", 
    "fiat_currency_support", "order_physical_card", "passcode_forgotten", "pin_blocked", 
    "request_refund"
]

# ==========================================
# MAIN LOGIC
# ==========================================
def main():
    os.makedirs(SAVE_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    
    train_path = os.path.join(DATA_DIR, "train.csv")
    test_path = os.path.join(DATA_DIR, "test.csv")

    if not os.path.exists(train_path) or not os.path.exists(test_path):
        print(f"ERROR: Cannot find train.csv or test.csv inside {DATA_DIR}")
        return

    print("Loading datasets...")
    df_train = pd.read_csv(train_path)
    df_test = pd.read_csv(test_path)
    df_all = pd.concat([df_train, df_test], ignore_index=True)

    # 1. Smarter column detection
    if 'label_name' not in df_all.columns:
        label_col = 'category' if 'category' in df_all.columns else 'label' if 'label' in df_all.columns else df_all.columns[-1]
        print(f"Translating integer column '{label_col}' into text...")
        df_all['label_name'] = df_all[label_col].apply(lambda x: BANKING77_LABELS[int(x)])

    # 2. Filter for exactly 30 selected classes
    print(f"Filtering dataset down to {len(SELECTED_30_CLASSES)} intent classes...")
    df_subset = df_all[df_all['label_name'].isin(SELECTED_30_CLASSES)].copy()
    
    if len(df_subset) == 0:
        print("ERROR: No matching classes found! Ensure your input CSV has all the original data.")
        return

    # 3. Balance the dataset
    min_count = df_subset['label_name'].value_counts().min()
    print(f"Balancing dataset: exactly {min_count} samples per class...")
    df_balanced = df_subset.groupby('label_name').sample(n=min_count, random_state=42).reset_index(drop=True)

    # 4. Create fresh IDs and save Label Map
    label_to_id = {label: i for i, label in enumerate(SELECTED_30_CLASSES)}
    id_to_label = {str(i): label for i, label in enumerate(SELECTED_30_CLASSES)}
    df_balanced['label_id'] = df_balanced['label_name'].map(label_to_id)

    map_path = os.path.join(SAVE_DIR, "label_map.json")
    with open(map_path, "w") as f:
        json.dump({"id_to_label": id_to_label, "label_to_id": label_to_id}, f, indent=4)

    # 5. Create Train/Test Splits (80/20)
    print("Splitting into Train (80%) and Test (20%)...")
    train_df, test_df = train_test_split(
        df_balanced, 
        test_size=0.20, 
        stratify=df_balanced['label_id'], 
        random_state=42
    )
    print(f"Final Train size: {len(train_df)} | Final Test size: {len(test_df)}")

    # 6. Save final CSV files AND Dataset Summary
    columns_to_save = ['text', 'label_id', 'label_name']
    train_df[columns_to_save].to_csv(os.path.join(SAVE_DIR, "train.csv"), index=False)
    test_df[columns_to_save].to_csv(os.path.join(SAVE_DIR, "test.csv"), index=False)
    print(f"Success! Files saved to: {SAVE_DIR}/")

    # Generate the Step 2.6 Summary Report
    print(f"\nGenerating intent_dataset_summary.csv...")
    summary_data = []
    splits = {'train': train_df, 'test': test_df}

    for split_name, df in splits.items():
        distribution = df['label_name'].value_counts()
        for label_name, count in distribution.items():
            summary_data.append({
                "split": split_name,
                "label_id": label_to_id[label_name],
                "label_name": label_name,
                "sample_count": count
            })

    summary_df = pd.DataFrame(summary_data)
    
    # Sort the dataframe so it looks neat and organized
    summary_df = summary_df.sort_values(by=['split', 'label_id'], ascending=[False, True])
    
    summary_path = os.path.join(RESULTS_DIR, "intent_dataset_summary.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"Success! Summary saved to: {summary_path}")

if __name__ == "__main__":
    main()
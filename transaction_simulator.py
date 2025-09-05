import pandas as pd
import time
import os
from datetime import datetime
import offer_generator_module 

# --- Configuration ---
TRANSACTION_DATA_FILE = 'transaction_data.csv' # Or 'transaction_data.xlsx'
SIMULATION_SPEED_FACTOR = 0.01 # Adjusted for faster testing. Adjust as needed.
                               # 1.0 = real-time, 0.1 = 10x faster, 0.01 = 100x faster

# --- Load the transaction data ---
# This part remains the same, as transaction_simulator needs its own access to this DF
try:
    if TRANSACTION_DATA_FILE.endswith('.csv'):
        transactions_df = pd.read_csv(TRANSACTION_DATA_FILE)
        print(f"[Simulator] Loaded {len(transactions_df)} transactions from {TRANSACTION_DATA_FILE} (CSV)")
    elif TRANSACTION_DATA_FILE.endswith('.xlsx'):
        transactions_df = pd.read_excel(TRANSACTION_DATA_FILE)
        print(f"[Simulator] Loaded {len(transactions_df)} transactions from {TRANSACTION_DATA_FILE} (XLSX)")
    else:
        raise ValueError("Unsupported file format. Please use .csv or .xlsx for transaction data.")
    
except FileNotFoundError:
    print(f"[Simulator] Error: {TRANSACTION_DATA_FILE} not found in {os.getcwd()}")
    exit()
except Exception as e:
    print(f"[Simulator] An error occurred while loading transaction data: {e}")
    exit()

# Ensure 'timestamp' column is datetime objects for calculation
transactions_df['timestamp'] = pd.to_datetime(transactions_df['timestamp'])

# Sort by timestamp to ensure chronological playback
transactions_df = transactions_df.sort_values(by='timestamp').reset_index(drop=True)

print("\n--- Starting Real-time Transaction Simulation ---")
print(f"Simulation speed factor: {SIMULATION_SPEED_FACTOR}x faster than original timestamps.")

last_timestamp = None

for index, transaction in transactions_df.iterrows():
    current_timestamp = transaction['timestamp']
    
    # Calculate time difference from the previous transaction
    if last_timestamp is not None:
        time_diff_seconds = (current_timestamp - last_timestamp).total_seconds()
        
        # Simulate delay based on speed factor
        if time_diff_seconds > 0:
            simulated_delay = time_diff_seconds * SIMULATION_SPEED_FACTOR
            time.sleep(simulated_delay)
    
    # --- PRINTING THE TRANSACTION (Optional, for visibility) ---
    # Convert transaction Series to dict for easier passing and consistent column names
    transaction_dict = transaction.to_dict() 

    # Handle potential column name mismatch for 'merchant_name' explicitly if it's not 'merchant'
    # Ensure 'merchant' is available for the prompt building.
    if 'merchant_name' in transaction_dict and 'merchant' not in transaction_dict:
        transaction_dict['merchant'] = transaction_dict['merchant_name'] # Create 'merchant' key if 'merchant_name' exists

    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Sending Transaction:")
    print(f"  Customer ID: {transaction_dict.get('customer_id', 'N/A')}")
    print(f"  Merchant: {transaction_dict.get('merchant_name', 'N/A')}") # Display original 'merchant_name'
    print(f"  Category: {transaction_dict.get('category', 'N/A')}")
    print(f"  Amount: ${transaction_dict.get('amount', 0.00):.2f}")
    print(f"  Original Timestamp: {transaction_dict.get('timestamp', 'N/A')}")
    
    # --- NEW: Call the AI to generate an offer for this transaction ---
    print("[Simulator] Requesting AI offer generation...")
    generated_prompt = offer_generator_module.build_offer_prompt(
        transaction_dict['customer_id'], # Pass the customer_id
        transaction_dict # Pass the entire transaction dict, including all relevant details
    )
    
    ollama_response = offer_generator_module.call_ollama_api(generated_prompt)
    
    if ollama_response:
        offer_generator_module.parse_and_display_offer(ollama_response)
    else:
        print("  [AI Offer] Failed to generate offer for this transaction.")
    
    # Update last timestamp for the next iteration
    last_timestamp = current_timestamp

print("\n--- Transaction simulation completed ---")
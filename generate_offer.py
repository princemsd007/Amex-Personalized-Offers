import pandas as pd
import requests
import json
import os # To check for file existence and potentially list files

# --- Configuration ---
OLLAMA_API_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "llama3" # Ensure this matches the model you pulled

# --- Load your datasets ---
try:
    # Try reading as CSV first, then Excel if CSV fails 
    try:
        customer_profiles_df = pd.read_csv('customer_profiles.csv')
        print("Loaded customer_profiles.csv")
    except FileNotFoundError:
        customer_profiles_df = pd.read_excel('customer_profiles.xlsx')
        print("Loaded customer_profiles.xlsx")
    
    offer_knowledge_base_df = pd.read_csv('offer_knowledge_base.csv')
    print("Loaded offer_knowledge_base.xlsx")
    
except FileNotFoundError as e:
    print(f"Error loading required dataset: {e}")
    print("Please ensure 'customer_profiles.csv'/.xlsx and 'offer_knowledge_base.xlsx' are in the same directory.")
    print(f"Current working directory: {os.getcwd()}")
    print(f"Files in current directory: {os.listdir()}")
    exit()

# --- Function to build the prompt dynamically ---
def build_offer_prompt(customer_id, transaction_details):
    # Get customer profile
    customer_profile = customer_profiles_df[customer_profiles_df['customer_id'] == customer_id].iloc[0].to_dict()

    # --- Manually select a few relevant offers for initial testing ---
    # In Phase 2, this will be replaced by smart RAG retrieval using embeddings.
    # For now, manually pick some diverse offers from your offer_knowledge_base.xlsx
    # Make sure these are actual offers from your file to ensure plausibility.
    
    # You can quickly inspect your offer_knowledge_base_df here in a Python console
    # or by opening the Excel file to pick relevant 'Offer Title' or 'Description' values.
    
    # Example placeholder offers - REPLACE THESE with actual examples from your file!
    sample_relevant_offers = [
       
        "Offer ID: DIN101: 'Get 10% cashback on your next dining purchase over $50 at participating restaurants.'",
        "Offer ID: MRB202: 'Earn 2X Membership Rewards points on all eligible purchases in the Dining category.'",
        "Offer ID: TRAV50: 'Get a $50 statement credit after spending $300 on eligible travel purchases with select airlines.'", # Included for diversity
        "Offer ID: RETL15: 'Save 15% on online retail purchases at select merchants after spending $75.'" # Included for diversity 
        ]
    
    
    offers_context_str = "\n".join(sample_relevant_offers)

    prompt = f"""
    You are an expert Amex marketing analyst with deep knowledge of Amex card member benefits and current offers. Your goal is to generate one highly personalized and compelling offer for an Amex Card Member based on their profile and immediate transaction context.

    Customer Profile:
    - Customer ID: {customer_profile.get('customer_id', 'N/A')}
    - Membership Tier: {customer_profile.get('membership_tier', 'N/A')}
    - Preferred Spending Habits: {customer_profile.get('preferred_spending_habits', 'N/A')}
    - Past Offer Redemptions: {customer_profile.get('past_offer_redemptions', 'None')}

    Recent Transaction:
    - Merchant: {transaction_details.get('merchant', 'N/A')}
    - Category: {transaction_details.get('category', 'N/A')}
    - Amount: ${transaction_details.get('amount', 0.00):.2f}
    - Timestamp: {transaction_details.get('timestamp', 'N/A')}

    Available Amex Offers (for context - choose one or combine aspects):
    {offers_context_str}

    Please generate ONE highly personalized offer based on the above information. Focus on making it highly relevant to the customer's tier and recent activity. Do NOT create offers that are not based on the 'Available Amex Offers' context provided. If no suitable offer can be generated from the available context, suggest a general benefit relevant to their tier.

    Format your response as a JSON object with the following keys:
    {{
      "offer_title": "string (e.g., 'Your next adventure awaits!')",
      "offer_details": "string (e.g., 'Earn 5X points on airline purchases or get lounge access.')",
      "value_proposition": "string (1-2 sentences explaining why this offer is perfect for THIS customer and transaction)",
      "call_to_action": "string (e.g., 'Click here to activate' or 'Check your Amex app')",
      "category": "string (e.g., 'Travel')"
    }}
    """
    return prompt

# --- Function to call Ollama API ---
def call_ollama_api(prompt):
    data = {
        "model": OLLAMA_MODEL,
        "prompt": prompt,
        "stream": False, # We want the full response at once
        "format": "json" # Ask Ollama to try to format the output as JSON
    }
    headers = {'Content-Type': 'application/json'}

    print(f"\nCalling Ollama with model: {OLLAMA_MODEL}...")
    try:
        response = requests.post(OLLAMA_API_URL, headers=headers, data=json.dumps(data))
        response.raise_for_status() # Raise an HTTPError for bad responses (4xx or 5xx)
        return response.json()
    except requests.exceptions.ConnectionError:
        print(f"Error: Could not connect to Ollama server at {OLLAMA_API_URL}.")
        print("Please ensure Ollama is running (`ollama run llama3` or just `ollama start` in background).")
        return None
    except requests.exceptions.HTTPError as err:
        print(f"HTTP Error: {err}")
        print(f"Response content: {response.text}")
        return None
    except Exception as e:
        print(f"An unexpected error occurred: {e}")
        return None

# --- Function to parse and display the offer ---
def parse_and_display_offer(ollama_response):
    if not ollama_response or 'response' not in ollama_response:
        print("Invalid Ollama response.")
        return

    try:
        # Ollama's 'response' field contains the model's text output
        # It should be a JSON string as per our prompt's request
        offer_json_str = ollama_response['response']
        
        # Sometimes LLMs add extra text like ```json ... ```, so we try to extract the JSON part
        if offer_json_str.strip().startswith("```json"):
            offer_json_str = offer_json_str.strip().strip("```json").strip("```")
        
        offer_data = json.loads(offer_json_str)

        print("\n--- Generated Personalized Offer ---")
        print(f"Title: {offer_data.get('offer_title', 'N/A')}")
        print(f"Details: {offer_data.get('offer_details', 'N/A')}")
        print(f"Value Prop: {offer_data.get('value_proposition', 'N/A')}")
        print(f"Call to Action: {offer_data.get('call_to_action', 'N/A')}")
        print(f"Category: {offer_data.get('category', 'N/A')}")
        print("------------------------------------")

    except json.JSONDecodeError:
        print("\nError: Could not decode JSON from LLM response.")
        print("Raw LLM response text (might not be valid JSON):", ollama_response['response'])
    except Exception as e:
        print(f"An error occurred during parsing/display: {e}")

# --- Main execution ---
if __name__ == "__main__":
    # --- Sample Data for Testing ---
    sample_customer_id = "CM0001" 
    
    # Define a sample transaction. Change this to test different scenarios!
    sample_transaction_details = {
        "merchant": "The Cheesecake Factory",
        "category": "Dining",
        "amount": 75.20,
        "timestamp": "2025-08-02 19:30:00"
    }

    print(f"\n--- Processing for Customer: {sample_customer_id} and Transaction: {sample_transaction_details['merchant']} ---")

    # 1. Build the prompt
    generated_prompt = build_offer_prompt(sample_customer_id, sample_transaction_details)
    
    # Uncomment the line below if you want to see the full prompt sent to the LLM:
    # print("\n--- Generated Prompt (for debugging) ---")
    # print(generated_prompt)
    # print("--------------------------------------")

    # 2. Call Ollama
    response = call_ollama_api(generated_prompt)

    # 3. Parse and display
    if response:
        parse_and_display_offer(response)
    else:
        print("Failed to get a valid response from Ollama.")
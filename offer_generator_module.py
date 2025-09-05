import pandas as pd
import requests
import json
import os
import numpy as np
import google.generativeai as genai
import sys # Added for error exits

# --- Configuration ---
# These are no longer used as we are using Gemini API directly
# OLLAMA_API_URL = "http://localhost:11434/api/generate" 
# OLLAMA_MODEL = "gemma:2b" 
# EMBEDDING_MODEL = "mxbai-embed-large" 

# --- Gemini API Configuration ---
try:
    genai.configure(api_key=os.environ["GEMINI_API_KEY"])
    print("[OfferGenModule] Connected to Gemini API.")
except KeyError:
    print("[OfferGenModule] CRITICAL ERROR: GEMINI_API_KEY environment variable not set.")
    print("Please set the GEMINI_API_KEY environment variable before running. Exiting.")
    sys.exit(1)
except Exception as e:
    print(f"[OfferGenModule] CRITICAL ERROR: Could not configure Gemini API: {e}. Exiting.")
    sys.exit(1)


# --- Load datasets (These will be loaded once when the module is imported) ---
customer_profiles_df = pd.DataFrame() 
try:
    if os.path.exists('customer_profiles.csv'):
        customer_profiles_df = pd.read_csv('customer_profiles.csv')
        print("[OfferGenModule] Loaded customer_profiles.csv")
    elif os.path.exists('customer_profiles.xlsx'):
        customer_profiles_df = pd.read_excel('customer_profiles.xlsx')
        print("[OfferGenModule] Loaded customer_profiles.xlsx")
    else:
        raise FileNotFoundError("customer_profiles.csv or .xlsx not found.")
except Exception as e:
    print(f"[OfferGenModule] Error loading customer profiles: {e}")

offer_knowledge_base_df = pd.DataFrame() 
try:
    if os.path.exists('offer_knowledge_base.csv'):
        offer_knowledge_base_df = pd.read_csv('offer_knowledge_base.csv')
        print("[OfferGenModule] Loaded offer_knowledge_base.csv")
    elif os.path.exists('offer_knowledge_base.xlsx'):
        offer_knowledge_base_df = pd.read_excel('offer_knowledge_base.xlsx')
        print("[OfferGenModule] Loaded offer_knowledge_base.xlsx")
    else:
        raise FileNotFoundError("offer_knowledge_base.csv or .xlsx not found.")
except Exception as e:
    print(f"[OfferGenModule] Error loading offer knowledge base: {e}")

if customer_profiles_df.empty:
    print("[OfferGenModule] CRITICAL: customer_profiles_df is empty or not loaded. Customer profiles will be default.")
if offer_knowledge_base_df.empty:
    print("[OfferGenModule] CRITICAL: offer_knowledge_base_df is empty or not loaded. RAG will fall back to hardcoded offers.")


# --- Scrappy RAG - In-Memory Embedding Storage and Setup ---
offers_data_with_embeddings = [] 

def initialize_scrappy_rag_db():
    global offers_data_with_embeddings 
    if not offer_knowledge_base_df.empty and not offers_data_with_embeddings: # Removed ollama_client check
        print(f"[ScrappyRAG] Initializing in-memory RAG DB with Gemini embeddings...")
        documents_to_embed = []
        original_offer_rows = []

        for index, row in offer_knowledge_base_df.iterrows():
            offer_text = f"Offer ID: {row.get('offer_id', '')}. Name: {row.get('name', '')}. Description: {row.get('description', '')}. Conditions: {row.get('conditions', '')}."
            if not row.get('description'):
                offer_text = f"Offer ID: {row.get('offer_id', '')}. Name: {row.get('name', '')}. Details: This offer is about {row.get('name', 'a general benefit')}."
            
            documents_to_embed.append(offer_text)
            original_offer_rows.append(row.to_dict())

        if documents_to_embed:
            print(f"[ScrappyRAG] Generating embeddings for {len(documents_to_embed)} offers with Gemini...")
            for i, doc in enumerate(documents_to_embed):
                try:
                    response_embedding = genai.embed_content(model="models/embedding-001", content=doc) 
                    embedding = response_embedding['embedding'] 
                    offers_data_with_embeddings.append({
                        'embedding': np.array(embedding), 
                        'original_data': original_offer_rows[i]
                    })
                    if (i + 1) % 10 == 0:
                        print(f"[ScrappyRAG] Generated {i+1}/{len(documents_to_embed)} embeddings.")
                except Exception as e:
                    print(f"[ScrappyRAG] ERROR: Failed to generate embedding for doc {i+1}: {e}. Skipping.")
            print(f"[ScrappyRAG] In-memory RAG DB initialized with {len(offers_data_with_embeddings)} offers.")
        else:
            print("[ScrappyRAG] No documents to embed from offer_knowledge_base_df.")
    else:
        if offers_data_with_embeddings:
            print(f"[ScrappyRAG] In-memory RAG DB already initialized with {len(offers_data_with_embeddings)} offers.")
        else:
            print("[ScrappyRAG] Cannot initialize RAG DB: offer_knowledge_base_df empty.")

# Call this initialization once when the module loads
initialize_scrappy_rag_db()

# --- Utility function for Cosine Similarity (for manual retrieval) ---
def cosine_similarity(vec1, vec2):
    vec1 = np.asarray(vec1)
    vec2 = np.asarray(vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    if norm1 == 0 or norm2 == 0:
        return 0 
    return np.dot(vec1, vec2) / (norm1 * norm2)


# --- Function to build the prompt dynamically (NOW WITH SCRAPPY RAG & GEMINI) ---
def build_offer_prompt(customer_id, transaction_details):
    global offers_data_with_embeddings 

    if customer_profiles_df.empty or offer_knowledge_base_df.empty:
        print("[OfferGenModule] Warning: DataFrames not loaded, cannot build full prompt.")
        offers_context_str = "No offers available."
    
    customer_profile_row = customer_profiles_df[customer_profiles_df['customer_id'] == customer_id]
    customer_details = {}
    if customer_profile_row.empty:
        print(f"[OfferGenModule] Customer ID {customer_id} not found in profiles. Using default profile.")
        customer_details = { 
            'customer_id': customer_id, 'membership_tier': 'Standard', 
            'preferred_spending_habits': 'General', 'past_offer_redemptions': 'None'
        }
        if 'tier' in customer_profile_row.columns:
            customer_details['membership_tier'] = customer_profile_row.iloc[0]['tier']
        if 'spending_profile' in customer_profile_row.columns:
             customer_details['preferred_spending_habits'] = customer_profile_row.iloc[0]['spending_profile']
        if 'recent_travel' in customer_profile_row.columns:
            customer_details['past_offer_redemptions'] = customer_profile_row.iloc[0]['recent_travel']
    else:
        customer_details = customer_profile_row.iloc[0].to_dict() 
        if 'tier' in customer_details and 'membership_tier' not in customer_details:
            customer_details['membership_tier'] = customer_details.pop('tier')
        if 'spending_profile' in customer_details and 'preferred_spending_habits' not in customer_details:
            customer_details['preferred_spending_habits'] = customer_details.pop('spending_profile')
        if 'recent_travel' in customer_details and 'past_offer_redemptions' not in customer_details:
            customer_details['past_offer_redemptions'] = customer_details.pop('recent_travel')


    offers_context_str = "" 

    if not offers_data_with_embeddings: 
        print("[ScrappyRAG] Warning: In-memory RAG DB not initialized/empty. Falling back to hardcoded offers.")
        sample_relevant_offers = [
            "Offer ID: DIN101: 'Get 10% cashback on your next dining purchase over $50 at participating restaurants.'",
            "Offer ID: MRB202: 'Earn 2X Membership Rewards points on all eligible purchases in the Dining category.'",
            "Offer ID: TRAV50: 'Get a $50 statement credit after spending $300 on eligible travel purchases with select airlines.'",
            "Offer ID: RETL15: 'Save 15% on online retail purchases at select merchants after spending $75.'"
        ]
        offers_context_str = "\n".join(sample_relevant_offers)
    else:
        query_text = (
            f"Customer ID: {customer_details.get('customer_id', 'N/A')}, "
            f"Membership: {customer_details.get('membership_tier', 'N/A')}, "
            f"Spending: {customer_details.get('preferred_spending_habits', 'N/A')}. "
            f"Recent Transaction: {transaction_details.get('merchant_name', 'N/A')} "
            f"({transaction_details.get('category', 'N/A')}), Amount: ${transaction_details.get('amount', 0.00):.2f}. "
            f"Looking for highly relevant Amex offers."
        )

        retrieved_offers_text = []
        try:
            print(f"[ScrappyRAG] Generating query embedding for '{query_text[:70]}...'")
            response_embedding = genai.embed_content(model="models/embedding-001", content=query_text)
            query_embedding = np.array(response_embedding['embedding']) 

            similarities = []
            for offer_data_item in offers_data_with_embeddings:
                sim = cosine_similarity(query_embedding, offer_data_item['embedding'])
                similarities.append((sim, offer_data_item['original_data']))
            
            similarities.sort(key=lambda x: x[0], reverse=True)
            
            num_to_retrieve = min(3, len(similarities))
            print(f"[ScrappyRAG] Retrieved top {num_to_retrieve} relevant offers.")
            for i, (sim, metadata) in enumerate(similarities[:num_to_retrieve]):
                retrieved_offers_text.append(
                    f"Offer ID: {metadata.get('offer_id', 'N/A')}. "
                    f"Name: {metadata.get('name', 'N/A')}. "
                    f"Description: {metadata.get('description', 'N/A')}. "
                    f"Conditions: {metadata.get('conditions', 'N/A')} (Similarity: {sim:.2f})."
                )
            offers_context_str = "\n".join(retrieved_offers_text)
        except Exception as e:
            print(f"[ScrappyRAG] Error during query embedding or retrieval from Gemini: {e}. Falling back to hardcoded offers.")
            sample_relevant_offers = [
                "Offer ID: DIN101: 'Get 10% cashback on your next dining purchase over $50 at participating restaurants.'",
                "Offer ID: MRB202: 'Earn 2X Membership Rewards points on all eligible purchases in the Dining category.'",
                "Offer ID: TRAV50: 'Get a $50 statement credit after spending $300 on eligible travel purchases with select airlines.'",
                "Offer ID: RETL15: 'Save 15% on online retail purchases at select merchants after spending $75.'"
            ]
            offers_context_str = "\n".join(sample_relevant_offers)
    
    prompt = f"""
    You are an expert Amex marketing analyst with deep knowledge of Amex card member benefits and current offers. Your goal is to generate one highly personalized and compelling offer for an Amex Card Member based on their profile and immediate transaction context.

    Customer Profile:
    - Customer ID: {customer_details.get('customer_id', 'N/A')}
    - Membership Tier: {customer_details.get('membership_tier', 'N/A')}
    - Preferred Spending Habits: {customer_details.get('preferred_spending_habits', 'N/A')}
    - Past Offer Redemptions: {customer_details.get('past_offer_redemptions', 'None')}

    Recent Transaction:
    - Merchant: {transaction_details.get('merchant_name', 'N/A')}
    - Category: {transaction_details.get('category', 'N/A')}
    - Amount: ${transaction_details.get('amount', 0.00):.2f}
    - Timestamp: {transaction_details.get('timestamp', 'N/A')}

    Available Amex Offers (for context - choose one or combine aspects):
    {offers_context_str}

    Please generate ONE highly personalized offer based on the above information. Focus on matching the transaction category and customer profile. If NO highly relevant offer can be generated from the provided context, state 'No relevant offer found in our current database for this transaction.'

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

# --- Function to call Gemini API for Generation ---
def call_ollama_api(prompt): 
    generation_model = genai.GenerativeModel('models/gemini-1.5-flash-8b-latest') 
    
    try:
        print(f"[OfferGenModule] Attempting to call Gemini API for generation...")
        response = generation_model.generate_content(
            contents=[{"role": "user", "parts": [{"text": prompt}]}],
            generation_config=genai.types.GenerationConfig(response_mime_type="application/json")
        )
        
        if response and response.candidates and response.candidates[0].content and response.candidates[0].content.parts:
            json_response_str = response.text 
            print("[OfferGenModule] Successfully received response from Gemini API.")
            return {"response": json_response_str} 
        else:
            print("[OfferGenModule] Gemini API response empty or unexpected format.")
            return None
    except Exception as e:
        print(f"[OfferGenModule] An error occurred during Gemini API call: {e}")
        if "API key not valid" in str(e) or "quota" in str(e).lower():
            print("[OfferGenModule] Please check your Gemini API key and quota.")
        return None

# --- Function to parse and display the offer ---
def parse_and_display_offer(api_response): 
    if not api_response or 'response' not in api_response:
        print("[OfferGenModule] Invalid API response or missing 'response' field. Cannot parse offer.")
        return None 

    offer_json_str = api_response['response']
    offer_data = {} 

    try:
        if offer_json_str.strip().startswith("```json"):
            offer_json_str = offer_json_str.strip().strip("```json\n").strip("```")
        else:
            json_start = offer_json_str.find('{')
            json_end = offer_json_str.rfind('}')
            if json_start != -1 and json_end != -1 and json_end > json_start:
                offer_json_str = offer_json_str[json_start : json_end+1]
            else:
                raise json.JSONDecodeError("No valid JSON structure found in API response.", offer_json_str, 0)
        
        offer_data = json.loads(offer_json_str)

        title = offer_data.get('offer_title', 'N/A')
        details = offer_data.get('offer_details', 'N/A')
        value_prop = offer_data.get('value_proposition', 'N/A')
        call_to_action = offer_data.get('call_to_action', 'N/A') 
        category = offer_data.get('category', 'N/A')

        if isinstance(title, str): title = title.replace('"', '').strip()
        if isinstance(details, str): details = details.replace('"', '').strip()
        if isinstance(value_prop, str): value_prop = value_prop.replace('"', '').strip()
        if isinstance(call_to_action, str): call_to_action = call_to_action.replace('"', '').strip() 
        if isinstance(category, str): category = category.replace('"', '').strip()

        print("\n--- Generated Personalized Offer ---")
        print(f"Title: {title}")
        print(f"Details: {details}")
        print(f"Value Prop: {value_prop}")
        print(f"Call to Action: {call_to_action}")
        print(f"Category: {category}")
        print("------------------------------------")
        
        return offer_data

    except json.JSONDecodeError as e:
        print(f"[OfferGenModule] Error: Could not decode JSON from API response: {e}")
        print("[OfferGenModule] Raw API response text (might not be valid JSON):", api_response['response'])
        return None
    except Exception as e:
        print(f"[OfferGenModule] An error occurred during parsing/display: {e}")
        return None
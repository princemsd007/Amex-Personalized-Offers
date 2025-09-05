import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import json
import random
import os
from datetime import datetime
from dotenv import load_dotenv
import google.generativeai as genai

# Load environment variables (for API key)
load_dotenv()

# --- 1. Initialize FastAPI Application ---
app = FastAPI(
    title="Amex GenAI Offer Engine Backend",
    description="Backend API to simulate personalized offer generation based on transaction data.",
    version="1.0.0"
)

# --- Configure Google Generative AI ---
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
if not GEMINI_API_KEY:
    print("Warning: GEMINI_API_KEY not found in .env file. LLM calls will fail.")
    # In a production environment, you might want to raise an exception here
    # For this demo, we'll allow it to run but LLM functionality won't work without key.
else:
    genai.configure(api_key=GEMINI_API_KEY)
    print("Gemini API configured successfully.")

# --- 2. Load Simulated Data ---
# IMPORTANT: These paths assume you run the backend from the 'backend' directory
# and the CSVs are in the parent 'amex' directory.
try:
    customers_df = pd.read_csv('../customer_profiles.csv')
    # Convert spending_profile string back to dictionary
    customers_df['spending_profile'] = customers_df['spending_profile'].apply(json.loads)
    
    offers_df = pd.read_csv('../offer_knowledge_base.csv')
    # Convert conditions and parameters strings back to dictionaries
    offers_df['conditions'] = offers_df['conditions'].apply(json.loads)
    offers_df['parameters'] = offers_df['parameters'].apply(json.loads)

    print("Successfully loaded customer profiles and offer knowledge base.")
except FileNotFoundError as e:
    print(f"Error loading data files: {e}. Make sure CSVs are in the parent directory.")
    print("Please ensure 'customer_profiles.csv' and 'offer_knowledge_base.csv' are in the directory above 'backend'.")
    exit(1) # Exit if data cannot be loaded

# --- 3. Define Request Models (what the frontend will send) ---
class TransactionEvent(BaseModel):
    customer_id: str
    category: str
    amount: float
    merchant_name: str = "Generic Merchant" # Added for more realistic prompts
    is_new_merchant: bool = False # Simulated flag for demo
    recent_travel_detected: bool = False # Simulated flag for demo

class OfferResponse(BaseModel):
    customer_id: str
    offer_text: str
    offer_id: str = "N/A"
    generated_timestamp: str = datetime.now().isoformat()
    generated_by_llm: bool = False # Indicate if LLM was actually used

# --- 4. The Core "Smart AI" (Offer Generation Logic) ---
async def generate_personalized_offer_logic(customer_data: dict, transaction_data: TransactionEvent) -> dict:
    """
    Generates a personalized offer using a Generative AI model (Gemini).
    It constructs a prompt based on customer, transaction, and offer knowledge.
    """
    
    # Check if API key is configured before attempting LLM call
    if not GEMINI_API_KEY:
        return {
            "offer_id": "NO_API_KEY",
            "offer_text": "LLM API key not configured. Cannot generate AI offer. Please set GEMINI_API_KEY in your .env file.",
            "generated_by_llm": False
        }

    model = genai.GenerativeModel('gemini-2.0-flash')
    
    # Filter offers based on basic conditions to provide relevant context to the LLM
    eligible_offers_context = []
    for index, offer in offers_df.iterrows():
        conditions = offer['conditions']
        
        meets_conditions = True
        
        # Check tier
        if 'tiers' in conditions and customer_data['tier'] not in conditions['tiers']:
            meets_conditions = False
        
        # Check category
        if 'category' in conditions and conditions['category'] != transaction_data.category:
            meets_conditions = False
        
        # Check minimum amount
        if 'min_amount' in conditions and transaction_data.amount < conditions['min_amount']:
            meets_conditions = False
            
        # Check new merchant flag
        if 'is_new_merchant' in conditions and conditions['is_new_merchant'] != transaction_data.is_new_merchant:
            meets_conditions = False
            
        # Check recent travel flag
        if 'recent_travel_detected' in conditions and conditions['recent_travel_detected'] != transaction_data.recent_travel_detected:
            meets_conditions = False
        
        if meets_conditions:
            # Add relevant offer details to context for LLM
            eligible_offers_context.append({
                "offer_id": offer['offer_id'],
                "name": offer['name'],
                "description": offer['description'],
                "template_segment": offer['template_prompt_segment'],
                "conditions": conditions,
                "parameters": offer['parameters']
            })
    
    # Construct the prompt for the LLM
    # This is crucial for guiding the LLM to generate the desired output
    prompt_parts = [
        f"You are an American Express personalized offer generation AI. Your goal is to create a highly relevant and compelling offer for a Card Member based on their recent activity and profile.",
        f"\nCard Member Profile:",
        f"- ID: {customer_data['customer_id']}",
        f"- Name: {customer_data['name']}",
        f"- Tier: {customer_data['tier']}",
        f"- Location: {customer_data['location']}",
        f"- Recent Travel: {customer_data['recent_travel'] if customer_data['recent_travel'] else 'None'}",
        f"- Spending Habits (Top Categories): {', '.join([k for k, v in customer_data['spending_profile'].items() if v > 0.2])}", # Simplified
        f"\nRecent Transaction Details:",
        f"- Category: {transaction_data.category}",
        f"- Merchant: {transaction_data.merchant_name}",
        f"- Amount: ${transaction_data.amount:.2f}",
        f"- Is New Merchant: {transaction_data.is_new_merchant}",
        f"\nAvailable Amex Offer Knowledge Base (relevant templates and conditions):"
    ]

    if eligible_offers_context:
        for offer_ctx in eligible_offers_context:
            prompt_parts.append(f"\n--- Offer Template: {offer_ctx['name']} ({offer_ctx['offer_id']}) ---")
            prompt_parts.append(f"Description: {offer_ctx['description']}")
            prompt_parts.append(f"Template Segment: '{offer_ctx['template_segment']}'")
            prompt_parts.append(f"Conditions: {json.dumps(offer_ctx['conditions'])}")
            prompt_parts.append(f"Parameters: {json.dumps(offer_ctx['parameters'])}")
    else:
        prompt_parts.append("\nNo specific offer templates directly match the current conditions, but you can still generate a general encouraging message about Amex benefits or exploring new offers.")

    prompt_parts.append("\nInstructions for Offer Generation:")
    prompt_parts.append("1. Select the MOST relevant offer template from the 'Available Amex Offer Knowledge Base' that best fits the Card Member's profile and recent transaction. Prioritize offers with specific conditions met.")
    prompt_parts.append("2. Personalize the 'template_segment' by filling in all placeholders (e.g., {tier}, {merchant_name}, {points}, {credit_amount}, {percentage}, {multiplier}, {min_amount}, {location}, {airport_name}) using the provided Card Member, Transaction, and Offer Parameters.")
    prompt_parts.append("3. If no specific template is highly relevant, generate a general, encouraging message about Amex benefits or exploring new offers.")
    prompt_parts.append("4. The response MUST be a JSON object with the following structure:")
    prompt_parts.append("```json")
    prompt_parts.append("{")
    prompt_parts.append("  \"offer_id\": \"[ID of the selected offer, or 'GENERAL_AMEX_OFFER' if general]\",")
    prompt_parts.append("  \"offer_text\": \"[The generated personalized offer message]\"")
    prompt_parts.append("}")
    prompt_parts.append("```")
    prompt_parts.append("Ensure the 'offer_text' is compelling and sounds like a real Amex communication.")
    prompt_parts.append("Example for a dining offer: {\"offer_id\": \"AMEX_DINING_BONUS\", \"offer_text\": \"Enjoy your meal, Alice! Earn 1000 bonus Membership Rewards points on your next dining purchase with your Gold Card.\"}")


    full_prompt = "\n".join(prompt_parts)
    print("\n--- LLM Prompt ---")
    print(full_prompt)
    print("------------------")

    try:
        # Make the LLM API call
        # Using generateContent for text-only output, with a simple generationConfig
        response = await genai.GenerativeModel('gemini-2.0-flash').generate_content(
            full_prompt,
            generation_config=genai.types.GenerationConfig(
                response_mime_type="application/json" # Request JSON output
            )
        )
        
        # Extract content and attempt to parse JSON
        llm_output_text = response.text
        print("\n--- LLM Raw Response ---")
        print(llm_output_text)
        print("--------------------")

        # LLMs sometimes include markdown formatting, so we need to clean it
        if llm_output_text.startswith("```json"):
            llm_output_text = llm_output_text.replace("```json", "").replace("```", "").strip()
        
        llm_response_json = json.loads(llm_output_text)
        
        return {
            "offer_id": llm_response_json.get("offer_id", "LLM_GENERATED"),
            "offer_text": llm_response_json.get("offer_text", "Could not generate a specific offer."),
            "generated_by_llm": True
        }
    except Exception as e:
        print(f"Error calling LLM or parsing response: {e}")
        return {
            "offer_id": "LLM_ERROR",
            "offer_text": f"Apologies, we encountered an issue generating a personalized offer at this moment. Please check your API key or try again later. Error: {e}",
            "generated_by_llm": False
        }

# --- 5. API Endpoint ---
@app.post("/generate_offer", response_model=OfferResponse)
async def generate_offer(event: TransactionEvent):
    """
    Receives a simulated transaction event and generates a personalized offer using GenAI.
    """
    customer_data = customers_df[customers_df['customer_id'] == event.customer_id].iloc[0].to_dict()
    
    if not customer_data:
        raise HTTPException(status_code=404, detail="Customer not found.")

    # Simulate recent travel detection based on customer profile
    # For a real system, this would be determined by a separate service
    customer_data['recent_travel_detected'] = bool(customer_data.get('recent_travel'))

    offer_result = await generate_personalized_offer_logic(customer_data, event) # Await the async function
    
    return OfferResponse(
        customer_id=event.customer_id,
        offer_text=offer_result['offer_text'],
        offer_id=offer_result['offer_id'],
        generated_by_llm=offer_result['generated_by_llm']
    )

# --- 6. Root Endpoint (for basic check) ---
@app.get("/")
async def read_root():
    return {"message": "Amex GenAI Offer Engine Backend is running!"}


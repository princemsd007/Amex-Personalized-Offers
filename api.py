from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware # NEW: Import CORSMiddleware
from pydantic import BaseModel
import uvicorn
import offer_generator_module # Import your core offer generation logic

# Initialize FastAPI application
app = FastAPI(
    title="Amex Personalized Offer API",
    description="API to generate real-time personalized offers using Generative AI.",
    version="0.1.0",
)

# --- CORS Middleware (NEW BLOCK) ---
# This middleware allows your index.html (opened directly from file system)
# to make requests to your API running on localhost.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Allows all origins for local testing
    allow_credentials=True,
    allow_methods=["*"],  # Allows all methods (GET, POST, etc.)
    allow_headers=["*"],  # Allows all headers
)

# --- Pydantic Models for Request and Response ---
# This defines the structure of the data your API expects as input
class TransactionInput(BaseModel):
    customer_id: str
    merchant_name: str
    category: str
    amount: float
    timestamp: str # We'll treat timestamp as a string for simplicity in input

# This defines the structure of the data your API will return
class OfferOutput(BaseModel):
    title: str
    details: str
    value_prop: str
    call_to_action: str
    category: str

# --- API Endpoint to Generate Offer ---
@app.post("/generate_offer", response_model=OfferOutput)
async def generate_offer_api(transaction_input: TransactionInput):
    """
    Generates a personalized offer based on customer and transaction details.
    """
    print(f"\n[API] Received request for Customer: {transaction_input.customer_id}, Merchant: {transaction_input.merchant_name}")

    # Prepare transaction_details in the format expected by offer_generator_module
    transaction_details = {
        "customer_id": transaction_input.customer_id,
        "merchant_name": transaction_input.merchant_name,
        "category": transaction_input.category,
        "amount": transaction_input.amount,
        "timestamp": transaction_input.timestamp,
    }

    # Step 1: Build the prompt using the offer_generator_module
    generated_prompt = offer_generator_module.build_offer_prompt(
        transaction_input.customer_id, # customer_id is part of transaction_input
        transaction_details
    )

    # Step 2: Call Ollama API via offer_generator_module
    ollama_response = offer_generator_module.call_ollama_api(generated_prompt)

    if ollama_response:
        # Step 3: Parse and validate the offer response.
        # The parse_and_display_offer function already handles robustness and prints.
        # We'll just return the parsed data as it's a Pydantic model.
        parsed_offer_data = offer_generator_module.parse_and_display_offer(ollama_response)
        
        if parsed_offer_data:
            # Ensure parsed_offer_data keys match OfferOutput model
            return OfferOutput(
                title=parsed_offer_data.get('offer_title', 'N/A'),
                details=parsed_offer_data.get('offer_details', 'N/A'),
                value_prop=parsed_offer_data.get('value_proposition', 'N/A'),
                call_to_action=parsed_offer_data.get('call_to_action', 'N/A'),
                category=parsed_offer_data.get('category', 'N/A')
            )
        else:
            raise HTTPException(status_code=500, detail="Failed to parse offer from AI response.")
    else:
        raise HTTPException(status_code=500, detail="AI offer generation failed or timed out.")

# --- Main function to run the API using Uvicorn ---
if __name__ == "__main__":
    print("Starting FastAPI server...")
    uvicorn.run(app, host="0.0.0.0", port=8000)
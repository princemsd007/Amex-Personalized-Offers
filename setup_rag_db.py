import pandas as pd
import chromadb
from ollama import Client
import os
import json
import sys

# --- Configuration ---
OLLAMA_API_URL = "http://localhost:11434/api/generate" # This is the generate endpoint
OLLAMA_BASE_URL = "http://localhost:11434" # Base URL for Ollama client
EMBEDDING_MODEL = "mxbai-embed-large" # Ensure this is correct
OFFER_KNOWLEDGE_BASE_FILE = 'offer_knowledge_base.csv' # Or 'offer_knowledge_base.xlsx'
COLLECTION_NAME = "amex_offers_knowledge_base"

# --- Global Ollama Client ---
ollama_client = None
try:
    # Client() by default connects to http://localhost:11434, which is what we need
    ollama_client = Client(host=OLLAMA_BASE_URL, timeout=60.0) # Set a 60-second timeout for client operations
    print(f"[SetupRAG] Connected to Ollama client for embeddings.") # Removed .host as it causes an error
except Exception as e:
    print(f"[SetupRAG] CRITICAL ERROR: Could not connect to Ollama client: {e}")
    print("[SetupRAG] Please ensure Ollama server is running (`ollama serve` or `ollama run gemma:2b`). Exiting.")
    sys.exit(1) # Exit script with an error code

# --- Load Offer Knowledge Base ---
offer_knowledge_base_df = pd.DataFrame() # Initialize as empty
try:
    if os.path.exists(OFFER_KNOWLEDGE_BASE_FILE.replace('.csv', '.xlsx')): # Check for XLSX first
        offer_knowledge_base_df = pd.read_excel(OFFER_KNOWLEDGE_BASE_FILE.replace('.csv', '.xlsx'))
        print(f"[SetupRAG] Loaded {OFFER_KNOWLEDGE_BASE_FILE.replace('.csv', '.xlsx')}")
    elif os.path.exists(OFFER_KNOWLEDGE_BASE_FILE): # Then check for CSV
        offer_knowledge_base_df = pd.read_csv(OFFER_KNOWLEDGE_BASE_FILE)
        print(f"[SetupRAG] Loaded {OFFER_KNOWLEDGE_BASE_FILE}")
    else:
        raise FileNotFoundError(f"{OFFER_KNOWLEDGE_BASE_FILE} or its .xlsx version not found.")
except Exception as e:
    print(f"[SetupRAG] Error loading offer knowledge base: {e}")
    print("[SetupRAG] Ensure file is in the same directory and is CSV/XLSX. Exiting.")
    sys.exit(1) # Exit script with an error code

if offer_knowledge_base_df.empty:
    print("[SetupRAG] CRITICAL: offer_knowledge_base_df is empty. Cannot set up RAG. Exiting.")
    sys.exit(1) # Exit script with an error code

# --- Create or Get ChromaDB Collection and Populate ---
def setup_chroma_db():
    print(f"[SetupRAG] Setting up ChromaDB collection '{COLLECTION_NAME}'...")
    # Use a persistent client if you want the DB to save to disk. For simple testing, in-memory is fine.
    # client = chromadb.PersistentClient(path="./chroma_db_data") # Uncomment for persistent storage
    client = chromadb.Client() # In-memory client

    try:
        collection = client.get_or_create_collection(name=COLLECTION_NAME)
        
        if collection.count() == 0:
            print(f"[RAG] Collection '{COLLECTION_NAME}' is empty. Adding offers...")
            
            # --- Initialize lists for documents, metadata, and IDs ---
            documents = []
            metadatas = []
            ids = []

            print("[SetupRAG] ***DEBUG MODE: Processing only the first 1 offer due to memory constraints.***")
            for index, row in offer_knowledge_base_df.head(1).iterrows():
                offer_text = f"Offer ID: {row.get('offer_id', '')}. Name: {row.get('name', '')}. Description: {row.get('description', '')}. Conditions: {row.get('conditions', '')}."
                if not row.get('description'):
                    offer_text = f"Offer ID: {row.get('offer_id', '')}. Name: {row.get('name', '')}. Details: This offer is about {row.get('name', 'a general benefit')}."
                
                documents.append(offer_text)
                metadatas.append(row.to_dict())
                ids.append(str(row.get('offer_id', f'offer_{index}')))

            # --- Initialize lists for embeddings and filtered valid data ---
            embeddings_list = []
            valid_documents = []
            valid_metadatas = []
            valid_ids = []
            valid_embeddings = []

            if ollama_client:
                print(f"[SetupRAG] Generating embeddings for {len(documents)} offers with '{EMBEDDING_MODEL}'...")
                for i, doc in enumerate(documents):
                    print(f"[SetupRAG] Processing doc {i+1}/{len(documents)}: '{doc[:50]}...'")
                    try:
                        response = ollama_client.embeddings(model=EMBEDDING_MODEL, prompt=doc)
                        embeddings_list.append(response['embedding'])
                        print(f"[SetupRAG] Generated embedding for doc {i+1}.")
                        if (i + 1) % 10 == 0:
                            print(f"[SetupRAG] Generated {i+1}/{len(documents)} embeddings.")
                    except Exception as e:
                        print(f"[SetupRAG] ERROR: Failed to generate embedding for doc {i+1}: {e}. Skipping.")
                        embeddings_list.append(None)
                
                # Filter out documents where embedding generation failed
                valid_indices = [i for i, emb in enumerate(embeddings_list) if emb is not None]
                valid_documents = [documents[i] for i in valid_indices]
                valid_metadatas = [metadatas[i] for i in valid_indices]
                valid_ids = [ids[i] for i in valid_indices]
                valid_embeddings = [emb for emb in embeddings_list if emb is not None]

                if valid_embeddings:
                    print(f"[SetupRAG] Attempting to add {len(valid_embeddings)} offers to ChromaDB...") # Existing debug print
                    try: # <--- Start of the new try block
                        collection.add(
                            documents=valid_documents,
                            metadatas=valid_metadatas,
                            embeddings=valid_embeddings,
                            ids=valid_ids
                        )
                        print(f"[SetupRAG] Successfully added {len(valid_embeddings)} offers to ChromaDB collection '{COLLECTION_NAME}'.")
                        print(f"[SetupRAG] Verifying collection count: {collection.count()} items.")
                    except Exception as e:
                        print(f"[SetupRAG] CRITICAL ERROR: Failed to add to ChromaDB collection: {e}") # Specific error for add
                        print(f"[SetupRAG] Debugging Add Data - Docs: {len(valid_documents)}, Metas: {len(valid_metadatas)}, Embs: {len(valid_embeddings)}, IDs: {len(valid_ids)}") # Print lengths
                        print(f"[SetupRAG] Sample Doc: {valid_documents[0][:50]}...") # Print a sample doc
                        print(f"[SetupRAG] Sample ID: {valid_ids[0]}") # Print a sample ID
                        # If you want to check the type of metadata, you can print: type(valid_metadatas[0])
                        return None # Indicate failure to add
                else:
                    print("[SetupRAG] No valid embeddings generated to add to ChromaDB. Check errors above.")
            else:
                print("[SetupRAG] Ollama client not available. Cannot generate embeddings. RAG will not function.")
        else: # Collection is not empty, skip adding
            print(f"[SetupRAG] Collection '{COLLECTION_NAME}' already exists with {collection.count()} items. Skipping add.")
        
        return collection

    except Exception as e:
        print(f"[SetupRAG] CRITICAL ERROR: Error setting up ChromaDB or adding data: {e}")
        return None

if __name__ == "__main__":
    offer_vector_db_collection = setup_chroma_db()
    if offer_vector_db_collection:
        print("\n[SetupRAG] ChromaDB RAG setup complete for this session.")
        print(f"[SetupRAG] Collection contains {offer_vector_db_collection.count()} offers.")
    else:
        print("\n[SetupRAG] ChromaDB RAG setup failed.")
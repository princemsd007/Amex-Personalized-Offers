from ollama import Client

EMBEDDING_MODEL = "mxbai-embed-large"
TEST_TEXT = "This is a test sentence for embedding."

try:
    # Initialize Ollama client
    client = Client() # Connects to http://localhost:11434 by default

    print(f"Attempting to generate embedding for '{TEST_TEXT}' using '{EMBEDDING_MODEL}'...")

    # Generate embedding
    response = client.embeddings(model=EMBEDDING_MODEL, prompt=TEST_TEXT)

    if 'embedding' in response:
        print("Embedding generated successfully!")
        print(f"Embedding length: {len(response['embedding'])}")
        print(f"First 5 dimensions: {response['embedding'][:5]}")
    else:
        print("Embedding generation failed. 'embedding' key not found in response.")
        print(f"Full response: {response}")

except Exception as e:
    print(f"An error occurred during embedding generation: {e}")
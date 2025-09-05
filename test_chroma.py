import chromadb

COLLECTION_NAME = "amex_offers_knowledge_base"

try:
    client = chromadb.Client() # Connects to the in-memory client
    collection = client.get_or_create_collection(name=COLLECTION_NAME)

    print(f"Checking ChromaDB collection '{COLLECTION_NAME}'...")
    count = collection.count()
    print(f"Collection contains {count} items.")

    if count > 0:
        # Optionally, retrieve a sample to confirm data presence
        results = collection.peek(limit=1) # Get first item
        print(f"Sample item from collection: ID={results['ids'][0]}, Document={results['documents'][0][:50]}...")
    else:
        print("Collection is empty. Offers were not added successfully.")

except Exception as e:
    print(f"An error occurred while checking ChromaDB: {e}")
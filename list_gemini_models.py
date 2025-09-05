import google.generativeai as genai
import os
import sys

try:
    genai.configure(api_key=os.environ["GEMINI_API_KEY"])
    print("Connected to Gemini API.")
except KeyError:
    print("CRITICAL ERROR: GEMINI_API_KEY environment variable not set.")
    sys.exit(1)
except Exception as e:
    print(f"CRITICAL ERROR: Could not configure Gemini API: {e}. Exiting.")
    sys.exit(1)

print("\n--- Available Gemini Models for Content Generation (generateContent) ---")
for m in genai.list_models():
    # Check if 'generateContent' is in the list of supported generation methods
    if "generateContent" in m.supported_generation_methods: # Corrected attribute
        print(f"Name: {m.name}")
        print(f"  Description: {m.description}")
        print(f"  Supported Methods: {m.supported_generation_methods}") # Corrected attribute
        print(f"  Input Token Limit: {m.input_token_limit}")
        print(f"  Output Token Limit: {m.output_token_limit}")
        print(f"  Version: {m.version}")
        print("-" * 20)

print("\n--- Available Gemini Models for Embeddings (embedContent) ---")
for m in genai.list_models():
    # Check if 'embedContent' is in the list of supported input methods
    if "embedContent" in m.supported_input_methods: # Corrected attribute
        print(f"Name: {m.name}")
        print(f"  Description: {m.description}")
        print(f"  Supported Methods: {m.supported_input_methods}") # Corrected attribute
        print("-" * 20)
import os
from dotenv import load_dotenv
import google.genai as genai

# Load your API key from .env
load_dotenv()
api_key = os.getenv("GEMINI_API_KEY")

# Create a client
client = genai.Client(api_key=api_key)

# List available models
models = client.models.list()

for model in models:
    print("Model name:", model.name)
    print("Supported actions:", model.supported_actions)  # ✅ correct attribute
    print("-" * 40)

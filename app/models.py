# app/models.py
import torch
from transformers import AutoModelForCausalLM, AutoProcessor
from langchain_zunno import ZunnoLLMEmbeddings # <-- Import Zunno

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def load_ai_models():
    """Loads and returns all necessary AI models."""
    print("Loading AI models...")
    
    # Load Vision Model (Florence-2) - This remains the same
    image_model, image_processor = None, None
    if DEVICE == "cuda":
        model_id = 'microsoft/Florence-2-base'
        print(f"⏳ Loading vision model {model_id}...")
        image_model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True, torch_dtype=torch.bfloat16).to(DEVICE)
        image_processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        print("✅ Vision model loaded.")
    else:
        print("⚠️ No GPU detected. Image processing will be skipped.")

    # Load Text Embedding Model (Now using Zunno)
    print("⏳ Initializing Zunno embeddings model...")
    # This uses the model_name from your Zunno documentation
    embedding_model = ZunnoLLMEmbeddings(model_name="mistral:latest")
    print("✅ Zunno embeddings model initialized.")
    
    return image_model, image_processor, embedding_model
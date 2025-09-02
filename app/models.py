import torch
from transformers import AutoModelForCausalLM, AutoProcessor
from sentence_transformers import SentenceTransformer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

def load_ai_models():
    """Loads and returns all necessary AI models."""
    print("Loading AI models...")
    
    # Load Vision Model (Florence-2)
    image_model, image_processor = None, None
    if DEVICE == "cuda":
        model_id = 'microsoft/Florence-2-base'
        print(f"⏳ Loading vision model {model_id}...")
        image_model = AutoModelForCausalLM.from_pretrained(model_id, trust_remote_code=True, torch_dtype=torch.bfloat16).to(DEVICE)
        image_processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
        print("✅ Vision model loaded.")
    else:
        print("⚠️ No GPU detected. Image processing will be skipped.")

    # Load Text Embedding Model
    print("⏳ Loading text embedding model 'all-MiniLM-L6-v2'...")
    embedding_model = SentenceTransformer('all-MiniLM-L6-v2', device=DEVICE)
    print("✅ Text embedding model loaded.")
    
    return image_model, image_processor, embedding_model

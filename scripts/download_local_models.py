# ml-service/scripts/download_local_models.py

from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
from pathlib import Path
import torch

def download_models():
    """Download and cache all required models locally"""
    
    print("=" * 60)
    print("📥 DOWNLOADING LOCAL MODELS")
    print("=" * 60 + "\n")
    
    models_dir = Path(__file__).parent.parent / 'local_models'
    models_dir.mkdir(exist_ok=True)
    
    # 1. Download Embedding Model (Required - 22MB)
    print("1️⃣  Downloading Embedding Model (all-MiniLM-L6-v2)...")
    embedding_model = SentenceTransformer('all-MiniLM-L6-v2')
    embedding_model.save(str(models_dir / 'embedding_model'))
    print("✅ Embedding model cached\n")
    
    # 2. Download Text Generation Model
    print("2️⃣  Downloading Text Generation Model...")
    
    # Check available RAM
    import psutil
    available_ram_gb = psutil.virtual_memory().available / (1024**3)
    print(f"💾 Available RAM: {available_ram_gb:.1f} GB\n")
    
    if available_ram_gb < 4:
        model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
        print("📦 Using TinyLlama (lightweight, 637MB)")
    elif available_ram_gb < 8:
        model_name = "microsoft/phi-2"
        print("📦 Using Phi-2 (medium, 2.7GB)")
    else:
        model_name = "mistralai/Mistral-7B-Instruct-v0.1"
        print("📦 Using Mistral-7B (powerful, 4GB)")
    
    print(f"🔄 Downloading {model_name}...")
    
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
            low_cpu_mem_usage=True
        )
        
        # Save locally
        tokenizer.save_pretrained(str(models_dir / 'text_generation'))
        model.save_pretrained(str(models_dir / 'text_generation'))
        
        print("✅ Text generation model cached\n")
        
    except Exception as e:
        print(f"⚠️  Error downloading {model_name}: {e}")
        print("Falling back to smaller model...\n")
        
        # Fallback to TinyLlama
        model_name = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForCausalLM.from_pretrained(model_name)
        
        tokenizer.save_pretrained(str(models_dir / 'text_generation'))
        model.save_pretrained(str(models_dir / 'text_generation'))
        print("✅ Fallback model cached\n")
    
    print("=" * 60)
    print("✅ ALL MODELS DOWNLOADED SUCCESSFULLY!")
    print("=" * 60)
    print(f"\n📁 Models saved to: {models_dir}")
    print(f"💾 Total size: ~{sum(f.stat().st_size for f in models_dir.rglob('*') if f.is_file()) / (1024**3):.1f} GB")

if __name__ == "__main__":
    download_models()
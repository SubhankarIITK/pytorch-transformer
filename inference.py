import torch
from utils.tokenizer import SimpleTokenizer
from models.transformer import TransformerModel
from utils.config import config
from generate.generate import generate

def load_model_and_generate(model_path="transformer_model.pt", data_path="data/input.txt", prompt="The", length=200, temperature=1.0):
    """Load trained model and generate text"""
    
    # Load dataset for tokenizer
    try:
        with open(data_path, "r", encoding="utf-8") as f:
            text = f.read()
    except FileNotFoundError:
        print(f"Error: {data_path} not found")
        return
    
    # Initialize tokenizer
    tokenizer = SimpleTokenizer(text)
    config.vocab_size = tokenizer.vocab_size
    
    # Initialize model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = TransformerModel(
        vocab_size=config.vocab_size,
        d_model=config.d_model,
        n_heads=config.n_heads,
        n_layers=config.n_layers,
        d_ff=config.d_ff,
        block_size=config.seq_length
    ).to(device)
    
    # Load checkpoint
    try:
        model.load_state_dict(torch.load(model_path, map_location=device))
        print(f"✓ Model loaded from {model_path}")
    except FileNotFoundError:
        print(f"Error: {model_path} not found. Train the model first with: python main.py")
        return
    
    # Generate text
    print(f"\nGenerating {length} characters from prompt: '{prompt}'")
    print("-" * 60)
    output = generate(model, tokenizer, prompt, length=length)
    print(output)
    print("-" * 60)
    return output

if __name__ == "__main__":
    import sys
    
    # Parse command line arguments
    prompt = sys.argv[1] if len(sys.argv) > 1 else "The"
    length = int(sys.argv[2]) if len(sys.argv) > 2 else 300
    
    print("=" * 60)
    print("Transformer Text Generation")
    print("=" * 60)
    load_model_and_generate(prompt=prompt, length=length)

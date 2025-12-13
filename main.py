import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from utils.config import config
from utils.tokenizer import SimpleTokenizer
from models.transformer import TransformerModel
from training.dataset import TextDataset
from training.trainer import train
from generate.generate import generate

def main():
    print("PyTorch Transformer Project Setup Complete!")
    print("CUDA Available:", torch.cuda.is_available())
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}\n")
    
    # Load dataset
    try:
        with open("data/input.txt", "r", encoding="utf-8") as f:
            text = f.read()
        print(f"Dataset loaded: {len(text)} characters")
    except FileNotFoundError:
        print("Error: data/input.txt not found. Please download your dataset first.")
        return
    
    # Initialize tokenizer
    tokenizer = SimpleTokenizer(text)
    config.vocab_size = tokenizer.vocab_size
    print(f"Vocabulary size: {tokenizer.vocab_size}\n")
    
    # Encode dataset
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    
    # Create dataset and dataloader
    dataset = TextDataset(data, config.seq_length)
    dataloader = DataLoader(dataset, batch_size=config.batch_size, shuffle=True)
    
    # Initialize model
    model = TransformerModel(
        vocab_size=config.vocab_size,
        d_model=config.d_model,
        n_heads=config.n_heads,
        n_layers=config.n_layers,
        d_ff=config.d_ff,
        block_size=config.seq_length
    ).to(device)
    
    print(f"Model initialized:")
    print(f"  - d_model: {config.d_model}")
    print(f"  - n_heads: {config.n_heads}")
    print(f"  - n_layers: {config.n_layers}")
    print(f"  - d_ff: {config.d_ff}\n")
    
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")
    print(f"Device: {device}")
    print(f"Estimated training time: ~2-4 hours on CPU\n")
    
    # Training loop
    print("Starting training...")
    train(model, dataloader, config, device)
    
    # Save model
    torch.save(model.state_dict(), "transformer_model.pt")
    print("\nModel saved to transformer_model.pt")
    
    # Test generation
    print("\nTesting text generation...")
    prompt = "The"
    generated_text = generate(model, tokenizer, prompt, length=100)
    print(f"Prompt: {prompt}")
    print(f"Generated: {generated_text}")

if __name__ == "__main__":
    main()

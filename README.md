# Transformer From Scratch in PyTorch

A minimal, production-ready implementation of a Transformer model for text generation, built entirely from scratch using PyTorch.

## Project Structure

```
pytorch-transformer/
├── data/              # Dataset directory
├── models/            # Transformer architecture
│   ├── attention.py   # Multi-head self-attention
│   ├── layers.py      # Transformer blocks
│   └── transformer.py # Complete model
├── training/          # Training utilities
│   ├── dataset.py     # Text dataset class
│   └── trainer.py     # Training loop
├── utils/             # Helper utilities
│   ├── config.py      # Hyperparameter configuration
│   └── tokenizer.py   # Character-level tokenizer
├── generate/          # Text generation
│   └── generate.py    # Generation function
├── main.py            # Main training script
└── requirements.txt   # Dependencies
```

## Installation

1. Clone the repository:
```bash
git clone https://github.com/SubhankarIITK/pytorch-transformer.git
cd pytorch-transformer
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Prepare Dataset

Place your text dataset in `data/input.txt`. The model uses character-level tokenization.

### Train Model

```bash
python main.py
```

The script will:
- Load and tokenize your dataset
- Initialize the Transformer model
- Train for the specified number of iterations
- Save the model to `transformer_model.pt`
- Generate sample text

### Custom Training

Edit `utils/config.py` to adjust hyperparameters:
```python
class Config:
    d_model = 256        # Model embedding dimension
    n_heads = 8          # Number of attention heads
    n_layers = 6         # Number of transformer layers
    d_ff = 1024          # Feed-forward hidden dimension
    batch_size = 64      # Training batch size
    seq_length = 128     # Sequence length
    learning_rate = 3e-4 # Learning rate
    max_iters = 5000     # Training iterations
```

### Generate Text

```python
from utils.tokenizer import SimpleTokenizer
from models.transformer import TransformerModel
from generate.generate import generate
import torch

# Load tokenizer and model
tokenizer = SimpleTokenizer(text)
model = TransformerModel(...)
model.load_state_dict(torch.load("transformer_model.pt"))

# Generate text
output = generate(model, tokenizer, "The", length=200)
print(output)
```

## Architecture

### Multi-Head Self-Attention
- Splits input into multiple heads
- Computes scaled dot-product attention
- Concatenates and projects outputs

### Transformer Block
- Self-attention layer with residual connection
- Feed-forward network with residual connection
- Layer normalization before each sub-layer

### Position Encoding
- Learnable position embeddings
- Combined with token embeddings

## Key Features

- ✅ Character-level tokenization
- ✅ Multi-head self-attention
- ✅ Residual connections
- ✅ Layer normalization
- ✅ Text generation with sampling
- ✅ GPU support (CUDA)
- ✅ Easy hyperparameter tuning

## Model Size

Default configuration: **~12M parameters**

Adjust `config.py` to scale up or down based on your compute.

## Training Tips

1. **Dataset**: Use at least 1MB of text for meaningful results
2. **Learning Rate**: Start at 3e-4, adjust if loss doesn't decrease
3. **Batch Size**: Increase for more stability, decrease if OOM
4. **Sequence Length**: Longer sequences = better context but slower training
5. **GPUs**: Use CUDA for 10-50x speedup

## References

- [Attention is All You Need](https://arxiv.org/abs/1706.03762)
- [Language Models are Unsupervised Multitask Learners (GPT-2)](https://d4mucfpksywv.cloudfront.net/better-language-models/language_models_are_unsupervised_multitask_learners.pdf)

## License

MIT

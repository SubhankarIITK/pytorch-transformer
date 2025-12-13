class Config:
    # Model dimensions (optimized for CPU)
    d_model = 128
    n_heads = 4
    n_layers = 3
    d_ff = 512

    # Training (CPU-friendly)
    batch_size = 16
    seq_length = 64
    learning_rate = 3e-4
    max_iters = 10000  # Increased for better quality

    # Tokenizer
    vocab_size = None  # To be set later

config = Config()

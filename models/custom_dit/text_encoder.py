"""
Simple Transformer-based Text Encoder
Built from scratch for text-to-video generation

Architecture:
- Word embedding layer
- Learned positional embeddings
- 2-layer Transformer encoder
- 256-dimensional output embeddings
"""

import torch
import torch.nn as nn


class SimpleTextEncoder(nn.Module):
    """
    Simple transformer-based text encoder for text-to-video generation

    Args:
        vocab_size: Size of vocabulary
        embed_dim: Embedding dimension (256 by default)
        max_length: Maximum sequence length (32 by default)

    Input:
        tokens: (B, L) - tokenized text

    Output:
        (B, L, D) - text embeddings for cross-attention
    """

    def __init__(self, vocab_size, embed_dim=256, max_length=32):
        super().__init__()

        # Token embedding (with padding index = 0)
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)

        # Learned positional embedding
        self.pos_embedding = nn.Parameter(torch.randn(1, max_length, embed_dim) * 0.02)

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=4,
            dim_feedforward=embed_dim * 2,
            batch_first=True,
            norm_first=True  # Pre-LN for better training stability
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=2)

    def forward(self, tokens):
        """
        Encode tokenized text to embeddings

        Args:
            tokens: (B, L) - token indices

        Returns:
            (B, L, D) - contextualized embeddings
        """
        # Get embeddings
        x = self.embedding(tokens)

        # Add positional embedding
        x = x + self.pos_embedding[:, :tokens.size(1), :]

        # Create padding mask (True = ignore)
        padding_mask = (tokens == 0)

        # Process through transformer
        x = self.transformer(x, src_key_padding_mask=padding_mask)

        return x

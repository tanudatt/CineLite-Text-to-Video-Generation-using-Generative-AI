"""
Simple Word-Level Tokenizer
Built from scratch for text-to-video generation

Features:
- Word-level tokenization (space-separated)
- 5,000 word vocabulary (configurable)
- Special tokens: <PAD> (0), <UNK> (1)
- Vocabulary built from training captions
"""

import torch
from collections import Counter


class SimpleTokenizer:
    """
    Simple word-level tokenizer for text encoding

    Args:
        max_vocab_size: Maximum vocabulary size (default: 5000)
        word_to_idx: Pre-built vocabulary (for loading from checkpoint)

    Example:
        # Build vocabulary from captions
        tokenizer = SimpleTokenizer(max_vocab_size=5000)
        tokenizer.build_vocab(all_captions)

        # Encode text
        tokens = tokenizer.encode("a man is walking", max_length=32)

        # Decode tokens
        text = tokenizer.decode(tokens)

        # Load from checkpoint
        tokenizer = SimpleTokenizer(word_to_idx=checkpoint['tokenizer_vocab'])
    """

    def __init__(self, max_vocab_size=5000, word_to_idx=None):
        if word_to_idx:
            # Load from saved vocabulary
            self.word_to_idx = word_to_idx
            self.idx_to_word = {v: k for k, v in word_to_idx.items()}
            self.vocab_size = len(word_to_idx)
        else:
            # Initialize with special tokens
            self.word_to_idx = {'<PAD>': 0, '<UNK>': 1}
            self.idx_to_word = {0: '<PAD>', 1: '<UNK>'}
            self.vocab_size = 2
            self.max_vocab_size = max_vocab_size

    def build_vocab(self, texts):
        """
        Build vocabulary from list of texts

        Args:
            texts: List of caption strings
        """
        # Count word frequencies
        word_counts = Counter()
        for text in texts:
            words = self._tokenize(text)
            word_counts.update(words)

        # Add most common words to vocabulary
        for word, count in word_counts.most_common(self.max_vocab_size - 2):
            self.word_to_idx[word] = self.vocab_size
            self.idx_to_word[self.vocab_size] = word
            self.vocab_size += 1

        print(f"Vocabulary built: {self.vocab_size} words")
        print(f"Most common words: {list(word_counts.most_common(10))}")

    def _tokenize(self, text):
        """Simple tokenization: lowercase, remove punctuation, split"""
        text = text.lower()
        # Remove common punctuation
        for char in [',', '.', '!', '?', '"', "'", ':', ';', '(', ')']:
            text = text.replace(char, ' ')
        return text.split()

    def encode(self, text, max_length=32):
        """
        Encode text to token indices

        Args:
            text: Input string
            max_length: Maximum sequence length (pad/truncate)

        Returns:
            torch.Tensor of shape (max_length,)
        """
        words = self._tokenize(text)[:max_length]

        # Convert to indices (use <UNK>=1 for unknown words)
        tokens = [self.word_to_idx.get(word, 1) for word in words]

        # Pad to max_length
        tokens += [0] * (max_length - len(tokens))

        return torch.tensor(tokens, dtype=torch.long)

    def decode(self, tokens):
        """
        Decode token indices back to text

        Args:
            tokens: Tensor or list of token indices

        Returns:
            Decoded string
        """
        if isinstance(tokens, torch.Tensor):
            tokens = tokens.tolist()

        words = []
        for idx in tokens:
            if isinstance(idx, torch.Tensor):
                idx = idx.item()
            word = self.idx_to_word.get(idx, '<UNK>')
            if word != '<PAD>':
                words.append(word)

        return ' '.join(words)

    def __len__(self):
        return self.vocab_size

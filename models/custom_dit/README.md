# Model 4: Custom DiT - Text-to-Video Generation from Scratch

This directory contains the model architecture implementations for a fully custom text-to-video generation system built entirely from scratch.

## Architecture Overview

```
Text Prompt → [Tokenizer] → [TextEncoder] → Text Embeddings
                                                   ↓
Noise → [DiT Blocks x12] ← Timestep ← [SinusoidalEmb]
              ↓
    Denoised Latent
              ↓
      [VAE Decoder]
              ↓
    Generated Video
```

## Files

| File | Description | Parameters |
|------|-------------|------------|
| `vae.py` | Video VAE (Encoder + Decoder) | ~198M |
| `dit.py` | Diffusion Transformer | ~50M |
| `text_encoder.py` | Transformer text encoder | ~2M |
| `tokenizer.py` | Word-level tokenizer | - |
| `diffusion.py` | Cosine noise schedule | - |

## Key Components

### Video VAE (`vae.py`)
- **Input:** RGB video (B, 3, 16, 256, 256)
- **Latent:** (B, 8, 16, 32, 32)
- **Compression:** 128x spatial
- **Architecture:** 3D ResBlocks with GroupNorm

### Diffusion Transformer (`dit.py`)
- **Hidden Size:** 384
- **Layers:** 12
- **Heads:** 6
- **Patch Size:** 2x2
- **Conditioning:** Cross-attention + AdaLN

### Text Encoder (`text_encoder.py`)
- **Embedding Dim:** 256
- **Layers:** 2
- **Vocabulary:** 5,000 words

## Usage

```python
from models.custom_dit import (
    VideoVAE, TextConditionalVideoDiT,
    SimpleTextEncoder, SimpleTokenizer, DiffusionSchedule
)

# Initialize
vae = VideoVAE(config)
dit = TextConditionalVideoDiT(config)
text_encoder = SimpleTextEncoder(vocab_size=5000, embed_dim=256)
tokenizer = SimpleTokenizer(max_vocab_size=5000)
diffusion = DiffusionSchedule(num_timesteps=1000, device="cuda")

# Training
latent = vae.encode(video)
tokens = tokenizer.encode(caption)
text_emb = text_encoder(tokens)
noisy = diffusion.add_noise(latent, t, noise)
pred_noise = dit(noisy, t, text_emb)
loss = F.mse_loss(pred_noise, noise)

# Generation
video = generate_video_from_text(prompt, dit, text_encoder, vae, diffusion, tokenizer)
```

## Checkpoints

Model weights are stored separately (not in Git):
- `vae_best.pt` - Video VAE (PSNR: 23.91 dB)
- `dit_text_epoch_90.pt` - DiT (Loss: 0.0523)

## References

- Peebles & Xie (2023). *Scalable Diffusion Models with Transformers*
- Ho et al. (2020). *Denoising Diffusion Probabilistic Models*

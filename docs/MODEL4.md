# Model 4: Custom Text-to-Video Generation from Scratch

## Overview

Model 4 is a **fully custom text-to-video generation system built entirely from scratch**. Unlike other models in this project that leverage pre-trained components, this implementation trains every component from the ground up, demonstrating a complete understanding of the text-to-video generation pipeline.

The model uses a **Diffusion Transformer (DiT)** architecture, the same architectural family used by state-of-the-art models like OpenAI's Sora.

## Key Specifications

| Specification | Details |
|---------------|---------|
| **Architecture** | Diffusion Transformer (DiT) with Cross-Attention |
| **Dataset** | MSR-VTT (10,000 videos, 200K captions) |
| **Training Hardware** | 8x NVIDIA H200 SXM (1128 GB VRAM) |
| **Training Time** | ~6.5 hours total (Phase 1: 1hr, Phase 2: 5.5hr) |
| **Output Resolution** | 256 x 256 pixels |
| **Frame Count** | 16 frames per video |
| **Final Loss** | 0.0523 (90 epochs) |

## Architecture

### Components Built from Scratch

1. **Video VAE (Variational Autoencoder)**
   - 3D Encoder-Decoder with ResBlock3D
   - 128x spatial compression (256x256 → 32x32)
   - 8 latent channels
   - ~198M parameters
   - PSNR: 23.91 dB, SSIM: 0.75

2. **Text Encoder**
   - Transformer-based architecture
   - Word-level tokenizer (5,000 vocabulary)
   - 256-dimensional embeddings
   - 2-layer transformer encoder

3. **Diffusion Transformer (DiT)**
   - 384 hidden dimensions
   - 12 transformer layers
   - 6 attention heads
   - Patch size: 2x2
   - Cross-attention for text conditioning
   - AdaLN (Adaptive Layer Normalization) for timestep conditioning
   - ~50M parameters

### Model Architecture Diagram

```
Text Prompt → [SimpleTokenizer] → [TextEncoder] → Text Embeddings
                                                        ↓
Noise → [DiT Blocks x12] ← Timestep Embedding ← [Sinusoidal Embedding]
              ↓
    Denoised Latent
              ↓
      [VAE Decoder]
              ↓
    Generated Video (16 frames, 256x256)
```

### DiT Block Structure

```
Input
  ↓
[LayerNorm + AdaLN] → [Self-Attention] → Residual Add
  ↓
[LayerNorm + AdaLN] → [Cross-Attention to Text] → Residual Add
  ↓
[LayerNorm + AdaLN] → [MLP (GELU)] → Residual Add
  ↓
Output
```

## Training Pipeline

### Phase 0: Data Preprocessing (~3 hours)
- Download 10,000 videos from MSR-VTT via GCP
- Resize to 256x256, 8 FPS
- Extract 16-frame clips
- Create train/val/test split (70/15/15)
- Output: 28,000 training clips, 6,000 validation clips

### Phase 1: Video VAE Training (~1 hour)
- Train 3D VAE for video compression
- Loss: MSE + KL + Perceptual (LPIPS)
- 4,500 iterations on 2x H200
- Target: PSNR > 20 dB

### Phase 2: Text-Conditional DiT Training (~5 hours)
- Pre-encode all videos to latent space
- Train DiT with classifier-free guidance
- CFG dropout: 10%
- 87,500 iterations (100 epochs) on 8x H200
- Cosine noise schedule

## Training Configuration

```yaml
# VAE Training
vae:
  latent_channels: 8
  hidden_channels: 128
  channel_mult: [1, 2, 4, 4]
  num_res_blocks: 2
  learning_rate: 1e-4
  iterations: 4500
  batch_size: 32

# DiT Training
dit:
  hidden_size: 384
  num_layers: 12
  num_heads: 6
  mlp_ratio: 4.0
  patch_size: 2
  learning_rate: 1e-4
  iterations: 87500
  batch_size: 32
  cfg_dropout: 0.1

# Diffusion
diffusion:
  num_timesteps: 1000
  schedule: cosine
  inference_steps: 100
  guidance_scale: 12.0
```

## Inference

### Generation Settings
- **Inference Steps:** 100 (DDIM sampling)
- **Guidance Scale:** 12.0 (classifier-free guidance)
- **Output:** 16 frames at 256x256

### Usage Example

```python
# Load models
vae = VideoVAE(config).to(device)
vae.load_state_dict(torch.load("vae_best.pt")["model_state_dict"])

text_encoder = SimpleTextEncoder(vocab_size, 256, 32).to(device)
model = TextConditionalVideoDiT(config).to(device)

checkpoint = torch.load("dit_text_epoch_90.pt")
model.load_state_dict(checkpoint["model_state_dict"])
text_encoder.load_state_dict(checkpoint["text_encoder_state_dict"])

# Generate
prompt = "a man is talking to the camera"
video = generate_video_from_text(
    prompt, model, text_encoder, vae, diffusion, tokenizer, config,
    guidance_scale=12.0, num_steps=100
)
```

## Results

### Training Metrics

| Metric | Value |
|--------|-------|
| VAE PSNR | 23.91 dB |
| VAE SSIM | 0.7524 |
| DiT Final Loss | 0.0523 |
| Training Epochs | 90 |

### Sample Generations

The model successfully generates videos for prompts like:
- "a man is talking to the camera"
- "a woman is cooking in a kitchen"
- "a car is driving on the road"
- "a person is playing guitar"

## Alternative Approach: UNet3D with Pre-trained Encoders

We also implemented a hybrid approach using:
- **Stable Diffusion VAE** (pre-trained, frozen)
- **CLIP ViT-L/14** (pre-trained, frozen)
- **Custom UNet3D** (trained from scratch, ~70M params)

This approach leverages CLIP's superior text understanding while still training the core diffusion model from scratch.

## Key Learnings

1. **Scale Matters:** Training from scratch requires significant compute (8x H200 GPUs)
2. **VAE Quality is Critical:** Poor VAE reconstruction limits final video quality
3. **CFG is Essential:** Classifier-free guidance dramatically improves text adherence
4. **DiT Architecture:** Transformers can effectively model video generation (same family as Sora)
5. **Cosine Schedule:** Better noise scheduling improves generation quality

## Limitations

- Resolution limited to 256x256 due to compute constraints
- 16 frames (~2 seconds at 8 FPS) limits video length
- Custom tokenizer has limited vocabulary compared to CLIP
- Training from scratch requires substantial GPU resources

## File Structure

```
custom_dit/
├── models/
│   └── custom_dit/
│       ├── vae.py              # Video VAE architecture
│       ├── text_encoder.py     # Simple text encoder
│       ├── dit.py              # Diffusion Transformer
│       ├── diffusion.py        # Noise schedule
│       └── tokenizer.py        # Word-level tokenizer
├── notebooks/
│   └── custom_dit/
│       ├── Phase0_DataPipeline.ipynb
│       ├── Phase1_VAE_Training.ipynb
│       ├── Phase2_DiT_Training.ipynb
│       └── Generate_Videos.ipynb
├── configs/
│   └── custom_dit_config.yaml
└── results/
    └── custom_dit/
        ├── samples/
        ├── metrics/
        └── training_logs/
```

## References

1. Peebles, W., & Xie, S. (2023). Scalable Diffusion Models with Transformers (DiT)
2. Ho, J., et al. (2020). Denoising Diffusion Probabilistic Models
3. Xu, J., et al. (2017). MSR-VTT: A Large Video Description Dataset
4. Kingma, D. P., & Welling, M. (2013). Auto-Encoding Variational Bayes
5. Rombach, R., et al. (2022). High-Resolution Image Synthesis with Latent Diffusion Models

## Hardware Requirements

| Phase | GPUs | VRAM | Time | Estimated Cost |
|-------|------|------|------|----------------|
| Phase 0 | 1x B200 | 80 GB | 3 hrs | ~$10 |
| Phase 1 | 2x H200 | 300 GB | 1 hr | ~$7 |
| Phase 2 | 8x H200 | 1128 GB | 5 hrs | ~$120 |
| **Total** | - | - | **~9 hrs** | **~$137** |

## Author

**Sainikhil** - DATA 298B Capstone Project, San Jose State University

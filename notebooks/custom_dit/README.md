# Model 4: Custom DiT - Training Notebooks

This directory contains Jupyter notebooks for training the custom text-to-video generation model.

## Notebook Overview

### Main Pipeline (Approach 1: Fully From Scratch)

| Notebook | Description | Runtime | Hardware |
|----------|-------------|---------|----------|
| `Phase0_TextToVideo_DataPipeline_FULL_10K.ipynb` | Data preprocessing from MSR-VTT | ~3 hours | 1x B200 |
| `Phase1_VideoVAE_Training_MultiGPU.ipynb` | Train Video VAE | ~1 hour | 2x H200 |
| `Phase2_TextConditional_8xH200_100epochs.ipynb` | Train Text-Conditional DiT | ~5 hours | 8x H200 |
| `Generate_Videos_90Epochs.ipynb` | Inference & video generation | ~5 min | 1x GPU |

### Alternative Approach (UNet3D + Pre-trained Encoders)

| Notebook | Description | Runtime | Hardware |
|----------|-------------|---------|----------|
| `UNet3D_CLIP_Training.ipynb` | Train UNet3D with CLIP + SD-VAE | ~5 hours | 2x H200 |
| `UNet3D_1xH200_Resume.ipynb` | Resume training on single GPU | ~4.5 hours | 1x H200 |

## Execution Order

### Approach 1: Everything From Scratch

```
1. Phase0_TextToVideo_DataPipeline_FULL_10K.ipynb
   ↓ (Outputs: preprocessed clips, train_clips.json)
2. Phase1_VideoVAE_Training_MultiGPU.ipynb
   ↓ (Outputs: vae_best.pt)
3. Phase2_TextConditional_8xH200_100epochs.ipynb
   ↓ (Outputs: dit_text_epoch_90.pt)
4. Generate_Videos_90Epochs.ipynb
   → (Outputs: generated videos)
```

### Approach 2: Hybrid with Pre-trained Components

```
1. Phase0_TextToVideo_DataPipeline_FULL_10K.ipynb
   ↓ (Same data preprocessing)
2. UNet3D_CLIP_Training.ipynb
   ↓ (Outputs: unet3d_final.pt)
3. [Use generation code in the notebook]
```

## Requirements

- Python 3.10+
- PyTorch 2.0+ with CUDA
- See `requirements.txt` in repository root

## Data Dependencies

All notebooks expect preprocessed data at:
```
data/msrvtt/preprocessed/
├── train_clips.json
├── val_clips.json
├── test_clips.json
└── clips/
    └── *.pt (preprocessed video tensors)
```

Run Phase 0 notebook first to generate this data.

## Model Checkpoints

Trained model weights (not in Git):
- `models/vae/checkpoints/vae_best.pt`
- `models/dit_text/checkpoints/dit_text_epoch_90.pt`

## Notes

- Notebooks are designed for cloud GPU environments (RunPod, Lambda Labs)
- GCP credentials required for Phase 0 data download
- Total training cost: ~$140 for full pipeline

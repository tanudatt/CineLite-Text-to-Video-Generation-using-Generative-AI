# Model 4: Custom DiT - Results

This directory contains generated outputs, metrics, and training logs for Model 4.

## Directory Structure

```
results/custom_dit/
├── samples/           # Generated video frames and GIFs
├── metrics/           # Training metrics and evaluation results
└── training_logs/     # TensorBoard logs and training summaries
```

## Sample Outputs

### Approach 1: DiT From Scratch
- `model_4_approach_1_output.png` - Sample frames from DiT model

### Approach 2: UNet3D + CLIP
- `model_4_approach_2_ocean_waves.gif` - Generated video GIF

## Training Metrics

### Video VAE (Phase 1)
| Metric | Value |
|--------|-------|
| Final PSNR | 23.91 dB |
| Final SSIM | 0.7524 |
| Final Loss | 0.0661 |
| Training Time | 59 minutes |

### DiT (Phase 2)
| Metric | Value |
|--------|-------|
| Final Loss | 0.0523 |
| Epochs Completed | 90 |
| Training Time | ~5 hours |

## Test Prompts

The model was evaluated on:
- "a man is talking to the camera"
- "a woman is cooking in a kitchen"
- "a car is driving on the road"
- "a person is playing guitar"

## Generation Settings

| Parameter | Value |
|-----------|-------|
| Inference Steps | 100 |
| Guidance Scale | 12.0 |
| Output Resolution | 256 x 256 |
| Frame Count | 16 |

## Notes

- Large checkpoint files are stored externally (not in Git)
- TensorBoard logs can be viewed with `tensorboard --logdir training_logs/`

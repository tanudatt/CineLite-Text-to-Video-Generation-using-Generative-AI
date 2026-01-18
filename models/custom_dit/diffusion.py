"""
Diffusion Schedule for DDPM/DDIM Sampling
Implements cosine noise schedule for video generation

Features:
- Cosine beta schedule (better than linear for images/video)
- Forward diffusion (adding noise)
- Pre-computed alpha values for efficient sampling
"""

import torch


class DiffusionSchedule:
    """
    Cosine diffusion schedule for training and sampling

    Args:
        num_timesteps: Number of diffusion steps (default: 1000)
        device: Device for tensors

    Example:
        diffusion = DiffusionSchedule(1000, device="cuda")

        # Add noise for training
        noisy = diffusion.add_noise(clean_latent, timesteps, noise)

        # Access schedule values
        alpha_t = diffusion.alphas_cumprod[t]
    """

    def __init__(self, num_timesteps=1000, device="cuda"):
        self.num_timesteps = num_timesteps

        # Cosine schedule (better than linear for generation quality)
        steps = num_timesteps + 1
        x = torch.linspace(0, num_timesteps, steps)

        # Cosine schedule formula
        alphas_cumprod = torch.cos(((x / num_timesteps) + 0.008) / 1.008 * torch.pi * 0.5) ** 2
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]

        # Compute betas from alphas_cumprod
        betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        betas = torch.clip(betas, 0.0001, 0.9999)

        # Compute all schedule values
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)

        # Store on device
        self.betas = betas.to(device)
        self.alphas = alphas.to(device)
        self.alphas_cumprod = alphas_cumprod.to(device)
        self.sqrt_alphas_cumprod = torch.sqrt(alphas_cumprod).to(device)
        self.sqrt_one_minus_alphas_cumprod = torch.sqrt(1.0 - alphas_cumprod).to(device)

    def add_noise(self, x_0, t, noise=None):
        """
        Add noise to clean data at timestep t (forward diffusion)

        q(x_t | x_0) = N(sqrt(alpha_bar_t) * x_0, (1 - alpha_bar_t) * I)

        Args:
            x_0: Clean data (B, C, T, H, W)
            t: Timesteps (B,)
            noise: Optional pre-generated noise

        Returns:
            Noisy data at timestep t
        """
        if noise is None:
            noise = torch.randn_like(x_0)

        # Get schedule values for batch
        sqrt_alpha = self.sqrt_alphas_cumprod[t].view(-1, 1, 1, 1, 1)
        sqrt_one_minus = self.sqrt_one_minus_alphas_cumprod[t].view(-1, 1, 1, 1, 1)

        # Forward diffusion
        return sqrt_alpha * x_0 + sqrt_one_minus * noise


class DDIMSampler:
    """
    DDIM sampler for fast inference

    Args:
        diffusion: DiffusionSchedule instance
        num_inference_steps: Number of sampling steps (default: 50)
    """

    def __init__(self, diffusion, num_inference_steps=50):
        self.diffusion = diffusion
        self.num_inference_steps = num_inference_steps

    def get_timesteps(self, device):
        """Get evenly spaced timesteps for sampling"""
        return torch.linspace(
            self.diffusion.num_timesteps - 1, 0,
            self.num_inference_steps,
            dtype=torch.long, device=device
        )

    def step(self, model_output, timestep, sample, prev_timestep=None):
        """
        Single DDIM denoising step

        Args:
            model_output: Predicted noise from model
            timestep: Current timestep
            sample: Current noisy sample
            prev_timestep: Previous timestep (optional)

        Returns:
            Denoised sample at prev_timestep
        """
        alpha_t = self.diffusion.alphas_cumprod[timestep]

        if prev_timestep is None:
            alpha_prev = torch.tensor(1.0, device=sample.device)
        elif prev_timestep >= 0:
            alpha_prev = self.diffusion.alphas_cumprod[prev_timestep]
        else:
            alpha_prev = torch.tensor(1.0, device=sample.device)

        # Predict x_0
        pred_x0 = (sample - torch.sqrt(1 - alpha_t) * model_output) / torch.sqrt(alpha_t)

        # DDIM formula (deterministic)
        pred_sample = torch.sqrt(alpha_prev) * pred_x0 + torch.sqrt(1 - alpha_prev) * model_output

        return pred_sample

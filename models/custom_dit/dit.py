"""
Diffusion Transformer (DiT) for Text-Conditional Video Generation
Built from scratch - same architectural family as OpenAI's Sora

Architecture:
- Patch embedding for 3D latents
- Transformer blocks with self-attention and cross-attention to text
- AdaLN (Adaptive Layer Normalization) for timestep conditioning
- ~50M parameters
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange


class TimestepEmbedding(nn.Module):
    """Sinusoidal timestep embedding (same as DDPM)"""

    def __init__(self, dim):
        super().__init__()
        self.dim = dim

    def forward(self, t):
        device = t.device
        half_dim = self.dim // 2
        emb = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=device) * -emb)
        emb = t[:, None].float() * emb[None, :]
        emb = torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)
        return emb


class DiTBlockWithCrossAttn(nn.Module):
    """
    DiT Block with:
    - Self-attention for spatial/temporal modeling
    - Cross-attention to text embeddings
    - AdaLN for timestep conditioning
    - MLP with GELU activation
    """

    def __init__(self, hidden_size, num_heads, context_dim, mlp_ratio=4.0):
        super().__init__()

        # Self-attention
        self.norm1 = nn.LayerNorm(hidden_size, elementwise_affine=False)
        self.self_attn = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True)

        # Cross-attention to text
        self.norm2 = nn.LayerNorm(hidden_size, elementwise_affine=False)
        self.cross_attn = nn.MultiheadAttention(
            hidden_size, num_heads, batch_first=True,
            kdim=context_dim, vdim=context_dim
        )

        # MLP
        self.norm3 = nn.LayerNorm(hidden_size, elementwise_affine=False)
        mlp_hidden = int(hidden_size * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, mlp_hidden),
            nn.GELU(),
            nn.Linear(mlp_hidden, hidden_size)
        )

        # AdaLN modulation (9 outputs: shift/scale/gate for each of 3 sub-layers)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_size, 9 * hidden_size)
        )

    def forward(self, x, context, c):
        """
        Args:
            x: (B, N, D) - patch tokens
            context: (B, L, C) - text embeddings
            c: (B, D) - timestep embedding
        """
        # Get modulation parameters
        shift_sa, scale_sa, gate_sa, shift_ca, scale_ca, gate_ca, shift_mlp, scale_mlp, gate_mlp = \
            self.adaLN_modulation(c).chunk(9, dim=-1)

        # Self-attention with AdaLN
        x_norm = self.norm1(x) * (1 + scale_sa[:, None, :]) + shift_sa[:, None, :]
        attn_out, _ = self.self_attn(x_norm, x_norm, x_norm)
        x = x + gate_sa[:, None, :] * attn_out

        # Cross-attention to text with AdaLN
        x_norm = self.norm2(x) * (1 + scale_ca[:, None, :]) + shift_ca[:, None, :]
        cross_out, _ = self.cross_attn(x_norm, context, context)
        x = x + gate_ca[:, None, :] * cross_out

        # MLP with AdaLN
        x_norm = self.norm3(x) * (1 + scale_mlp[:, None, :]) + shift_mlp[:, None, :]
        x = x + gate_mlp[:, None, :] * self.mlp(x_norm)

        return x


class TextConditionalVideoDiT(nn.Module):
    """
    Text-Conditional Video Diffusion Transformer

    Processes 3D video latents with text conditioning using
    cross-attention and predicts noise for diffusion denoising.

    Args:
        config: Configuration with model hyperparameters

    Input:
        x: (B, C, T, H, W) - noisy latent video
        t: (B,) - diffusion timesteps
        text_embeddings: (B, L, D) - encoded text

    Output:
        (B, C, T, H, W) - predicted noise
    """

    def __init__(self, config):
        super().__init__()
        self.config = config
        self.patch_size = config.PATCH_SIZE

        # Calculate number of patches
        self.num_patches = (config.LATENT_SIZE // config.PATCH_SIZE) ** 2 * config.LATENT_FRAMES
        patch_dim = config.LATENT_CHANNELS * (config.PATCH_SIZE ** 2)

        # Patch embedding
        self.patch_embed = nn.Linear(patch_dim, config.HIDDEN_SIZE)
        self.pos_embed = nn.Parameter(torch.randn(1, self.num_patches, config.HIDDEN_SIZE) * 0.02)

        # Timestep embedding
        self.time_embed = nn.Sequential(
            TimestepEmbedding(config.HIDDEN_SIZE),
            nn.Linear(config.HIDDEN_SIZE, config.HIDDEN_SIZE),
            nn.SiLU(),
            nn.Linear(config.HIDDEN_SIZE, config.HIDDEN_SIZE)
        )

        # Transformer blocks
        self.blocks = nn.ModuleList([
            DiTBlockWithCrossAttn(
                config.HIDDEN_SIZE,
                config.NUM_HEADS,
                config.TEXT_EMBED_DIM,
                config.MLP_RATIO
            )
            for _ in range(config.NUM_LAYERS)
        ])

        # Output projection
        self.final_layer = nn.Sequential(
            nn.LayerNorm(config.HIDDEN_SIZE, elementwise_affine=False),
            nn.Linear(config.HIDDEN_SIZE, patch_dim)
        )

        self._init_weights()

    def _init_weights(self):
        """Initialize weights with Xavier uniform"""
        def _basic_init(m):
            if isinstance(m, nn.Linear):
                torch.nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
        self.apply(_basic_init)

    def patchify(self, x):
        """Convert 3D latent to sequence of patches"""
        B, C, T, H, W = x.shape
        p = self.patch_size
        # Rearrange to (B, num_patches, patch_dim)
        return rearrange(x, 'b c t (h p1) (w p2) -> b (t h w) (c p1 p2)', p1=p, p2=p)

    def unpatchify(self, x):
        """Convert sequence of patches back to 3D latent"""
        p = self.patch_size
        T = self.config.LATENT_FRAMES
        H = W = self.config.LATENT_SIZE // p
        C = self.config.LATENT_CHANNELS
        return rearrange(x, 'b (t h w) (c p1 p2) -> b c t (h p1) (w p2)',
                        t=T, h=H, w=W, c=C, p1=p, p2=p)

    def forward(self, x, t, text_embeddings):
        """
        Forward pass for noise prediction

        Args:
            x: (B, C, T, H, W) - noisy latent
            t: (B,) - timesteps
            text_embeddings: (B, L, D) - text context

        Returns:
            (B, C, T, H, W) - predicted noise
        """
        # Patchify and add positional embedding
        x = self.patch_embed(self.patchify(x)) + self.pos_embed

        # Get timestep embedding
        t_emb = self.time_embed(t.float())

        # Handle unconditional case (for CFG)
        if text_embeddings is None:
            text_embeddings = torch.zeros(
                x.shape[0], 1, self.config.TEXT_EMBED_DIM,
                device=x.device
            )

        # Process through transformer blocks
        for block in self.blocks:
            x = block(x, text_embeddings, t_emb)

        # Final projection and unpatchify
        x = self.final_layer(x)
        return self.unpatchify(x)

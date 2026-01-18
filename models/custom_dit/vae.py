"""
Video VAE (Variational Autoencoder) for 3D Video Compression
Built from scratch for text-to-video generation

Architecture:
- 3D Encoder with ResBlocks and downsampling
- 3D Decoder with ResBlocks and upsampling
- Latent space: 8 channels, 16x32x32
- Compression ratio: 128x (256x256 -> 32x32 spatial)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResBlock3D(nn.Module):
    """3D Residual Block with GroupNorm and SiLU activation"""

    def __init__(self, in_channels, out_channels=None):
        super().__init__()
        out_channels = out_channels or in_channels

        self.conv1 = nn.Conv3d(in_channels, out_channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv3d(out_channels, out_channels, kernel_size=3, padding=1)
        self.norm1 = nn.GroupNorm(8, out_channels)
        self.norm2 = nn.GroupNorm(8, out_channels)
        self.skip = nn.Conv3d(in_channels, out_channels, kernel_size=1) if in_channels != out_channels else nn.Identity()

    def forward(self, x):
        residual = self.skip(x)
        x = F.silu(self.norm1(self.conv1(x)))
        x = self.norm2(self.conv2(x))
        return F.silu(x + residual)


class Encoder3D(nn.Module):
    """
    3D Encoder for video compression

    Input: (B, 3, 16, 256, 256) - RGB video
    Output: (B, 8, 16, 32, 32) - Latent mean and logvar
    """

    def __init__(self, in_channels=3, hidden_channels=128, latent_channels=8,
                 channel_mult=(1, 2, 4, 4), num_res_blocks=2):
        super().__init__()

        self.conv_in = nn.Conv3d(in_channels, hidden_channels, kernel_size=3, padding=1)
        self.down_blocks = nn.ModuleList()
        curr_channels = hidden_channels

        for i, mult in enumerate(channel_mult):
            out_channels = hidden_channels * mult
            for j in range(num_res_blocks):
                block_in = curr_channels if j == 0 else out_channels
                self.down_blocks.append(ResBlock3D(block_in, out_channels))
            curr_channels = out_channels
            if i < len(channel_mult) - 1:
                # Spatial downsampling only (keep temporal)
                self.down_blocks.append(
                    nn.Conv3d(out_channels, out_channels, kernel_size=(1, 3, 3),
                             stride=(1, 2, 2), padding=(0, 1, 1)))

        self.mid_block1 = ResBlock3D(curr_channels)
        self.mid_block2 = ResBlock3D(curr_channels)
        self.norm_out = nn.GroupNorm(8, curr_channels)
        self.conv_out = nn.Conv3d(curr_channels, latent_channels * 2, kernel_size=3, padding=1)

    def forward(self, x):
        x = self.conv_in(x)
        for block in self.down_blocks:
            x = block(x)
        x = self.mid_block1(x)
        x = self.mid_block2(x)
        x = F.silu(self.norm_out(x))
        x = self.conv_out(x)
        mean, logvar = torch.chunk(x, 2, dim=1)
        return mean, logvar


class Decoder3D(nn.Module):
    """
    3D Decoder for video reconstruction

    Input: (B, 8, 16, 32, 32) - Latent
    Output: (B, 3, 16, 256, 256) - RGB video
    """

    def __init__(self, latent_channels=8, hidden_channels=128, out_channels=3,
                 channel_mult=(1, 2, 4, 4), num_res_blocks=2):
        super().__init__()

        start_channels = hidden_channels * channel_mult[-1]
        self.conv_in = nn.Conv3d(latent_channels, start_channels, kernel_size=3, padding=1)
        self.mid_block1 = ResBlock3D(start_channels)
        self.mid_block2 = ResBlock3D(start_channels)

        self.up_blocks = nn.ModuleList()
        curr_channels = start_channels

        for i, mult in enumerate(reversed(channel_mult)):
            out_channels_block = hidden_channels * mult
            for j in range(num_res_blocks):
                block_in = curr_channels if j == 0 else out_channels_block
                self.up_blocks.append(ResBlock3D(block_in, out_channels_block))
            curr_channels = out_channels_block
            if i < len(channel_mult) - 1:
                # Spatial upsampling only (keep temporal)
                self.up_blocks.append(
                    nn.ConvTranspose3d(out_channels_block, out_channels_block,
                                      kernel_size=(1, 4, 4), stride=(1, 2, 2), padding=(0, 1, 1)))

        self.norm_out = nn.GroupNorm(8, hidden_channels)
        self.conv_out = nn.Conv3d(hidden_channels, out_channels, kernel_size=3, padding=1)

    def forward(self, z):
        x = self.conv_in(z)
        x = self.mid_block1(x)
        x = self.mid_block2(x)
        for block in self.up_blocks:
            x = block(x)
        x = F.silu(self.norm_out(x))
        return self.conv_out(x)


class VideoVAE(nn.Module):
    """
    Complete Video VAE for encoding/decoding video clips

    Args:
        config: Configuration object with VAE settings

    Example:
        vae = VideoVAE(config)
        video = torch.randn(2, 3, 16, 256, 256)  # B, C, T, H, W
        recon, mean, logvar = vae(video)
        latent = vae.encode(video)  # For diffusion training
        decoded = vae.decode(latent)  # For inference
    """

    def __init__(self, config):
        super().__init__()
        self.encoder = Encoder3D(
            in_channels=getattr(config, 'INPUT_CHANNELS', 3),
            hidden_channels=getattr(config, 'VAE_HIDDEN_CHANNELS', config.HIDDEN_CHANNELS),
            latent_channels=getattr(config, 'VAE_LATENT_CHANNELS', config.LATENT_CHANNELS),
            channel_mult=getattr(config, 'VAE_CHANNEL_MULT', config.CHANNEL_MULT),
            num_res_blocks=getattr(config, 'VAE_NUM_RES_BLOCKS', config.NUM_RES_BLOCKS)
        )
        self.decoder = Decoder3D(
            latent_channels=getattr(config, 'VAE_LATENT_CHANNELS', config.LATENT_CHANNELS),
            hidden_channels=getattr(config, 'VAE_HIDDEN_CHANNELS', config.HIDDEN_CHANNELS),
            out_channels=getattr(config, 'INPUT_CHANNELS', 3),
            channel_mult=getattr(config, 'VAE_CHANNEL_MULT', config.CHANNEL_MULT),
            num_res_blocks=getattr(config, 'VAE_NUM_RES_BLOCKS', config.NUM_RES_BLOCKS)
        )

    def reparameterize(self, mean, logvar):
        """Reparameterization trick for VAE training"""
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mean + eps * std

    def encode(self, x):
        """Encode video to latent space (returns mean only for inference)"""
        mean, _ = self.encoder(x)
        return mean

    def decode(self, z):
        """Decode latent back to video"""
        return self.decoder(z)

    def forward(self, x):
        """Full forward pass with reparameterization (for training)"""
        mean, logvar = self.encoder(x)
        z = self.reparameterize(mean, logvar)
        recon = self.decoder(z)
        return recon, mean, logvar

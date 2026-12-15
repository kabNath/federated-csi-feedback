"""
CsiNet — a compact autoencoder for massive MIMO CSI feedback.

Architecture follows the original CsiNet of Wen, Shih, Jin (IEEE WCL 2018),
simplified for the smaller (16-antenna, 16-delay-bin) angular-delay matrices
we use here. Both encoder and decoder operate on 2-channel real tensors
(real and imaginary parts), exactly as in the reference paper.

Encoder:
    Conv(2->16, 3x3) -> BN -> LeakyReLU
    Flatten -> Dense(D_in -> M)         # M = code dimension

Decoder:
    Dense(M -> D_in) -> Reshape
    Two RefineNet blocks (residual conv blocks)
    Conv(16->2, 3x3) -> Sigmoid centred around 0

Compression ratio = (Nt * truncate * 2) / M
"""

from __future__ import annotations
import torch
import torch.nn as nn
import torch.nn.functional as F


class RefineBlock(nn.Module):
    """A single 'RefineNet' residual block from CsiNet."""

    def __init__(self, channels: int = 8):
        super().__init__()
        self.conv1 = nn.Conv2d(2, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels * 2, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels * 2)
        self.conv3 = nn.Conv2d(channels * 2, 2, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        x = F.leaky_relu(self.bn1(self.conv1(x)), 0.3)
        x = F.leaky_relu(self.bn2(self.conv2(x)), 0.3)
        x = self.bn3(self.conv3(x))
        return F.leaky_relu(x + identity, 0.3)


class CsiNetEncoder(nn.Module):
    def __init__(
        self,
        num_antennas: int,
        truncate_delay_bins: int,
        code_dim: int,
        conv_channels: int = 16,
    ):
        super().__init__()
        self.num_antennas = num_antennas
        self.truncate_delay_bins = truncate_delay_bins
        self.code_dim = code_dim

        self.conv = nn.Conv2d(2, conv_channels, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(conv_channels)
        flat = conv_channels * num_antennas * truncate_delay_bins
        self.fc = nn.Linear(flat, code_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, 2, Nt, Nc_trunc)
        h = F.leaky_relu(self.bn(self.conv(x)), 0.3)
        h = h.flatten(1)
        return self.fc(h)  # (B, code_dim)


class CsiNetDecoder(nn.Module):
    def __init__(
        self,
        num_antennas: int,
        truncate_delay_bins: int,
        code_dim: int,
    ):
        super().__init__()
        self.num_antennas = num_antennas
        self.truncate_delay_bins = truncate_delay_bins

        flat = 2 * num_antennas * truncate_delay_bins
        self.fc = nn.Linear(code_dim, flat)
        self.refine1 = RefineBlock(channels=8)
        self.refine2 = RefineBlock(channels=8)
        self.out_conv = nn.Conv2d(2, 2, kernel_size=3, padding=1)

    def forward(self, code: torch.Tensor) -> torch.Tensor:
        # code: (B, code_dim)
        B = code.shape[0]
        h = self.fc(code)
        h = h.view(B, 2, self.num_antennas, self.truncate_delay_bins)
        h = self.refine1(h)
        h = self.refine2(h)
        out = self.out_conv(h)
        # Tanh keeps the output in [-1, 1] matching the input normalisation.
        return torch.tanh(out)


class CsiNet(nn.Module):
    """End-to-end CSI compression autoencoder."""

    def __init__(
        self,
        num_antennas: int = 16,
        truncate_delay_bins: int = 16,
        code_dim: int = 64,
        conv_channels: int = 16,
    ):
        super().__init__()
        self.num_antennas = num_antennas
        self.truncate_delay_bins = truncate_delay_bins
        self.code_dim = code_dim
        self.compression_ratio = code_dim / (2 * num_antennas * truncate_delay_bins)

        self.encoder = CsiNetEncoder(num_antennas, truncate_delay_bins, code_dim, conv_channels)
        self.decoder = CsiNetDecoder(num_antennas, truncate_delay_bins, code_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.decoder(self.encoder(x))

    def count_parameters(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ---- Metrics ----

def nmse_db(H_true: torch.Tensor, H_pred: torch.Tensor) -> float:
    """
    Normalised MSE in dB. Both tensors as (B, 2, Nt, Nc) real channels.

    NMSE = E[ ||H_true - H_pred||^2 / ||H_true||^2 ]
    """
    err = (H_true - H_pred).flatten(1).pow(2).sum(dim=1)
    norm = H_true.flatten(1).pow(2).sum(dim=1).clamp_min(1e-12)
    return float(10.0 * torch.log10((err / norm).mean()).item())


def cosine_similarity(H_true: torch.Tensor, H_pred: torch.Tensor) -> float:
    """
    Magnitude of complex inner product, averaged across the batch.

    Treats the 2-channel real tensor as complex: H = H[:,0,...] + j H[:,1,...].
    """
    Ht_r, Ht_i = H_true[:, 0], H_true[:, 1]
    Hp_r, Hp_i = H_pred[:, 0], H_pred[:, 1]
    # Inner product per sample
    inner_real = (Ht_r * Hp_r + Ht_i * Hp_i).flatten(1).sum(dim=1)
    inner_imag = (Ht_i * Hp_r - Ht_r * Hp_i).flatten(1).sum(dim=1)
    inner_mag = torch.sqrt(inner_real ** 2 + inner_imag ** 2)
    norm_t = torch.sqrt((Ht_r ** 2 + Ht_i ** 2).flatten(1).sum(dim=1).clamp_min(1e-12))
    norm_p = torch.sqrt((Hp_r ** 2 + Hp_i ** 2).flatten(1).sum(dim=1).clamp_min(1e-12))
    rho = inner_mag / (norm_t * norm_p)
    return float(rho.mean().item())

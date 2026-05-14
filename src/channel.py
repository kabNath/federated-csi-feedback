"""
MIMO multipath channel model and angular-delay domain transformation.

We model a wideband massive MIMO downlink: gNB with `num_antennas` elements
(uniform linear array, half-wavelength spacing), single UE, `num_subcarriers`
OFDM subcarriers, and a small number of dominant multipath components.

The full frequency-spatial CSI matrix `H ∈ C^{Nt × Nc}` is dense. However, in
the angular-delay (AD) domain — obtained by applying the 2D DFT — the CSI is
naturally **sparse**, concentrated around a few delay bins and angle bins
corresponding to the physical scatterers. This sparsity is what makes
autoencoder-based compression work efficiently (Wen et al., "Deep Learning for
Massive MIMO CSI Feedback", IEEE WCL, 2018).

References:
    - Wen, Shih, Jin, "Deep Learning for Massive MIMO CSI Feedback",
      IEEE Wireless Communications Letters, 2018.
    - 3GPP TR 38.843, "Study on AI/ML for NR Air Interface", 2024.
"""

from __future__ import annotations
import numpy as np
from numpy.typing import NDArray


def generate_csi_sample(
    num_antennas: int = 16,
    num_subcarriers: int = 32,
    num_paths: int = 5,
    angular_spread_deg: float = 15.0,
    rms_delay_spread: float = 3.0,
    rng: np.random.Generator | None = None,
) -> NDArray[np.complex128]:
    """
    Generate one realisation of the frequency-spatial CSI matrix.

    Args:
        num_antennas: Number of gNB antenna elements (ULA, half-wavelength).
        num_subcarriers: Number of OFDM subcarriers.
        num_paths: Number of dominant multipath components.
        angular_spread_deg: RMS angular spread of AoDs in degrees
            (Laplacian distribution around 0).
        rms_delay_spread: RMS delay spread in sample units
            (exponential distribution).
        rng: NumPy random generator.

    Returns:
        Complex CSI matrix of shape (num_antennas, num_subcarriers).

    Notes:
        Channel model: H[m, n] = Σ_p α_p · exp(-jπ m sin(θ_p)) · exp(-j2π n τ_p / Nc)
        where α_p ~ CN(0, 1/L), θ_p ~ Laplacian, τ_p ~ Exponential.
    """
    if rng is None:
        rng = np.random.default_rng()

    # Complex path gains: CN(0, 1/L) so total channel power = 1
    gains = (rng.standard_normal(num_paths) + 1j * rng.standard_normal(num_paths))
    gains /= np.sqrt(2.0 * num_paths)

    # AoDs: Laplacian around 0 with the given spread
    aods_deg = rng.laplace(0.0, angular_spread_deg, num_paths)
    aods_deg = np.clip(aods_deg, -60.0, 60.0)  # limit to typical sector
    aods_rad = np.deg2rad(aods_deg)

    # Delays: exponential, clipped to [0, Nc)
    delays = rng.exponential(rms_delay_spread, num_paths)
    delays = np.clip(delays, 0.0, num_subcarriers - 1)

    # Build steering vectors and delay phases.
    # Shapes broadcast: m (Nt, 1, 1), n (1, Nc, 1), p (1, 1, L)
    m = np.arange(num_antennas)[:, None, None]
    n = np.arange(num_subcarriers)[None, :, None]
    sin_aods = np.sin(aods_rad)[None, None, :]
    delays_b = delays[None, None, :]

    spatial = np.exp(-1j * np.pi * m * sin_aods)  # ULA steering
    delay = np.exp(-1j * 2 * np.pi * n * delays_b / num_subcarriers)

    # H = Σ_p α_p · spatial · delay
    contributions = gains[None, None, :] * spatial * delay
    H = np.sum(contributions, axis=-1)  # (Nt, Nc)
    return H


def to_angular_delay_domain(H: NDArray[np.complex128]) -> NDArray[np.complex128]:
    """
    Apply the 2D DFT to obtain the sparse angular-delay representation.

    H_AD = F_a^H @ H @ F_d^H
    where F_a and F_d are the unitary DFT matrices of sizes Nt and Nc.

    Args:
        H: Frequency-spatial CSI of shape (Nt, Nc).

    Returns:
        Angular-delay CSI of shape (Nt, Nc), same shape, but with energy
        concentrated on a few entries.
    """
    Nt, Nc = H.shape
    F_a = np.fft.fft(np.eye(Nt)) / np.sqrt(Nt)
    F_d = np.fft.fft(np.eye(Nc)) / np.sqrt(Nc)
    return F_a.conj().T @ H @ F_d.conj().T


def from_angular_delay_domain(H_AD: NDArray[np.complex128]) -> NDArray[np.complex128]:
    """Inverse: angular-delay back to frequency-spatial."""
    Nt, Nc = H_AD.shape
    F_a = np.fft.fft(np.eye(Nt)) / np.sqrt(Nt)
    F_d = np.fft.fft(np.eye(Nc)) / np.sqrt(Nc)
    return F_a @ H_AD @ F_d


def truncate_delay(H_AD: NDArray[np.complex128], num_keep: int) -> NDArray[np.complex128]:
    """
    Keep only the first `num_keep` delay bins of the angular-delay matrix.

    By the sparsity of the multipath channel, almost all energy lies in the
    first few delay bins (≤ max delay spread in samples). The remaining bins
    are dominated by side-lobes of the DFT and contribute little.

    Args:
        H_AD: Angular-delay CSI of shape (Nt, Nc).
        num_keep: Number of delay bins to retain. Must satisfy num_keep <= Nc.

    Returns:
        Truncated angular-delay CSI of shape (Nt, num_keep).
    """
    assert num_keep <= H_AD.shape[1]
    return H_AD[:, :num_keep]


def zero_pad_delay(H_AD_trunc: NDArray[np.complex128], num_subcarriers: int) -> NDArray[np.complex128]:
    """Inverse of truncate_delay: zero-pad along delay axis."""
    Nt, num_keep = H_AD_trunc.shape
    H_AD_full = np.zeros((Nt, num_subcarriers), dtype=H_AD_trunc.dtype)
    H_AD_full[:, :num_keep] = H_AD_trunc
    return H_AD_full

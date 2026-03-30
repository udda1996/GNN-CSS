"""
dataset_generator.py
====================
Signal and sensing-matrix generator for GNN-based Cooperative Spectrum Sensing.

Covers the system models of all three papers:
  • Janu et al. (GCN-CSS)  — multi-SU, multi-antenna, Rayleigh/Rician/Weibull fading,
                              imperfect reporting channel, hidden nodes
  • Li et al.  (SM-GIN)   — single SU, multi-antenna, AWGN + noise uncertainty
  • Dong et al.(SCM-GNN)  — single SU, multi-antenna, AWGN/CGGN/Rayleigh/Nakagami-m,
                              large-scale fading, noise uncertainty, imperfect reporting

Binary hypothesis:
  H0 : y_m(n) = w_m(n)               — PU absent
  H1 : y_m(n) = h_m * s(n) + w_m(n) — PU present
"""

import numpy as np
from scipy.special import gamma as gamma_fn


# ---------------------------------------------------------------------------
# 1.  Fading channel generators
# ---------------------------------------------------------------------------

def rayleigh_channel(num_samples: int, sigma: float = 0.707) -> np.ndarray:
    """
    Rayleigh fading envelope.

    PDF: f(a) = (a / sigma^2) * exp(-a^2 / (2*sigma^2))

    Implemented as the magnitude of a complex Gaussian:
      h = (X + jY) / sqrt(2),  X,Y ~ N(0, sigma^2)

    Parameters
    ----------
    num_samples : int   Number of channel realisations to draw.
    sigma       : float Scale parameter (default gives mean power ≈ 1).

    Returns
    -------
    h : ndarray, shape (num_samples,), complex  Channel gains.
    """
    real = np.random.normal(0, sigma, num_samples)
    imag = np.random.normal(0, sigma, num_samples)
    return real + 1j * imag


def rician_channel(num_samples: int, k0: float = 1.0, sigma: float = 0.707) -> np.ndarray:
    """
    Rician fading channel.

    k0 (K-factor) = a0^2 / (2*sigma^2)
    where a0 is the amplitude of the dominant LOS component.

    A higher k0 means a stronger LOS path → less fading severity.
    k0 = 0 degenerates to Rayleigh fading.

    Parameters
    ----------
    num_samples : int    Number of channel realisations.
    k0          : float  Rician K-factor.
    sigma       : float  Standard deviation of each scattered component.

    Returns
    -------
    h : ndarray, shape (num_samples,), complex
    """
    a0 = np.sqrt(2 * k0 * sigma**2)           # LOS amplitude
    real = np.random.normal(a0 / np.sqrt(2), sigma, num_samples)
    imag = np.random.normal(a0 / np.sqrt(2), sigma, num_samples)
    return real + 1j * imag


def weibull_channel(num_samples: int, mw: float = 2.0, P0: float = 1.0) -> np.ndarray:
    """
    Weibull fading channel (magnitude only, as in Janu et al.).

    PDF of received power p:
      f(p) = (mw/P0) * p^(mw-1) * exp(-(p/P0)^mw)

    We sample from the Weibull distribution of the envelope
    (not the power) and then form a complex signal.

    Parameters
    ----------
    num_samples : int    Number of samples.
    mw          : float  Fading/shape parameter  (larger → less fading).
    P0          : float  Average power = 2*sigma^2.

    Returns
    -------
    h : ndarray, shape (num_samples,), complex
    """
    scale = (P0 / 2) ** (1.0 / mw)            # Weibull scale from average power
    envelope = np.random.weibull(mw, num_samples) * scale
    phase = np.random.uniform(0, 2 * np.pi, num_samples)
    return envelope * np.exp(1j * phase)


def nakagami_channel(num_samples: int, m: float = 1.0, omega: float = 1.0) -> np.ndarray:
    """
    Nakagami-m fading channel (used in SCM-GNN, Dong et al.).

    The squared envelope follows a Gamma distribution:
      |h|^2 ~ Gamma(m, omega/m)

    Parameters
    ----------
    num_samples : int    Number of realisations.
    m           : float  Fading parameter (m >= 0.5).  m=1 → Rayleigh.
    omega       : float  Mean power E[|h|^2].

    Returns
    -------
    h : ndarray, shape (num_samples,), complex
    """
    envelope_sq = np.random.gamma(m, omega / m, num_samples)
    envelope = np.sqrt(envelope_sq)
    phase = np.random.uniform(0, 2 * np.pi, num_samples)
    return envelope * np.exp(1j * phase)


def large_scale_fading(n_samples: int, P_dBm: float = 23.0,
                        beta: float = 103.453, alpha: float = 3.8,
                        sigma_dB: float = 7.9, d_m: float = 200.0) -> np.ndarray:
    """
    Large-scale fading coefficient κ(n) from Dong et al. (SCM-GNN).

    κ(n) = sqrt( P / (β * d^α * 10^(h(n)/10)) )

    where h(n) ~ N(0, sigma_dB^2) is log-normal shadow fading.

    Parameters
    ----------
    n_samples : int    Number of time samples.
    P_dBm     : float  Transmitter power in dBm.
    beta, alpha: float Path loss constant and exponent.
    sigma_dB  : float  Shadow fading standard deviation in dB.
    d_m       : float  PU–SU distance in metres.

    Returns
    -------
    kappa : ndarray, shape (n_samples,), real  Fading coefficients.
    """
    P_linear = 10 ** ((P_dBm - 30) / 10)      # dBm → Watts
    shadow_dB = np.random.normal(0, sigma_dB, n_samples)
    shadow_linear = 10 ** (shadow_dB / 10)
    kappa = np.sqrt(P_linear / (beta * (d_m ** alpha) * shadow_linear))
    return kappa


# ---------------------------------------------------------------------------
# 2.  Noise generators
# ---------------------------------------------------------------------------

def awgn(shape, sigma2: float = 1.0) -> np.ndarray:
    """Additive White Gaussian Noise (complex)."""
    std = np.sqrt(sigma2 / 2)
    return (np.random.normal(0, std, shape) +
            1j * np.random.normal(0, std, shape))


def noisy_sigma2(sigma2_nominal: float, uncertainty_dB: float = 0.0) -> float:
    """
    Draw a random noise power under noise uncertainty (Dong et al.).

    The actual noise power is uniform in log-scale over
    [sigma2/B, sigma2*B],  B = 10^(uncertainty_dB/10).

    Parameters
    ----------
    sigma2_nominal  : float  Nominal (design) noise variance.
    uncertainty_dB  : float  Noise uncertainty in dB (0 → no uncertainty).

    Returns
    -------
    sigma2_actual : float
    """
    if uncertainty_dB == 0:
        return sigma2_nominal
    B = 10 ** (uncertainty_dB / 10)
    log_low = np.log10(sigma2_nominal / B)
    log_high = np.log10(sigma2_nominal * B)
    return 10 ** np.random.uniform(log_low, log_high)


# ---------------------------------------------------------------------------
# 3.  Single-SU, multi-antenna received signal  (SM-GIN / SCM-GNN model)
# ---------------------------------------------------------------------------

def generate_single_su_signal(M: int, N: int, snr_db: float,
                               fading: str = 'rayleigh',
                               noise_uncertainty_dB: float = 0.0,
                               use_large_scale: bool = False,
                               label: int = 1) -> np.ndarray:
    """
    Generate one received signal matrix X ∈ ℂ^{M × N} for a single SU
    with M antennas and N observation samples.

    Model (H1): x_m(n) = κ(n) * h_m * s(n) + w_m(n)
    Model (H0): x_m(n) = w_m(n)

    Parameters
    ----------
    M           : int    Number of receive antennas.
    N           : int    Number of observations (samples per sensing period).
    snr_db      : float  Signal-to-Noise Ratio in dB.
    fading      : str    'rayleigh' | 'rician' | 'nakagami' | 'none'
    noise_uncertainty_dB : float  Noise uncertainty in dB.
    use_large_scale : bool  Whether to apply large-scale fading.
    label       : int    1 = H1 (PU present), 0 = H0 (PU absent).

    Returns
    -------
    X : ndarray, shape (M, N), complex   Received signal matrix.
    """
    sigma2_n = noisy_sigma2(1.0, noise_uncertainty_dB)   # noise power
    snr_linear = 10 ** (snr_db / 10)
    sigma2_s = snr_linear * sigma2_n                      # signal power

    # Additive noise for all antennas
    W = awgn((M, N), sigma2_n)

    if label == 0:
        return W

    # PU signal — i.i.d. Gaussian (standard assumption in all three papers)
    s = np.sqrt(sigma2_s / 2) * (np.random.randn(N) + 1j * np.random.randn(N))

    # Large-scale fading coefficient (scalar per sample)
    if use_large_scale:
        kappa = large_scale_fading(N)                     # shape (N,)
        s = kappa * s

    # Small-scale fading: one coefficient per antenna per sensing period
    if fading == 'rayleigh':
        h = rayleigh_channel(M)
    elif fading == 'rician':
        h = rician_channel(M, k0=1.0)
    elif fading == 'nakagami':
        h = nakagami_channel(M, m=0.8)
    else:   # 'none' — no fading (AWGN only)
        h = np.ones(M, dtype=complex)

    # Normalize channel so E[|h|^2] ≈ 1
    h = h / (np.abs(h) + 1e-12)

    # Received signal: h_m * s(n) + w_m(n)
    X = np.outer(h, s) + W          # shape (M, N)
    return X


# ---------------------------------------------------------------------------
# 4.  Multi-SU, multi-antenna sensing matrices  (GCN-CSS model)
# ---------------------------------------------------------------------------

def generate_rss_matrix(S: int, M: int, N: int, snr_db: float,
                         hidden_nodes: int = 0,
                         fading_mix: bool = True,
                         imperfect_reporting: bool = False,
                         label: int = 1) -> np.ndarray:
    """
    Build the sensing matrix T ∈ ℝ^{(S-ζ) × M} used by GCN-CSS (Janu et al.).

    Each entry T_s^m = (1/N) * Σ_n |y_s^m(n)|^2  (accumulated RSS).

    Parameters
    ----------
    S           : int  Total number of secondary users.
    M           : int  Antennas per SU.
    N           : int  Observation samples per sensing period.
    snr_db      : float  SNR in dB.
    hidden_nodes: int  Number of SUs that are 'hidden' (not reporting).
    fading_mix  : bool  Mix Rayleigh, Rician, Weibull across antennas (True)
                         or use only Rician (False).
    imperfect_reporting : bool  Apply fading on the SU→FC reporting channel.
    label       : int  1 = H1, 0 = H0.

    Returns
    -------
    T : ndarray, shape (S - hidden_nodes, M), float
        Sensing matrix (accumulated RSS values).
    """
    active_SUs = S - hidden_nodes
    T = np.zeros((active_SUs, M), dtype=float)

    sigma2_n = 1.0
    snr_linear = 10 ** (snr_db / 10)
    sigma2_s = snr_linear * sigma2_n

    # Fading parameter pools (Table I of Janu et al.)
    rayleigh_sigmas = [0.58, 0.60, 0.61, 0.62, 0.65]
    rician_k0s = [0.0, 0.3, 0.4, 0.5, 0.55]
    weibull_mws = [2.0, 2.5, 3.0, 3.5, 4.0]

    for s in range(active_SUs):
        # PU signal (same source, independent per sensing period)
        if label == 1:
            s_pu = np.sqrt(sigma2_s / 2) * (
                np.random.randn(N) + 1j * np.random.randn(N))
        for m in range(M):
            # --- Sensing channel fading ---
            if label == 1:
                if fading_mix:
                    # Randomly pick a fading type for this antenna (Table I)
                    fading_type = np.random.choice(['rayleigh', 'rician', 'weibull'])
                    if fading_type == 'rayleigh':
                        h = rayleigh_channel(1, sigma=np.random.choice(rayleigh_sigmas))[0]
                    elif fading_type == 'rician':
                        h = rician_channel(1, k0=np.random.choice(rician_k0s))[0]
                    else:
                        h = weibull_channel(1, mw=np.random.choice(weibull_mws))[0]
                else:
                    h = rician_channel(1, k0=np.random.choice(rician_k0s))[0]
                # Received signal at antenna m of SU s
                y = h * s_pu + awgn(N, sigma2_n)
            else:
                y = awgn(N, sigma2_n)

            # --- Imperfect reporting channel ---
            # SU forwards its measured signal to FC through a fading channel
            if imperfect_reporting:
                h_r = rayleigh_channel(1)[0]   # reporting channel gain
                y = h_r * y + awgn(N, sigma2_n)

            # Accumulated RSS (energy detector statistic)
            T[s, m] = np.mean(np.abs(y) ** 2)

    return T


# ---------------------------------------------------------------------------
# 5.  Sample covariance matrix  (SM-GIN / SCM-GNN)
# ---------------------------------------------------------------------------

def sample_covariance(X: np.ndarray) -> np.ndarray:
    """
    Compute the sample covariance matrix R_x = (1/N) * X @ X^H.

    Parameters
    ----------
    X : ndarray, shape (M, N), complex

    Returns
    -------
    R : ndarray, shape (M, M), complex
    """
    N = X.shape[1]
    return (X @ X.conj().T) / N


def covariance_smooth_factor(X: np.ndarray, zeta: int = 4) -> np.ndarray:
    """
    Compute the covariance matrix with smooth factor R_y(N) ∈ ℝ^{ζM × ζM},
    as defined in SCM-GNN (Dong et al., Eq. 7).

    The smooth factor ζ controls the window size of a rectangular window
    that slides over the received data:
      ỹ(t) = [y(t)^T, y(t-1)^T, ..., y(t-ζ+1)^T]^T   (ζM × 1)
      R_y(N) = (1/N') * Σ_t  ỹ(t) * ỹ(t)^H

    This matrix stacks ζ×ζ blocks where each block is a time-delay
    cross-covariance matrix R̂_y(τ1, τ2) ∈ ℝ^{M × M}.

    Parameters
    ----------
    X    : ndarray, shape (M, N), complex   Received signal matrix.
    zeta : int  Smooth factor (number of time delays stacked).

    Returns
    -------
    Ry : ndarray, shape (ζM, ζM), real   Covariance matrix with smooth factor.
    """
    M, N = X.shape
    size = zeta * M
    Ry = np.zeros((size, size), dtype=float)

    # Build ζ×ζ block matrix; each block is M×M cross-covariance
    for tau1 in range(zeta):
        for tau2 in range(zeta):
            # Time-delay cross-covariance R̂_y(τ1, τ2)
            t_start = max(tau1, tau2)
            t_end = N
            n_eff = t_end - t_start
            if n_eff <= 0:
                block = np.zeros((M, M))
            else:
                Y1 = X[:, t_start - tau1: t_end - tau1]   # shape (M, n_eff)
                Y2 = X[:, t_start - tau2: t_end - tau2]   # shape (M, n_eff)
                block = np.real((Y1 @ Y2.conj().T) / n_eff)
            Ry[tau1*M:(tau1+1)*M, tau2*M:(tau2+1)*M] = block

    return Ry


# ---------------------------------------------------------------------------
# 6.  Full dataset builders
# ---------------------------------------------------------------------------

def build_css_dataset(n_samples: int, S: int = 15, M: int = 15, N: int = 500,
                       snr_db: float = -12.0, hidden_nodes_list=None,
                       fading_mix: bool = True,
                       imperfect_reporting: bool = False):
    """
    Build the GCN-CSS dataset of sensing matrices (Janu et al.).

    Half the samples are H1 (PU present), half H0 (PU absent).

    Parameters
    ----------
    n_samples        : int    Total samples (half H1, half H0).
    S, M, N          : int    #SUs, #antennas, #observations.
    snr_db           : float  SNR in dB.
    hidden_nodes_list: list   e.g. [0, 2, 4] — varies per sample randomly.
    fading_mix       : bool   Mix fading types if True.
    imperfect_reporting : bool  Imperfect SU→FC channel.

    Returns
    -------
    matrices : list of ndarray   Variable-size sensing matrices.
    labels   : ndarray, shape (n_samples,)  0/1 labels.
    """
    if hidden_nodes_list is None:
        hidden_nodes_list = [0, 2, 4]

    matrices, labels = [], []
    half = n_samples // 2

    for label in [1, 0]:
        for _ in range(half):
            zeta = int(np.random.choice(hidden_nodes_list))
            T = generate_rss_matrix(S, M, N, snr_db,
                                    hidden_nodes=zeta,
                                    fading_mix=fading_mix,
                                    imperfect_reporting=imperfect_reporting,
                                    label=label)
            matrices.append(T)
            labels.append(label)

    labels = np.array(labels, dtype=int)
    return matrices, labels


def build_single_su_dataset(n_samples: int, M: int = 28, N: int = 100,
                              snr_db: float = -12.0, fading: str = 'rayleigh',
                              noise_uncertainty_dB: float = 0.0,
                              use_large_scale: bool = False,
                              stat: str = 'raw'):
    """
    Build a dataset for single-SU models (SM-GIN / SCM-GNN).

    Parameters
    ----------
    n_samples  : int   Total samples.
    M          : int   Antennas.
    N          : int   Samples per sensing period.
    snr_db     : float SNR.
    fading     : str   Fading model.
    noise_uncertainty_dB : float  Noise uncertainty.
    use_large_scale : bool  Large-scale fading.
    stat       : str   'raw'      → return raw X (M×N)
                       'cov'      → return sample covariance (M×M)
                       'cov_smooth' → return Ry with ζ=4 (4M×4M)

    Returns
    -------
    data   : list of ndarray   One array per sample.
    labels : ndarray, shape (n_samples,)
    """
    data, labels = [], []
    half = n_samples // 2

    for label in [1, 0]:
        for _ in range(half):
            X = generate_single_su_signal(M, N, snr_db,
                                          fading=fading,
                                          noise_uncertainty_dB=noise_uncertainty_dB,
                                          use_large_scale=use_large_scale,
                                          label=label)
            if stat == 'raw':
                data.append(X)
            elif stat == 'cov':
                data.append(sample_covariance(X))
            elif stat == 'cov_smooth':
                data.append(covariance_smooth_factor(X, zeta=4))
            labels.append(label)

    return data, np.array(labels, dtype=int)


# ---------------------------------------------------------------------------
# 7.  Train / test split
# ---------------------------------------------------------------------------

def train_test_split(data, labels, test_ratio: float = 0.25, seed: int = 42):
    """
    Shuffle and split data into train/test sets.

    Parameters
    ----------
    data       : list    Input data (matrices or arrays).
    labels     : ndarray Shape (N,).
    test_ratio : float   Fraction for test set.
    seed       : int     Random seed.

    Returns
    -------
    (train_data, train_labels, test_data, test_labels)
    """
    rng = np.random.default_rng(seed)
    n = len(labels)
    idx = rng.permutation(n)
    split = int(n * (1 - test_ratio))
    tr_idx, te_idx = idx[:split], idx[split:]
    train_data = [data[i] for i in tr_idx]
    test_data = [data[i] for i in te_idx]
    return train_data, labels[tr_idx], test_data, labels[te_idx]

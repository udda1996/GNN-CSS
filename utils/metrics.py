"""
metrics.py
==========
Evaluation metrics and classical baseline detectors for spectrum sensing.

Metrics:
  - ROC curve  (Pd vs Pf)
  - Area Under ROC Curve (AUC)
  - Pd vs SNR  (at fixed Pf)

Classical baselines:
  - Energy Detector (ED)           — Urkowitz 1967
  - Maximum Eigenvalue Detector (MED)  — Zeng et al. 2008
  - CAV Detector                   — Zeng & Liang 2009
  - ANN baseline (2-layer MLP)     — for comparison with Janu et al.
"""

import numpy as np
from scipy.special import gammainc, gammaincc


# ---------------------------------------------------------------------------
# ROC curve computation
# ---------------------------------------------------------------------------

def compute_roc(scores: np.ndarray, labels: np.ndarray,
                n_thresholds: int = 200) -> tuple:
    """
    Compute Receiver Operating Characteristic (ROC) curve.

    Sweeps a threshold γ over [min(scores), max(scores)] and computes
    (Pf, Pd) pairs.

    Parameters
    ----------
    scores   : ndarray, shape (N,)  Detection test statistics
               (higher score → more likely H1).
    labels   : ndarray, shape (N,)  Ground truth labels (1=H1, 0=H0).
    n_thresholds : int  Number of threshold values to sweep.

    Returns
    -------
    pf_arr : ndarray, shape (n_thresholds,)  False alarm probabilities.
    pd_arr : ndarray, shape (n_thresholds,)  Detection probabilities.
    """
    thresholds = np.linspace(scores.min(), scores.max(), n_thresholds)

    h1_mask = (labels == 1)
    h0_mask = (labels == 0)
    n_h1 = h1_mask.sum()
    n_h0 = h0_mask.sum()

    pf_arr = np.zeros(n_thresholds)
    pd_arr = np.zeros(n_thresholds)

    for i, gamma in enumerate(thresholds):
        # Decision: H1 if score >= gamma
        decisions = (scores >= gamma).astype(int)
        pd_arr[i] = decisions[h1_mask].mean() if n_h1 > 0 else 0.0
        pf_arr[i] = decisions[h0_mask].mean() if n_h0 > 0 else 0.0

    # Sort by ascending Pf for plotting
    sort_idx = np.argsort(pf_arr)
    return pf_arr[sort_idx], pd_arr[sort_idx]


def auc(pf_arr: np.ndarray, pd_arr: np.ndarray) -> float:
    """
    Compute Area Under ROC Curve using the trapezoidal rule.

    Parameters
    ----------
    pf_arr : ndarray  False alarm probabilities (x-axis), sorted ascending.
    pd_arr : ndarray  Detection probabilities (y-axis).

    Returns
    -------
    auc_val : float  AUC in [0, 1].  Perfect = 1.0, random = 0.5.
    """
    return float(np.trapezoid(pd_arr, pf_arr))


def pd_at_fixed_pf(scores: np.ndarray, labels: np.ndarray,
                   target_pf: float = 0.1) -> float:
    """
    Find the detection probability Pd achievable at a target false alarm Pf.

    Implements the Monte-Carlo threshold approach from all three papers:
    set threshold on H0 scores, then evaluate Pd on H1 scores.

    Parameters
    ----------
    scores     : ndarray, shape (N,)  Test statistics (higher → H1).
    labels     : ndarray, shape (N,)  Ground truth labels.
    target_pf  : float  Desired false alarm probability.

    Returns
    -------
    pd : float  Detection probability at the given Pf.
    """
    h0_scores = scores[labels == 0]
    h1_scores = scores[labels == 1]

    if len(h0_scores) == 0 or len(h1_scores) == 0:
        return 0.0

    # Sort H0 scores in descending order, pick threshold at rank (1-Pf)*N_H0
    h0_sorted = np.sort(h0_scores)[::-1]
    Ln = len(h0_sorted)
    idx = int(round((1 - target_pf) * Ln))
    idx = min(idx, Ln - 1)
    gamma = h0_sorted[idx]

    # Pd = fraction of H1 samples with score >= gamma
    pd = (h1_scores >= gamma).mean()
    return float(pd)


# ---------------------------------------------------------------------------
# Classical baseline detectors
# ---------------------------------------------------------------------------

class EnergyDetector:
    """
    Energy Detector (ED) — Urkowitz (1967).

    Test statistic: T_ED = (1/MN) * Σ_m Σ_n |x_m(n)|^2
    Under H0: T_ED ~ (σ²_n / MN) * χ²(2MN)   (scaled chi-squared)

    The threshold γ = σ²_n * (1 + z_{1-Pf} / sqrt(MN))  for large MN.

    In this data-driven context, we compute T_ED for all samples
    and use it as a test statistic for ROC analysis.
    """

    def compute_statistic(self, X: np.ndarray) -> float:
        """
        Compute energy statistic for signal matrix X ∈ ℂ^{M × N}.

        Parameters
        ----------
        X : ndarray, shape (M, N), complex or real.

        Returns
        -------
        T_ED : float  Energy statistic.
        """
        return float(np.mean(np.abs(X) ** 2))

    def compute_statistics(self, signals: list) -> np.ndarray:
        return np.array([self.compute_statistic(X) for X in signals])


class MaxEigenvalueDetector:
    """
    Maximum Eigenvalue Detector (MED) — Zeng, Koh, Liang (ICC 2008).

    Test statistic: T_MED = λ_max(R̂_x)
    where R̂_x = (1/N) * X @ X^H is the sample covariance matrix.

    Intuition: Under H1, the largest eigenvalue grows above the noise
    floor due to the rank-1 (or low-rank) PU signal contribution.
    """

    def compute_statistic(self, X: np.ndarray) -> float:
        """
        Parameters
        ----------
        X : ndarray, shape (M, N), complex

        Returns
        -------
        T_MED : float  Maximum eigenvalue.
        """
        N = X.shape[1]
        Rx = (X @ X.conj().T) / N                     # sample covariance
        eigenvalues = np.linalg.eigvalsh(np.real(Rx))  # real symmetric
        return float(eigenvalues.max())

    def compute_statistics(self, signals: list) -> np.ndarray:
        return np.array([self.compute_statistic(X) for X in signals])


class CAVDetector:
    """
    Covariance Absolute Value (CAV) detector — Zeng & Liang (2009).

    Test statistic: T_CAV = Σ_{i≠j} |R̂_x[i,j]| / Σ_i R̂_x[i,i]
    = (sum of off-diagonal |covariance|) / (sum of diagonal = total energy)

    Under H0: off-diagonal elements are near zero (independent noise).
    Under H1: PU signal introduces correlation → off-diagonal grows.
    """

    def compute_statistic(self, X: np.ndarray) -> float:
        """
        Parameters
        ----------
        X : ndarray, shape (M, N), complex

        Returns
        -------
        T_CAV : float
        """
        M, N = X.shape
        Rx = np.real((X @ X.conj().T) / N)    # real sample covariance
        # Sum of absolute off-diagonal elements
        off_diag = np.sum(np.abs(Rx)) - np.trace(np.abs(Rx))
        diag_sum = np.trace(Rx)
        return float(off_diag / (diag_sum + 1e-12))

    def compute_statistics(self, signals: list) -> np.ndarray:
        return np.array([self.compute_statistic(X) for X in signals])


class RSSDetector:
    """
    Simple RSS sum detector for sensing matrices (used in GCN-CSS ablation).

    Test statistic: sum of all entries in the sensing matrix T.
    Equivalent to energy detection aggregated across all SUs and antennas.
    """

    def compute_statistic(self, T: np.ndarray) -> float:
        return float(T.sum())

    def compute_statistics(self, matrices: list) -> np.ndarray:
        return np.array([self.compute_statistic(T) for T in matrices])


# ---------------------------------------------------------------------------
# Simple ANN baseline (2-layer MLP for comparison with Janu et al.)
# ---------------------------------------------------------------------------

class ANNBaseline:
    """
    Simple 2-layer MLP baseline for spectrum sensing.

    Used by Janu et al. (Table II: ANN has 22,802 learnable params)
    and as a benchmark in all three papers.

    The input is the flattened sensing matrix or feature vector.
    Architecture: input → 100 → 2  (with ReLU, Softmax).
    """

    def __init__(self, input_dim: int, hidden: int = 100, seed: int = 42):
        rng = np.random.default_rng(seed)

        def glorot(a, b):
            lim = np.sqrt(6.0 / (a + b))
            return rng.uniform(-lim, lim, (a, b))

        self.W1 = glorot(input_dim, hidden)
        self.b1 = np.zeros(hidden)
        self.W2 = glorot(hidden, 2)
        self.b2 = np.zeros(2)
        self.threshold = 0.5

    def _relu(self, x):
        return np.maximum(0.0, x)

    def _softmax(self, x):
        e = np.exp(x - x.max())
        return e / e.sum()

    def forward(self, x: np.ndarray) -> np.ndarray:
        """x: shape (input_dim,). Returns probs shape (2,)."""
        h = self._relu(x @ self.W1 + self.b1)
        out = h @ self.W2 + self.b2
        return self._softmax(out)

    def predict_scores(self, data: list) -> np.ndarray:
        scores = []
        for item in data:
            x = np.real(item).flatten().astype(float)
            probs = self.forward(x)
            scores.append(probs[0] / (probs[1] + 1e-12))   # likelihood ratio
        return np.array(scores)

    def calibrate_threshold(self, h0_data: list, target_pf: float = 0.1):
        scores_h0 = self.predict_scores(h0_data)
        scores_sorted = np.sort(scores_h0)[::-1]
        Ln = len(scores_sorted)
        idx = int(round((1 - target_pf) * Ln))
        idx = min(idx, Ln - 1)
        self.threshold = scores_sorted[idx]

    def train(self, data: list, labels: np.ndarray,
              lr: float = 0.01, epochs: int = 50, verbose: bool = True):
        losses = []
        n = len(data)
        eps = 1e-7
        for epoch in range(epochs):
            epoch_loss = 0.0
            for i in np.random.permutation(n):
                x = np.real(data[i]).flatten().astype(float)
                y = labels[i]
                probs = self.forward(x)
                loss = -np.log(probs[y] + eps)
                epoch_loss += loss
                # Backprop through softmax + cross-entropy
                grad = probs.copy();  grad[y] -= 1.0
                # Gradient W2
                h1 = self._relu(x @ self.W1 + self.b1)
                self.W2 -= lr * np.outer(h1, grad)
                self.b2 -= lr * grad
                # Gradient W1 (ReLU gate)
                dh = (self.W2 @ grad) * (h1 > 0)
                self.W1 -= lr * np.outer(x, dh)
                self.b1 -= lr * dh
            avg = epoch_loss / n
            losses.append(avg)
            if verbose and (epoch % 10 == 0 or epoch == epochs - 1):
                print(f"  [ANN]     Epoch {epoch+1:3d}/{epochs}  "
                      f"loss = {avg:.4f}")
        return losses

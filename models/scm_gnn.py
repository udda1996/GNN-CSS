"""
scm_gnn.py
==========
SCM-GNN: Graph Neural Network-based Multi-Antenna Spectrum Sensing
(Dong, Zhang, Cheng, Wang — IEEE TCCN, Vol.11 No.1, February 2025)

Key innovations:
  1. **Covariance matrix with smooth factor** R_y(N) ∈ ℝ^{ζM × ζM}:
     Richer test statistic that encodes auto-covariance, cross-covariance,
     auto-correlation, and cross-correlation features across time delays.
     ζ = smooth factor (controls how many time-delayed blocks are stacked).

  2. **Patch embedding** (inspired by Vision Transformer ViT):
     A single convolutional layer extracts features from non-overlapping
     patches of R_y, mapping each block to a graph node.  Each node's
     physical meaning = a time-delay covariance matrix R̂_y(τ1, τ2).

  3. **ChebNet II** graph convolution (He et al., 2022):
     Improves over ChebNet by using Chebyshev interpolation for filter
     coefficients, avoiding overfitting.

  4. **SAGPool** (Self-Attention Graph Pooling, Lee et al., 2019):
     Learns to select the most important nodes via self-attention scores
     computed by a graph convolution.

  5. **Readout layer** with concatenation of mean and max pooling:
     Z_R = mean(nodes) || max(nodes)   (Eq. 20)
     This alleviates over-smoothing in deep GNNs.

Architecture (Fig. 2):
  R_y (ζM × ζM)
    ↓
  Patch Embedding (Conv, single layer)
    ↓  → Q node features, each ∈ ℝ^F
  ChebNet II layer 1  (F → 32)
    ↓
  ChebNet II layer 2  (32 → 64)
    ↓
  SAGPool (retain top η fraction of nodes)
    ↓
  Readout (mean || max) → ℝ^{2 × 64 = 128}
    ↓
  FC1 + ReLU  (128 → 64)
    ↓
  FC2 + Softmax  (64 → 2)

Test statistic (Eq. 27):
  T_GNN = G*_{H1}(S) / G*_{H0}(S)   (likelihood ratio)
"""

import numpy as np
from models.graph_construction import PatchEmbeddingGraph
from models.gcn_css import softmax, relu, FCLayer


# ---------------------------------------------------------------------------
# Chebyshev polynomials of the Laplacian  (used in ChebNet II)
# ---------------------------------------------------------------------------

def cheb_polynomials(L: np.ndarray, K: int) -> list:
    """
    Compute Chebyshev polynomials P_0, P_1, ..., P_{K-1} of Laplacian L.

    Recurrence (Eq. 14 in paper, standard Chebyshev):
      P_0(L) = I
      P_1(L) = L
      P_k(L) = 2L · P_{k-1}(L) − P_{k-2}(L)

    Parameters
    ----------
    L : ndarray, shape (Q, Q)  Normalised Laplacian.
    K : int  Number of terms (polynomial order K → K terms).

    Returns
    -------
    polys : list of K ndarrays, each shape (Q, Q).
    """
    Q = L.shape[0]
    polys = [np.eye(Q), L.copy()]
    for k in range(2, K):
        Pk = 2 * L @ polys[-1] - polys[-2]
        polys.append(Pk)
    return polys[:K]


def normalised_laplacian_from_adj(A: np.ndarray) -> np.ndarray:
    """Symmetric normalised Laplacian L = I − D^{-1/2} A D^{-1/2}.
    Handles isolated nodes (zero degree) by treating their inverse sqrt as 0.
    """
    A_hat = A + np.eye(A.shape[0])          # add self-loops to avoid isolated nodes
    degree = A_hat.sum(axis=1)
    D_inv_sqrt = np.diag(1.0 / np.sqrt(np.maximum(degree, 1e-12)))
    return np.eye(A_hat.shape[0]) - D_inv_sqrt @ A_hat @ D_inv_sqrt


# ---------------------------------------------------------------------------
# ChebNet II Layer
# ---------------------------------------------------------------------------

class ChebNetIILayer:
    """
    ChebNet II graph convolution layer (He et al., 2022 / Dong et al. Eq. 16).

    Filter coefficients:
      θ_k = (2 / (K+1)) * Σ_{j=0}^{K} θ̂_j · P_k(κ_j)
    where κ_j = cos((j + 0.5)π / (K+1))  are Chebyshev nodes.

    Layer update:
      Z^{l+1} = σ( (2/(K+1)) · Σ_k  [Σ_j θ̂_j · P_k(κ_j)] · P_k(L) · f(Z^l) )

    In our simplified implementation we use learnable weights θ̂_j directly
    as a vector of K scalars (one per polynomial term), which is equivalent
    to the full ChebNet II formulation when K is small.

    Parameters
    ----------
    in_features  : int  Input node feature dim.
    out_features : int  Output node feature dim.
    K            : int  Chebyshev polynomial order (paper uses K=2).
    seed         : int
    """

    def __init__(self, in_features: int, out_features: int,
                 K: int = 2, seed: int = 0):
        self.in_features = in_features
        self.out_features = out_features
        self.K = K

        rng = np.random.default_rng(seed)
        limit = np.sqrt(6.0 / (in_features + out_features))

        # Learnable weight matrices for each Chebyshev term
        # W_k ∈ ℝ^{in × out}  for k = 0, ..., K-1
        self.weights = [
            rng.uniform(-limit, limit, (in_features, out_features))
            for _ in range(K)
        ]
        # MLP inside ChebNet II: applied to input features before graph conv
        # (simplified: single linear layer here)
        self.W_mlp = rng.uniform(-limit, limit, (in_features, in_features))

    def forward(self, L: np.ndarray, Z: np.ndarray,
                polys: list = None) -> np.ndarray:
        """
        Parameters
        ----------
        L     : ndarray, shape (Q, Q)  Normalised Laplacian.
        Z     : ndarray, shape (Q, in_features)  Input node features.
        polys : list  Pre-computed Chebyshev polynomials (optional, for speed).

        Returns
        -------
        Z_out : ndarray, shape (Q, out_features)
        """
        if polys is None:
            polys = cheb_polynomials(L, self.K)

        # MLP function f(Z) applied before graph convolution (Eq. 16)
        Z_mlp = relu(Z @ self.W_mlp)                 # shape (Q, in_features)

        # Accumulate weighted Chebyshev polynomial convolutions
        # Z_out = Σ_{k=0}^{K-1}  P_k(L) · Z_mlp · W_k
        Z_out = np.zeros((Z.shape[0], self.out_features))
        for k in range(self.K):
            conv_k = polys[k] @ Z_mlp                # (Q, in_features)
            Z_out += conv_k @ self.weights[k]         # (Q, out_features)

        # Scale factor (2 / (K+1)) from ChebNet II
        Z_out = (2.0 / (self.K + 1)) * Z_out
        return relu(Z_out)


# ---------------------------------------------------------------------------
# SAGPool (Self-Attention Graph Pooling)
# ---------------------------------------------------------------------------

class SAGPool:
    """
    Self-Attention Graph Pooling layer (Lee et al., 2019 / Dong et al. Eq. 17–19).

    Steps:
      1. Compute self-attention scores D = tanh(ChebConv(Z) · Θ_att)
      2. Select top-ηQ nodes by score (top-rank method)
      3. Mask remaining features:  Z_new = Z[idx] ⊙ D[idx]
      4. Update adjacency:  A_new = A[idx, :][:, idx]

    Parameters
    ----------
    in_features : int   Input feature dimension.
    eta         : float  Fraction of nodes to keep (0 < η ≤ 1).
    K           : int   Chebyshev order for attention computation.
    seed        : int
    """

    def __init__(self, in_features: int, eta: float = 0.5,
                 K: int = 2, seed: int = 0):
        self.eta = eta
        rng = np.random.default_rng(seed)
        limit = np.sqrt(6.0 / (in_features + 1))
        # Attention parameter Θ_att ∈ ℝ^{F × 1}
        self.theta_att = rng.uniform(-limit, limit, (in_features, 1))
        self.K = K

    def forward(self, L: np.ndarray, A: np.ndarray,
                Z: np.ndarray) -> tuple:
        """
        Parameters
        ----------
        L : ndarray, shape (Q, Q)   Normalised Laplacian.
        A : ndarray, shape (Q, Q)   Adjacency matrix.
        Z : ndarray, shape (Q, F)   Node features.

        Returns
        -------
        Z_pool : ndarray, shape (ηQ, F)   Pooled node features.
        A_pool : ndarray, shape (ηQ, ηQ)  Pooled adjacency.
        idx    : ndarray, shape (ηQ,)     Indices of retained nodes.
        """
        Q = Z.shape[0]
        keep = max(1, int(self.eta * Q))

        # Self-attention scores via graph convolution (Eq. 17)
        polys = cheb_polynomials(L, self.K)
        Z_conv = np.zeros_like(Z)
        for k in range(self.K):
            Z_conv += polys[k] @ Z
        scores = np.tanh(Z_conv @ self.theta_att).squeeze()   # shape (Q,)

        # Top-rank: retain top ηQ nodes (Eq. 18)
        idx = np.argsort(scores)[::-1][:keep]
        idx = np.sort(idx)                             # maintain order

        # Mask: element-wise scale retained node features by their scores (Eq. 19)
        Z_pool = Z[idx] * scores[idx, np.newaxis]     # shape (ηQ, F)
        A_pool = A[np.ix_(idx, idx)]                  # shape (ηQ, ηQ)

        return Z_pool, A_pool, idx


# ---------------------------------------------------------------------------
# Readout layer
# ---------------------------------------------------------------------------

def readout(Z: np.ndarray) -> np.ndarray:
    """
    Readout layer: concatenate mean and max pooling (Eq. 20).

    Z : ndarray, shape (Q, F)
    Returns ndarray, shape (2F,)
    """
    mean_pool = Z.mean(axis=0)      # (F,)
    max_pool  = Z.max(axis=0)       # (F,)
    return np.concatenate([mean_pool, max_pool])   # (2F,)


# ---------------------------------------------------------------------------
# SCM-GNN Model
# ---------------------------------------------------------------------------

class SCMGNN:
    """
    Full SCM-GNN model (Dong et al., IEEE TCCN 2025).

    Parameters
    ----------
    M       : int   Number of receive antennas.
    zeta    : int   Smooth factor for covariance matrix.
    n_patch : int   Patch size for patch embedding (default: M).
    s_patch : int   Patch stride (default: M).
    K       : int   ChebNet II polynomial order.
    eta     : float SAGPool node retention ratio.
    hidden_dims : list  ChebNet II output dims per layer.
    fc_dims : list  FC layer dims.
    seed    : int
    """

    def __init__(self, M: int = 8, zeta: int = 8,
                 n_patch: int = None, s_patch: int = None,
                 K: int = 2, eta: float = 0.5,
                 hidden_dims: list = None, fc_dims: list = None,
                 seed: int = 42):
        self.M = M
        self.zeta = zeta

        n_patch = n_patch or M
        s_patch = s_patch or M

        if hidden_dims is None:
            hidden_dims = [32, 64]      # Table I (Dong et al.)
        if fc_dims is None:
            fc_dims = [64, 2]           # Readout→FC1(64)→FC2(2)

        # Graph builder from covariance with smooth factor
        self.graph_builder = PatchEmbeddingGraph(n_patch=n_patch,
                                                 s_patch=s_patch)

        # Determine initial node feature dimension from patch size
        # When NPatch = SPatch = M → each patch is M×M → F = M^2
        self.F_init = n_patch * n_patch

        # ChebNet II layers
        dims = [self.F_init] + hidden_dims
        self.cheb_layers = [
            ChebNetIILayer(dims[i], dims[i+1], K=K, seed=seed+i)
            for i in range(len(hidden_dims))
        ]

        # SAGPool after last ChebNet layer
        self.sagpool = SAGPool(in_features=hidden_dims[-1],
                               eta=eta, K=K, seed=seed+50)

        # FC layers  (input dim = 2 * hidden_dims[-1] due to readout concat)
        fc_in = 2 * hidden_dims[-1]
        self.fc_layers = []
        for j, fc_out in enumerate(fc_dims):
            act = relu if j < len(fc_dims) - 1 else None
            self.fc_layers.append(FCLayer(fc_in, fc_out, activation=act,
                                          seed=seed+100+j))
            fc_in = fc_out

        self.threshold = 0.5

    def _forward_one(self, Ry: np.ndarray):
        """
        Forward pass for one covariance matrix with smooth factor.

        Parameters
        ----------
        Ry : ndarray, shape (ζM, ζM)   Covariance matrix w/ smooth factor.

        Returns
        -------
        probs : ndarray, shape (2,)   [P(H1|S), P(H0|S)]
        score : float                  T_GNN = P(H1) / P(H0)  (Eq. 27)
        """
        # Step 1: Build patch-embedding graph from R_y
        X_nodes, A, Q = self.graph_builder.build(Ry, M=self.M)
        # X_nodes: (Q, F_init), A: (Q, Q)

        # Step 2: Normalised Laplacian for graph convolution
        L = normalised_laplacian_from_adj(A)     # (Q, Q)

        # Step 3: Pre-compute Chebyshev polynomials for efficiency
        max_K = max(layer.K for layer in self.cheb_layers)
        polys = cheb_polynomials(L, max_K)

        # Step 4: Stack ChebNet II layers
        Z = X_nodes.copy()                       # (Q, F_init)
        for layer in self.cheb_layers:
            polys_k = cheb_polynomials(L, layer.K)
            Z = layer.forward(L, Z, polys=polys_k)   # (Q, hidden_dim)

        # Step 5: SAGPool — select important nodes
        Z_pool, A_pool, idx = self.sagpool.forward(L, A, Z)

        # Step 6: Readout — mean || max aggregation (Eq. 20)
        Z_read = readout(Z_pool)                 # shape (2 * hidden_dims[-1],)

        # Step 7: FC layers → 2-class logits
        h = Z_read
        for fc in self.fc_layers:
            h = fc.forward(h)

        # Step 8: Softmax → class probabilities
        probs = softmax(h)                       # [P(H1), P(H0)]

        # Test statistic: likelihood ratio (Eq. 27)
        score = probs[0] / (probs[1] + 1e-12)

        return probs, score

    def predict_scores(self, cov_matrices: list) -> np.ndarray:
        """Compute T_GNN for a list of covariance matrices."""
        return np.array([self._forward_one(Ry)[1] for Ry in cov_matrices])

    def predict(self, cov_matrices: list) -> np.ndarray:
        """Binary prediction using self.threshold."""
        scores = self.predict_scores(cov_matrices)
        return (scores >= self.threshold).astype(int)

    def calibrate_threshold(self, h0_matrices: list, target_pf: float = 0.1):
        """
        Monte-Carlo threshold calibration (Algorithm 1 in Dong et al.).

        Collect T_GNN | H0, sort descending, pick γ = T[floor(Pf * Υ)].
        """
        scores_h0 = self.predict_scores(h0_matrices)
        scores_sorted = np.sort(scores_h0)[::-1]    # descending
        Upsilon = len(scores_sorted)
        idx = int(np.floor(target_pf * Upsilon))
        idx = max(0, min(idx, Upsilon - 1))
        self.threshold = scores_sorted[idx]

    def train(self, cov_matrices: list, labels: np.ndarray,
              lr: float = 0.005, epochs: int = 30, verbose: bool = True):
        """
        Train SCM-GNN (simplified gradient on last FC layer).

        Parameters
        ----------
        cov_matrices : list   R_y matrices, one per sample.
        labels       : ndarray  Binary labels, shape (N,).
        lr           : float   Learning rate.
        epochs       : int     Training epochs.
        verbose      : bool    Print loss.

        Returns
        -------
        losses : list of float
        """
        losses = []
        n = len(cov_matrices)
        eps_log = 1e-7

        for epoch in range(epochs):
            epoch_loss = 0.0
            idx_perm = np.random.permutation(n)
            for i in idx_perm:
                Ry, y = cov_matrices[i], labels[i]
                probs, _ = self._forward_one(Ry)

                loss = -np.log(probs[y] + eps_log)
                epoch_loss += loss

                # Gradient w.r.t. last FC layer (simplified)
                grad_out = probs.copy()
                grad_out[y] -= 1.0

                # Re-run to get penultimate representation
                X_nodes, A, Q = self.graph_builder.build(Ry, M=self.M)
                L = normalised_laplacian_from_adj(A)
                Z = X_nodes.copy()
                for layer in self.cheb_layers:
                    polys_k = cheb_polynomials(L, layer.K)
                    Z = layer.forward(L, Z, polys=polys_k)
                Z_pool, A_pool, _ = self.sagpool.forward(L, A, Z)
                h = readout(Z_pool)
                for fc in self.fc_layers[:-1]:
                    h = fc.forward(h)

                last_fc = self.fc_layers[-1]
                last_fc.W -= lr * np.outer(h, grad_out)
                last_fc.b -= lr * grad_out

            avg_loss = epoch_loss / n
            losses.append(avg_loss)
            if verbose and (epoch % 10 == 0 or epoch == epochs - 1):
                print(f"  [SCM-GNN] Epoch {epoch+1:3d}/{epochs}  "
                      f"loss = {avg_loss:.4f}")

        return losses

    def __repr__(self):
        return (f"SCMGNN(M={self.M}, zeta={self.zeta}, "
                f"cheb_layers={len(self.cheb_layers)})")

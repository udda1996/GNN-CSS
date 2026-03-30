"""
graph_construction.py
=====================
Graph construction methods for GNN-based Spectrum Sensing.

Three distinct graph construction strategies, one per paper:

  1. RBF-based graph (GCN-CSS, Janu et al.)
     ─ Nodes  : each antenna of each SU → total P = S·M nodes
     ─ Features: accumulated RSS  (scalar per node)
     ─ Edges  : radial basis function (RBF) of Euclidean distance between
                node feature vectors

  2. Similarity-Measure graph (SM-GIN, Li et al.)
     ─ Nodes  : each receive antenna  → total M nodes
     ─ Features: diagonal of weight matrix (self-similarity score)
     ─ Edges  : threshold on SM = 2(1 − R_x)  between antenna pairs

  3. Patch-Embedding graph (SCM-GNN, Dong et al.)
     ─ Nodes  : non-overlapping patches of the covariance matrix
     ─ Features: patch features extracted by a single conv kernel (simulated
                 here by vectorising each patch)
     ─ Edges  : cosine similarity between node feature vectors
"""

import numpy as np


# ---------------------------------------------------------------------------
# Shared utilities
# ---------------------------------------------------------------------------

def normalised_laplacian(A: np.ndarray) -> np.ndarray:
    """
    Compute the symmetrically normalised Laplacian:
      L_sym = I - D^{-1/2} A D^{-1/2}

    Used by GCN-CSS (spectral graph convolution, Kipf & Welling 2016).

    Parameters
    ----------
    A : ndarray, shape (P, P)  Adjacency matrix (non-negative, symmetric).

    Returns
    -------
    L_sym : ndarray, shape (P, P)
    """
    degree = A.sum(axis=1)                           # D diagonal
    D_inv_sqrt = np.diag(1.0 / np.sqrt(degree + 1e-12))
    I = np.eye(A.shape[0])
    return I - D_inv_sqrt @ A @ D_inv_sqrt


def chebyshev_polynomials(L_norm: np.ndarray, K: int = 3) -> list:
    """
    Pre-compute Chebyshev polynomials T_0, T_1, ..., T_K of the
    normalised Laplacian  (Hammond et al. 2011 / Kipf & Welling 2016).

    T_0(L) = I
    T_1(L) = L
    T_k(L) = 2L * T_{k-1}(L) − T_{k-2}(L)

    The normalised Laplacian used here is:
      L_norm = (2 / λ_max) * L_sym − I,   with λ_max ≈ 2

    which simplifies to  L_norm = L_sym − I  for K=1 in Kipf & Welling.

    Parameters
    ----------
    L_norm : ndarray, shape (P, P)  Normalised Laplacian.
    K      : int                    Polynomial order.

    Returns
    -------
    polys : list of K+1 arrays, each shape (P, P).
    """
    P = L_norm.shape[0]
    polys = [np.eye(P), L_norm.copy()]
    for k in range(2, K + 1):
        Tk = 2 * L_norm @ polys[-1] - polys[-2]
        polys.append(Tk)
    return polys


# ---------------------------------------------------------------------------
# 1. RBF-based Graph  (GCN-CSS — Janu et al.)
# ---------------------------------------------------------------------------

class RBFGraph:
    """
    Builds the graph G = (V, A, E) from a sensing matrix T ∈ ℝ^{P × F}
    where P = (S − ζ) × M and F = 1 (RSS value per antenna).

    Adjacency matrix element (Eq. 9 in Janu et al.):
      A_{ij} = exp(−‖x_i − x_j‖² / ρ²)

    Parameters
    ----------
    rho : float  RBF bandwidth parameter.
    """

    def __init__(self, rho: float = 1.0):
        self.rho = rho

    def build(self, T: np.ndarray):
        """
        Construct graph from sensing matrix.

        Parameters
        ----------
        T : ndarray, shape (active_SUs, M)  Sensing matrix (RSS values).

        Returns
        -------
        X : ndarray, shape (P, 1)          Node features (RSS, column vector).
        A : ndarray, shape (P, P)          Adjacency matrix.
        L_sym : ndarray, shape (P, P)      Normalised Laplacian.
        """
        # Flatten row-major: rows = SUs, cols = antennas
        # Node i → antenna (i % M) of SU (i // M)
        P = T.shape[0] * T.shape[1]
        X = T.flatten(order='C').reshape(P, 1)     # shape (P, 1)

        # Pairwise squared Euclidean distances between scalar RSS values
        diff = X - X.T                              # (P, P) broadcast
        dist_sq = diff ** 2

        # RBF kernel adjacency
        A = np.exp(-dist_sq / (self.rho ** 2))
        np.fill_diagonal(A, 0.0)                   # no self-loops

        L_sym = normalised_laplacian(A)
        return X, A, L_sym


# ---------------------------------------------------------------------------
# 2. Similarity-Measure Graph  (SM-GIN — Li et al.)
# ---------------------------------------------------------------------------

class SimilarityMeasureGraph:
    """
    Builds graph from received signal matrix X ∈ ℂ^{M × N} using the
    Similarity Measure (SM) matrix r^2 ∈ ℝ^{M × M} (Li et al., Eq. 3):

      r²_{ξη} = Σ(x_ξ(n) − x_η(n))² / [Σx²_ξ(n) · Σx²_η(n)]

    Equivalently (using the covariance form, Eq. 6):
      r_CSS = 2(1 − R_x)   where R_x is the sample covariance matrix.

    Edge weight (Eq. 9):
      w_{ξη} = exp(−r²_{ξη} / τ)   if r_{ξη} ≤ κ, else 0

    Adjacency (Eq. 10):
      a_{ξη} = 1 if w_{ξη} > 0, else 0

    Node features = diagonal of W (self-similarity, Eq. 23).

    Parameters
    ----------
    tau   : float  Bandwidth for weight function.
    kappa : float  Distance threshold for edge connection.
    """

    def __init__(self, tau: float = 1.0, kappa: float = 1.8):
        self.tau = tau
        self.kappa = kappa

    def _similarity_matrix(self, X: np.ndarray) -> np.ndarray:
        """
        Compute SM matrix r² ∈ ℝ^{M × M} from received signal X ∈ ℂ^{M × N}.

        We use the covariance form:  r_CSS = 2(1 − Re(R_x))
        where R_x = (1/N) * X @ X^H  (normalised so diagonal ≈ 1).

        Returns
        -------
        r2 : ndarray, shape (M, M), real-valued  SM matrix.
        """
        M, N = X.shape
        X_real = np.real(X)
        # Normalise each row to unit energy
        energy = np.sqrt(np.sum(X_real**2, axis=1, keepdims=True)) + 1e-12
        X_norm = X_real / energy

        # Sample covariance of normalised signal (real part only)
        Rx_norm = (X_norm @ X_norm.T) / N     # shape (M, M)

        # SM matrix: r²_{ξη} = 2(1 − Rx_{ξη})
        r2 = 2.0 * (1.0 - Rx_norm)
        r2 = np.clip(r2, 0, None)             # ensure non-negative
        return r2

    def build(self, X: np.ndarray):
        """
        Construct graph from raw received signal matrix.

        Parameters
        ----------
        X : ndarray, shape (M, N), complex   Received signal.

        Returns
        -------
        F_node : ndarray, shape (M, 1)   Node features (diagonal of W).
        A      : ndarray, shape (M, M)   Binary adjacency matrix.
        W      : ndarray, shape (M, M)   Weight matrix (continuous edge weights).
        r2     : ndarray, shape (M, M)   Similarity measure matrix.
        """
        r2 = self._similarity_matrix(X)

        # Weight matrix W (Eq. 9)
        W = np.where(np.sqrt(r2) <= self.kappa,
                     np.exp(-r2 / self.tau),
                     0.0)
        np.fill_diagonal(W, np.exp(0.0))      # self-weight = 1

        # Binary adjacency (Eq. 10)
        A = (W > 0).astype(float)
        np.fill_diagonal(A, 0.0)              # no self-loops in adjacency

        # Node features = diagonal of W (each node's self-SM score)
        F_node = np.diag(W).reshape(-1, 1)    # shape (M, 1)

        return F_node, A, W, r2


# ---------------------------------------------------------------------------
# 3. Patch-Embedding Graph  (SCM-GNN — Dong et al.)
# ---------------------------------------------------------------------------

class PatchEmbeddingGraph:
    """
    Builds a graph from the covariance matrix with smooth factor
    R_y ∈ ℝ^{ζM × ζM} (Dong et al., Section III-B).

    Construction:
      1. Apply a patch embedding (single-conv) to R_y with kernel
         (N_patch × N_patch) and stride S_patch to get patches.
      2. Each patch → one graph node (physical meaning: a time-delay
         covariance sub-matrix).
      3. Adjacency A_{ij} = cosine_similarity(X_i, X_j)  (Eq. 11).

    Parameters
    ----------
    n_patch  : int  Patch (kernel) size.  Default = M (one block per delay).
    s_patch  : int  Stride size.          Default = M.
    """

    def __init__(self, n_patch: int = None, s_patch: int = None):
        self.n_patch = n_patch
        self.s_patch = s_patch

    def build(self, Ry: np.ndarray, M: int):
        """
        Construct graph from covariance matrix with smooth factor.

        Parameters
        ----------
        Ry : ndarray, shape (ζM, ζM)  Covariance matrix w/ smooth factor.
        M  : int                       Number of antennas (used to set defaults).

        Returns
        -------
        X_nodes : ndarray, shape (Q, F)  Node features.
        A       : ndarray, shape (Q, Q)  Adjacency matrix (cosine similarity).
        Q       : int                    Number of graph nodes.
        """
        n_patch = self.n_patch if self.n_patch is not None else M
        s_patch = self.s_patch if self.s_patch is not None else M

        size = Ry.shape[0]

        # Extract non-overlapping patches
        patches = []
        row = 0
        while row + n_patch <= size:
            col = 0
            while col + n_patch <= size:
                patch = Ry[row:row + n_patch, col:col + n_patch]
                patches.append(patch.flatten())       # vectorise patch
                col += s_patch
            row += s_patch

        if len(patches) == 0:
            # Fallback: treat entire matrix as one node
            patches = [Ry.flatten()]

        X_nodes = np.array(patches)                   # shape (Q, F)
        Q = X_nodes.shape[0]

        # Adjacency: cosine similarity between all pairs of node features
        # A_{ij} = X_i · X_j / (|X_i| |X_j|)
        norms = np.linalg.norm(X_nodes, axis=1, keepdims=True) + 1e-12
        X_norm = X_nodes / norms
        A = X_norm @ X_norm.T                         # shape (Q, Q)
        np.fill_diagonal(A, 0.0)                      # remove self-loops

        return X_nodes, A, Q

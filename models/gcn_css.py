"""
gcn_css.py
==========
GCN-CSS: Graph Convolution Network based Cooperative Spectrum Sensing
(Janu, Kumar, Singh — IEEE Transactions on Vehicular Technology, 2022)

Architecture (Fig. 2 in the paper):
  Input: variable-size graph (sensing matrix → graph with P = (S-ζ)M nodes)
    ↓
  GCNConv1 + ReLU  (1   → 32  features)
    ↓
  GCNConv2 + ReLU  (32  → 64  features)
    ↓
  GCNConv3 + ReLU  (64  → 128 features)
    ↓
  Global Sum Pooling  → fixed-size vector (128,)
    ↓
  FC1 + ReLU  (128 → 64)
    ↓
  FC2 + Softmax  (64 → 2)   → [P(H1|G), P(H0|G)]

Key idea: GCN propagation rule (Kipf & Welling 2016, Eq. 15 / 16):
  H^{l+1} = σ( D̃^{-1/2} Ã D̃^{-1/2}  H^{l}  W^{l} )
where Ã = A + I (add self-loops), D̃ is the corresponding degree matrix.

GCN-based test statistic (Eq. 28):
  β_GCN = h*_{H1}(G) / h*_{H0}(G)
Detection threshold γ set by Monte-Carlo to achieve desired P_f (Eq. 30).
"""

import numpy as np
from models.graph_construction import RBFGraph, normalised_laplacian


def relu(x: np.ndarray) -> np.ndarray:
    """Rectified Linear Unit activation: max(0, x)."""
    return np.maximum(0.0, x)


def softmax(x: np.ndarray) -> np.ndarray:
    """Numerically stable softmax over last axis."""
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def normalise_adjacency(A: np.ndarray) -> np.ndarray:
    """
    Compute the symmetrically normalised adjacency with self-loops:
      Ã_hat = D̃^{-1/2} Ã D̃^{-1/2}
    where Ã = A + I.

    This is the propagation matrix used in Kipf & Welling (2016) and
    directly used in the GCN layer forward pass (Eq. 16 of Janu et al.).
    """
    A_hat = A + np.eye(A.shape[0])                    # add self-loops
    degree = A_hat.sum(axis=1)
    D_inv_sqrt = np.diag(1.0 / np.sqrt(degree + 1e-12))
    return D_inv_sqrt @ A_hat @ D_inv_sqrt             # shape (P, P)


# ---------------------------------------------------------------------------
# GCN layer  (single layer forward pass)
# ---------------------------------------------------------------------------

class GCNLayer:
    """
    One spectral graph convolution layer.

    Forward pass (Eq. 16):
      Z^{l+1} = σ( A_hat  Z^{l}  W^{l+1} )

    Parameters
    ----------
    in_features  : int  Dimensionality of input node features.
    out_features : int  Dimensionality of output node features.
    activation   : callable  Non-linearity (default: ReLU).
    seed         : int  Random seed for weight initialisation.
    """

    def __init__(self, in_features: int, out_features: int,
                 activation=relu, seed: int = 0):
        self.in_features = in_features
        self.out_features = out_features
        self.activation = activation

        # Glorot (Xavier) uniform initialisation
        rng = np.random.default_rng(seed)
        limit = np.sqrt(6.0 / (in_features + out_features))
        self.W = rng.uniform(-limit, limit, (in_features, out_features))
        self.b = np.zeros(out_features)

    def forward(self, A_hat: np.ndarray, Z: np.ndarray) -> np.ndarray:
        """
        Parameters
        ----------
        A_hat : ndarray, shape (P, P)  Normalised adjacency (with self-loops).
        Z     : ndarray, shape (P, F)  Input node features.

        Returns
        -------
        Z_out : ndarray, shape (P, out_features)
        """
        # Message passing: aggregate neighbour features weighted by adjacency
        agg = A_hat @ Z                                # (P, F)
        # Linear transform + bias
        out = agg @ self.W + self.b                    # (P, out_features)
        return self.activation(out)

    def __repr__(self):
        return (f"GCNLayer(in={self.in_features}, "
                f"out={self.out_features})")


# ---------------------------------------------------------------------------
# Fully-connected layer
# ---------------------------------------------------------------------------

class FCLayer:
    """
    Dense (fully connected) layer.

    Parameters
    ----------
    in_dim    : int      Input dimension.
    out_dim   : int      Output dimension.
    activation: callable Non-linearity; None → linear.
    seed      : int
    """

    def __init__(self, in_dim: int, out_dim: int,
                 activation=relu, seed: int = 0):
        self.activation = activation
        rng = np.random.default_rng(seed)
        limit = np.sqrt(6.0 / (in_dim + out_dim))
        self.W = rng.uniform(-limit, limit, (in_dim, out_dim))
        self.b = np.zeros(out_dim)

    def forward(self, x: np.ndarray) -> np.ndarray:
        out = x @ self.W + self.b
        if self.activation is not None:
            out = self.activation(out)
        return out


# ---------------------------------------------------------------------------
# GCN-CSS Model
# ---------------------------------------------------------------------------

class GCNCSS:
    """
    Full GCN-CSS model (Janu et al., 2022).

    Architecture parameters match Table II of the paper:
      GCNConv1: 1  → 32
      GCNConv2: 32 → 64
      GCNConv3: 64 → 128
      Global Sum Pooling
      FC1:  128 → 64
      FC2:  64  → 2  (binary classification)

    Parameters
    ----------
    rho      : float  RBF bandwidth for graph construction.
    n_gcn    : int    Number of GCN layers (default 3 as per paper).
    hidden_dims : list  Feature dimensions after each GCN layer.
    fc_dims  : list   Hidden sizes of FC layers.
    seed     : int    Random seed for reproducibility.
    """

    def __init__(self, rho: float = 1.0,
                 hidden_dims: list = None,
                 fc_dims: list = None,
                 seed: int = 42):
        if hidden_dims is None:
            hidden_dims = [32, 64, 128]      # Table II: GCN layer widths
        if fc_dims is None:
            fc_dims = [64, 2]                # Table II: FC1=64, FC2=2

        self.graph_builder = RBFGraph(rho=rho)

        # Build GCN stack: 1 input feature → hidden_dims[-1] output features
        dims = [1] + hidden_dims
        self.gcn_layers = [
            GCNLayer(dims[i], dims[i+1], activation=relu, seed=seed+i)
            for i in range(len(hidden_dims))
        ]

        # Build FC stack
        fc_in = hidden_dims[-1]
        self.fc_layers = []
        for i, fc_out in enumerate(fc_dims):
            act = relu if i < len(fc_dims) - 1 else None   # last layer: linear
            self.fc_layers.append(FCLayer(fc_in, fc_out, activation=act, seed=seed+10+i))
            fc_in = fc_out

        # Detection threshold (set after Monte-Carlo calibration)
        self.threshold = 0.5

    # ------------------------------------------------------------------
    # Forward pass
    # ------------------------------------------------------------------

    def _forward_one(self, T: np.ndarray):
        """
        Forward pass for a single sensing matrix T.

        Parameters
        ----------
        T : ndarray, shape (active_SUs, M)  Sensing matrix.

        Returns
        -------
        probs : ndarray, shape (2,)  [P(H1|G), P(H0|G)]
        score : float                Likelihood ratio β_GCN (Eq. 28).
        """
        # Step 1: Build graph from sensing matrix
        X, A, _ = self.graph_builder.build(T)   # X: (P,1), A: (P,P)

        # Step 2: Normalised adjacency (with self-loops, Kipf & Welling)
        A_hat = normalise_adjacency(A)           # shape (P, P)

        # Step 3: GCN layers — message passing to get node embeddings
        Z = X.copy()                             # initial node features
        for gcn in self.gcn_layers:
            Z = gcn.forward(A_hat, Z)            # shape (P, hidden_dim)

        # Step 4: Global sum pooling → fixed-size graph representation
        # Sums all node features: ℝ^{P × F} → ℝ^F
        graph_repr = Z.sum(axis=0)               # shape (hidden_dims[-1],)

        # Step 5: Fully connected layers
        h = graph_repr
        for fc in self.fc_layers:
            h = fc.forward(h)

        # Step 6: Softmax → class probabilities
        probs = softmax(h)                       # shape (2,) = [P(H1), P(H0)]

        # GCN test statistic: likelihood ratio (Eq. 28)
        score = probs[0] / (probs[1] + 1e-12)

        return probs, score

    def predict_scores(self, matrices: list) -> np.ndarray:
        """
        Compute GCN test statistics β_GCN for a list of sensing matrices.

        Returns
        -------
        scores : ndarray, shape (n_samples,)
        """
        return np.array([self._forward_one(T)[1] for T in matrices])

    def predict(self, matrices: list) -> np.ndarray:
        """
        Binary prediction (H0=0, H1=1) using self.threshold.

        Returns
        -------
        preds : ndarray, shape (n_samples,)
        """
        scores = self.predict_scores(matrices)
        return (scores >= self.threshold).astype(int)

    # ------------------------------------------------------------------
    # Monte-Carlo threshold calibration (Eq. 30)
    # ------------------------------------------------------------------

    def calibrate_threshold(self, h0_matrices: list, target_pf: float = 0.1):
        """
        Set detection threshold γ to achieve desired false alarm probability P_f.

        Procedure (Algorithm from Section IV-C / Eq. 30):
          1. Run forward pass on H0 samples to get β_GCN | H0.
          2. Sort in descending order.
          3. γ = the value at rank  round((1−α) * L_n).

        Parameters
        ----------
        h0_matrices : list   Sensing matrices under H0.
        target_pf   : float  Desired false-alarm probability α.
        """
        scores_h0 = self.predict_scores(h0_matrices)
        scores_sorted = np.sort(scores_h0)[::-1]     # descending
        Ln = len(scores_sorted)
        idx = int(round((1 - target_pf) * Ln))
        idx = min(idx, Ln - 1)
        self.threshold = scores_sorted[idx]

    # ------------------------------------------------------------------
    # Training (supervised, cross-entropy minimisation)
    # ------------------------------------------------------------------

    def train(self, matrices: list, labels: np.ndarray,
              lr: float = 0.01, epochs: int = 50, verbose: bool = True):
        """
        Train GCN-CSS using stochastic gradient descent on cross-entropy loss.

        NOTE: This is a simplified numerical gradient (finite-differences)
        approach to illustrate the training loop without an autodiff framework.
        In practice (PyTorch/TF) backprop through GCN layers is used.

        For educational purposes the training here uses a heuristic
        weight-perturbation approach per mini-batch, which converges slowly
        but demonstrates the optimisation objective from the paper (Eq. 26-27).

        Parameters
        ----------
        matrices : list   Training sensing matrices (variable size).
        labels   : ndarray  Binary labels (0/1), shape (N,).
        lr       : float  Learning rate.
        epochs   : int    Number of passes over training data.
        verbose  : bool   Print epoch loss.

        Returns
        -------
        losses : list of float  Per-epoch average cross-entropy loss.
        """
        losses = []
        n = len(matrices)
        eps = 1e-7  # for log stability

        for epoch in range(epochs):
            epoch_loss = 0.0
            # Shuffle
            idx = np.random.permutation(n)
            for i in idx:
                T, y = matrices[i], labels[i]
                probs, _ = self._forward_one(T)

                # Cross-entropy loss (Eq. 26 log-likelihood)
                p_correct = probs[y]          # probability assigned to true class
                loss = -np.log(p_correct + eps)
                epoch_loss += loss

                # ── Simplified weight update ──────────────────────────────
                # Since we cannot backprop through NumPy GCN easily, we use
                # the output gradient to nudge the last FC layer weights.
                # This is NOT full backprop but illustrates the update step.
                # For full backprop, use PyTorch (see main.py torch note).
                grad_out = probs.copy()
                grad_out[y] -= 1.0           # softmax cross-entropy gradient

                # Update last FC layer (FC2) weights only for simplicity
                last_fc = self.fc_layers[-1]
                # We need the input to the last FC layer — re-run partial forward
                X, A, _ = self.graph_builder.build(T)
                A_hat = normalise_adjacency(A)
                Z = X.copy()
                for gcn in self.gcn_layers:
                    Z = gcn.forward(A_hat, Z)
                graph_repr = Z.sum(axis=0)
                # Pass through FC1
                h = graph_repr
                for fc in self.fc_layers[:-1]:
                    h = fc.forward(h)

                # Gradient w.r.t. W of last FC layer
                dW = np.outer(h, grad_out)   # (64, 2)
                db = grad_out                # (2,)
                last_fc.W -= lr * dW
                last_fc.b -= lr * db

            avg_loss = epoch_loss / n
            losses.append(avg_loss)
            if verbose and (epoch % 10 == 0 or epoch == epochs - 1):
                print(f"  [GCN-CSS] Epoch {epoch+1:3d}/{epochs}  "
                      f"loss = {avg_loss:.4f}")

        return losses

    def __repr__(self):
        return (f"GCNCSS(gcn_layers={self.gcn_layers}, "
                f"fc_layers={self.fc_layers})")

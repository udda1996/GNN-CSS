"""
sm_gin.py
=========
SM-GIN: Similarity-Measure Graph Isomorphism Network for Cooperative
Spectrum Sensing  (Li, Lu, Li, Ye — IEEE WCNC, 2024)

Key innovations over GCN-CSS:
  1. **Graph construction via Similarity Measure (SM)**:
     The received signal is converted to a graph using the SM matrix
     r² = 2(1 − R_x), which exploits the covariance structure and
     produces discriminative graph topologies under H0 vs H1.

  2. **Graph Isomorphism Network (GIN)** instead of GCN:
     GIN (Xu et al., 2019) is more expressive than GCN — it can
     distinguish graph structures that GCN cannot (Weisfeiler-Lehman test).

     GIN layer update (Eq. 14 in Li et al.):
       F_v^{k} = MLP^{k}( (1 + ε^{k}) · F_v^{k-1}
                           + Σ_{u ∈ N(v)} F_u^{k-1} )

  3. **Global mean pooling** aggregates node features:
       F_g = (1/M) Σ_v F_v^{K}

Architecture (Fig. 2):
  Input graph (A ∈ ℝ^{M×M}, F ∈ ℝ^{M×1})
    ↓
  GIN Layer 1 + ReLU  (1  → 32)
    ↓
  GIN Layer 2 + ReLU  (32 → 64)
    ↓
  Global Mean Pooling  → ℝ^{64}
    ↓
  FC1 + ReLU  (64 → 128)
    ↓
  FC2 + Softmax  (128 → 2)

Test statistic (Eq. 21):
  T_{SM-GIN} = s_{H0} · h_θ(G_u)  where s_{H0} = [1, 0]
  (i.e. T = P(H0 | G) → lower T → more likely H1)
"""

import numpy as np
from models.graph_construction import SimilarityMeasureGraph
from models.gcn_css import softmax, relu, FCLayer


# ---------------------------------------------------------------------------
# MLP helper (used inside GIN layer)
# ---------------------------------------------------------------------------

class MLP:
    """
    Two-layer MLP used inside GIN layers.

    Forward: x → Linear → BN (approx via layer norm) → ReLU → Linear → ReLU

    Parameters
    ----------
    in_dim  : int
    hidden  : int
    out_dim : int
    seed    : int
    """

    def __init__(self, in_dim: int, hidden: int, out_dim: int, seed: int = 0):
        rng = np.random.default_rng(seed)

        def glorot(a, b):
            lim = np.sqrt(6.0 / (a + b))
            return rng.uniform(-lim, lim, (a, b))

        self.W1 = glorot(in_dim, hidden)
        self.b1 = np.zeros(hidden)
        self.W2 = glorot(hidden, out_dim)
        self.b2 = np.zeros(out_dim)

    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        x : ndarray, shape (..., in_dim)
        Returns ndarray, shape (..., out_dim)
        """
        h = relu(x @ self.W1 + self.b1)
        return relu(h @ self.W2 + self.b2)


# ---------------------------------------------------------------------------
# GIN Layer
# ---------------------------------------------------------------------------

class GINLayer:
    """
    Graph Isomorphism Network layer (Xu et al., 2019).

    Update rule (Eq. 14 in Li et al.):
      F_v^{k} = MLP( (1 + ε) · F_v^{k-1}  +  Σ_{u ∈ N(v)} F_u^{k-1} )

    Key difference from GCN:
      - GCN uses a *mean* aggregator (normalised sum).
      - GIN uses a *sum* aggregator — theoretically more expressive.
      - ε is a learnable scalar (here initialised to 0 for simplicity).

    Parameters
    ----------
    in_dim  : int  Input feature dimension.
    out_dim : int  Output feature dimension.
    eps     : float  Initial value of learnable ε (Eq. 14).
    seed    : int
    """

    def __init__(self, in_dim: int, out_dim: int,
                 eps: float = 0.0, seed: int = 0):
        self.eps = eps
        # MLP inside GIN:  in_dim → 2*in_dim → out_dim
        self.mlp = MLP(in_dim, max(in_dim * 2, out_dim), out_dim, seed=seed)

    def forward(self, A: np.ndarray, F: np.ndarray) -> np.ndarray:
        """
        Parameters
        ----------
        A : ndarray, shape (M, M)  Adjacency matrix (binary or weighted).
        F : ndarray, shape (M, d_in)  Node features.

        Returns
        -------
        F_new : ndarray, shape (M, d_out)
        """
        # Neighbourhood aggregation (sum over neighbours)
        # Σ_{u ∈ N(v)} F_u = A @ F  (sum, not mean — key GIN property)
        neighbour_sum = A @ F                             # shape (M, d_in)

        # GIN update: self-feature scaled by (1+ε) + neighbour sum
        agg = (1.0 + self.eps) * F + neighbour_sum       # shape (M, d_in)

        # Apply MLP to get new node representations
        F_new = self.mlp.forward(agg)                    # shape (M, d_out)
        return F_new

    def __repr__(self):
        return f"GINLayer(eps={self.eps})"


# ---------------------------------------------------------------------------
# SM-GIN Model
# ---------------------------------------------------------------------------

class SMGIN:
    """
    Full SM-GIN model (Li et al., IEEE WCNC 2024).

    Architecture hyperparameters match Table I of the paper:
      M = 28 antennas  (user-configurable)
      GIN layer 1: 1  → 32
      GIN layer 2: 32 → 64
      Global MEAN Pooling (Eq. 16)
      FC1: 64  → 128
      FC2: 128 → 2

    Parameters
    ----------
    tau   : float  SM graph edge bandwidth parameter.
    kappa : float  SM graph edge distance threshold.
    hidden_dims : list  GIN layer output dims.
    fc_dims     : list  FC layer output dims.
    seed  : int
    """

    def __init__(self, tau: float = 1.0, kappa: float = 1.8,
                 hidden_dims: list = None, fc_dims: list = None,
                 seed: int = 42):
        if hidden_dims is None:
            hidden_dims = [32, 64]         # Table I
        if fc_dims is None:
            fc_dims = [128, 2]             # Table I

        self.graph_builder = SimilarityMeasureGraph(tau=tau, kappa=kappa)

        # GIN layers
        dims = [1] + hidden_dims
        self.gin_layers = [
            GINLayer(dims[i], dims[i+1], eps=0.0, seed=seed+i)
            for i in range(len(hidden_dims))
        ]

        # FC layers
        fc_in = hidden_dims[-1]
        self.fc_layers = []
        for j, fc_out in enumerate(fc_dims):
            act = relu if j < len(fc_dims) - 1 else None
            self.fc_layers.append(FCLayer(fc_in, fc_out, activation=act,
                                          seed=seed+20+j))
            fc_in = fc_out

        self.threshold = 0.5

    def _forward_one(self, X: np.ndarray):
        """
        Forward pass for one received signal matrix X ∈ ℂ^{M × N}.

        Returns
        -------
        probs : ndarray, shape (2,)   [P(H1|G), P(H0|G)]
        score : float                  T_{SM-GIN} = P(H0|G)  (Eq. 21–22)
        """
        # Step 1: Build SM graph
        F_node, A, W, r2 = self.graph_builder.build(X)
        # F_node: (M, 1), A: (M, M) binary

        # Step 2: GIN layers — aggregate graph features
        Z = F_node.copy()
        for gin in self.gin_layers:
            Z = gin.forward(A, Z)               # shape (M, hidden_dim)

        # Step 3: Global mean pooling (Eq. 16)
        #   F_g = (1/M) * Σ_v F_v
        F_g = Z.mean(axis=0)                    # shape (hidden_dims[-1],)

        # Step 4: FC network
        h = F_g
        for fc in self.fc_layers:
            h = fc.forward(h)

        # Step 5: Softmax
        probs = softmax(h)                      # [P(H1), P(H0)]

        # SM-GIN test statistic: T = s_{H0} · h_θ = P(H0|G)  (Eq. 21–22)
        # Lower T → more likely H1 (decision boundary: T < γ → H1)
        score = probs[1]                        # P(H0|G)

        return probs, score

    def predict_scores(self, signals: list) -> np.ndarray:
        """
        Return SM-GIN test statistics for all signals.

        Note: lower score → higher probability of H1.
        """
        return np.array([self._forward_one(X)[1] for X in signals])

    def predict(self, signals: list) -> np.ndarray:
        """
        Binary prediction: H1 if score < threshold, H0 otherwise.
        (Eq. 26: H0 if T_{SM-GIN} >= γ, H1 if T_{SM-GIN} < γ)
        """
        scores = self.predict_scores(signals)
        return (scores < self.threshold).astype(int)

    def calibrate_threshold(self, h0_signals: list, target_pf: float = 0.1):
        """
        Monte-Carlo threshold calibration (Eq. 25).

        Collect T_{SM-GIN} | H0, sort ascending, pick γ = T[floor(Pf * φ)].

        Parameters
        ----------
        h0_signals : list  Raw signal matrices under H0.
        target_pf  : float  Desired false-alarm rate P_f.
        """
        scores_h0 = self.predict_scores(h0_signals)
        scores_sorted = np.sort(scores_h0)                # ascending
        phi = len(scores_sorted)
        idx = int(np.floor(target_pf * phi))
        idx = max(0, min(idx, phi - 1))
        self.threshold = scores_sorted[idx]

    def train(self, signals: list, labels: np.ndarray,
              lr: float = 0.005, epochs: int = 50, verbose: bool = True):
        """
        Train SM-GIN using cross-entropy loss on last FC layer
        (simplified gradient step — same educational caveat as GCN-CSS).

        Parameters
        ----------
        signals : list   List of received signal matrices X ∈ ℂ^{M×N}.
        labels  : ndarray  Binary labels (0/1), shape (N,).
        lr      : float   Learning rate.
        epochs  : int     Training epochs.
        verbose : bool    Print progress.

        Returns
        -------
        losses : list of float
        """
        losses = []
        n = len(signals)
        eps_log = 1e-7

        for epoch in range(epochs):
            epoch_loss = 0.0
            idx_perm = np.random.permutation(n)
            for i in idx_perm:
                X, y = signals[i], labels[i]
                probs, _ = self._forward_one(X)

                # Cross-entropy loss
                loss = -np.log(probs[y] + eps_log)
                epoch_loss += loss

                # Gradient on last FC layer (simplified backprop)
                grad_out = probs.copy()
                grad_out[y] -= 1.0

                # Re-run to get input to last FC layer
                F_node, A, _, _ = self.graph_builder.build(X)
                Z = F_node.copy()
                for gin in self.gin_layers:
                    Z = gin.forward(A, Z)
                h = Z.mean(axis=0)
                for fc in self.fc_layers[:-1]:
                    h = fc.forward(h)

                last_fc = self.fc_layers[-1]
                dW = np.outer(h, grad_out)
                last_fc.W -= lr * dW
                last_fc.b -= lr * grad_out

            avg_loss = epoch_loss / n
            losses.append(avg_loss)
            if verbose and (epoch % 10 == 0 or epoch == epochs - 1):
                print(f"  [SM-GIN]  Epoch {epoch+1:3d}/{epochs}  "
                      f"loss = {avg_loss:.4f}")

        return losses

    def __repr__(self):
        return (f"SMGIN(gin_layers={self.gin_layers}, "
                f"fc_layers={self.fc_layers})")

"""
visualize.py
============
Plotting utilities for spectrum sensing evaluation.

Generates:
  1. ROC curves  (Pd vs Pf)          — for each model / SNR
  2. Pd vs SNR plots                  — at fixed Pf = 0.1
  3. Graph topology visualisation     — showing how graphs change with SNR
  4. Training loss curves
"""

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')                    # headless rendering (no display needed)
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches


SAVE_DIR = os.path.join(os.path.dirname(__file__), '..', 'results')
os.makedirs(SAVE_DIR, exist_ok=True)

# Consistent colour palette across all plots
COLOURS = {
    'GCN-CSS':   '#1f77b4',    # blue
    'SM-GIN':    '#ff7f0e',    # orange
    'SCM-GNN':   '#2ca02c',    # green
    'ANN':       '#d62728',    # red
    'ED':        '#9467bd',    # purple
    'MED':       '#8c564b',    # brown
    'CAV':       '#e377c2',    # pink
    'RSS':       '#7f7f7f',    # grey
}

LINE_STYLES = ['-', '--', '-.', ':', (0,(3,1,1,1)), (0,(5,1))]


# ---------------------------------------------------------------------------
# 1. ROC Curves
# ---------------------------------------------------------------------------

def plot_roc(roc_data: dict, snr_db: float, filename: str = None,
             title_suffix: str = ''):
    """
    Plot ROC curves for multiple methods at a given SNR.

    Parameters
    ----------
    roc_data : dict   {method_name: (pf_arr, pd_arr)}
    snr_db   : float  SNR label for the title.
    filename : str    Output filename (auto-generated if None).
    title_suffix : str  Extra label (e.g. fading type).
    """
    fig, ax = plt.subplots(figsize=(7, 6))

    for idx, (name, (pf, pd)) in enumerate(roc_data.items()):
        color = COLOURS.get(name, f'C{idx}')
        ls = LINE_STYLES[idx % len(LINE_STYLES)]
        ax.plot(pf, pd, label=name, color=color, linestyle=ls, linewidth=2)

    ax.plot([0, 1], [0, 1], 'k--', linewidth=0.8, label='Random')
    ax.set_xlabel('Probability of False Alarm $P_f$', fontsize=13)
    ax.set_ylabel('Probability of Detection $P_d$', fontsize=13)
    ax.set_title(f'ROC Curves  (SNR = {snr_db:.0f} dB){title_suffix}', fontsize=13)
    ax.legend(fontsize=11, loc='lower right')
    ax.grid(True, alpha=0.35)
    ax.set_xlim([0, 1]);  ax.set_ylim([0, 1])

    fname = filename or f'roc_snr{int(snr_db):+d}dB.png'
    path = os.path.join(SAVE_DIR, fname)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  [Plot] Saved ROC curve → {path}")
    return path


# ---------------------------------------------------------------------------
# 2. Pd vs SNR
# ---------------------------------------------------------------------------

def plot_pd_vs_snr(pd_snr_data: dict, snr_range: np.ndarray,
                   pf_target: float = 0.1, filename: str = None,
                   title_suffix: str = ''):
    """
    Plot detection probability vs SNR at a fixed false alarm rate.

    Parameters
    ----------
    pd_snr_data : dict   {method_name: np.ndarray of Pd values}
    snr_range   : ndarray  SNR values in dB.
    pf_target   : float  Fixed Pf.
    filename    : str    Output filename.
    title_suffix: str
    """
    fig, ax = plt.subplots(figsize=(8, 6))

    for idx, (name, pd_vals) in enumerate(pd_snr_data.items()):
        color = COLOURS.get(name, f'C{idx}')
        ls = LINE_STYLES[idx % len(LINE_STYLES)]
        ax.plot(snr_range, pd_vals, marker='o', label=name,
                color=color, linestyle=ls, linewidth=2, markersize=5)

    ax.axhline(y=pf_target, color='gray', linestyle=':', linewidth=0.8,
               label=f'$P_f$ = {pf_target}')
    ax.set_xlabel('SNR (dB)', fontsize=13)
    ax.set_ylabel(f'$P_d$  (at $P_f$ = {pf_target})', fontsize=13)
    ax.set_title(f'Detection Probability vs SNR{title_suffix}', fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.35)
    ax.set_ylim([0, 1.02])

    fname = filename or f'pd_vs_snr_pf{int(pf_target*100)}.png'
    path = os.path.join(SAVE_DIR, fname)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  [Plot] Saved Pd-SNR plot → {path}")
    return path


# ---------------------------------------------------------------------------
# 3. Graph topology visualisation  (SM-GIN insight)
# ---------------------------------------------------------------------------

def plot_graph_topology(adjacency_matrices: dict, M: int, filename: str = None):
    """
    Visualise SM-GIN graph adjacency matrices at different SNRs.

    Recreates Fig. 3 from Li et al. (WCNC 2024):
    shows how graph connectivity increases with SNR.

    Parameters
    ----------
    adjacency_matrices : dict  {snr_label: A ∈ ℝ^{M×M}}
    M                  : int   Number of nodes (antennas).
    filename           : str   Output filename.
    """
    n_plots = len(adjacency_matrices)
    fig, axes = plt.subplots(1, n_plots, figsize=(4 * n_plots, 4))
    if n_plots == 1:
        axes = [axes]

    for ax, (label, A) in zip(axes, adjacency_matrices.items()):
        # Draw nodes in a circle
        angles = np.linspace(0, 2 * np.pi, M, endpoint=False)
        xs = np.cos(angles)
        ys = np.sin(angles)

        # Draw edges
        n_edges = 0
        for i in range(M):
            for j in range(i + 1, M):
                if A[i, j] > 0:
                    ax.plot([xs[i], xs[j]], [ys[i], ys[j]],
                            color='steelblue', alpha=0.5, linewidth=0.8)
                    n_edges += 1

        # Draw nodes
        ax.scatter(xs, ys, s=80, color='tomato', zorder=5)
        for k in range(M):
            ax.annotate(str(k + 1), (xs[k], ys[k]),
                        fontsize=6, ha='center', va='center', zorder=6)

        ax.set_title(f'SNR = {label}\n({n_edges} edges)', fontsize=11)
        ax.set_aspect('equal')
        ax.axis('off')

    fig.suptitle('SM-GIN Graph Topology at Different SNRs', fontsize=13)
    fname = filename or 'sm_gin_graph_topology.png'
    path = os.path.join(SAVE_DIR, fname)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  [Plot] Saved graph topology → {path}")
    return path


# ---------------------------------------------------------------------------
# 4. Covariance matrix visualisation  (SCM-GNN insight)
# ---------------------------------------------------------------------------

def plot_covariance_matrices(cov_h1: np.ndarray, cov_h0: np.ndarray,
                              filename: str = None):
    """
    Visualise covariance matrices under H1 and H0, recreating Fig. 1
    from Dong et al. (SCM-GNN, TCCN 2025).

    Shows the visual difference between R_y under H1 and H0.

    Parameters
    ----------
    cov_h1 : ndarray  Covariance matrix w/ smooth factor under H1.
    cov_h0 : ndarray  Covariance matrix w/ smooth factor under H0.
    filename : str
    """
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    for ax, cov, label in zip(axes, [cov_h1, cov_h0], ['H1 (PU present)', 'H0 (PU absent)']):
        im = ax.imshow(np.abs(cov), aspect='auto', cmap='viridis')
        ax.set_title(f'$R_y(N)$ — {label}', fontsize=12)
        ax.set_xlabel('Column index', fontsize=10)
        ax.set_ylabel('Row index', fontsize=10)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle('Covariance Matrix with Smooth Factor (SCM-GNN)', fontsize=13)
    fname = filename or 'scm_gnn_covariance_matrices.png'
    path = os.path.join(SAVE_DIR, fname)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  [Plot] Saved covariance matrices → {path}")
    return path


# ---------------------------------------------------------------------------
# 5. Training loss curves
# ---------------------------------------------------------------------------

def plot_training_losses(loss_data: dict, filename: str = None):
    """
    Plot training loss vs epoch for all trained models.

    Parameters
    ----------
    loss_data : dict  {model_name: list_of_losses}
    filename  : str
    """
    fig, ax = plt.subplots(figsize=(8, 5))

    for idx, (name, losses) in enumerate(loss_data.items()):
        color = COLOURS.get(name, f'C{idx}')
        epochs = np.arange(1, len(losses) + 1)
        ax.plot(epochs, losses, label=name, color=color,
                linewidth=2, marker='.' if len(losses) <= 50 else None)

    ax.set_xlabel('Epoch', fontsize=13)
    ax.set_ylabel('Cross-Entropy Loss', fontsize=13)
    ax.set_title('Training Loss Curves', fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.35)

    fname = filename or 'training_losses.png'
    path = os.path.join(SAVE_DIR, fname)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  [Plot] Saved training losses → {path}")
    return path


# ---------------------------------------------------------------------------
# 6. Hidden-node ablation bar plot  (GCN-CSS Fig. 7)
# ---------------------------------------------------------------------------

def plot_hidden_node_ablation(pd_data: dict, snr_labels: list,
                               filename: str = None):
    """
    Bar plot showing Pd for different numbers of hidden nodes across SNRs.
    Recreates Fig. 7 from Janu et al. (GCN-CSS).

    Parameters
    ----------
    pd_data   : dict  {n_hidden: {snr_label: pd_value}}
    snr_labels: list  SNR labels (strings), e.g. ['-20dB', '-16dB', ...]
    filename  : str
    """
    hidden_counts = list(pd_data.keys())
    n_hidden = len(hidden_counts)
    n_snr = len(snr_labels)

    x = np.arange(n_snr)
    width = 0.8 / n_hidden

    fig, ax = plt.subplots(figsize=(9, 5))
    colors = plt.cm.get_cmap('tab10', n_hidden)

    for i, nh in enumerate(hidden_counts):
        pd_vals = [pd_data[nh].get(s, 0.0) for s in snr_labels]
        offset = (i - n_hidden / 2 + 0.5) * width
        ax.bar(x + offset, pd_vals, width=width * 0.9,
               color=colors(i), label=f'HN = {nh}')

    ax.set_xticks(x)
    ax.set_xticklabels(snr_labels)
    ax.set_xlabel('SNR (dB)', fontsize=13)
    ax.set_ylabel('$P_d$', fontsize=13)
    ax.set_title('Effect of Hidden Nodes on $P_d$  (GCN-CSS)', fontsize=13)
    ax.legend(fontsize=11)
    ax.grid(True, axis='y', alpha=0.35)
    ax.set_ylim([0, 1.05])

    fname = filename or 'gcncss_hidden_node_ablation.png'
    path = os.path.join(SAVE_DIR, fname)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"  [Plot] Saved hidden-node ablation → {path}")
    return path


# ---------------------------------------------------------------------------
# 7. Summary AUC comparison table (printed)
# ---------------------------------------------------------------------------

def print_auc_table(auc_data: dict):
    """
    Print a formatted table of AUC values for each model.

    Parameters
    ----------
    auc_data : dict  {model_name: auc_value}
    """
    print("\n" + "=" * 45)
    print(f"  {'Model':<20} {'AUC':>10}")
    print("-" * 45)
    for name, val in sorted(auc_data.items(), key=lambda x: -x[1]):
        bar = '█' * int(val * 20)
        print(f"  {name:<20} {val:>8.4f}  {bar}")
    print("=" * 45 + "\n")

"""
main.py
=======
Entry point for the GNN-based Cooperative Spectrum Sensing project.

This script trains and evaluates all three GNN models from the literature:
  1. GCN-CSS  (Janu et al., IEEE TVT 2022)
  2. SM-GIN   (Li et al., IEEE WCNC 2024)
  3. SCM-GNN  (Dong et al., IEEE TCCN 2025)

Along with classical baselines:
  - Energy Detector (ED)
  - Maximum Eigenvalue Detector (MED)
  - CAV Detector
  - ANN baseline

Experiments run:
  A. ROC curves at a fixed SNR (comparing all models)
  B. Pd vs SNR sweep (at Pf = 0.1)
  C. Hidden-node ablation (GCN-CSS)
  D. Graph topology visualisation (SM-GIN)
  E. Covariance matrix visualisation (SCM-GNN)

Usage:
  python main.py

All plots are saved to results/.
"""

import sys
import os
import numpy as np

# ── Make project importable from any directory ───────────────────────────────
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from data.dataset_generator import (
    build_css_dataset, build_single_su_dataset,
    generate_single_su_signal, covariance_smooth_factor, train_test_split
)
from models.gcn_css import GCNCSS
from models.sm_gin import SMGIN
from models.scm_gnn import SCMGNN
from models.graph_construction import SimilarityMeasureGraph
from utils.metrics import (
    EnergyDetector, MaxEigenvalueDetector, CAVDetector, RSSDetector,
    ANNBaseline, compute_roc, auc, pd_at_fixed_pf
)
from utils.visualize import (
    plot_roc, plot_pd_vs_snr, plot_graph_topology,
    plot_covariance_matrices, plot_training_losses,
    plot_hidden_node_ablation, print_auc_table
)


# ═══════════════════════════════════════════════════════════════════════════
# Configuration
# ═══════════════════════════════════════════════════════════════════════════

# Reduce sample counts for fast demo — increase for publication-quality results
N_TRAIN = 200        # training samples per model
N_TEST  = 100        # test samples per model
EPOCHS  = 30         # training epochs (increase to 100+ for convergence)
SNR_FIXED = -12.0    # SNR for ROC curve experiment (dB)
PF_TARGET = 0.1      # IEEE 802.22 target false alarm rate
SEED = 42
np.random.seed(SEED)

# SNR sweep range (Pd vs SNR plot)
SNR_RANGE = np.arange(-20, -6, 2)    # [-20, -18, ..., -8] dB

print("=" * 65)
print("  GNN-Based Cooperative Spectrum Sensing — Full Pipeline")
print("=" * 65)
print(f"  Training samples : {N_TRAIN}")
print(f"  Test samples     : {N_TEST}")
print(f"  Epochs           : {EPOCHS}")
print(f"  Fixed SNR        : {SNR_FIXED} dB")
print(f"  SNR sweep        : {SNR_RANGE[0]} to {SNR_RANGE[-1]} dB")
print("=" * 65 + "\n")


# ═══════════════════════════════════════════════════════════════════════════
# EXPERIMENT A — ROC Curves at fixed SNR
# ═══════════════════════════════════════════════════════════════════════════

print("─" * 65)
print("EXPERIMENT A: ROC curves at SNR = {:.0f} dB".format(SNR_FIXED))
print("─" * 65)

# ── A1: GCN-CSS (multi-SU, multi-antenna, fading, hidden nodes) ──────────
print("\n[A1] Building GCN-CSS dataset (S=15 SUs, M=15 antennas)...")
gcn_matrices, gcn_labels = build_css_dataset(
    n_samples=N_TRAIN + N_TEST, S=8, M=8, N=100,
    snr_db=SNR_FIXED, hidden_nodes_list=[0, 2, 4],
    fading_mix=True, imperfect_reporting=False)

gcn_train_X, gcn_train_y, gcn_test_X, gcn_test_y = train_test_split(
    gcn_matrices, gcn_labels,
    test_ratio=N_TEST / (N_TRAIN + N_TEST), seed=SEED)

print(f"  Train: {len(gcn_train_X)} samples  |  Test: {len(gcn_test_X)} samples")

# Instantiate and train GCN-CSS
gcn_model = GCNCSS(rho=1.0, hidden_dims=[32, 64, 128], fc_dims=[64, 2], seed=SEED)
print("\n  Training GCN-CSS...")
gcn_losses = gcn_model.train(gcn_train_X, gcn_train_y,
                              lr=0.005, epochs=EPOCHS, verbose=True)

# Calibrate threshold and get test scores
gcn_h0_test = [gcn_test_X[i] for i in range(len(gcn_test_y)) if gcn_test_y[i] == 0]
gcn_model.calibrate_threshold(gcn_h0_test, target_pf=PF_TARGET)
gcn_scores = gcn_model.predict_scores(gcn_test_X)

# ── A2: RSS baseline for same GCN-CSS data ───────────────────────────────
rss_det = RSSDetector()
rss_scores = rss_det.compute_statistics(gcn_test_X)

# ── A3: ANN baseline on same data ────────────────────────────────────────
# For ANN: pad all sensing matrices to max size, flatten as input
max_size = max(T.shape[0] * T.shape[1] for T in gcn_train_X)
def pad_flatten(T, max_size):
    flat = T.flatten()
    padded = np.zeros(max_size)
    padded[:len(flat)] = flat
    return padded

ann_train_X = [pad_flatten(T, max_size) for T in gcn_train_X]
ann_test_X  = [pad_flatten(T, max_size) for T in gcn_test_X]

ann_model = ANNBaseline(input_dim=max_size, hidden=100, seed=SEED)
print("\n  Training ANN baseline...")
ann_losses = ann_model.train(ann_train_X, gcn_train_y,
                              lr=0.01, epochs=EPOCHS, verbose=True)
ann_h0_test = [ann_test_X[i] for i in range(len(gcn_test_y)) if gcn_test_y[i] == 0]
ann_model.calibrate_threshold(ann_h0_test, target_pf=PF_TARGET)
ann_scores = ann_model.predict_scores(ann_test_X)

# ── A4: SM-GIN (single SU, multi-antenna, AWGN) ──────────────────────────
print("\n[A2] Building SM-GIN dataset (M=8 antennas, AWGN)...")
M_smgin = 8
smgin_raw, smgin_labels = build_single_su_dataset(
    n_samples=N_TRAIN + N_TEST, M=M_smgin, N=100,
    snr_db=SNR_FIXED, fading='rayleigh', stat='raw')

smgin_train_X, smgin_train_y, smgin_test_X, smgin_test_y = train_test_split(
    smgin_raw, smgin_labels,
    test_ratio=N_TEST / (N_TRAIN + N_TEST), seed=SEED)

smgin_model = SMGIN(tau=1.0, kappa=1.8,
                    hidden_dims=[32, 64], fc_dims=[128, 2], seed=SEED)
print("\n  Training SM-GIN...")
smgin_losses = smgin_model.train(smgin_train_X, smgin_train_y,
                                  lr=0.005, epochs=EPOCHS, verbose=True)

smgin_h0_test = [smgin_test_X[i] for i in range(len(smgin_test_y))
                 if smgin_test_y[i] == 0]
smgin_model.calibrate_threshold(smgin_h0_test, target_pf=PF_TARGET)

# SM-GIN score: P(H0|G), lower → H1.  Convert to H1-score for ROC: 1 - score
smgin_raw_scores = smgin_model.predict_scores(smgin_test_X)
smgin_scores = 1.0 - smgin_raw_scores          # higher → H1

# Classical baselines on same data
ed_det  = EnergyDetector()
med_det = MaxEigenvalueDetector()
cav_det = CAVDetector()
ed_scores  = ed_det.compute_statistics(smgin_test_X)
med_scores = med_det.compute_statistics(smgin_test_X)
cav_scores = cav_det.compute_statistics(smgin_test_X)

# ── A5: SCM-GNN (single SU, multi-antenna, smooth-factor covariance) ─────
print("\n[A3] Building SCM-GNN dataset (M=8, ζ=4, Rayleigh fading)...")
M_scm = 8
zeta  = 4
scm_cov, scm_labels = build_single_su_dataset(
    n_samples=N_TRAIN + N_TEST, M=M_scm, N=200,
    snr_db=SNR_FIXED, fading='rayleigh', stat='cov_smooth')

scm_train_X, scm_train_y, scm_test_X, scm_test_y = train_test_split(
    scm_cov, scm_labels,
    test_ratio=N_TEST / (N_TRAIN + N_TEST), seed=SEED)

scm_model = SCMGNN(M=M_scm, zeta=zeta,
                    n_patch=M_scm, s_patch=M_scm,
                    K=2, eta=0.5,
                    hidden_dims=[32, 64], fc_dims=[64, 2], seed=SEED)
print("\n  Training SCM-GNN...")
scm_losses = scm_model.train(scm_train_X, scm_train_y,
                              lr=0.005, epochs=EPOCHS, verbose=True)

scm_h0_test = [scm_test_X[i] for i in range(len(scm_test_y))
               if scm_test_y[i] == 0]
scm_model.calibrate_threshold(scm_h0_test, target_pf=PF_TARGET)
scm_scores = scm_model.predict_scores(scm_test_X)

# ── Compute & plot ROC for SM-GIN dataset (common test) ──────────────────
print("\n  Computing ROC curves...")

roc_results = {}
for name, scores, labels in [
    ('SM-GIN',   smgin_scores,  smgin_test_y),
    ('ED',        ed_scores,    smgin_test_y),
    ('MED',       med_scores,   smgin_test_y),
    ('CAV',       cav_scores,   smgin_test_y),
]:
    pf, pd = compute_roc(scores, labels)
    roc_results[name] = (pf, pd)
    auc_val = auc(pf, pd)
    pd_val  = pd_at_fixed_pf(scores, labels, PF_TARGET)
    print(f"  {name:<12}  AUC={auc_val:.4f}  Pd@Pf=0.1={pd_val:.4f}")

plot_roc(roc_results, snr_db=SNR_FIXED,
         filename='roc_smgin_vs_baselines.png',
         title_suffix=' — SM-GIN vs Classical')

# Separate ROC for GCN-CSS
roc_gcn = {}
for name, scores, labels in [
    ('GCN-CSS', gcn_scores,  gcn_test_y),
    ('ANN',     ann_scores,  gcn_test_y),
    ('RSS',     rss_scores,  gcn_test_y),
]:
    pf, pd = compute_roc(scores, labels)
    roc_gcn[name] = (pf, pd)
    auc_val = auc(pf, pd)
    print(f"  {name:<12}  AUC={auc_val:.4f}  "
          f"Pd@Pf=0.1={pd_at_fixed_pf(scores, labels, PF_TARGET):.4f}")

plot_roc(roc_gcn, snr_db=SNR_FIXED,
         filename='roc_gcncss_vs_ann.png',
         title_suffix=' — GCN-CSS vs ANN/RSS')


# ═══════════════════════════════════════════════════════════════════════════
# EXPERIMENT B — Pd vs SNR sweep
# ═══════════════════════════════════════════════════════════════════════════

print("\n" + "─" * 65)
print("EXPERIMENT B: Pd vs SNR  (Pf = {})".format(PF_TARGET))
print("─" * 65)

pd_snr = {name: [] for name in ['SM-GIN', 'ED', 'MED', 'CAV']}

for snr in SNR_RANGE:
    print(f"  SNR = {snr:+.0f} dB ...", end=' ', flush=True)

    # Generate test data at this SNR
    raw_test, lbl_test = build_single_su_dataset(
        n_samples=N_TEST, M=M_smgin, N=100,
        snr_db=float(snr), fading='rayleigh', stat='raw')

    # SM-GIN (use already-trained model — zero-shot generalisation)
    sc_smgin = 1.0 - smgin_model.predict_scores(raw_test)
    pd_snr['SM-GIN'].append(pd_at_fixed_pf(sc_smgin, lbl_test, PF_TARGET))

    # Classical baselines
    for det_name, det in [('ED', ed_det), ('MED', med_det), ('CAV', cav_det)]:
        sc = det.compute_statistics(raw_test)
        pd_snr[det_name].append(pd_at_fixed_pf(sc, lbl_test, PF_TARGET))

    print("done")

for name, vals in pd_snr.items():
    print(f"  {name:<12}: " + "  ".join(f"{v:.3f}" for v in vals))

plot_pd_vs_snr(
    {k: np.array(v) for k, v in pd_snr.items()},
    snr_range=SNR_RANGE, pf_target=PF_TARGET,
    filename='pd_vs_snr_smgin.png',
    title_suffix=' — SM-GIN vs Baselines (Rayleigh)')


# ═══════════════════════════════════════════════════════════════════════════
# EXPERIMENT C — GCN-CSS Hidden-Node Ablation
# ═══════════════════════════════════════════════════════════════════════════

print("\n" + "─" * 65)
print("EXPERIMENT C: GCN-CSS Hidden-Node Ablation")
print("─" * 65)

hidden_counts = [0, 2, 4, 6]
snr_labels_abl = ['-20dB', '-16dB', '-12dB', '-10dB']
snr_vals_abl   = [-20.0, -16.0, -12.0, -10.0]
pd_hidden = {nh: {} for nh in hidden_counts}

for nh in hidden_counts:
    for snr, snr_lbl in zip(snr_vals_abl, snr_labels_abl):
        mats, lbls = build_css_dataset(
            n_samples=N_TEST, S=8, M=8, N=100,
            snr_db=float(snr),
            hidden_nodes_list=[nh],          # fixed hidden count
            fading_mix=True)
        sc = gcn_model.predict_scores(mats)
        pd_val = pd_at_fixed_pf(sc, lbls, PF_TARGET)
        pd_hidden[nh][snr_lbl] = pd_val
        print(f"  HN={nh}  SNR={snr_lbl}  Pd={pd_val:.4f}")

plot_hidden_node_ablation(pd_hidden, snr_labels=snr_labels_abl)


# ═══════════════════════════════════════════════════════════════════════════
# EXPERIMENT D — SM-GIN Graph Topology Visualisation
# ═══════════════════════════════════════════════════════════════════════════

print("\n" + "─" * 65)
print("EXPERIMENT D: SM-GIN Graph Topology Visualisation")
print("─" * 65)

from data.dataset_generator import generate_single_su_signal

graph_builder_viz = SimilarityMeasureGraph(tau=1.0, kappa=1.8)
snr_viz = {'∞ (AWGN)': None, '-10dB': -10.0, '-2dB': -2.0, '3dB': 3.0}
adj_mats = {}

for label, snr in snr_viz.items():
    if snr is None:
        # Pure noise (H0)
        X_viz = generate_single_su_signal(M_smgin, 100, -20.0,
                                          fading='none', label=0)
    else:
        X_viz = generate_single_su_signal(M_smgin, 100, snr,
                                          fading='rayleigh', label=1)
    _, A_viz, _, _ = graph_builder_viz.build(X_viz)
    adj_mats[label] = A_viz
    n_edges = int(A_viz.sum()) // 2
    print(f"  SNR={label:<12}  edges={n_edges}")

plot_graph_topology(adj_mats, M=M_smgin)


# ═══════════════════════════════════════════════════════════════════════════
# EXPERIMENT E — SCM-GNN Covariance Matrix Visualisation
# ═══════════════════════════════════════════════════════════════════════════

print("\n" + "─" * 65)
print("EXPERIMENT E: SCM-GNN Covariance Matrix Visualisation")
print("─" * 65)

X_h1 = generate_single_su_signal(M_scm, 200, -10.0, fading='rayleigh', label=1)
X_h0 = generate_single_su_signal(M_scm, 200, -10.0, fading='rayleigh', label=0)
Ry_h1 = covariance_smooth_factor(X_h1, zeta=zeta)
Ry_h0 = covariance_smooth_factor(X_h0, zeta=zeta)
plot_covariance_matrices(Ry_h1, Ry_h0)
print(f"  R_y shape: {Ry_h1.shape}  (ζ={zeta}, M={M_scm})")


# ═══════════════════════════════════════════════════════════════════════════
# Training Loss Summary
# ═══════════════════════════════════════════════════════════════════════════

print("\n" + "─" * 65)
print("Training Loss Summary")
print("─" * 65)
plot_training_losses({'GCN-CSS': gcn_losses,
                      'SM-GIN':  smgin_losses,
                      'SCM-GNN': scm_losses,
                      'ANN':     ann_losses})


# ═══════════════════════════════════════════════════════════════════════════
# Final AUC Summary
# ═══════════════════════════════════════════════════════════════════════════

print("\n" + "─" * 65)
print("Final AUC Summary (SM-GIN experiment test set)")
print("─" * 65)

auc_summary = {}
for name, scores, labels in [
    ('SM-GIN',  smgin_scores,  smgin_test_y),
    ('ED',      ed_scores,     smgin_test_y),
    ('MED',     med_scores,    smgin_test_y),
    ('CAV',     cav_scores,    smgin_test_y),
    ('GCN-CSS', gcn_scores,    gcn_test_y),
    ('ANN',     ann_scores,    gcn_test_y),
]:
    pf, pd = compute_roc(scores, labels)
    auc_summary[name] = auc(pf, pd)

print_auc_table(auc_summary)

print("\n✓ All experiments complete.  Results saved to: results/")
print("=" * 65)

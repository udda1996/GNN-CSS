# GNN-Based Cooperative Spectrum Sensing — Full Project

## Papers Implemented
1. **GCN-CSS** — "A Graph Convolution Network Based Adaptive Cooperative Spectrum Sensing in Cognitive Radio Network" (Janu et al., IEEE TVT 2022)
2. **SM-GIN** — "Graph Neural Network Based Cooperative Spectrum Sensing for Cognitive Radio" (Li et al., IEEE WCNC 2024)
3. **SCM-GNN** — "SCM-GNN: A Graph Neural Network-Based Multi-Antenna Spectrum Sensing in Cognitive Radio" (Dong et al., IEEE TCCN 2025)

## Project Structure
```
gnn_css_project/
├── data/
│   └── dataset_generator.py     # Signal + sensing matrix generation (all fading models)
├── models/
│   ├── graph_construction.py    # Graph building: RBF, SM-based, Patch-Embedding
│   ├── gcn_css.py               # GCN-CSS model (Janu et al.)
│   ├── sm_gin.py                # SM-GIN model (Li et al.)
│   └── scm_gnn.py               # SCM-GNN model (Dong et al.)
├── utils/
│   ├── metrics.py               # ROC, Pd, Pf, AUC computation
│   └── visualize.py             # ROC curves, Pd vs SNR plots
├── main.py                      # Entry point — train & evaluate all models
└── README.md
```

## How to Run
```bash
python main.py
```
Results (ROC curves, Pd-SNR plots) are saved to `results/`.

## Requirements
- Python 3.8+
- numpy, scipy, scikit-learn, matplotlib

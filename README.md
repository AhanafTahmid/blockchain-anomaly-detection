# Blockchain Anomaly Detection: A Comprehensive Analysis of Bitcoin Transaction Fraud Detection

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-%23EE4C2C.svg?style=flat&logo=PyTorch&logoColor=white)](https://pytorch.org/)
[![Jupyter](https://img.shields.io/badge/jupyter-%23FA0F00.svg?style=flat&logo=jupyter&logoColor=white)](https://jupyter.org/)

## 🔍 Overview

This research project presents a comprehensive analysis of blockchain anomaly detection using the Elliptic Bitcoin dataset. We implement and compare multiple machine learning approaches including classical ML models, deep learning transformers, graph neural networks, and unsupervised anomaly detection methods to identify illicit Bitcoin transactions.

![Dataset Overview](dataset.png)

## 📊 Dataset

This project utilizes the **Elliptic Bitcoin Dataset** from [Kaggle](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set), which contains:

- **203,769 Bitcoin transactions** spanning 49 time steps (approximately 3 hours each)
- **166 features** per transaction:
  - 94 local features (transaction-specific)
  - 72 aggregated features (neighborhood information)
- **Transaction Labels**:
  - Illicit (class 1): 4,545 transactions
  - Licit (class 2): 42,019 transactions  
  - Unknown (unlabeled): 157,205 transactions
- **Transaction Graph**: Edge list representing Bitcoin transaction flows

### Dataset Structure
```
elliptic_txs_features.csv    # Node features (166 features)
elliptic_txs_classes.csv     # Node labels (illicit/licit/unknown)
elliptic_txs_edgelist.csv    # Graph edges (transaction flows)
```

## 🛠️ Methodology

### 1. Classical Machine Learning
- **Random Forest**: Ensemble method with 200 trees, class balancing
- **XGBoost**: Gradient boosting with optimized hyperparameters
- **Logistic Regression**: Linear model with balanced class weights

### 2. Transformer
- **TabTransformer**: Transformer-based architecture for tabular data with attention mechanisms

### 3. Unsupervised Anomaly Detection
- **Local Outlier Factor (LOF)**: Density-based anomaly detection

### 4. Graph Neural Networks + Deep Learning Models
- **Graph Attention Network (GAT)**: Multi-head attention on graph structure
- **GraphSAGE**: Sampling and aggregating approach for large graphs
- **Graph Autoencoder (GAE)**: Unsupervised representation learning

## 📈 Results

![Model Accuracy Comparison](model%20accuracy.png)

![ROC-AUC Comparison](roc-auc%20comparison.png)


### Key Findings

1. **Classical ML Dominance**: Random Forest and XGBoost achieved the highest performance (98.4%+ accuracy)
2. **Deep Learning Competitiveness**: TabTransformer performed well with 98.2% accuracy
3. **Graph Models**: GAT and GraphSAGE leveraged network structure effectively (97.8%+ accuracy)
4. **Unsupervised Methods**: LOF and GAE showed promise for unlabeled anomaly detection

## 📝 Technical Details

### Data Preprocessing
- Robust scaling for numerical stability
- Graph construction from transaction flows
- Train/validation/test split with stratification
- Handling of temporal aspects (49 time steps)

### Model Architecture
- **TabTransformer**: 3-layer transformer encoder with multi-head attention
- **GAT**: 3-layer architecture with 8 attention heads
- **GraphSAGE**: 3-layer sampling and aggregation
- **Classical ML**: Optimized hyperparameters with cross-validation

### Evaluation Metrics
- Accuracy, Precision, Recall, F1-Score
- ROC-AUC for ranking performance
- Confusion matrices for error analysis
- Computational efficiency comparison

## 📖 Citation

If you use this code in your research, please cite:

```bibtex
@misc{blockchain-anomaly-detection-2026,
  title={Blockchain Anomaly Detection: A Comprehensive Analysis of Bitcoin Transaction Fraud Detection},
  author={Ahanaf Tahmid},
  year={2026},
  howpublished={\url{https://github.com/AhanafTahmid/blockchain-anomaly-detection}}
}
```

## 📞 Contact

For questions or collaborations, please reach out:

- GitHub: [@AhanafTahmid](https://github.com/AhanafTahmid)
- Email: ahanaftahmid57@gmail.com

---

**Disclaimer**: This research is for educational and academic purposes only. The models and findings should not be used for actual financial fraud detection without proper validation and compliance with relevant regulations.